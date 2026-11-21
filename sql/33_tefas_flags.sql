-- Fund screening flags: measurable outliers to look into. NOT a verdict of fraud or a "pyramid" label.
-- Params: tefas_dir, window, min_obs, min_peers, smooth_pct, smooth_min, ac_min, sharpe_pct,
--         conc_max, illiquid_csv (comma-separated column names), illiquid_min,
--         min_start_aum, min_growth, min_flow_share, inv_growth, inv_min_start.

-- 1) Daily NAV-change statistics over the last `window` observations (weekday, positive prices only).
CREATE OR REPLACE TABLE fund_return_stats AS
WITH p AS (
    SELECT fund_code, CAST(date AS DATE) AS date, value
    FROM read_parquet('{{tefas_dir}}/fund_prices.parquet')
    WHERE value > 0 AND dayofweek(date) NOT IN (0, 6)
),
r AS (SELECT fund_code, date, value / LAG(value) OVER (PARTITION BY fund_code ORDER BY date) - 1 AS r FROM p),
rr AS (
    SELECT *, LAG(r) OVER (PARTITION BY fund_code ORDER BY date) AS r_prev,
           ROW_NUMBER() OVER (PARTITION BY fund_code ORDER BY date DESC) AS recency
    FROM r WHERE r IS NOT NULL
)
SELECT fund_code, COUNT(*) AS n_obs, MIN(date) AS first_date, MAX(date) AS last_date,
       AVG(CASE WHEN r > 0 THEN 1.0 ELSE 0.0 END) AS share_up,
       AVG(CASE WHEN r < 0 THEN 1.0 ELSE 0.0 END) AS share_down,
       corr(r, r_prev)                            AS autocorr_1,
       AVG(r)                                     AS mean_daily,
       STDDEV_SAMP(r)                             AS vol_daily,
       AVG(r) / NULLIF(STDDEV_SAMP(r), 0)          AS mean_to_vol
FROM rr WHERE recency <= {{window}}
GROUP BY fund_code;

-- Peer percentiles within category (only funds with enough history, only categories with enough funds).
CREATE OR REPLACE TABLE fund_return_peers AS
WITH s AS (
    SELECT r.*, f.category, f.fund_type, COUNT(*) OVER (PARTITION BY f.category) AS peers
    FROM fund_return_stats r JOIN tefas_funds f USING (fund_code)
    WHERE r.n_obs >= {{min_obs}}
)
SELECT *,
    CASE WHEN peers >= {{min_peers}} THEN percent_rank() OVER (PARTITION BY category ORDER BY share_up) END    AS pct_share_up,
    CASE WHEN peers >= {{min_peers}} THEN percent_rank() OVER (PARTITION BY category ORDER BY mean_to_vol) END AS pct_mean_to_vol
FROM s;

-- 2) Portfolio structure from the latest allocation whose asset classes add up to 90-110 %
--    (many rows in the export cover only part of the portfolio; those are treated as missing, not as concentrated).
CREATE OR REPLACE TABLE fund_alloc_long AS
UNPIVOT (SELECT * FROM read_parquet('{{tefas_dir}}/asset_allocations.parquet'))
ON COLUMNS(* EXCLUDE (fund_code, fund_title, date)) INTO NAME asset_class VALUE pct;

CREATE OR REPLACE TABLE fund_concentration AS
WITH totals AS (
    SELECT fund_code, date, SUM(pct) AS total_pct FROM fund_alloc_long GROUP BY ALL
),
latest_complete AS (
    SELECT fund_code, date, total_pct FROM totals WHERE total_pct BETWEEN 90 AND 110
    QUALIFY ROW_NUMBER() OVER (PARTITION BY fund_code ORDER BY date DESC) = 1
),
stats AS (
    SELECT l.fund_code, l.date AS alloc_date, l.total_pct,
           MAX(a.pct) AS max_class_pct, arg_max(a.asset_class, a.pct) AS max_class,
           COALESCE(SUM(a.pct) FILTER (WHERE list_contains(string_split('{{illiquid_csv}}', ','), a.asset_class)), 0) AS illiquid_pct,
           COALESCE(SUM(a.pct) FILTER (WHERE list_contains(string_split('{{cash_csv}}', ','), a.asset_class)), 0) AS cash_like_pct
    FROM latest_complete l JOIN fund_alloc_long a USING (fund_code, date)
    GROUP BY l.fund_code, l.date, l.total_pct
),
typical AS (    -- most common dominant asset class in each category
    SELECT f.category, mode(s.max_class) AS typical_class
    FROM stats s JOIN tefas_funds f USING (fund_code) GROUP BY f.category
)
SELECT s.*, t.typical_class
FROM stats s JOIN tefas_funds f USING (fund_code) LEFT JOIN typical t USING (category);

-- 3) Growth over the flow period: how much came from net new money vs NAV change; investor growth.
CREATE OR REPLACE TABLE fund_growth AS
SELECT fund_code,
       arg_min(shares * price, date) AS start_value, arg_max(shares * price, date) AS end_value,
       MIN(date) AS start_date, MAX(date) AS end_date, COUNT(*) AS n_snapshots,
       SUM(net_flow) AS cum_flow, SUM(price_effect) AS cum_price_effect,
       arg_min(investors, date) AS start_investors, arg_max(investors, date) AS end_investors
FROM tefas_daily GROUP BY fund_code;

CREATE OR REPLACE TABLE fund_flags AS
SELECT f.fund_code, f.title, f.fund_type, f.category,
    r.n_obs, r.share_up, r.autocorr_1, r.mean_to_vol, r.pct_share_up, r.pct_mean_to_vol, r.peers,
    c.max_class, c.max_class_pct, c.illiquid_pct, c.cash_like_pct, c.alloc_date, c.typical_class,
    g.start_value, g.end_value, g.cum_flow, g.cum_price_effect, g.start_investors, g.end_investors,
    g.end_value / NULLIF(g.start_value, 0) - 1                      AS value_growth,
    g.cum_flow / NULLIF(g.end_value - g.start_value, 0)              AS flow_share_of_growth,
    g.end_investors / NULLIF(g.start_investors, 0)                   AS investor_growth,
    -- flags (NULL-safe: missing data -> FALSE, reported separately as data coverage)
    -- cash-like funds (>= cash_max % in cash_csv) are exempt; unknown allocation -> not exempt
    COALESCE(r.pct_share_up >= {{smooth_pct}} AND r.share_up >= {{smooth_min}}, FALSE)
        AND COALESCE(c.cash_like_pct, 0) < {{cash_max}}                                AS flag_smooth_returns,
    COALESCE(r.autocorr_1 >= {{ac_min}}, FALSE)                                         AS flag_autocorrelation,
    COALESCE(r.pct_mean_to_vol >= {{sharpe_pct}}, FALSE)
        AND COALESCE(c.cash_like_pct, 0) < {{cash_max}}                                AS flag_outlier_return_to_risk,
    -- concentrated in a class that is illiquid or untypical for the category (not just following the mandate)
    COALESCE(c.max_class_pct >= {{conc_max}}
             AND (list_contains(string_split('{{illiquid_csv}}', ','), c.max_class) OR c.max_class <> c.typical_class),
             FALSE)
        AND COALESCE(c.cash_like_pct, 0) < {{cash_max}}                                AS flag_concentration,
    COALESCE(c.illiquid_pct >= {{illiquid_min}}, FALSE)                                 AS flag_illiquid_assets,
    COALESCE(g.start_value >= {{min_start_aum}}
             AND g.end_value / g.start_value - 1 >= {{min_growth}}
             AND g.cum_flow / NULLIF(g.end_value - g.start_value, 0) >= {{min_flow_share}}, FALSE) AS flag_inflow_driven_growth,
    COALESCE(g.start_investors >= {{inv_min_start}}
             AND g.end_investors / g.start_investors >= {{inv_growth}}, FALSE)          AS flag_investor_surge
FROM tefas_funds f
LEFT JOIN fund_return_peers r USING (fund_code)
LEFT JOIN fund_concentration c USING (fund_code)
LEFT JOIN fund_growth g USING (fund_code);
