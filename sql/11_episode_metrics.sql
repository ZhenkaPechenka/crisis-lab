-- Per-episode metrics. Base level = close on trading day -1 (the last close before the shock).
-- Params: window_after, spx, sox (tickers), sector_beta_window.
-- Requires table sector_map(country, ticker) (may be empty) and index_map.

CREATE OR REPLACE TABLE episode_metrics AS
WITH base AS (
    SELECT e.*, d.date AS base_date, d.close AS base_close
    FROM episodes e
    JOIN daily d ON d.ticker = e.ticker AND d.rn = e.rn0 - 1
),
win AS (    -- day 0 .. day +window_after
    SELECT b.episode_id, d.rn - b.rn0 AS k, d.date, d.close, d.close / b.base_close - 1 AS cum_ret
    FROM base b
    JOIN daily d ON d.ticker = b.ticker AND d.rn BETWEEN b.rn0 AND b.rn0 + {{window_after}}
),
trough AS (
    SELECT episode_id,
           MIN(cum_ret)           AS depth,
           arg_min(k, close)      AS days_to_trough,
           arg_min(date, close)   AS trough_date,
           MAX(k)                 AS days_observed
    FROM win GROUP BY episode_id
),
recovery AS (   -- first close back at/above the day -1 level, searched after the trough up to the data end
    SELECT b.episode_id, MIN(d.rn) - ANY_VALUE(b.rn0) AS days_to_recovery, MIN(d.date) AS recovery_date
    FROM base b
    JOIN trough t USING (episode_id)
    JOIN daily d ON d.ticker = b.ticker AND d.date > t.trough_date AND d.close >= b.base_close
    GROUP BY b.episode_id
),
fx AS (         -- local currency per USD; ASOF = last FX quote on or before the equity date
    SELECT ticker, date, close FROM daily WHERE ticker IN (SELECT fx_ticker FROM index_map)
),
fx_base AS (
    SELECT b.episode_id, f.close AS fx_base
    FROM base b JOIN index_map m USING (ticker)
    ASOF JOIN fx f ON f.ticker = m.fx_ticker AND b.base_date >= f.date
),
fx_day0 AS (
    SELECT b.episode_id, f.close AS fx_day0
    FROM base b JOIN index_map m USING (ticker)
    ASOF JOIN fx f ON f.ticker = m.fx_ticker AND b.day0 >= f.date
),
fx_trough AS (
    SELECT t.episode_id, f.close AS fx_trough
    FROM trough t JOIN base b USING (episode_id) JOIN index_map m USING (ticker)
    ASOF JOIN fx f ON f.ticker = m.fx_ticker AND t.trough_date >= f.date
),
fx_max AS (     -- weakest local currency within the window
    SELECT b.episode_id, MAX(f.close) AS fx_max
    FROM base b JOIN index_map m USING (ticker)
    JOIN fx f ON f.ticker = m.fx_ticker
     AND f.date BETWEEN b.day0 AND (SELECT MAX(date) FROM win w WHERE w.episode_id = b.episode_id)
    GROUP BY b.episode_id
),
spx AS (SELECT date, ret FROM daily WHERE ticker = '{{spx}}'),
sox AS (SELECT date, ret FROM daily WHERE ticker = '{{sox}}'),
us_prev AS (    -- last US session strictly before day 0 (it closes before the Korean session opens)
    SELECT b.episode_id, s.ret AS spx_prev_ret, s.date AS us_prev_date
    FROM base b ASOF JOIN spx s ON b.day0 > s.date
),
us_day0 AS (    -- US session dated day 0 (overlaps the end of the BIST session; after the KRX close)
    SELECT b.episode_id, s.ret AS spx_day0_ret
    FROM base b JOIN spx s ON s.date = b.day0
),
sox_prev AS (
    SELECT b.episode_id, s.ret AS sox_prev_ret
    FROM base b ASOF JOIN sox s ON b.day0 > s.date
),
proxy_daily AS (  -- sector proxy and its home index on the same dates
    SELECT s.country, d.ticker, d.date, d.ret, i.ret AS idx_ret
    FROM sector_map s
    JOIN index_map m ON m.country = s.country
    JOIN daily d ON d.ticker = s.ticker
    JOIN daily i ON i.ticker = m.ticker AND i.date = d.date
    WHERE d.ret IS NOT NULL AND i.ret IS NOT NULL
),
proxy_beta AS (   -- beta to the index over the previous {{sector_beta_window}} days (day itself excluded)
    SELECT *,
        regr_slope(ret, idx_ret) OVER (PARTITION BY ticker ORDER BY date
            ROWS BETWEEN {{sector_beta_window}} PRECEDING AND 1 PRECEDING) AS beta
    FROM proxy_daily
),
sector AS (       -- mean day-0 move of the proxies beyond what their beta to the index implies
    SELECT b.episode_id,
           AVG(p.ret) AS sector_day0_ret,
           AVG(p.ret - p.beta * p.idx_ret) AS sector_abnormal_ret,
           COUNT(*) AS n_sector_proxies
    FROM base b JOIN proxy_beta p ON p.country = b.country AND p.date = b.day0
    GROUP BY b.episode_id
)
SELECT
    b.episode_id, b.country, b.market, b.ticker, b.day0, b.base_date, b.base_close,
    b.n_crash_days, b.crash_dates, b.last_crash_day, b.worst_day, b.worst_day_ret,
    d0.ret                     AS day0_ret,
    d0.low_vs_prev_close       AS day0_low_vs_prev_close,
    d0.rel_volume_20d          AS day0_rel_volume,
    t.depth, t.days_to_trough, t.trough_date, t.days_observed,
    t.days_observed = {{window_after}} AS window_complete,
    r.days_to_recovery, r.recovery_date,
    fd.fx_day0 / fb.fx_base - 1  AS fx_change_day0,     -- > 0: local currency weaker vs USD
    ft.fx_trough / fb.fx_base - 1 AS fx_change_to_trough,
    fm.fx_max / fb.fx_base - 1   AS fx_max_weakening,
    u.us_prev_date, u.spx_prev_ret, ud.spx_day0_ret, sp.sox_prev_ret,
    sc.sector_day0_ret, sc.sector_abnormal_ret,
    LEAD(b.day0) OVER (PARTITION BY b.country ORDER BY b.day0) AS next_day0,
    -- next episode starts inside this one's window -> depth/recovery mix several shocks
    COALESCE(LEAD(b.rn0) OVER (PARTITION BY b.country ORDER BY b.day0) - b.rn0 <= {{window_after}}, FALSE) AS overlaps_next
FROM base b
JOIN daily d0 ON d0.ticker = b.ticker AND d0.rn = b.rn0
JOIN trough t USING (episode_id)
LEFT JOIN recovery r USING (episode_id)
LEFT JOIN fx_base fb USING (episode_id)
LEFT JOIN fx_day0 fd USING (episode_id)
LEFT JOIN fx_trough ft USING (episode_id)
LEFT JOIN fx_max fm USING (episode_id)
LEFT JOIN us_prev u USING (episode_id)
LEFT JOIN us_day0 ud USING (episode_id)
LEFT JOIN sox_prev sp USING (episode_id)
LEFT JOIN sector sc USING (episode_id)
ORDER BY b.country, b.day0;
