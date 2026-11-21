-- TEFAS base tables from data/processed/tefas/*.parquet. Params: tefas_dir, start, end, glitch_jump, glitch_offset.
--
-- Snapshot rows are kept only when they are usable; the reason for dropping is kept in tefas_snap_flagged:
--   weekend          dated Saturday/Sunday (vendor carry-over rows)
--   no_value         price, shares or assets missing / zero
--   inconsistent     assets differ from shares x price by more than 1 %

CREATE OR REPLACE TABLE tefas_funds AS
SELECT f.fund_code,
       COALESCE(d.title, f.fund_title)                 AS title,
       f.fund_type,
       COALESCE(d.category, f.fund_type, 'unknown')    AS category,
       f.founder_code, d.risk_level, d.interest_content
FROM read_parquet('{{tefas_dir}}/funds.parquet') f
LEFT JOIN read_parquet('{{tefas_dir}}/fund_details.parquet') d USING (fund_code);

CREATE OR REPLACE TABLE tefas_snap_flagged AS
SELECT fund_code, CAST(snapshot_date AS DATE) AS date, last_price AS price, total_shares AS shares,
       total_value_tl AS aum, investor_count AS investors,
       CASE
           WHEN dayofweek(snapshot_date) IN (0, 6)                              THEN 'weekend'
           WHEN NOT (last_price > 0 AND total_shares > 0 AND total_value_tl > 0) THEN 'no_value'
           WHEN abs(total_value_tl / (total_shares * last_price) - 1) > 0.01      THEN 'inconsistent'
       END AS flag
FROM read_parquet('{{tefas_dir}}/fund_snapshots.parquet')
WHERE snapshot_date BETWEEN DATE '{{start}}' AND DATE '{{end}}';

-- Price / flow decomposition between consecutive usable snapshots of the same fund:
--   Δ(shares·price) = shares_{t-1}·(price_t − price_{t-1})  [price effect]
--                   + (shares_t − shares_{t-1})·price_t      [net flow: subscriptions − redemptions]
-- The identity is exact on shares·price; aum is the reported value (within 1 % by construction).
CREATE OR REPLACE TABLE tefas_daily AS
WITH s AS (SELECT * FROM tefas_snap_flagged WHERE flag IS NULL),
d AS (
    SELECT s.*, f.fund_type, f.category,
        LAG(date)   OVER w AS prev_date,
        LAG(shares) OVER w * (price - LAG(price) OVER w) AS price_effect_raw,
        (shares - LAG(shares) OVER w) * price            AS net_flow_raw,
        LAG(shares * price) OVER w                       AS prev_value
    FROM s JOIN tefas_funds f USING (fund_code)
    WINDOW w AS (PARTITION BY fund_code ORDER BY date)
),
g AS (  -- share-count glitch: flow > {{glitch_jump}} of assets, offset by >= {{glitch_offset}} of its TL amount at the next snapshot
    SELECT *,
        net_flow_raw / NULLIF(prev_value, 0) AS flow_rel,
        LEAD(net_flow_raw) OVER w2 AS next_flow_raw,
        LAG(net_flow_raw)  OVER w2 AS prev_flow_raw,
        LAG(net_flow_raw / NULLIF(prev_value, 0)) OVER w2 AS prev_flow_rel
    FROM d WINDOW w2 AS (PARTITION BY fund_code ORDER BY date)
)
SELECT * EXCLUDE (net_flow_raw, price_effect_raw, next_flow_raw, prev_flow_raw, prev_flow_rel),
    COALESCE(
        (abs(flow_rel) > {{glitch_jump}} AND net_flow_raw * next_flow_raw < 0
         AND abs(net_flow_raw + next_flow_raw) <= (1 - {{glitch_offset}}) * abs(net_flow_raw))
     OR (abs(prev_flow_rel) > {{glitch_jump}} AND prev_flow_raw * net_flow_raw < 0
         AND abs(prev_flow_raw + net_flow_raw) <= (1 - {{glitch_offset}}) * abs(prev_flow_raw)),
    FALSE) AS flow_suspect,
    CASE WHEN flow_suspect THEN NULL ELSE net_flow_raw END     AS net_flow,
    CASE WHEN flow_suspect THEN NULL ELSE price_effect_raw END AS price_effect
FROM g;

-- Category x day aggregates (only fund-days with a previous snapshot contribute to flows).
CREATE OR REPLACE TABLE tefas_category_daily AS
SELECT category, fund_type, date,
       COUNT(*)              AS funds,
       SUM(shares * price)   AS value,
       SUM(net_flow)         AS net_flow,
       SUM(price_effect)     AS price_effect,
       SUM(prev_value)       AS prev_value,
       SUM(investors)        AS investors
FROM tefas_daily
GROUP BY ALL;
