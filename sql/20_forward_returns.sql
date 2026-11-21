-- Forward index returns after each trading day (close t -> close t+h, in index trading days).
-- Requires: daily, index_map, crash_days (from 10_episodes.sql). Params: threshold (fraction).
-- A row is a crash day when ret <= -threshold; ep_seq ties crash days to their episode (for cluster bootstrap).

CREATE OR REPLACE TABLE forward_returns AS
WITH f AS (
    SELECT d.ticker, m.country, d.date, d.rn, d.ret,
        LEAD(d.close, 1)  OVER w / d.close - 1 AS fwd_1,
        LEAD(d.close, 5)  OVER w / d.close - 1 AS fwd_5,
        LEAD(d.close, 20) OVER w / d.close - 1 AS fwd_20
    FROM daily d JOIN index_map m USING (ticker)
    WINDOW w AS (PARTITION BY d.ticker ORDER BY d.rn)
)
SELECT f.*,
    f.ret <= -{{threshold}} AS is_crash_day,
    c.ep_seq
FROM f
LEFT JOIN crash_days c ON c.ticker = f.ticker AND c.date = f.date
WHERE f.ret IS NOT NULL;
