-- Crash days and episodes.
-- Requires table index_map(ticker, market, country, fx_ticker) registered from config.
-- Params: threshold (fraction, e.g. 0.05), gap (trading days).

CREATE OR REPLACE TABLE crash_days AS
WITH c AS (
    SELECT d.*, m.market, m.country
    FROM daily d JOIN index_map m USING (ticker)
    WHERE d.ret <= -{{threshold}}
),
g AS (  -- gaps-and-islands: a new episode starts when the previous crash day is > gap trading days back
    SELECT *, rn - LAG(rn) OVER (PARTITION BY ticker ORDER BY rn) AS gap_from_prev
    FROM c
)
SELECT *,
    SUM(CASE WHEN gap_from_prev IS NULL OR gap_from_prev > {{gap}} THEN 1 ELSE 0 END)
        OVER (PARTITION BY ticker ORDER BY rn ROWS UNBOUNDED PRECEDING) AS ep_seq
FROM g;

CREATE OR REPLACE TABLE episodes AS
SELECT
    country || '-' || strftime(MIN(date), '%Y-%m-%d') AS episode_id,
    ticker, market, country, ep_seq,
    MIN(date)              AS day0,
    MIN(rn)                AS rn0,
    MAX(date)              AS last_crash_day,
    COUNT(*)               AS n_crash_days,
    MIN(ret)               AS worst_day_ret,
    arg_min(date, ret)     AS worst_day,
    string_agg(strftime(date, '%Y-%m-%d'), ', ' ORDER BY date) AS crash_dates
FROM crash_days
GROUP BY ticker, market, country, ep_seq;
