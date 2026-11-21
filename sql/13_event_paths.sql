-- Aligned paths: k = trading days relative to day 0 (index trading days).
-- Index and local-currency-per-USD both rebased to 100 at day -1.
-- Params: window_before, window_after.

CREATE OR REPLACE TABLE event_paths AS
WITH b AS (
    SELECT m.episode_id, m.country, e.ticker, e.rn0, m.base_close, im.fx_ticker
    FROM episode_metrics m JOIN episodes e USING (episode_id) JOIN index_map im ON im.ticker = e.ticker
),
p AS (
    SELECT b.episode_id, b.country, b.fx_ticker, d.rn - b.rn0 AS k, d.date,
           100 * d.close / b.base_close AS index_level
    FROM b JOIN daily d ON d.ticker = b.ticker
     AND d.rn BETWEEN b.rn0 - {{window_before}} AND b.rn0 + {{window_after}}
),
fx AS (SELECT ticker, date, close FROM daily WHERE ticker IN (SELECT fx_ticker FROM index_map)),
p_fx AS (
    SELECT p.*, f.close AS fx_close
    FROM p ASOF LEFT JOIN fx f ON f.ticker = p.fx_ticker AND p.date >= f.date
)
SELECT episode_id, country, k, date, index_level,
       100 * fx_close / FIRST_VALUE(fx_close) OVER (PARTITION BY episode_id ORDER BY CASE WHEN k = -1 THEN 0 ELSE 1 END, k)
           AS fx_level
FROM p_fx
ORDER BY episode_id, k;
