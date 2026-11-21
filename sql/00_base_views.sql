-- Base views over the long price table (date, ticker, open, high, low, close, adj_close, volume).

CREATE OR REPLACE VIEW prices AS
SELECT CAST(date AS DATE) AS date, ticker, open, high, low, close, adj_close, volume,
       CAST(fetched_on AS DATE) AS fetched_on
FROM read_parquet('{{prices_path}}');

-- Daily simple return on close, and volume relative to its trailing 20-day mean
-- (the mean excludes the current day so a spike day does not dilute its own baseline).
CREATE OR REPLACE VIEW returns AS
SELECT
    date,
    ticker,
    close,
    close / LAG(close) OVER w - 1                                   AS ret,
    volume,
    volume / NULLIF(AVG(volume) OVER (w ROWS BETWEEN 20 PRECEDING AND 1 PRECEDING), 0) AS rel_volume_20d
FROM prices
WINDOW w AS (PARTITION BY ticker ORDER BY date);
