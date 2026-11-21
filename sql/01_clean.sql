-- Data-quality flags. Nothing is dropped silently: every excluded row keeps its reason in prices_flagged.
--   no_close          close missing or <= 0
--   incomplete_bar    bar dated on/after the download date (session may still be open)
--   stale_no_trading  zero volume AND close unchanged, for a series that normally reports volume
--                     (holiday rows / market closures carried by the vendor)
--   placeholder_bar   zero volume AND open = high = low = close (vendor filler bar, not a trading session)
--   volume_missing    zero volume but the price moved: keep the price, treat volume as unknown

CREATE OR REPLACE VIEW prices_flagged AS
WITH s AS (
    SELECT *,
        AVG(CASE WHEN volume > 0 THEN 1.0 ELSE 0.0 END) OVER (PARTITION BY ticker) AS share_days_with_volume,
        LAG(close) OVER (PARTITION BY ticker ORDER BY date) AS prev_close_raw
    FROM prices
)
SELECT *,
    CASE
        WHEN close IS NULL OR isnan(close) OR close <= 0                      THEN 'no_close'
        WHEN date >= fetched_on                                               THEN 'incomplete_bar'
        WHEN share_days_with_volume > 0.5 AND volume = 0 AND close = prev_close_raw THEN 'stale_no_trading'
        WHEN share_days_with_volume > 0.5 AND volume = 0 AND open = high AND high = low AND low = close
                                                                              THEN 'placeholder_bar'
        WHEN share_days_with_volume > 0.5 AND volume = 0                      THEN 'volume_missing'
    END AS flag
FROM s;

-- Clean daily series with a per-ticker trading-day counter rn (event windows are counted in rn).
CREATE OR REPLACE TABLE daily AS
WITH c AS (
    SELECT date, ticker, close, low,
           CASE WHEN flag = 'volume_missing' OR share_days_with_volume <= 0.5 THEN NULL ELSE volume END AS volume
    FROM prices_flagged
    WHERE flag IS NULL OR flag = 'volume_missing'
)
SELECT
    date, ticker, close, low, volume,
    ROW_NUMBER() OVER w                    AS rn,
    close / LAG(close) OVER w - 1          AS ret,
    low   / LAG(close) OVER w - 1          AS low_vs_prev_close,
    -- Relative volume is set to NULL when the 21-day window spans a >25x jump in volume:
    -- that is a vendor unit change (seen in XU100 in 2020), not trading activity.
    CASE WHEN MAX(volume) OVER (w ROWS BETWEEN 20 PRECEDING AND CURRENT ROW)
              > 25 * MIN(volume) OVER (w ROWS BETWEEN 20 PRECEDING AND CURRENT ROW) THEN NULL
         ELSE volume / NULLIF(AVG(volume) OVER (w ROWS BETWEEN 20 PRECEDING AND 1 PRECEDING), 0)
    END AS rel_volume_20d
FROM c
WINDOW w AS (PARTITION BY ticker ORDER BY date);
