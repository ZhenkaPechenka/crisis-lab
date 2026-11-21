-- Category flows around an index episode. Params: day0 (DATE), k_min, k_max, alert (fraction).
-- k counts TEFAS reporting days (dates present in tefas_daily), day 0 = first such date >= day0.
-- Cumulative flow and price effect are summed from day 0 and scaled by category value on day -1.

CREATE OR REPLACE TABLE tefas_episode AS
WITH d AS (
    SELECT date, ROW_NUMBER() OVER (ORDER BY date) AS rn FROM (SELECT DISTINCT date FROM tefas_daily)
),
z AS (SELECT MIN(rn) AS rn0 FROM d WHERE date >= DATE '{{day0}}'),
k AS (SELECT d.date, d.rn - z.rn0 AS k FROM d, z WHERE d.rn - z.rn0 BETWEEN {{k_min}} AND {{k_max}}),
c AS (SELECT c.*, k.k FROM tefas_category_daily c JOIN k USING (date)),
base AS (SELECT category, fund_type, value AS base_value FROM c WHERE k = -1)
SELECT c.category, c.fund_type, c.k, c.date, c.funds, c.value, c.net_flow, c.price_effect, b.base_value,
    c.net_flow / b.base_value AS flow_pct,
    SUM(CASE WHEN c.k >= 0 THEN c.net_flow END)     OVER w / b.base_value AS cum_flow_pct,
    SUM(CASE WHEN c.k >= 0 THEN c.price_effect END) OVER w / b.base_value AS cum_price_pct
FROM c JOIN base b USING (category, fund_type)   -- same category name exists for several fund types
WINDOW w AS (PARTITION BY c.category, c.fund_type ORDER BY c.k ROWS UNBOUNDED PRECEDING);

-- First day each category's cumulative net flow reached -alert of its day -1 value.
CREATE OR REPLACE TABLE tefas_episode_first_loss AS
SELECT category, fund_type, ANY_VALUE(base_value) AS base_value,
       MIN(k) FILTER (WHERE cum_flow_pct <= -{{alert}})          AS first_k_outflow,
       arg_max(cum_flow_pct, k)                                  AS cum_flow_pct_end,   -- value at the last day
       arg_max(cum_price_pct, k)                                 AS cum_price_pct_end,
       MIN(cum_flow_pct)                                         AS min_cum_flow_pct
FROM tefas_episode
GROUP BY category, fund_type;
