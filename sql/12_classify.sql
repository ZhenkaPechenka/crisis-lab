-- Shock labels from measurable features (an interpretation, not a fact). Several tags can apply.
-- Params (fractions): global_spx, sector_sox, sector_excess, liq_volume, liq_days, local_fx.

CREATE OR REPLACE TABLE episode_labels AS
SELECT
    episode_id,
    COALESCE(LEAST(spx_prev_ret, spx_day0_ret) <= -{{global_spx}}, FALSE)     AS tag_global,
    COALESCE(sector_abnormal_ret <= -{{sector_excess}}, FALSE)
        -- chips: SOX underperformed the S&P 500 by >= sector_sox in the previous US session
        OR (country = 'KR' AND COALESCE(sox_prev_ret - spx_prev_ret <= -{{sector_sox}}, FALSE)) AS tag_sector,
    COALESCE(day0_rel_volume >= {{liq_volume}} AND days_to_recovery <= {{liq_days}}, FALSE) AS tag_liquidity,
    COALESCE(fx_change_day0 >= {{local_fx}}, FALSE)                           AS tag_local_fx
FROM episode_metrics;

CREATE OR REPLACE TABLE episode_classified AS
SELECT m.*, l.* EXCLUDE (episode_id),
    CASE
        WHEN l.tag_global THEN 'global'
        WHEN l.tag_sector THEN 'sector'
        ELSE 'country-specific'
    END AS primary_label,
    concat_ws(', ',
        CASE WHEN l.tag_global    THEN 'global' END,
        CASE WHEN l.tag_sector    THEN 'sector' END,
        CASE WHEN NOT l.tag_global AND NOT l.tag_sector THEN 'country-specific' END,
        CASE WHEN l.tag_local_fx  THEN 'currency stress' END,
        CASE WHEN l.tag_liquidity THEN 'liquidity (volume spike + fast rebound)' END
    ) AS labels
FROM episode_metrics m JOIN episode_labels l USING (episode_id);
