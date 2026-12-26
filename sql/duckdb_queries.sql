-- Incremental Ad Targeting — DuckDB queries
-- Mock portfolio project (not written or endorsed by RZR Global).
-- Data: Criteo Uplift Prediction Dataset, 10% random sample (seed 42).
-- The notebook registers the in-memory sample as the table `criteo_sample`.
-- If you saved the sample yourself as criteo.csv, replace `criteo_sample`
-- with read_csv_auto('criteo.csv').

-- Q1. Users, exposure, visit and conversion rates by randomised treatment.
--     This is the intention-to-treat (ITT) comparison: group by `treatment`,
--     never by `exposure` (exposure was not randomly assigned).
SELECT
    treatment,
    COUNT(*)        AS users,
    AVG(exposure)   AS exposure_rate,
    AVG(visit)      AS visit_rate,
    AVG(conversion) AS conversion_rate,
    SUM(visit)      AS visits,
    SUM(conversion) AS conversions
FROM criteo_sample
GROUP BY treatment
ORDER BY treatment;

-- Q2. Absolute and relative ITT lift for visits and conversions.
WITH rates AS (
    SELECT
        treatment,
        COUNT(*)        AS users,
        AVG(visit)      AS visit_rate,
        AVG(conversion) AS conversion_rate
    FROM criteo_sample
    GROUP BY treatment
)
SELECT
    MAX(CASE WHEN treatment = 1 THEN visit_rate END)
        - MAX(CASE WHEN treatment = 0 THEN visit_rate END)      AS visit_lift_pp,
    MAX(CASE WHEN treatment = 1 THEN visit_rate END)
        / MAX(CASE WHEN treatment = 0 THEN visit_rate END) - 1  AS visit_relative_lift,
    MAX(CASE WHEN treatment = 1 THEN conversion_rate END)
        - MAX(CASE WHEN treatment = 0 THEN conversion_rate END) AS conversion_lift_pp,
    MAX(CASE WHEN treatment = 1 THEN conversion_rate END)
        / MAX(CASE WHEN treatment = 0 THEN conversion_rate END) - 1
                                                                AS conversion_relative_lift
FROM rates;

-- Q3. Treatment share check (randomisation ratio).
SELECT
    treatment,
    COUNT(*) AS users,
    COUNT(*) * 1.0 / SUM(COUNT(*)) OVER () AS share_of_users
FROM criteo_sample
GROUP BY treatment
ORDER BY treatment;

-- Q4. Exposure is a post-assignment variable: show it, do not analyse by it.
--     Control users cannot be exposed; only a minority of treated users are.
SELECT
    treatment,
    exposure,
    COUNT(*) AS users,
    AVG(visit) AS visit_rate
FROM criteo_sample
GROUP BY treatment, exposure
ORDER BY treatment, exposure;

-- Q5. Feature means by treatment (input to the SMD balance check in pandas).
SELECT
    treatment,
    AVG(f0) AS f0, AVG(f1) AS f1, AVG(f2) AS f2,   AVG(f3) AS f3,
    AVG(f4) AS f4, AVG(f5) AS f5, AVG(f6) AS f6,   AVG(f7) AS f7,
    AVG(f8) AS f8, AVG(f9) AS f9, AVG(f10) AS f10, AVG(f11) AS f11
FROM criteo_sample
GROUP BY treatment
ORDER BY treatment;

-- Q6. Missing-value check across every column.
SELECT
    COUNT(*) - COUNT(f0) AS f0_missing,
    COUNT(*) - COUNT(f1) AS f1_missing,
    COUNT(*) - COUNT(f2) AS f2_missing,
    COUNT(*) - COUNT(f3) AS f3_missing,
    COUNT(*) - COUNT(f4) AS f4_missing,
    COUNT(*) - COUNT(f5) AS f5_missing,
    COUNT(*) - COUNT(f6) AS f6_missing,
    COUNT(*) - COUNT(f7) AS f7_missing,
    COUNT(*) - COUNT(f8) AS f8_missing,
    COUNT(*) - COUNT(f9) AS f9_missing,
    COUNT(*) - COUNT(f10) AS f10_missing,
    COUNT(*) - COUNT(f11) AS f11_missing,
    COUNT(*) - COUNT(treatment) AS treatment_missing,
    COUNT(*) - COUNT(exposure) AS exposure_missing,
    COUNT(*) - COUNT(visit) AS visit_missing,
    COUNT(*) - COUNT(conversion) AS conversion_missing
FROM criteo_sample;
