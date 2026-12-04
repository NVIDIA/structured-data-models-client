WITH TMP as (
  SELECT
    f.index as __KUMO_BATCH__,
    f.value[0]::NUMBER as __KUMO_ID__,
    f.value[1]::TIMESTAMP_NTZ as __KUMO_END_TIME__,
    f.value[2]::TIMESTAMP_NTZ as __KUMO_START_TIME__
  FROM TABLE(FLATTEN(INPUT => PARSE_JSON(?))) f
),
__sdm_e AS (
SELECT DISTINCT s.__KUMO_ID__ AS "e" FROM TMP s WHERE s.__KUMO_ID__ IS NOT NULL
),
__sdm_c0 AS (
SELECT "e", "e" AS "v" FROM __sdm_e
),
__sdm_c1 AS (
SELECT DISTINCT p."e", t."branch_id" AS "v"
FROM __sdm_c0 p
JOIN "c"."s"."cards" t ON t."card_id" = p."v"
WHERE t."branch_id" IS NOT NULL
),
__sdm_one AS (
SELECT CASE WHEN COUNT(*) = COUNT(DISTINCT "e") THEN 1 ELSE 0 END AS "one" FROM __sdm_c1
),
__sdm_g AS (
SELECT c."e", c."v", CASE WHEN o."one" = 1 THEN DENSE_RANK() OVER (ORDER BY c."v") ELSE DENSE_RANK() OVER (ORDER BY c."e") END + 0 AS "g"
FROM __sdm_c1 c CROSS JOIN __sdm_one o
),
__sdm_w0 AS (
SELECT DISTINCT "g", "v" FROM __sdm_g
),
__sdm_w1 AS (
SELECT DISTINCT p."g", t."account_id" AS "v"
FROM __sdm_w0 p
JOIN "c"."s"."accounts" t ON t."branch_id" = p."v"
WHERE t."account_id" IS NOT NULL
),
__sdm_s AS (
SELECT s.__KUMO_BATCH__ AS "b", x."g", s.__KUMO_END_TIME__ AS "hi", s.__KUMO_START_TIME__ AS "lo"
FROM TMP s
LEFT JOIN (SELECT DISTINCT "e", "g" FROM __sdm_g) x ON x."e" = s.__KUMO_ID__
),
__sdm_b AS (
SELECT "g", MAX("hi") AS "hi", MIN("lo") AS "lo" FROM __sdm_s WHERE "g" IS NOT NULL GROUP BY "g"
),
__sdm_k AS (
SELECT w."g", w."v", x."hi", x."lo" FROM __sdm_w1 w JOIN __sdm_b x ON x."g" = w."g"
),
__sdm_t AS (
SELECT k."g", t."ts" AS "ts", t."qty" AS "x"
FROM __sdm_k k
JOIN "c"."s"."facts" t
  ON t."account_id" = k."v"
 AND t."ts" <= k."hi"
 AND t."ts" > k."lo"
)
SELECT s."b" AS "__kumo_batch__", s."g" AS "__sdm_group", CAST(COUNT(t."x") AS BIGINT) AS "__sdm_count", CAST(NULL AS BIGINT) AS "__sdm_high", CAST(NULL AS BIGINT) AS "__sdm_low", CAST(MIN(t."x") AS BIGINT) AS "__sdm_value"
FROM __sdm_s s
LEFT JOIN __sdm_t t
  ON t."g" = s."g" AND t."ts" <= s."hi" AND t."ts" > s."lo"
GROUP BY s."b", s."g"
