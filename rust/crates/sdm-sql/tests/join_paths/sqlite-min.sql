WITH __sdm_e AS (
SELECT DISTINCT s."key" AS "e" FROM temp."__sdm_seeds_a4cccd19eefe2a10__" s WHERE s."key" IS NOT NULL
),
__sdm_c0 AS (
SELECT "e", "e" AS "v" FROM __sdm_e
),
__sdm_c1 AS (
SELECT DISTINCT p."e", t."branch_id" AS "v"
FROM __sdm_c0 p
JOIN "cards" t ON t."card_id" = p."v"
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
JOIN "accounts" t ON t."branch_id" = p."v"
WHERE t."account_id" IS NOT NULL
),
__sdm_s AS (
SELECT s."batch" AS "b", x."g", substr(s."end", 1, 10) || ' ' || substr(s."end", 12, 8) AS "hi", substr(s."start", 1, 10) || ' ' || substr(s."start", 12, 8) AS "lo"
FROM temp."__sdm_seeds_a4cccd19eefe2a10__" s
LEFT JOIN (SELECT DISTINCT "e", "g" FROM __sdm_g) x ON x."e" = s."key"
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
JOIN "facts" t
  ON t."account_id" = k."v"
 AND t."ts" <= k."hi"
 AND t."ts" > k."lo"
)
SELECT s."b" AS "__kumo_batch__", s."g" AS "__sdm_group", CAST(COUNT(t."x") AS BIGINT) AS "__sdm_count", CAST(NULL AS BIGINT) AS "__sdm_high", CAST(NULL AS BIGINT) AS "__sdm_low", CAST(MIN(t."x") AS BIGINT) AS "__sdm_value"
FROM __sdm_s s
LEFT JOIN __sdm_t t
  ON t."g" = s."g" AND t."ts" <= s."hi" AND t."ts" > s."lo"
GROUP BY s."b", s."g"
