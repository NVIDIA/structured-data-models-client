WITH "__sdm_seeds__" AS (
  SELECT (r.value->>'id')::bigint AS "key", (r.ordinality - 1)::bigint AS "batch", w2."ts" AS "end", w3."ts" AS "start"
  FROM jsonb_array_elements($1::jsonb) WITH ORDINALITY AS r(value, ordinality)
  CROSS JOIN (SELECT ROW(t.*)::"public"."facts" AS base FROM "public"."facts" AS t LIMIT 1) AS b
  CROSS JOIN LATERAL jsonb_populate_record(b.base, jsonb_build_object('ts', r.value->'e')) AS w2
  CROSS JOIN LATERAL jsonb_populate_record(b.base, jsonb_build_object('ts', r.value->'s')) AS w3
),
__sdm_e AS (
SELECT DISTINCT s."key" AS "e" FROM "__sdm_seeds__" s WHERE s."key" IS NOT NULL
),
__sdm_c0 AS (
SELECT "e", "e" AS "v" FROM __sdm_e
),
__sdm_c1 AS (
SELECT DISTINCT p."e", t."branch_id" AS "v"
FROM __sdm_c0 p
JOIN "public"."cards" t ON t."card_id" = p."v"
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
JOIN "public"."accounts" t ON t."branch_id" = p."v"
WHERE t."account_id" IS NOT NULL
),
__sdm_s AS (
SELECT s."batch" AS "b", x."g", s."end" AS "hi", s."start" AS "lo"
FROM "__sdm_seeds__" s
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
JOIN "public"."facts" t
  ON t."account_id" = k."v"
 AND t."ts" <= k."hi"
 AND t."ts" > k."lo"
),
__sdm_ev AS (
SELECT "g", "ts", 0 AS "kind", CAST(NULL AS BIGINT) AS "b", "x" FROM __sdm_t
UNION ALL
SELECT "g", "hi", 1, "b", NULL FROM __sdm_s WHERE "g" IS NOT NULL AND "hi" IS NOT NULL
UNION ALL
SELECT "g", "lo", 2, "b", NULL FROM __sdm_s WHERE "g" IS NOT NULL AND "lo" IS NOT NULL
),
__sdm_r AS (
SELECT "kind", "b", CAST(COUNT("x") OVER (PARTITION BY "g" ORDER BY "ts", "kind" ROWS BETWEEN UNBOUNDED PRECEDING AND CURRENT ROW) AS BIGINT) AS "n", CAST(SUM(("x" - ((("x") % 4294967296) + 4294967296) % 4294967296) / 4294967296) OVER (PARTITION BY "g" ORDER BY "ts", "kind" ROWS BETWEEN UNBOUNDED PRECEDING AND CURRENT ROW) AS BIGINT) AS "h", CAST(SUM(((("x") % 4294967296) + 4294967296) % 4294967296) OVER (PARTITION BY "g" ORDER BY "ts", "kind" ROWS BETWEEN UNBOUNDED PRECEDING AND CURRENT ROW) AS BIGINT) AS "l", CAST(MIN("x") OVER (PARTITION BY "g" ORDER BY "ts", "kind" ROWS BETWEEN UNBOUNDED PRECEDING AND CURRENT ROW) AS BIGINT) AS "m"
FROM __sdm_ev
)
SELECT s."b" AS "__kumo_batch__", s."g" AS "__sdm_group", CASE WHEN s."hi" IS NULL OR s."lo" IS NULL THEN NULL ELSE COALESCE(e."n", 0) - COALESCE(st."n", 0) END AS "__sdm_count", CASE WHEN s."hi" IS NULL OR s."lo" IS NULL THEN NULL ELSE COALESCE(e."h", 0) - COALESCE(st."h", 0) END AS "__sdm_high", CASE WHEN s."hi" IS NULL OR s."lo" IS NULL THEN NULL ELSE COALESCE(e."l", 0) - COALESCE(st."l", 0) END AS "__sdm_low", CAST(NULL AS BIGINT) AS "__sdm_value"
FROM __sdm_s s
LEFT JOIN __sdm_r e ON e."kind" = 1 AND e."b" = s."b"
LEFT JOIN __sdm_r st ON st."kind" = 2 AND st."b" = s."b"
