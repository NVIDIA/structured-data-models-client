WITH __sdm_e AS (
SELECT DISTINCT s."key" AS "e" FROM temp."__sdm_seeds_c05507be3cd7da5d__" s WHERE s."key" IS NOT NULL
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
SELECT s."batch" AS "b", x."g", (strftime('%Y-%m-%d %H:%M:%S', substr(s."end", 1, 19) || (CASE WHEN substr(s."end", -5, 1) IN ('+', '-') THEN substr(s."end", -5, 3) || ':' || substr(s."end", -2) ELSE ltrim(substr(s."end", 20), '.0123456789') END)) || '.' || CASE WHEN substr(s."end", 20, 1) = '.' THEN substr(substr(substr(s."end", 21), 1, length(substr(s."end", 21)) - length(ltrim(substr(s."end", 21), '0123456789'))) || '000000000', 1, 9) ELSE '000000000' END) AS "hi"
FROM temp."__sdm_seeds_c05507be3cd7da5d__" s
LEFT JOIN (SELECT DISTINCT "e", "g" FROM __sdm_g) x ON x."e" = s."key"
),
__sdm_b AS (
SELECT "g", MAX("hi") AS "hi" FROM __sdm_s WHERE "g" IS NOT NULL GROUP BY "g"
),
__sdm_k AS (
SELECT w."g", w."v", x."hi" FROM __sdm_w1 w JOIN __sdm_b x ON x."g" = w."g"
),
__sdm_t AS (
SELECT k."g", (strftime('%Y-%m-%d %H:%M:%S', substr(t."ts", 1, 19) || (CASE WHEN substr(t."ts", -5, 1) IN ('+', '-') THEN substr(t."ts", -5, 3) || ':' || substr(t."ts", -2) ELSE ltrim(substr(t."ts", 20), '.0123456789') END)) || '.' || CASE WHEN substr(t."ts", 20, 1) = '.' THEN substr(substr(substr(t."ts", 21), 1, length(substr(t."ts", 21)) - length(ltrim(substr(t."ts", 21), '0123456789'))) || '000000000', 1, 9) ELSE '000000000' END) AS "ts", t."qty" AS "x"
FROM __sdm_k k
JOIN "facts" t
  ON t."account_id" = k."v"
 AND (strftime('%Y-%m-%d %H:%M:%S', substr(t."ts", 1, 19) || (CASE WHEN substr(t."ts", -5, 1) IN ('+', '-') THEN substr(t."ts", -5, 3) || ':' || substr(t."ts", -2) ELSE ltrim(substr(t."ts", 20), '.0123456789') END)) || '.' || CASE WHEN substr(t."ts", 20, 1) = '.' THEN substr(substr(substr(t."ts", 21), 1, length(substr(t."ts", 21)) - length(ltrim(substr(t."ts", 21), '0123456789'))) || '000000000', 1, 9) ELSE '000000000' END) <= k."hi"
),
__sdm_ev AS (
SELECT "g", "ts", 0 AS "kind", CAST(NULL AS BIGINT) AS "b", "x" FROM __sdm_t
UNION ALL
SELECT "g", "hi", 1, "b", NULL FROM __sdm_s WHERE "g" IS NOT NULL AND "hi" IS NOT NULL
),
__sdm_r AS (
SELECT "kind", "b", CAST(COUNT("x") OVER (PARTITION BY "g" ORDER BY "ts", "kind" ROWS BETWEEN UNBOUNDED PRECEDING AND CURRENT ROW) AS BIGINT) AS "n", CAST(SUM(("x" - ((("x") % 4294967296) + 4294967296) % 4294967296) / 4294967296) OVER (PARTITION BY "g" ORDER BY "ts", "kind" ROWS BETWEEN UNBOUNDED PRECEDING AND CURRENT ROW) AS BIGINT) AS "h", CAST(SUM(((("x") % 4294967296) + 4294967296) % 4294967296) OVER (PARTITION BY "g" ORDER BY "ts", "kind" ROWS BETWEEN UNBOUNDED PRECEDING AND CURRENT ROW) AS BIGINT) AS "l", CAST(MAX("x") OVER (PARTITION BY "g" ORDER BY "ts", "kind" ROWS BETWEEN UNBOUNDED PRECEDING AND CURRENT ROW) AS BIGINT) AS "m"
FROM __sdm_ev
)
SELECT s."b" AS "__kumo_batch__", s."g" AS "__sdm_group", CASE WHEN s."hi" IS NULL THEN NULL ELSE COALESCE(e."n", 0) END AS "__sdm_count", CAST(NULL AS BIGINT) AS "__sdm_high", CAST(NULL AS BIGINT) AS "__sdm_low", CASE WHEN s."hi" IS NULL THEN NULL ELSE e."m" END AS "__sdm_value"
FROM __sdm_s s
LEFT JOIN __sdm_r e ON e."kind" = 1 AND e."b" = s."b"
