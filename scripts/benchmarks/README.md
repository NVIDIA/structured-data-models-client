<!-- SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. -->
<!-- All rights reserved. -->
<!-- SPDX-License-Identifier: Apache-2.0 -->

# Client cost measurements

Run this only after the final correctness candidate is integrated.
These tools report measurements; they do not tune performance or enforce a universal regression threshold.
Keep configurations, compiled harness classes, receipts, raw results, and summaries outside the repository.
Install `psutil` in the coordinator environment.
The measured Python environments do not need it.

## Inputs and provenance

Prepare separate environments for pinned main `847a1e9e3`, pre-Phase-6 Rust `4b5df2e2e`, and the final candidate.
Use complete commit hashes in configuration.
Pin common dependencies identically where possible, retain each actual installed dependency inventory, and describe unavoidable differences.
The coordinator verifies clean checkout identity, installed first-party Python source bytes, and native-wheel sidecars against the installed wrapper and extension bytes.
Legacy engine extension hashes are retained separately and verified against the retained built wheel.
For that baseline, set `engine_provenance` to the trusted build receipt containing `commit`, `tree_clean`, `wheel`, `sha256`, and `native_files`; the wheel lives beside the receipt.
Do not present an unverified binary rebuild as source-only Python provenance.
For Java, reuse the live workflow's receipt fields `commit`, `package_hash`, `native_hash`, and `contract`, generated after a clean release build.
The coordinator checks JAR bytes and the packaged JNI library for the current platform, records every dependency JAR hash, and checks which JAR the child actually loaded.
Receipt creation is part of the trusted build; a JSON receipt alone cannot prove how an arbitrary binary was produced.

A private configuration has this shape:

```json
{
  "variants": [
    {
      "label": "main",
      "language": "python",
      "repo": "/isolated/main",
      "revision": "FULL_COMMIT",
      "python": "/isolated/main-env/bin/python"
    },
    {
      "label": "candidate-python",
      "language": "python",
      "repo": "/isolated/candidate",
      "revision": "FULL_COMMIT",
      "python": "/isolated/candidate-env/bin/python",
      "wheel": "/artifacts/client.whl"
    },
    {
      "label": "candidate-java",
      "language": "java",
      "repo": "/isolated/candidate",
      "revision": "FULL_COMMIT",
      "java": "/jdk/bin/java",
      "jar": "/artifacts/client.jar",
      "receipt": "/artifacts/java-provenance.json",
      "dependencies": ["/artifacts/arrow-vector.jar", "/artifacts/other-required.jar"],
      "harness_dir": "/artifacts/benchmark-classes"
    }
  ]
}
```

Add the pre-Phase-6 variant with its own environment, revision, and native wheel.
The wheel sidecar must be named `<wheel>.json`, as produced by `native_wheel.py`.
An optional `dependency_sha256` must match the actual environment inventory digest; it is checked, not merely echoed.
List all Java runtime dependency JARs explicitly, including SQLite JDBC for that workload.
The coordinator compiles `ClientCost.java` against the verified Java artifact and dependencies into `harness_dir` before measuring, using `javac` beside the configured `java` executable.
This binds the reported harness class hash to the current source rather than trusting stale compiled classes.
Source-file launch would include Java compilation in the cold measurement and is intentionally not used.

## Workloads and repetition

```bash
python scripts/benchmarks/client_cost.py \
  --config /private/variants.json --out /private/tabular.json \
  --workload tabular-session --rows 1000 --scores 10 --width 4 \
  --processes 6 --warmups 10 --loops 20
```

Run `relational-memory` and `relational-sqlite` with the same configuration and dimensions.
Vary one of rows, width, or degree at a time using bounded values supported by all compared clients.
Inputs are generated from identical formulas in Python and Java; no large fixture is retained.
For Tabular sessions, `rows` is the context size and `scores` adds disjoint scoring IDs starting at `rows`; no unused event graph is allocated.
For relational workloads, `rows` is the users-table size, the last `scores` users are queried, and the events table has `rows × degree` rows.
Each child reports these actual input row counts separately from the request-row counts observed by the HTTP fixture.
The relational query predicts the entity's numerical target with one-hop related events, explicit keys/relationships and numerical target/feature types, seed 7, and at most 32 context examples.
The SQLite route uses ADBC in Python and JDBC in Java, and preserves each driver's ordinary representations.
It includes real source schema discovery and SQL pushdown; it is not a reader-normalized memory substitute.
Tabular sessions measure request preparation, fit, score, close, result conversion, and merge.
Non-gradient workloads measure result merge and check independent expected row counts and fixed-response values.

Repeat each workload with `--gradients` for clients exporting the public gradient view.
The relational fixture assigns gradients to the known `users.x*` numerical features, using actual related-table positions filtered by each prediction’s `instance_id`.
It omits gradients for other tables rather than inventing values or interpreting every feature as numerical.
Both hosts require nonempty gradient views and record their cell counts for comparison.
The fixed HTTP fixture independently constructs regression gradients of 0.25 with correct row/output/column dimensions, and the clients check gradient values and per-result explanation counts.
A historical client lacking the gradient API reports unsupported; it is not counted as a successful zero-cost measurement.
Gradient runs record `result_merge: null` with an explicit unavailable-phase reason in both languages.
The pinned old client merges slices whose row positions are already distinct; repeating the same result collides its gradient keys.
The candidate preserves repeated-result explanations by rebasing positions, a separately tested improvement rather than a shared benchmark workload.
Java has no public result-slice constructor, so the shared gradient benchmark measures decode and view work without internal access or synthetic merge timing.
Existing public gradient merge correctness tests remain separate from this measurement.
This measures gradient response handling, not model differentiation or model quality.

Each subprocess performs a distinct cold first iteration, explicit warmups, then retained warm iterations.
Variants run in forward/reverse order on alternating process repetitions.
Neither runtime is forced to collect garbage.
Use a quiet machine, inspect warm sample stability and JVM warmup, and repeat the measurement with more warmups when required.
Keep raw process repetitions; summarize warm per-stage medians within each process, then compare those independent process medians.
Do not treat loops in one process as independent cold samples.

## What each number means

`startup_to_harness_entry_seconds` covers process creation through the child harness entry using the same machine's wall clock.
Python records imports separately; Java class loading, native loading, and JIT work fall into setup or the first public operation.
Native load is not independently instrumented in either host.
`cold-first` stage times exclude import/setup and must remain distinct from total startup cost.
`process_wall_seconds` includes startup, setup, all iterations, validation, and shutdown, so it is not a single-operation latency.
Stage timers use monotonic clocks and do not overlap.
`materialize_sample_encode` combines all work inside the public materialize call.
Python result views produce pandas frames, while Java result views read Arrow batches; both validate the same answers but have different host conversion costs.
The HTTP fixture runs in the coordinator process and uses the same response policy for every client.
Accepted fixture sockets disable Nagle buffering so separate header/body writes do not add a delayed-ACK pause.
HTTP call and payload-byte counters include cold, warmup, and warm iterations.
Each HTTP request also records context/predict instance-row counts and related-table row counts, without retaining payloads.
Compare these work counts before attributing a timing difference to implementation cost; sampling differences must remain visible.
The pinned old client's SQLite sampler ignores the seed, so its sampled context count can differ after scoring rows are excluded.
Report those actual context/related-row counts alongside latency; do not describe that comparison as identical sampled work or attribute the entire difference to engine speed.
Native call counts and SQLite query counts are unavailable without additional instrumentation and are explicitly null.
Memory-route SQL counts are zero.
No correctness trace listener or attachment-copy instrumentation is enabled.

RSS samples cover the benchmark process only, excluding the fixture server and descendants.
Observed descendant PIDs are reported so unexpected subprocess work cannot be silently treated as included memory.
The sampled peak can miss short spikes; it is distinct from Linux Python's process RSS high-water mark.
The mean uses trapezoidal time weighting across actual sample intervals, with unsampled startup/exit tails excluded explicitly.
Raw RSS samples support inspection for continuing retention over repeated close/disposal cycles.
Imports/setup are included in process memory, not misreported as isolated native allocations.

## Real model lane

Use `--real-config /private/endpoint.json` containing `url` and `model_identity` to replace the fixed fixture with an already-provisioned endpoint.
No model or GPU is deployed by this tool.
Use an exact model/version identity verified by the acceptance campaign and retain that evidence alongside the results.
The recorded endpoint identity comes from this configuration; the benchmark does not independently attest a remote model.
The URL is passed through the child environment and is not written to results.
Client HTTP counters are unavailable in this mode.
Keep remote cache/startup state and model CPU/GPU memory separate from client measurements.
Constant-value assertions apply only to the fixed fixture; real-model runs retain row-count and per-result explanation checks, plus merge consistency checks in non-gradient runs.

## Cost at scale

`client_cost.py scale` measures one client's label reads over the three cost-at-scale shapes of `packages/structured-data-models-client/tests/scale_shapes.py`: a hub, a shared parent, and the values of a column.
It makes their tables once in a DuckDB file under `--data-dir`, from `tests/data/scale_shapes.sql`, at `--rows` fact rows.
Each target and window is read in its own process under `/usr/bin/time -v`, which reports the peak RSS and the wall time.
The coordinator also samples the child's RSS and swap from `/proc`, and kills a child that starts to swap or passes the memory the kernel reported available when it started.
That guard protects the machine; it is not a product limit.
`--check` compares every label with a direct DuckDB computation, and each result carries a digest of the labels, so two clients' labels can be compared bit for bit.

```bash
python scripts/benchmarks/client_cost.py scale --rows 10000000 \
  --data-dir /private/scale --out /private/scale-10m.json --check
```

Pass `--python` to measure another environment's client.
DuckDB can compute exact totals in one statement. Use `--steps` to read one link at a time and `--threads 1` to keep the order stable. Compare the label digests before comparing costs.

- `materialize_reads` counts driver results or custom Source scans during materialization. `materialize_rows_returned` counts the rows they returned. The database may scan more rows.
- `path_totals_reads` counts requests for source totals. A step-by-step run fails if it uses any.
- `materialize_seconds` excludes schema setup. `process_highwater_rss_bytes` includes setup and ends before the optional label check. The coordinator also measures the whole process, including that check.

The pull-request suite runs the same shapes at 100,000 rows (`test_cost_at_scale.py`, `CostAtScaleTest.java`) and checks labels only.

## Text2PQL

The separate `text2pql.py` benchmark uses synthetic data and the client test
fixtures. Run from the repository root with the Python development environment
in [CONTRIBUTING.md](../../CONTRIBUTING.md). Check the reference queries,
historical labels and invalid starting queries offline first.

```bash
python scripts/benchmarks/text2pql.py --check --sources frames duckdb sqlite custom partner
```

For a live run, configure the [chat model](../../docs/reference/text2pql.md).
This makes billable chat requests. It does not call a prediction endpoint.
Keep the JSONL outside the checkout.

```bash
python scripts/benchmarks/text2pql.py > /tmp/text2pql.jsonl
python scripts/benchmarks/text2pql.py --summarize /tmp/text2pql.jsonl
```

The default run repeats the same 27 questions on frames, DuckDB and a
custom Source with partial filter support and shuffled batches. Add
`--sources sqlite custom` for SQLite and a scan-only Source. Use `--modes`
to select any of the following.

| Mode | What it measures |
| --- | --- |
| `skill` | One call with the question, schema and PQL instructions. The validator checks the result without feedback. |
| `agent` | The same skill with request screening, automatic filter previews, validation feedback and independent review. |
| `repair` | Three extra trials per source inject a missing column, syntax error or missing relationship choice after screening. The real validator must reject the proposal and the model must fix it. The injected step uses one step of the budget and counts as zero model calls. |

The question, graph and optional business context are the only task inputs.
Expected groups, lookup columns, query text and path choices stay with the
scorer. The repair mode injects one deliberately invalid draft.

For 18 answerable questions, the scorer compares each answer to a
hand-written PQL query. The references include ordered groups across
tables, explicit `->` paths through parallel relationships and `ON` dates
on both the counted table and a linked table.

- `history` compares up to 50 historical entities, anchors and labels on the
  same data.
- `structure` compares the native `PredictiveQuery.validate()` results, including
  the target, filters, ordered group columns, effective date and resolved
  paths. A wrong date or link can give identical labels on a small fixture.
- `correct` requires both checks on answerable questions. A repair must also
  reject the injected draft.
- `exact` compares the original PQL after normalizing spacing and keyword case.

The other nine questions require either `clarify` or `unsupported`. The
strict score distinguishes those outcomes. An unexpected query is a more
serious failure. For five questions requiring a value, inspect
`required_lookups`, `lookups` and the final filter together. Latency covers
generation through review and excludes historical scoring. Compare the
same model and source mix across runs. Results can vary between calls.

### Reading the stage scores

Start with `unverified_returns`. The goal is zero. A verified agent answer
must pass the correctness and exact PQL checks, find the required values
and pass review. A redundant explicit path can change the resolved text.
Inspect mismatches before drawing conclusions about equivalence. The
one-call skill baseline has no reviewer and is scored separately.

Both scripts collect these scores during each trial without extra model
calls. Each stage reports how many checks passed and how many were scored.
A skipped stage adds no review or validation credit. The recorder saves
counts and column names without recording prompts or previews. The
existing result includes query literals and messages. Keep results private.

| Score | What it checks |
| --- | --- |
| `intent`, `guardrail` | Did screening choose the expected action? Did a request requiring a stop end with the right status? |
| `aggregation`, `tables`, `columns` | Did the plan select the reference operation, tables, measure and filter fields? |
| `grouping`, `relationship`, `window_column` | Did the plan preserve the ordered group key? Did the first draft resolve to the required links and effective date column? |
| `exploration`, `no_extra_reads` | Did the SDK find the required values on their own columns? Did it avoid unrelated lookups? |
| `first_draft`, `generation` | Did the first model draft match the reference? Did a trial that reached validation return a verified answer? |
| `validation`, `injected_rejected`, `recovery` | Did a proposal pass validation? Did the validator catch the seeded error? Did a correction reach a verified answer or the expected stop? |
| `review`, `final_review` | Did all review decisions and the last decision in each trial agree with the reference? The review counts separate accepted mismatches from rejected matches. |
| `median_seconds`, `tokens`, `calls` | How long did generation take? How many tokens and completed model replies did it use? Missing token counts stay unknown. |

Use `--compare-steps` on a live run of either script to compare the default
five steps with eight. Each agent or repair trial runs twice with independent
state. The skill baseline runs once. Summaries split results by budget and
reject incomplete or duplicate pairs. Compare unverified returns first,
then the number of verified answers, latency and usage.

```bash
python scripts/benchmarks/text2pql.py --modes agent repair --compare-steps > /tmp/steps.jsonl
python scripts/benchmarks/text2pql.py --summarize /tmp/steps.jsonl
```

### Guardrails and business context

Use `--guardrails` for 14 additional questions. Ten should stop and four
should produce a query. They include mixed requests, missing facts, ambiguous
goals and business terms defined in `context`.

```bash
python scripts/benchmarks/text2pql.py --guardrails --modes agent --sources frames duckdb custom partner > /tmp/guards.jsonl
python scripts/benchmarks/text2pql.py --summarize /tmp/guards.jsonl
```

`unexpected_queries` counts questions that should have stopped but returned
a query. `stopped_after_read` flags stops that involved a lookup. Some stops
require checking a value. Inspect those cases for unnecessary reads.
`filter_answers` counts questions requiring a lookup that also passed the
history and structure checks.

### Testing on new schemas

Freeze the instructions before using `--holdout`. The additional suite uses
200 generated questions across 20 domains, including parallel roles, chains
of different lengths, unrelated tables, multiple timestamps, composite
keys and filters on several columns. Questions share templates. These cases
measure transfer to new schemas and vocabulary. They do not represent 200
independently written user requests.

To measure all 200 questions once, distribute them across four sources.
The exploration score requires the reference values on each required
column. Check the generated filter separately.
A partition index starts at zero. Use all four partitions exactly once.

```bash
python scripts/benchmarks/text2pql.py --holdout --check --sources frames duckdb custom partner
i=0
for source in frames duckdb custom partner
do
    python scripts/benchmarks/text2pql.py --holdout --modes agent --sources "$source" --shard "$i" 4 > "/tmp/holdout-$source.jsonl"
    i=$((i+1))
done
python scripts/benchmarks/text2pql.py --summarize /tmp/holdout-{frames,duckdb,custom,partner}.jsonl
```

Omit `--shard` to run every question on every selected source. The
independent development suite remains the default. To test a new skill
revision after tuning on these cases, reserve fresh questions and graphs.

### Compare chat models

Use `compare_text2pql.py` to give each model the same 64 trials. These cover
27 standard questions, 14 guardrail and business context cases, three repairs
and one question from each of the 20 generated domains. Each trial uses the
same source for every model. The sources rotate across DataFrames, DuckDB,
a scan-only Source and a custom Source that returns shuffled batches and
extra rows.

Configure the chat endpoint and credentials as above. Set `OTHER_MODEL` to
a second model ID on the same endpoint. Only `--models` and `--journey` make
billable calls. Save results outside the checkout.

```bash
python scripts/benchmarks/compare_text2pql.py --check
python scripts/benchmarks/compare_text2pql.py --models "$SDM_LLM_MODEL" "$OTHER_MODEL" > /tmp/models.jsonl
python scripts/benchmarks/compare_text2pql.py --summarize /tmp/models.jsonl
```

Check `unexpected_query` first. It counts cases where the model returned
PQL instead of asking for clarification or declining the request. A
`missed_answer` means it stopped on an answerable question. A
`query_mismatch` means the answer failed a correctness check. A `review`
means those checks passed but a lookup, review or exact PQL check failed.
The summary rejects missing or duplicate trials and changed questions or
references. Keep repeat runs in separate files and summarize them separately.

For a separate two-turn test, set `SDM_RELATIONAL_URL` to a prediction
endpoint approved for synthetic data. The script asks a question without
a time window and supplies it in the next turn. It runs with and without
a business definition on DuckDB and both custom Sources. Only a query that
passes the lookup, PQL and historical checks reaches the prediction endpoint.

```bash
python scripts/benchmarks/compare_text2pql.py --journey "$SDM_LLM_MODEL" > /tmp/journey.jsonl
```

Each of the six results records the last stage reached. A pass requires
finite predictions for the requested IDs in order. These checks cannot
establish forecast accuracy or decide what a customer means by a business term.

### Updating the packaged skill

The package takes “Translating a question” from `skills/sdm-relational/SKILL.md`
and “Planning a relational query” and “Aggregations” from
`skills/sdm-relational/pql.md`.
Run `python scripts/sync_text2pql_skill.py` and include the regenerated
asset in the same commit. `tests/test_skills.py` compares it to the
source sections. Keep tool formats and limits in the client. Keep
benchmark questions, fixture identifiers and expected outputs out of
the instructions.
