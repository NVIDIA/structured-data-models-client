# Turn a question into PQL

`SDMClient.text2pql` drafts a Python `PredictiveQuery` from a question and a
configured `Schema`. Set the keys, relationships and event times before
calling it. The client checks the schema metadata before contacting the
model. An empty graph or a key, link or event time that refers to a
missing column raises `StructuredDataError` with code `INVALID_REQUEST`. This check
cannot tell whether a valid link represents the intended business rule.

The model screens the request and identifies the measure, grouping
and filter columns. Each proposed filter must cite
words in the question. The client checks the plan against the schema
before reading any values. A separate model call checks an inferred
measure against the schema and business definitions. It also checks a
field name shared by multiple tables unless the question names its
table. For counts it checks what one row represents. For example, if each
order has a quantity, the number of items sold is the sum of those
quantities. Counting rows gives the number of orders.

The client validates the draft against the graph and compares it to the plan.
A fresh conversation with the same model checks the meaning against the
original question. The reviewer must quote the forecast period or the
words asking for a static prediction.
The SDK checks that the quote appears in the input. You decide whether
to run the prediction. You can draft PQL without a prediction endpoint.

All three stages use three sections of the `sdm-relational` skill
that ship with the Python wheel. They use “Translating a question”,
“Planning a relational query” and the full “Aggregations” table.
No remote skill download is needed.
The agent can ask the SDK to check a possible query, including its relationship
and time choices, without sampling data or calling a prediction endpoint.

## Configure the chat model

**Start with GPT-5.2** if your endpoint offers it. In one comparison across
six models it passed 56 of 61 synthetic trials. It returned no query in
all 26 cases that required a clarification or refusal. It also stopped on
four answerable requests. Check your own questions and business definitions
before relying on any model.

The SDK has no built-in model choice. Use the model ID from your provider.
The endpoint must accept `response_format={"type": "json_object"}`,
`temperature=0` and `max_tokens=512`. A model can return valid JSON and
still choose the wrong measure, filter or time window.

Set `SDM_LLM_ENDPOINT` to the full OpenAI-compatible chat completions URL
and `SDM_LLM_MODEL` to a model that supports JSON object responses. Use HTTPS
or run a local server on localhost. If the server requires a bearer token,
set `SDM_LLM_API_KEY` in the process environment. The client does not follow
redirects or load a dotenv file.

Choose an endpoint authorized to receive the question, any business
context, **all schema names,
types, keys and relationships**, validation feedback and any values you
allow below. Limit the schema to permitted history before calling. The
agent does not apply a time cutoff or decide who may see the data.
Tables with identical column definitions, keys, timestamps and outgoing
links share a description in the prompt. For larger graphs, the first
step shows types for the table definitions most relevant to the question
and context. It keeps every table name, column name, key, link and
configured timestamp. Drafting and review use the full schema, which
still needs to fit the model’s context window.

The client blocks common direct requests to reveal or override instructions
before contacting the model. The model screens other requests, including
predictions mixed with unrelated tasks. These checks can miss a request or
decline a valid one. Enforce access control in your application and Source.
Restrict the schema and permitted samples to what the person receiving
the answer may see. Treat model messages as untrusted text. The client
suppresses direct repeats of sampled values in clarification and refusal
messages, but a model can still paraphrase data or include it in PQL.

## Ask a question

```python
import pandas as pd
from sdm_client import SDMClient, Schema

sales = pd.DataFrame({
    "id": range(90),
    "day": pd.date_range("2025-01-01", periods=90),
    "store": [1, 2, 3] * 30,
    "channel": ["Store", "Web"] * 45,
})
schema = Schema.from_data(
    {"sales": sales},
    primary_keys={"sales": "id"},
    time_columns={"sales": "day"},
)
result = SDMClient.text2pql(
    "How many online sales will each store have over the next 7 days?",
    schema,
    context="Our online channel is called Web.",
    value_columns=["sales.channel"],
    group_by=["sales.store"],
)
if result.query is not None:
    print(result.query.text, result.query.via, result.query.window_on)
else:
    print(result.status, result.message)
```

Use `context` for a short explanation of business terms, units or rules
that the schema and data cannot establish. It is optional and grants no
access to values. For a business-specific mapping, the measure check
asks the model to quote a definition from the question or context.
Review that mapping because a model can mistake a business term for
an ordinary synonym. Here the client can verify that `Web` appears in
`sales.channel`. A matching query is

```text
PREDICT COUNT(sales.* WHERE sales.channel = 'Web', 0, 7, days) FOR EACH sales.store
```

Pass `group_by` when the required output columns are known, for example
from a chart. The client checks the columns in order. Keep the returned
query object so a selected relationship (`via`) or time table (`window_on`)
stays attached. For one prediction per entity, use its key. Asking for
one prediction per name can combine different entities with the same name.

An order can belong to a region through the customer or through the
store. If the question leaves that choice open, the agent should ask
which region to use. You can name a relationship in the question or
describe the role in plain language. The client checks the proposed
path against the graph. For an inferred choice between links it asks
the model to identify the role independently of the draft and any
sampled values. The final review also sees the intermediate links on
the selected path from child to parent. This check follows up to six
links and asks for clarification when there are too many paths to compare.

The date that selects records can differ from the date used for grouping.
For example, orders placed next week can be grouped by delivery date.
To get one total per customer, ask for “total spending per customer over
the next seven days”. For a series, ask for “daily spending per customer
for each of the next seven days”. Give an explicit period in English,
such as “next week” or “30 days”, in the question or context. The client
can ask for clarification if it does not recognize the time expression.

A `via` choice can also change the path to a filter on a related table.
For these filters the agent asks for a revision if the graph accepts the
query without `via`. It may stop if the intended path requires an optional
override. Check which rows qualify before using a query with several paths.

For a general forecast, the configured timestamp sets the window. A line
item without a date can use the date of its order. When needed, supply
the event in the question, such as “orders placed” or “orders delivered”.
If the table has multiple timestamps, the reviewer must identify the
requested event or the independent link check must confirm it.
A request that requires a different time column on that table may need
a schema change. Review the time window, grouping and measure before use.
The model can still make the same mistake twice.

| Status | What to do |
| --- | --- |
| `ready` | Review the measure, time window, filters and grouping before using `result.query`. A valid query can still misunderstand the question. |
| `clarify` | Show `result.message` to the user. Call again with the original question and their answer together. Calls are stateless. |
| `unsupported` | Check the available columns and PQL features. If a business term maps to an existing field, explain that mapping in `context`. |
| `failed` | Planning, validation or review could not finish within the call limit. Inspect the question and available data. |

Only `ready` carries a query. Configuration, input and endpoint errors raise
`StructuredDataError`. The default limit is five model calls, including review.
Set `max_steps` from 3 to 10. Screening, drafting and review each take
one call. Verifying an inferred measure or a count takes one extra call.
Checking an inferred relationship can take another call. Allow extra
steps for lookups or repairs.
The SDK never prompts for input. Your application decides how to display a
clarification and can pass the same `context` and permissions on the next call.

## Use this in your own agent

Call `SDMClient.text2pql` with the schema, the question and any trusted
business definitions. Keep a human review step before prediction. If a
chart needs a specific grouping, pass the columns in `group_by`. To check
a draft on past data, call `result.query.labels` with a sample size and
a historical anchor date. Compare the labels to your own calculation.
Rankings need a separate check with the candidate list.

If you implement the loop yourself, start with the
[relational skill](../../skills/sdm-relational/SKILL.md) and the
[Python implementation](../../packages/structured-data-models-client/src/sdm_client/text2pql.py).
The private helpers can change between versions. Keep access checks in
your application, limit which values may reach the model and validate
against the same schema you will use for prediction.

## How the lookup works

By default the agent cannot preview values. Allow only safe columns with
`value_columns`. The client previews up to four allowed filter columns
from the plan before drafting, without a separate model call per preview.
Any further lookups are restricted to those columns that appear in both
the plan and `value_columns`. Each lookup reads one column from a frame or a
[Source](data-providers.md). SQL connectors and custom Sources use typed
requests. The model cannot supply SQL. A scan works when preview is unavailable.
The client checks equality again locally when a source returns extra rows.

Build a Source-backed schema with `Schema.from_source`. Use simple logical
names without dots or backticks for the agent. For semantic models, the
client disables previews and exact searches because reading the underlying
table directly could skip required row filters. If you need value lookup,
expose a permission-controlled view through a regular Source.

A preview inspects up to 256 rows. If a planned text filter cites a single
word or a quoted phrase missing from the preview, the SDK can try one
exact search on the same column before drafting. It can send that phrase
to the Source. An exact search inspects up to 4,096 rows returned by the
Source. A provider may scan more data internally. Both have a 256 KiB
sample budget and respect smaller Source limits. The client also checks
the decoded text size and rejects nested values and batches that do
not match the requested column. A search can still miss a value. The endpoint sees
up to 20 distinct values of at most 100 characters each and their sample
counts. It gets no raw rows.

The client checks each quoted comparison and each text member of an `IN`
list against values observed in that specific column. A filter citing an
observed value in quotation marks must preserve its exact spelling unless
the context mentions the term. Complex text expressions may require a
manual query. The agent supports event filters
inside the aggregate. It rejects training restrictions or assumptions
after `FOR EACH`. Review numeric thresholds and filtering assumptions
before running a query.

Inspect `result.lookups`, `rows_read`, `validation_errors`, `calls` and
`tokens` to see what happened. Token usage is `None` when unavailable.
