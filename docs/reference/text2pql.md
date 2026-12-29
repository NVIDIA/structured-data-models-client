# Turn a question into PQL

Use `SDMClient.text2pql` in Python or `SdmClient.text2pql` in Java to draft
a relational `PredictiveQuery` from a question and a configured `Schema`.
Both run locally and call your chat endpoint. Java has no Python dependency. Set the keys, relationships and event times before
calling it. The client checks the schema metadata before contacting the
model. An empty graph or a key, link or event time that refers to a
missing column raises `StructuredDataError` in Python or `StructuredDataException` in Java
with code `INVALID_REQUEST`. This check
cannot tell whether a valid link represents the intended business rule.

The model screens the request and identifies the measure, grouping
and filter columns. Each proposed filter must cite
words in the question. The client checks the plan against the schema
before reading any values. A separate model call checks an inferred
measure against the schema and business definitions. It also checks a
field name shared by multiple tables unless the question names its
table. For counts it checks what one row represents. For example, if each
order has a quantity, the number of items sold is the sum of those
quantities. Counting rows gives the number of orders. The plan and the
count check must also agree on whether the answer is a number or a
yes or no prediction. For example, “at least three orders” requires
a count followed by `>= 3`.

The client validates the draft against the graph and compares it to the plan.
A fresh conversation with the same model checks the meaning against the
original question. The reviewer must quote the forecast period or the
words asking for a static prediction.
The SDK checks the quoted period against the query window and, for a
series, the step size and number of steps. You decide whether to run the
prediction. You can draft PQL without a prediction endpoint.

All three stages use three sections of the `sdm-relational` skill
that ship in both the wheel and the JAR. They use “Translating a question”,
“Planning a relational query” and the full “Aggregations” table.
No remote skill download is needed.
The agent can ask the SDK to check a possible query, including its relationship
and time choices, without sampling data or calling a prediction endpoint.

## Configure the chat model

Start with GPT-5.2 or [compare models](../../scripts/benchmarks/README.md#compare-chat-models)
using the questions and schemas you expect in production. Check which
queries the model returned, which it declined and which needed clarification.
Historical results can help verify the query. Assess prediction accuracy
separately with held-out outcomes.

The SDK has no built-in model choice. Use the model ID from your provider.
The endpoint must accept `response_format={"type": "json_object"}`,
`temperature=0` and `max_tokens=1536`. A model can return valid JSON and
still choose the wrong measure, filter or time window.

Set `SDM_LLM_ENDPOINT` to the full OpenAI-compatible chat completions URL
and `SDM_LLM_MODEL` to a model that supports JSON object responses. Use HTTPS
or run a local server on localhost. If the server requires a bearer token,
set `SDM_LLM_API_KEY` in the process environment. The client does not follow
redirects or load a dotenv file.

**Only supply data that both the user and your configured model may see.**
The endpoint receives the question, optional context, schema metadata
including names, types, keys and links, and validation feedback. It can
also receive sample values and counts from any column the agent selects
as a filter. Keys restricted to matching cannot be previewed. Other
columns in the supplied graph can be eligible for previews.
Remove sensitive columns and restrict rows to authorized history before
building the graph. Use a restricted view or connector credentials for a
Source, or filter and project your Pandas frames first. The agent applies
no time cutoff.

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
Treat model messages as untrusted text. The client
suppresses direct repeats of sampled values in clarification and refusal
messages, but a model can still paraphrase data or include it in PQL.

## Ask a question

### Python

```python
import pandas as pd
from sdm_client import SDMClient, Schema

sales = pd.DataFrame({
    "id": range(90),
    "day": pd.date_range("2025-01-01", periods=90),
    "store": ["East", "Central", "West"] * 30,
    "channel": ["Store", "Web"] * 45,
})
schema = Schema.from_data(
    {"sales": sales},
    primary_keys={"sales": "id"},
    time_columns={"sales": "day"},
)
question = "How many Web sales will each store have over the next 7 days?"
result = SDMClient.text2pql(question, schema)
if result.query is not None:
    print(result.query.text)
else:
    print(result.status, result.message)
```

### Java

For the same configured sales schema, call the static method directly.

```java
String question = "How many Web sales will each store have over the next 7 days?";
var result = SdmClient.text2pql(question, schema);
if (result.query() != null) {
    System.out.println(result.query().text());
} else {
    System.out.println(result.message());
}
```

To pass business context and a call limit, use
`SdmClient.text2pql(question, schema, context, 5)`. The two shorter overloads
omit the limit or both optional arguments. Use `null` for no context.

### Business context

Use `context` for a short explanation of business terms, units or rules
that the schema and data cannot establish. It is optional and grants no
access to values. For a business-specific mapping, the measure check
asks the model to quote a definition that names the column. For example,
`context="Spend is recorded in orders.amount."` tells the agent which
field to sum. Without a definition, the SDK can ask for the column when
the wording of a numeric measure shares no terms with its name.

For filters, pass `context="Our online channel is called Web."` if the user
asks about online sales. The client can verify that `Web` appears in
`sales.channel`. A matching query is

```text
PREDICT COUNT(sales.* WHERE sales.channel = 'Web', 0, 7, days) FOR EACH sales.store
```

The agent infers what each prediction represents. For a specific chart,
say which groups you want in the question. If the choice is unclear,
the agent asks for clarification. The SDK checks the inferred grouping
against the query, including composite key order. The query text contains
the relationship paths and any explicit choice of date. For a prediction
per customer, use the customer primary key. A group on the foreign key
in orders can omit customers without orders. A name can merge customers
who share it.

An order can belong to a region through the customer or through the
store. If the question leaves that choice open, the agent should ask
which region to use. For grouping, name the relationship or describe
the role in plain language. The client checks the proposed
path against the graph. For an inferred choice between links it asks
the model to identify the role independently of the draft and any
sampled values. The final review also sees the intermediate links on
the selected path from child to parent. This check follows up to six
links and asks for clarification if a longer route could reach the same
group or if there are too many paths to compare.

For a chain such as orders → customers → stores → regions, try “Predict
the total order amount per region over the next 30 days.” If the graph
also connects orders to regions through shipping addresses, specify which
route to follow, for example “Use the customer’s store via orders.customer_id.”
If a bridge table connects the records, name that table. A glossary
describing both roles does not select one. A valid path can still represent
the wrong business relationship, so check it before running the query.

The date that selects records can differ from the date used for grouping.
For example, orders placed next week can be grouped by delivery date.
If several paths reach a filter or date, name the foreign key at the
branch. When two links reach the same calendar, state their roles
explicitly, for example “Use orders.ship_date_id for the window and
orders.order_date_id for the filter.”
To get one total per customer, ask for “total spending per customer over
the next seven days”. For a series, ask for “daily spending per customer
for each of the next seven days”. Give an explicit period in English,
such as “next week” or “30 days”, in the question or a business definition
in context. The client checks common relative periods starting at prediction
time. “Next 30 days” is a rolling window from that time. “Tomorrow”
and “next calendar month” need an anchor date and calendar boundaries.
Use an explicit rolling interval to clarify the question. For a
shifted window, a business calendar or an expression the client cannot
verify, write the PQL directly.

For example, to count orders for each recipient by shipping date, use
the recipient link inside the aggregate and the date after `ON`.

```text
PREDICT COUNT(orders.recipient_id -> orders.*, 0, 7, days ON orders.shipped_at)
FOR EACH customers.id
```

A filter on a related field can have its own path. Check the path
in the filter as well as the route from the events to the group.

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
| `clarify` | Show `result.message` and pass the answer to `result.clarify(user_answer, schema)`. |
| `unsupported` | Check the available columns and PQL features. If a business term maps to an existing field, explain that mapping in `context`. |
| `failed` | Planning, validation or review could not finish within the call limit. Inspect the question and available data. |

Only `ready` carries a query. Configuration, input and endpoint errors raise
`StructuredDataError` in Python or `StructuredDataException` in Java. The default limit is five model calls, including review.
Set `max_steps` from 3 to 10. Screening, drafting and review each take
one call. Verifying an inferred measure or a count takes one extra call.
Checking an inferred relationship can take another call. Allow extra
steps for lookups or repairs.

## Answer a clarification

Your application collects the answer. In a terminal, you can use `input()`.
A chat application can keep the result until the user replies.

```python
result = SDMClient.text2pql("How many Web sales will each store have?", schema)
while result.status == "clarify":
    user_answer = input(result.message + " ")
    result = result.clarify(user_answer, schema)

if result.query is not None:
    print(result.query.text)
else:
    print(result.message)
```

In Java, display `result.message()` when `"clarify".equals(result.status())`.
Once your application collects the answer, call
`result = result.clarify(userAnswer, schema)` and check the new status.

For example, if the agent asks for the time period, reply “Next seven days.”
The new result can have any of the four statuses. Each call gets the same
`max_steps` limit and reports its own usage. An empty answer or a call on
a result that did not ask for clarification raises an exception with code
`INVALID_REQUEST`.

The clarification result keeps the original question, follow-up questions,
answers and business context locally. The SDK sends that history to the
configured chat model on the next call. Keep the result private to that
conversation. No server session is required. The SDK checks the supplied
schema and permissions again and takes fresh samples as needed. The
clarification result retains no graph or previews.

Temporary connection errors, timeouts and HTTP 408, 429, 500, 502, 503
and 504 get one automatic retry of the affected model call. If
`Retry-After` requests more than five seconds, the SDK leaves the retry
to your application. Authentication errors and redirects stop immediately.
A retry can incur a second charge if the service processed the first request.
`calls` counts completed model replies, including review. Retries do not
restart planning, repeat data lookups or consume a separate reasoning step.

## Use this in your own agent

Call `SDMClient.text2pql` with the schema, the question and any trusted
business definitions. Keep a human review step before prediction. If a
chart needs a specific grouping, name it in the question. To check
a draft on past data, call `result.query.labels` with a sample size and
a historical anchor date. Compare the labels to your own calculation.
Rankings need a separate check with the candidate list.

If you implement the loop yourself, start with the
[relational skill](../../skills/sdm-relational/SKILL.md), the
[Python implementation](../../packages/structured-data-models-client/src/sdm_client/text2pql.py)
and the [Java implementation](../../java/src/main/java/com/nvidia/sdm/Text2Pql.java).
The private helpers can change between versions. Keep access checks in
your application, limit which values may reach the model and validate
against the same schema you will use for prediction.

## How the lookup works

The model identifies relevant filter columns. The SDK checks them against
the supplied graph and previews up to four before drafting. Later lookups
are limited to filters in that plan. Grouping alone reads no values.

The SDK reads one column at a time from in-memory tables or sends typed requests to a
[Source](data-providers.md). SQL connectors generate their own SQL. The model
never supplies SQL. For custom Sources, the SDK requests a preview when
supported and otherwise uses a bounded scan. A denied read blocks further
lookups on that column for the call. The SDK checks exact matches locally
even when a Source accepts a filter and returns extra rows.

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
list against values observed in that specific column. A filter citing a
quoted value must preserve its exact spelling unless the context defines
it. A unique match ignoring case must use the spelling stored in the data.
When the plan names one numeric threshold, the query must use it on the
same column. The SDK skips the automatic preview for non-text filters
that already specify a number. The model can still request a bounded
lookup of a planned column. Complex text expressions may require a manual query. The agent
supports event filters inside the aggregate. It rejects training restrictions or assumptions
after `FOR EACH`. Review numeric thresholds and filtering assumptions
before running a query.

Inspect `result.lookups`, `rows_read`, `validation_errors`, `calls` and
`tokens` to see what happened. The Java equivalents are
`lookups()`, `rowsRead()`, `validationErrors()`, `calls()` and `tokens()`.
Token usage is `None` in Python or `null` in Java when unavailable.
