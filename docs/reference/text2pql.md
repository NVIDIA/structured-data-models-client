# Turn a question into PQL

`SDMClient.text2pql` drafts a Python `PredictiveQuery` from a question and an
existing `Schema`. It calls a chat model, validates PQL against the graph and
asks the model to check the meaning in a fresh conversation. You decide whether
to run the prediction. You can use this method without a prediction endpoint.

## Configure the chat model

Set `SDM_LLM_ENDPOINT` to the full OpenAI-compatible chat completions URL
and `SDM_LLM_MODEL` to a model that supports JSON object responses. Use HTTPS
or run a local server on localhost. If the server requires a bearer token,
set `SDM_LLM_API_KEY` in the process environment. The client does not follow
redirects or load a dotenv file.

Choose an endpoint authorized to receive the question, **all schema names,
types, keys and relationships**, validation feedback and any values you
allow below. Limit the schema to permitted history before calling. The
agent does not apply a time cutoff or decide who may see the data.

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
    value_columns=["sales.channel"],
    group_by=["sales.store"],
)
if result.query is not None:
    print(result.query.text, result.query.via, result.query.window_on)
else:
    print(result.status, result.message)
```

Here the agent can look up how online sales are recorded. If it finds
`Web`, a matching query is

```text
PREDICT COUNT(sales.* WHERE sales.channel = 'Web', 0, 7, days) FOR EACH sales.store
```

Pass `group_by` when the required output columns are known, for example
from a chart. The client checks the columns in order. Keep the returned
query object so a selected relationship (`via`) or time table (`window_on`)
stays attached.

| Status | What to do |
| --- | --- |
| `ready` | Review the measure, time window, filters and grouping before using `result.query`. A valid query can still misunderstand the question. |
| `clarify` | Show `result.message` to the user. Call again with the original question and their answer together. Calls are stateless. |
| `unsupported` | Check the question against the available columns and PQL features. |
| `failed` | No query completed validation and review within the call limit. Inspect the question and available data. |

Only `ready` carries a query. Configuration, input and endpoint errors raise
`StructuredDataError`. The default limit is five model calls, including review.
Set `max_steps` from 2 to 10. A lookup, a draft and a review need at least three.

## How the lookup works

By default the agent cannot preview values. Allow only safe columns with
`value_columns`. Each lookup reads one column from a frame or a
[Source](data-providers.md). SQL connectors and custom Sources use typed
requests. The model cannot supply SQL. A scan works when preview is unavailable.
The client checks equality again locally when a source returns extra rows.

The client inspects up to 256 rows per lookup with a 256 KiB sample budget
and sends up to 20 distinct values of at most 100 characters each, with
sample counts. A missing value in a sample does not prove absence. The
client requires an observed value for a direct quoted comparison. Complex
text expressions can require a manual query. Numeric thresholds come from
the model and need review.

Inspect `result.lookups`, `rows_read`, `validation_errors`, `calls` and
`tokens` to see what happened. Token usage is `None` when unavailable.
