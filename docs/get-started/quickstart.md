# Quickstart

## One table

You have labelled rows and rows you want scored. That is the whole input.

```python
import pandas as pd
from sdm_client import Request, SDMClient, KumoTabular

labelled = pd.DataFrame(
    {
        'age': [31.0, 44.5, 28.0, 51.0, 39.0],
        'spend': [120.0, 430.0, 90.0, 510.0, 260.0],
        'churn': [0, 1, 0, 1, 0],
    }
)
to_score = pd.DataFrame({'age': [33.0, 47.0], 'spend': [150.0, 480.0]})

request = Request(
    context=labelled, predict=to_score, target='churn', task='classification'
)

with SDMClient(url='http://localhost:8000') as client:
    print(client.predict(request, model=KumoTabular()).to_pandas())
```

The model can score rows absent from the labelled half.

### Check accuracy and classify new flowers

All 150 flowers in the Iris dataset have a known species. Use 120 as labelled
examples and hide the species of the other 30 to measure accuracy. Then use
all 150 labelled flowers to classify two new ones in a single call.

This example requires `scikit-learn` for the dataset and a Kumo Tabular endpoint.
The dataset is sorted by species, so shuffle it before assigning IDs.

```python
import pandas as pd
from sklearn.datasets import load_iris
from sdm_client import KumoTabular, PredictiveQuery, Schema, SDMClient

iris = load_iris()
features = ['SepalLength', 'SepalWidth', 'PetalLength', 'PetalWidth']
flowers = pd.DataFrame(iris.data, columns=features)
flowers['Species'] = iris.target_names[iris.target]
flowers = flowers.sample(frac=1, random_state=42, ignore_index=True)
flowers['ID'] = flowers.index

schema = Schema.from_data({'Flowers': flowers}, primary_keys={'Flowers': 'ID'})
query = PredictiveQuery('PREDICT Flowers.Species FOR EACH Flowers.ID', schema)
model = KumoTabular()
new_flowers = pd.DataFrame(
    [[301, 5.1, 3.5, 1.4, 0.2], [302, 6.7, 3.1, 5.6, 2.4]],
    columns=['ID', *features],
)

with SDMClient(url='http://localhost:8000') as client:
    report = query.accuracy_report(
        client, model=model, held_back=30, random_seed=42
    )
    print(f'Accuracy on {report.held_back} flowers was {report.score:.1%}')

    request = query.materialize(predict=new_flowers, model=model)
    results = client.predict(request, model=model).to_pandas()
    print(results[['id', 'prediction']])
```

During the accuracy check, the SDK excludes the 30 test IDs from context
and sends their measurements without `Species`. It compares predictions with
the known answers locally. The score describes this split.

Give each new flower a unique ID unused in `flowers`. Match the feature
names, types and units (centimetres), and omit `Species`. Pass the whole
batch together or use a single row to classify one flower.

`materialize(predict=...)` requires a single in-memory table. With
`Schema.from_source`, both SQL and custom Sources reject `predict=`. For
rows already in the source, use `indices=` with `KumoRelational()`. For new
rows, load the labelled examples into memory and use `Schema.from_data` as
above.

## Several related tables

Describe the tables, ask in PQL, and name the entities to score.

```python
import pandas as pd
from sdm_client import PredictiveQuery, SDMClient, KumoRelational

users = pd.DataFrame({'user_id': range(20)})
orders = pd.DataFrame(
    {
        'order_id': range(200),
        'user_id': [i % 20 for i in range(200)],
        'ordered_at': pd.date_range('2026-01-01', periods=200, freq='D'),
    }
)

query = PredictiveQuery(
    'PREDICT COUNT(orders.*, 0, 30, days) FOR EACH users.user_id',
    {'users': users, 'orders': orders},
)
request = query.materialize(indices=[7, 12, 3])

with SDMClient(url='http://localhost:8001') as client:
    print(client.predict(request, model=KumoRelational()).to_pandas())
```

`materialize()` resolves the query, finds
labelled examples in history, samples each entity's neighbourhood and encodes
the result. This expensive work uses a separate call.

Pass `context_indices` to choose eligible examples independently of the rows
being scored. The client selects these entities before sampling, then applies
the query's filters and removes rows without labels. For a static target it
also removes every scored ID from context, including across prediction batches.
An empty usable selection raises an error; omitting `context_indices` keeps
the default selection. The option works for both Tabular and Relational:

```python
request = PredictiveQuery(
    'PREDICT Customers.Segment FOR EACH Customers.CustomerKey', schema
).materialize(indices=[95, 80, 12], context_indices=[76, 77, 80, 82, 83])
```

Here customer 80 is scored and cannot be context. Any selected customer with
no `Segment` is also excluded. `num_context_samples` can further limit the
remaining examples.

**Pick a window your data can support.** An example's features come from
before its anchor and its label from the window after it, so a query over
`0, 30, days` needs a dataset spanning comfortably more than 30 days. A
dataset shorter than the window leaves no anchor with a later label and
nothing to learn from. The client reports this condition.

**The window opens after the anchor and closes on its last day.** `0, 30,
days` covers `(anchor, anchor + 30 days]`: a row at the anchor itself does not
count, one a day later does, one exactly thirty days later does, one thirty-one
days later does not. If you compute the same aggregate to check a baseline,
reversing either edge changes every number.

A column prediction can return a linked ID as a category, for example
`PREDICT Products.CategoryKey FOR EACH Products.ProductKey`. The request
hides that answer column and its links in both directions before sampling,
for context products as well as scored products. The client warns with
`TARGET_HIDDEN`, naming the link the model cannot follow. Products with missing
categories can be scored. Answers come only from categories represented in
the usable context, and no usable context produces a client error. A target
cannot be part of its table's primary key, which would reveal the answer.
A column on an example's own row that equals the answer on every labelled
example sent, where the answers hold two values or more, may be a copy of the
answer: the client warns with `TARGET_COPY`, naming the column, and still
shows the column to the model.

A query reaches a column of another table through the links. Where more than
one route reaches it, the query writes the path, such as
`Sales.StoreKey -> Stores.StoreKey -> Stores.Region`. A window over a table
with several dates names one with `ON`.
[Writing a query across tables](../reference/queries.md) gives these rules,
and how to predict for each value of a column.

## Tables that stay in the warehouse

Tables too large to read into memory stay where they are.
Describe them with `Schema.from_source`, and `materialize()` samples them there with SQL: only the rows a prediction needs leave the warehouse.

```python
from databricks.sdk import WorkspaceClient
from sdm_client import DatabricksSource, PredictiveQuery, Schema
from sdm_connectors.databricks import warehouse

# In a Databricks notebook this is the notebook's own identity. Elsewhere it is
# whatever the Databricks SDK finds: a profile in ~/.databrickscfg, chosen with
# WorkspaceClient(profile=...), or DATABRICKS_HOST and a credential in the
# environment.
workspace = WorkspaceClient()
connection = warehouse(warehouse_id, workspace=workspace)
source = DatabricksSource(connection, catalog='main', schema='sales')
schema = Schema.from_source(
    source,
    {'users': 'crm_users', 'orders': 'shop_orders'},
    time_columns={'orders': 'ordered_at'},
)
request = PredictiveQuery(
    'PREDICT COUNT(orders.*, 0, 30, days) FOR EACH users.user_id', schema
).materialize(indices=[7, 12, 3])
```

`warehouse()` looks the SQL warehouse up by its id and returns the `databricks.sql` driver's own connection, authenticated as `workspace`.
It reads no credential from the environment itself, so how `workspace` authenticates is the one place to look.
The connection is yours: the source never closes it, so close it once you are done sampling.
`warehouse()` comes with the `databricks` extra.
In a Databricks notebook, `DatabricksSource(spark, catalog=..., schema=...)` samples through the notebook's own session instead of a SQL warehouse (Databricks Runtime 17.3 LTS or serverless environment 4 and later).
`SnowflakeSource`, `PostgresSource`, `DuckDBSource` and `SQLiteSource` work the same way, each taking its driver's own connection and naming its own namespace.
For Lakebase, `lakebase(endpoint, database='databricks_postgres', workspace=workspace)`, from the same module, opens a `psycopg` connection for `PostgresSource` as `workspace` too; it comes with the `lakebase` extra.
Leave `tables` out to take every table the source holds.
Each is described from the catalog, which on a warehouse costs seconds per table, so on a large schema name the ones you need.
Each key is then checked against every row, in one statement that scans each table once, because Databricks and Snowflake do not enforce a declared key.
A key that repeats a value in more than 1% of rows is refused, as `Schema.from_data` refuses one; `check_keys=False` skips the scan and the check.
Below that, the schema warns (`KEY_REPEATS`), and each run keeps the first row the source returns for a repeated key, for the whole run.
The run reports the rows it left out, and a prediction for such a key answers from the kept row.
A longer path that passes through such a table keeps each key's first row too, and the run says how many rows it dropped, as `[customers: 1 of 201 rows dropped (1 with a repeated primary key)]`.
On a database such a path is read a table at a time, not in one statement.

With `check_keys=False` you vouch for the keys.
A key that repeats then gives wrong labels, with no warning.
If order 5 is held by two rows, of amounts 1.0 and 100.0, customer 5's 30-day total over orders 5, 15 and 25 is 103.0, where checked keys keep the first row and give 3.0.
A longer path through a table whose key repeats is refused instead, naming the key.

A link points at a table's primary key, or at a column declared unique.
When sales name products by a code rather than by the key, declare the code
unique and link to it:

```python
from sdm_client import Relationship

schema = Schema.from_source(
    source,
    {'Products': 'products', 'Sales': 'sales'},
    primary_keys={'Products': 'ProductKey', 'Sales': 'SaleKey'},
    unique_columns={'Products': ['ProductCode']},
    relationships=[Relationship('Sales', 'ProductCode', 'Products', 'ProductCode')],
)
```

A link to any other column is refused when the schema is built, and the
message names the column to declare. A value repeated in a unique column
stops the run when a query uses that column. A sale whose code is missing, or
matches no product, counts for no product: the run goes on and reports these
sales under `UNLINKED_ROWS`. `schema.with_unique_columns('Products',
['ProductCode'])` declares the column on an existing schema. Java provides
`FromSourceOptions.builder().uniqueColumns("Products", "ProductCode")` and
`schema.withUniqueColumns("Products", "ProductCode")`.
A schema's tables all come from one source.
A semantic model, such as a Databricks metric view or a Snowflake semantic view, is a source of its own, and brings its tables, keys and relationships: `Schema.from_source(source.semantic_model('sales_metrics'))`.
Its expressions run as SQL under your credentials, so a column calling anything but a standard built-in SQL function is left out with a message; `semantic_model(name, trust_expressions=True)` keeps it when you trust whoever wrote the model.
A metric view's `filter` limits every read of its source table; one on a joined table is refused, since only a regular view with that `WHERE` clause can hold it.
Its measures stay in the query, but the columns a measure over one table aggregates join the schema.
`schema.conversion_notes` holds one note per simple measure naming the aggregation that matches it, such as `SUM(order_lines.LineTotal, 0, 30, days)` for `revenue`; the notes are for reading, and their wording is not part of the contract.

### How the two guess

`Schema.from_data` and `Schema.from_source` guess keys, links and types by different rules, so the same tables can come out differently.
Take `customers(cid, age)` and `orders(order_id, cid, status, promotion_id)`, where `status` holds five codes and no table is keyed by `promotion_id`.
In memory and on DuckDB they come out as:

| | `Schema.from_data` | `Schema.from_source` |
|---|---|---|
| Key of `customers` | `cid` | none |
| Link from `orders.cid` | to `customers.cid` | none |
| Type of `orders.status` | numerical | categorical |
| Type of `orders.promotion_id` | numerical | ID |

Declare the keys, links and types that matter, and both agree:

```python
import duckdb
import pandas as pd
from sdm_client import DuckDBSource, Relationship, Schema

frames = {
    'customers': pd.DataFrame({'cid': range(1, 41), 'age': [20 + i % 30 for i in range(40)]}),
    'orders': pd.DataFrame(
        {
            'order_id': range(1, 201),
            'cid': [1 + i % 40 for i in range(200)],
            'status': [1 + i % 5 for i in range(200)],
            'promotion_id': [100 + i % 7 for i in range(200)],
        }
    ),
}
connection = duckdb.connect()
for name, frame in frames.items():
    connection.execute(f'CREATE TABLE {name} AS SELECT * FROM frame')

declared = {
    'primary_keys': {'customers': 'cid', 'orders': 'order_id'},
    'relationships': [Relationship('orders', 'cid', 'customers', 'cid')],
}
for schema in (
    Schema.from_data(frames, **declared),
    Schema.from_source(DuckDBSource(connection), **declared),
):
    schema['orders']['status'].stype = 'categorical'
    schema['orders']['promotion_id'].stype = 'ID'
```

## Asking the same context several questions

Use `fit` to upload a context once and score against it repeatedly.

```python
with client.fit(
    request, model=KumoRelational(), holdout=every_key_you_will_score
) as fitted:
    first = fitted.predict(request)
    second = fitted.predict(other_request)
```

**Name every row the session will score in `holdout`.** The context is
chosen once, when you call `fit`, and it excludes only the rows `request`
itself names. Any row a later call scores that was not held back is sitting
in that context with its answer attached, and the answer comes back
flattered. Unlike the one-shot route, nothing can be done about it
afterwards, because the context cannot be changed once pinned.

For a grouped or composite entity, use the same IDs you give to
`materialize`. A tuple such as `('West', '007')` holds out that combination
at every training date. Pass a timezone-aware timestamp to identify an
instant during a repeated hour.

Use exact strings for text IDs in both `holdout` and scoring calls. Mixing
numeric types or decimal scales can change how an ID is written when calls
are split into batches. Relational `fit` rejects a holdout if the IDs
resolve differently when interpreted individually and as one batch.

Tabular sessions store timestamps to the microsecond and fractional
decimal IDs as double-precision numbers. Holding out an ID excludes all
rows with that encoded key.

For `materialize(predict=...)`, keep the ID type consistent across tables.
When a decimal column and a floating-point column are both sent as numbers,
the SDK excludes every ID that matches at double precision. This can leave
no training rows. A mixed batch or a large unsigned integer can make an ID
column travel as text. For text IDs, preserve the exact spelling, including
leading zeros and decimal places. The strings `"5"` and `"5.00"` identify
different rows. Explicit `indices` and `context_indices` select the original
IDs. Use distinct text IDs when finer precision matters.

## A model served on Databricks

A model deployed to Databricks Model Serving is reached by the endpoint's name.
In a notebook the call authenticates as the notebook, so there is no URL or key
to supply.

```python
from sdm_client import KumoRelational, SDMClient

with SDMClient.for_databricks_serving('kumo-relational') as client:
    result = client.predict(request, model=KumoRelational())
```

This needs `pip install 'structured-data-models-client[databricks-serving]'`. A serving endpoint
answers one request at a time, so `fit()` is refused there; `predict()` sends
the context with every call.

A `kumo-tabular` endpoint is reached the same way, with `model=KumoTabular()`.
The Databricks notebooks
[`kumo_relational_quickstart`](https://github.com/NVIDIA/structured-data-models-client/blob/main/examples/databricks/kumo_relational_quickstart.ipynb) and
[`kumo_tabular_quickstart`](https://github.com/NVIDIA/structured-data-models-client/blob/main/examples/databricks/kumo_tabular_quickstart.ipynb)
deploy each model to a serving endpoint and ask it questions about the
AdventureWorks sample data.

The relational notebook installs
`structured-data-models-client[relational,databricks,databricks-serving]`;
the tabular notebook installs
`structured-data-models-client[databricks,databricks-serving]`.

## Snowflake notebooks

The Snowflake quickstarts run on Container Runtime with an active Snowpark
session and a deployed NIM endpoint:

- [Kumo Relational](../../examples/snowflake/kumo_relational_quickstart.ipynb)
  samples uploaded AdventureWorks tables in place through `SnowflakeSource`.
- [Kumo Tabular](../../examples/snowflake/kumo_tabular_quickstart.ipynb)
  reads `Cleaned_data.csv` from a Snowflake stage and predicts through direct
  requests and PQL.

Download and upload the sample data yourself, following the notebook's source
links and schema instructions. Configure external access for package
installation and any NIM endpoint outside Snowflake.

## A model in this process

The model can also run in your own Python process, with no NIM at all. The
calls are the same; only how the client is opened differs:

```python
from sdm_client import KumoRelational, SDMClient

with SDMClient.in_process() as client:
    result = client.predict(request, model=KumoRelational())
```

Each model is loaded from its published weights on Hugging Face the first time
it is asked for, on a GPU when there is one. A model you already loaded with
structured-data-models is used as it is:

```python
import sdm

relational = sdm.models.KumoRelational(device='cuda')
with SDMClient.in_process(relational) as client:
    result = client.predict(request, model=KumoRelational())
```

It answers as the NIM does. The request is prepared exactly as it is for a NIM,
and the model is run on it directly, with no HTTP in between. The context is
fitted with the NIM's seed and settings, and `fit()` holds its session in
memory. On a GPU it computes as the NIM does, and with the published weights on
the same GPU it gives the NIM's answers exactly.

A request the model cannot answer is refused with a `StructuredDataError` whose
`code` says why, from the codes a NIM uses, such as `UNSUPPORTED_OUTPUT`. It is
not a `NimRequestError` and has no HTTP status, since nothing was sent. Inside
a session the code is the reason's own, where a NIM files the refusal under
`SESSION_CREATE_VALIDATION_FAILED` or `SESSION_PREDICT_SCHEMA_MISMATCH`. A
request is checked for what the model needs to read it, not against every rule
of the request contract: a name longer than the contract's 1,024 characters, or
a key the contract does not name in a request built by hand and passed to
`Request.materialized`, is answered here where a NIM refuses it with
`VALIDATION_FAILED`.

Two things differ by design. On a CPU it computes at full precision and draws
its random numbers there, so its answers can differ from a GPU-hosted NIM's by
more than rounding: in one comparison a class probability moved by 0.16. And
the limits a deployment sets to protect a shared server are not applied, since
none is shared here; see [limits](../reference/limits.md). That includes a
session's expiry: what `fit()` returns holds its fitted context, in GPU memory
when the model is on a GPU, until it or the client is closed, so open it in a
`with` block, as above, or call its `close()`.

This needs `pip install 'structured-data-models-client[in-process]'`, which
brings PyTorch, on Python 3.11 or later. It covers both `KumoTabular` and
`KumoRelational`.

## Which rows get scored

A relational query can name the rows to score. For example,
`FOR customers.id IN (1, 2)` scores customers 1 and 2 when you omit
`indices`. With `indices=[2, 3]`, only customer 2 is scored.
Use `FOR EACH` with explicit indices to choose the rows at call time.

| You want to score | Schema | Use |
|---|---|---|
| existing rows | single table | `materialize(indices=[...])` |
| [new rows supplied separately](#check-accuracy-and-classify-new-flowers) | one in-memory table | `Request(context=…, predict=…)` or `materialize(predict=…)` |
| existing entities | multiple related tables | `materialize(indices=[...])` |

There is no all-rows default, because it would silently score a whole table.

For multiple tables, `materialize()` also gathers records related to each
entity.

## Which model it is gathered for

The two models read a request differently, so it is gathered for one of them.
By default, the schema's shape decides. One table with no relationships uses
`kumo-tabular`. A second table or a self-referencing table uses
`kumo-relational`.

Name a model when that default is not what you want. A single table is a graph
of one node, and the relational model answers it:

```python
request = query.materialize(indices=[7, 12, 3], model='kumo-relational')
client.predict(request, model='kumo-relational')
```

Gather and send for the same model. A request built for one is refused by the
other, before anything is sent.

## Ranking and forecasting

The endpoint serves classification and regression. A ranking and a multi-step
forecast are neither, so the client asks each as the questions it does serve
and puts the answers back together.

A ranking asks once per candidate: *will this entity reach this one?* It orders
the candidates by answer confidence. You must name the set because no ranking
task chooses it:

```python
request = PredictiveQuery(
    'PREDICT LIST_DISTINCT(orders.item_id, 0, 30, days) RANK TOP 3 '
    'FOR EACH users.user_id',
    schema,
).materialize(indices=[1, 2, 3], candidates=items['item_id'])

result = client.predict(request, model=KumoRelational())
result.to_pandas()   # row_index, id, prediction, rankings
```

`prediction` holds the top candidates in order, and `rankings` pairs each with
its score. Ask for one of them by name to get only that one. The ranked column
has to be a relationship into the table whose rows you want ordered; ranking an
ordinary column is refused, because which labels a column takes is a different
question.

A candidate that no entity in its sampled context reached in the window cannot
be scored, so it is left out of every row and named on
`result.unscored_candidates`, and a row can hold fewer than `k`.
[Prediction output](../reference/prediction-output.md) says why, and how a
table of (entity, candidate) pairs scores every candidate.

A forecast is asked once per step, each over the window moved along by its own
span. Every entity comes back once per step, and `forecast_step` numbers them
from one:

```python
request = PredictiveQuery(
    'PREDICT COUNT(orders.*, 0, 30, days) FORECAST 4 TIMEFRAMES '
    'FOR EACH users.user_id',
    schema,
).materialize(indices=[1, 2, 3])
```

Both use several calls. A ranking over fifty candidates uses fifty calls.
`request.context_rows` and `request.predict_rows` count the rows actually
sent. Neither can be pinned with `fit()` because each part needs the context
that supplies its own labels, while a session pins one context.


### Predict for a composite primary key

A budget table is keyed by store and month together. Declare such a key as a
tuple. A list is refused, because a list names separate things. `None` in
place of a key says the table has none. A link to the key pairs each column
with the column it names:

```python
schema = Schema.from_data(
    {'Stores': stores, 'Budget': budget, 'Sales': sales},
    primary_keys={'Stores': 'StoreKey', 'Budget': ('StoreKey', 'Month'), 'Sales': 'SaleKey'},
    relationships=[
        Relationship('Budget', 'StoreKey', 'Stores', 'StoreKey'),
        Relationship('Sales', {'StoreKey': 'StoreKey', 'Month': 'Month'}, 'Budget'),
    ],
)
```

A link of several columns is never inferred from names, so give it. In Java,
write it as `Relationship.of("Sales", Map.of("StoreKey", "StoreKey", "Month",
"Month"), "Budget")`.

To predict for each budget row, name both columns in their declared order.
The query defaults to Kumo Relational. Supply one tuple per prediction in Python or
one ordered list per prediction in Java, such as `List.of(List.of("S1", 3))`.
Each prediction returns the store and month in the same order and types.

```python
request = PredictiveQuery(
    'PREDICT Budget.Target FOR EACH Budget.(StoreKey, Month)', schema
).materialize(indices=[('S1', 3), ('S1', 4)])
```

## Checking a model on the past

`accuracy_report` holds back rows of the query's past whose answer is known.
It predicts them with their answers hidden, and compares. Here it checks the
order count of [Several related tables](#several-related-tables):

```python
with SDMClient(url='http://localhost:8001') as client:
    report = query.accuracy_report(client, model=KumoRelational(), held_back=10)
print(report.metric, report.score, report.held_back, report.anchor_time)
print(report.rows.head(3))  # id, actual, predicted
```

A yes-or-no or class prediction scores the share predicted right. A number
scores the mean absolute error. For a time window, pass [`data_coverage`](../reference/date-rules.md)
to score the latest complete period or check a specific `anchor_time`.
Without confirmed coverage, the report warns that answers may be incomplete.

`random_seed`, 42 by default, draws the rows, and `held_back` is 100 by default. The report
calls the model once per 10,000 held-back rows, and counts the calls in
`report.model_calls`. A forecast and a ranking are refused before any read.
In Java, call `query.accuracyReport(client, schema,
AccuracyOptions.builder(SdmClient.KUMO_RELATIONAL).heldBack(10).build())`.
