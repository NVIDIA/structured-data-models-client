# The Rust core

One Rust library that every host language shares.
A host (Python or Java) starts an operation, and the core answers with steps: run these SQL statements, send this request body to the model, or here is the result.
The host runs each step with its own database driver or HTTP client and hands back Arrow tables or response bytes.
The core opens no database connection and no network socket.
Time zones come from directories the host names, then from a bundled copy.

## Crates

The last column is what `scripts/rust_core/dependency_policy.py` allows, for any kind of dependency, test ones included; the diagram below shows what is used.

| Crate | Purpose | May depend on |
|---|---|---|
| `sdm-contract` | The versioned messages and types between the core and its hosts; no logic, no I/O | nothing |
| `sdm-pql` | The PQL lexer, parser and validators | nothing |
| `sdm-wire` | The model API's JSON: the payload and the response | `sdm-contract` |
| `sdm-schema` | Schema inference over Arrow, assembly and edits (the schema's types are `sdm-contract`'s) | `sdm-contract` |
| `sdm-data` | The engine-neutral data layer: request parts and time-series preparation | `sdm-contract` |
| `sdm-plan` | A checked query's plan: what its entity names, the tables of a column's values it is answered with, and the path of links each aggregation follows; reads no data and writes no SQL | `sdm-schema`, `sdm-contract` |
| `sdm-sql` | The SQL kit: each dialect's statements (DuckDB, SQLite, Postgres, Databricks, Snowflake), key-set binding, catalog reading, view-text answers | `sdm-contract` |
| `sdm-engine` | Time and zones, random streams, sampling rules, labels | `sdm-schema`, `sdm-contract` |
| `sdm-request` | The model request's payload and options, the ranking and the result layout | `sdm-engine`, `sdm-schema`, `sdm-wire`, `sdm-contract` |
| `sdm-core` | The run state machine and the operations: describe, edit, validate, materialize, predict | every crate above but `sdm-sql`, which only its tests take |
| `sdm-host` | The layer every binding shares: message codec, Arrow admission, run ownership, panic containment, zones | `sdm-core`, `sdm-data`, `sdm-sql`, `sdm-contract` |
| `sdm-py` (in `bindings/`) | The Python module `sdm_client._native` | exactly `sdm-host` and `sdm-contract` |
| `sdm-jni` (in `bindings/`) | The JNI bridge used by the Java client | exactly `sdm-host` and `sdm-contract` |
| `sdm-testkit` (dev only) | A pure-Rust test host and the `sdm-contract-run` program for the contract cases | `sdm-host`, `sdm-contract` |

The Java binding, `sdm-jni`, lives under `bindings/` with the same dependency rule as `sdm-py`.

## Dependency diagram

The normal (non-test) dependencies in use today.
Shipped `sdm-core` code sends every source typed requests and reaches a database's own reading only through the `DataLayer` trait in `sdm-contract`; `sdm-host` plugs `sdm-sql`'s in, and answers a built-in source's requests through its SQL kit.
`sdm-engine` depends on `sdm-schema` only to implement its `infer::TextTimes` trait, which is how inference reads text as times.
Test-only dependencies, not drawn: `sdm-core`'s tests use `sdm-sql`, and the tests of `sdm-host` and `sdm-testkit` use `test-ops` builds of `sdm-core` and `sdm-host`.
Each crate's own README repeats its part of this graph.

```mermaid
flowchart TD
    sdm_jni["sdm-jni"] --> sdm_host
    sdm_jni --> sdm_contract
    sdm_py["sdm-py"] --> sdm_host["sdm-host"]
    sdm_testkit["sdm-testkit (dev only)"] --> sdm_host
    sdm_host --> sdm_core["sdm-core"]
    sdm_host --> sdm_sql["sdm-sql"]
    sdm_core --> sdm_data["sdm-data"]
    sdm_core --> sdm_request["sdm-request"]
    sdm_core --> sdm_engine["sdm-engine"]
    sdm_core --> sdm_schema["sdm-schema"]
    sdm_core --> sdm_wire["sdm-wire"]
    sdm_core --> sdm_pql["sdm-pql"]
    sdm_core --> sdm_plan["sdm-plan"]
    sdm_plan --> sdm_contract
    sdm_request --> sdm_engine
    sdm_request --> sdm_wire
    sdm_engine --> sdm_schema
    sdm_schema --> sdm_contract["sdm-contract"]
    sdm_wire --> sdm_contract
    sdm_data --> sdm_contract
    sdm_sql --> sdm_contract
    sdm_engine --> sdm_contract
    sdm_request --> sdm_contract
    sdm_core --> sdm_contract
    sdm_host --> sdm_contract
    sdm_py --> sdm_contract
    sdm_testkit --> sdm_contract
```

The same graph in plain text (each crate also depends on `sdm-contract`, except `sdm-pql`):

```text
sdm-py ----------+
sdm-testkit -----+--> sdm-host --+--> sdm-core --+--> sdm-request --+--> sdm-wire
                                 |               |                  +--> sdm-engine --> sdm-schema
                                 |               +--> sdm-engine
                                 |               +--> sdm-schema
                                 |               +--> sdm-wire
                                 |               +--> sdm-pql
                                 |               +--> sdm-plan
                                 |               +--> sdm-data
                                 +--> sdm-sql

sdm-contract: the leaf every crate but sdm-pql shares
sdm-pql: depends on no crate of ours
```

## Rules the boundaries enforce

- Only `sdm-sql` writes SQL or knows a dialect; `sdm-data`, `sdm-schema`, `sdm-engine`, `sdm-request` and `sdm-core` hold neither.
- The Python providers in `sdm_client/_rust/providers/` write no SQL either; they run what `sdm-sql` rendered.
- `sdm-pql` depends on no crate of ours, and only `sdm-core` depends on it, through `sdm-core/src/pql.rs` (and the test-only `test_ops.rs`).
- `sdm-contract` depends on no crate of ours and does no I/O; a change of its message shapes bumps the contract version, and `sdm-contract/schema/contract.lock` holds the shapes.
- No shipped crate links a database driver, and only a binding links a language runtime, its own (`pyo3` for `sdm-py`).
- A binding depends on exactly `sdm-host` and `sdm-contract`, never on `sdm-core` directly.
- No shipped crate depends on `sdm-testkit`.
- Unsafe code is forbidden in every shipped library crate (all of `crates/` but `sdm-testkit`), and denied in `sdm-py` and `sdm-testkit`.
- Copying a Python library's incidental behavior (a codec, a repr) is confined to three `sdm-pql` modules, named in `scripts/rust_core/emulation-allowlist.txt`: Python's integer digit limit, its float text, and its string escapes.
  Porting an algorithm the Python code defines (random streams, seed hashes, date offsets) is allowed in the crate that owns it.

`scripts/rust_core/dependency_policy.py` checks the crate graph and `scripts/rust_core/architecture_policy.py` checks the SQL, dialect and Python-behavior rules.

## Building and testing

The workspace is this folder: `cargo test --workspace` runs the Rust tests.
The `test-ops` feature adds operations that only tests reach; shipped builds leave it off.
The Python wheel is built from `bindings/sdm-py` with maturin; [`CONTRIBUTING.md`](../CONTRIBUTING.md) has the commands.

See [engine boundaries and diagrams](../docs/development/engine-boundaries.md) for an illustrated host/core flow and capability rules.
