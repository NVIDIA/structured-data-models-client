# What is public, and what changing it costs

This page defines the compatibility contract. Under Hyrum's law, enough users
will depend on every observable behaviour. A library that does not state its
promises has promised everything.

## What is public

For Python, public objects are those named by `__all__` in the packages below, together with their documented public constructors, methods and attributes:

```python
import sdm_client
sdm_client.__all__
```

Concretely, the public surface is:

| Package | Public |
|---|---|
| `sdm_client` | Everything in `sdm_client.__all__`: the client, `Schema`, `Request`, `PredictiveQuery`, the model handles, `PredictionResult`, `Source` and the built-in sources, the exception types and `SDMWarning` |
| `sdm_api` | Everything in `sdm_api.__all__`: the wire vocabulary |
| `sdm_connectors` | Everything in `sdm_connectors.__all__` |
| `sdm_client.provider` | Everything in `sdm_client.provider.__all__`: `Source`, and the types a caller's own source answers the core's data requests with, `Capabilities` and the request and filter types |
| `sdm_connectors.databricks` | Everything in `sdm_connectors.databricks.__all__`: `warehouse` and `lakebase` |

Not public, and free to change in any release:

- Any name beginning with `_`, at any depth, except the dunders a package
  exports: `__version__` is public where the table above lists the package.
- Any submodule the table above does not name and the top level does not
  re-export, including `sdm_client.core.transport`,
  `sdm_client.adapters`, `sdm_client.materializers` and `sdm_client.wire`.
  Their contents are implementation details, however stable they look.
- Internal Rust query/schema modules and their Python adapters.
  Write PQL with `sdm_client.PredictiveQuery`; parsing and validation use the shared Rust core.
- How a `FittedModel` is constructed. `SDMClient.fit()` returns one, and
  calling the class yourself raises `TypeError`.
- The exact text of an exception or warning message. Branch on the exception
  **type** and on `StructuredDataError.code`, never on the message. Codes are
  public; prose is not.
- The text of a conversion note in `Schema.conversion_notes`.
  The notes are for a person to read, and their wording and number may change.
- The order of rows in a `PredictionResult`. Join on the entity key when the
  model has one, otherwise on `row_index`. Row order is not a promise.

What *is* promised beyond the names: the exception hierarchy under
`StructuredDataError`, the `code` values it carries, the `SDMWarning` category,
and the columns `PredictionResult.to_pandas()` produces for a given set of
requested output fields.

`PROVIDER_ERROR` is the code of a failure in the data source a schema reads,
such as a warehouse query that errors; where the client saw the driver's
exception, `details['driver_class']` names its class. 1.0.0 reported these as
`INTERNAL_ERROR`.

A refusal can also say why, in one word, on `StructuredDataError.reason`
(Java `reason()`):

| Reason | Means |
|---|---|
| `unknown_value` | an ID or a value named in `indices` is not in the data |
| `too_many_combinations` | the request predicts for more groups than its limit |
| `not_enough_history` | the data holds no history for the time asked, such as an anchor before the data starts |
| `unsupported_theme` | the query is well formed, and the model does not serve that part of it |

Any other error has no reason: `None` in Python, empty in Java. `reason` is
not `details['reason']`, which some refusals carry for another purpose. The
refusals of `PredictiveQuery.labels()` carry it as well.

## Java and the shared Rust implementation

Java's public surface is the public classes in `com.nvidia.sdm`, including public nested builders and their public/protected members.
`com.nvidia.sdm.internal` is implementation detail.
Python and Java promise equivalent capabilities, with idiomatic data containers and naming rather than identical method signatures.
Python uses pandas/NumPy/Arrow inputs where supported; Java uses its documented Arrow and source APIs.
The compatibility ledger in `tests/compatibility/manifest.json` records explicit language applicability exceptions.

| Boundary | Responsibility |
|---|---|
| Python/Java APIs and connectors | User objects, conversion, credentials, database/HTTP I/O and presentation |
| PyO3/JNI and `sdm-host`/`sdm-contract` | Native object ownership, Arrow admission and typed host/core operations |
| `sdm-core` | Compose operations and request host I/O |
| Domain crates | Query/schema rules, sampling, SQL generation, model payloads and result interpretation |

The native message protocol is internal and versioned for matching bindings, not a separately supported user API.
The Rust crates are currently unpublished; a Rust `pub` declaration does not by itself promise an independently stable embedding API.
Keep shared computation and validation in Rust, and host-specific object handling and I/O in the language adapters.

API changes must update the ledger's symbol mappings and behavior tests.
Changes to coverage promises require a reason tied to the target branch merge base, including removals and narrowed language applicability.
A mapping names the tests responsible for a capability; passing local tests does not establish live endpoint coverage.
The maintained matrix must distinguish supported behavior, local checks and live evidence.

## What a version number means

[Semantic versioning](https://semver.org) applies to the public surface above
and all three distributions together. They share one version and are released
together, so `structured-data-models-client==1.2.0` always means `structured-data-models-api==1.2.0`.

| Bump | Means |
|---|---|
| **Major** | Something public was removed or changed shape. Read the changelog before upgrading. |
| **Minor** | Something was added. Existing code keeps working. A deprecation may begin here; nothing is removed. |
| **Patch** | A defect was fixed, with no intended change to the public surface. |

A fix that changes observable behaviour is a minor bump, even if the API shape
does not change. Examples include correcting a wrong answer or refusing a
request that was previously sent. The changelog identifies the change.

## When this starts

**The contract starts at the first published release.** These promises begin at
1.0.0; they do not apply to anything earlier.

The exported API snapshots and the compatibility ledger define the supported surface.
Internal adapters, model specifications and query implementation details are not public APIs unless explicitly exported and documented.
After 1.0.0, public removals follow the deprecation policy below.

## Deprecation

Nothing public is removed without a release that warns about it first.

1. In the release where it is deprecated, the name keeps working and raises
   `DeprecationWarning` on use, naming the replacement and the version it will
   be removed in.
2. It keeps working for **at least one minor release**, and removal only
   happens in a major one.
3. The changelog entry names the old thing, the new thing, and the upgrade.

```python
import warnings

warnings.simplefilter('always', DeprecationWarning)   # see them in a notebook
```

To fail your own build on them, so an upgrade cannot surprise you later:

```bash
python -W error::DeprecationWarning -m pytest
```

## How this is enforced

Tests enforce the contract. `tests/golden/public_api.json` records every
exported name and signature. `tests/test_release_contract.py` compares them on
every run. Changing the public surface requires recording a new snapshot in
the same commit, making the change visible in review. Canonical wire requests run through the current client and are checked against independent source-value, task and sampling assertions.
When the pinned model specification is available, the same current payloads also pass its request-schema checks.
There is no recorded wire-output snapshot to refresh.

A public name may not hand out a type that is not public. The same test file
reads every type a public signature, dataclass field, property or class
attribute names, and the value every public class attribute holds, and fails
when one is this project's and not exported. Types from the standard library
and third-party packages pass.

What a name declares is what is read. A value a call produces is not, and
cannot be: an unannotated property, or a field whose default factory returns
something its annotation does not name, is beyond anything read from source.
Those are caught in review rather than here.

The few internal types a public name still hands out are listed in that test,
each with the reason it stays.
