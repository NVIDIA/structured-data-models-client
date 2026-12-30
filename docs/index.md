# structured-data-models-client

One Python client for NVIDIA's structured-data foundation models.

- **[Overview](about/overview.md):** what this is and when to use it
- **[Architecture](about/architecture.md):** how the packages fit together
- **[Prerequisites](get-started/prerequisites.md)** and
  **[Installation](get-started/installation.md)**
- **[Quickstart](get-started/quickstart.md):** a prediction in ten lines
- **[Writing a query across tables](reference/queries.md):** paths, `ON`,
  predicting for each group of one column, several columns or several
  tables, `MIN`, `MAX` and sums of keys, and nested aggregations
- [Turn a question into PQL](reference/text2pql.md) with a chat model
- **[Prediction output](reference/prediction-output.md):** returned data and
  joins
- **[Stability](reference/stability.md):** public APIs, versioning and
  deprecation
- **[Limits](reference/limits.md):** endpoint and client limits
- **[Your own source](reference/data-providers.md):** reading data
  through your own code, in Python or Java

For maintainers: [change guide](development/change-guide.md), [engine boundaries and diagrams](development/engine-boundaries.md), and [validation evidence](development/validation.md).
Date handling is specified in [date and timestamp rules](reference/date-rules.md).
