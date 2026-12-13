# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0

r"""One Python client for NVIDIA's structured-data foundation models.

Structured-data foundation models predict in context: you give the model
labelled rows and the rows you want scored, and it answers in one pass. There
is no training loop and no per-dataset artifact.

>>> from sdm_client import Request, SDMClient, KumoTabular
>>> request = Request(context=labelled, predict=to_score,
...                   target='churn', task='classification')
>>> with SDMClient(url='http://localhost:8000') as client:
...     print(client.predict(request, model=KumoTabular()).to_pandas())

The model is an argument, not a method name. A request is gathered for one
model and answered by that one: `materialize(model=...)` says which, and
defaults to what the schema's shape implies.
"""

from sdm_client._version import __version__
from sdm_client.accuracy import AccuracyReport
from sdm_client.base import ModelCapabilities
from sdm_client.client import FittedModel, SDMClient
from sdm_client.context_report import (
    ContextDraw,
    ContextReport,
    PredictionWindow,
)
from sdm_client.core.warnings import SDMWarning
from sdm_client.errors import (
    MissingExtraError,
    NimRequestError,
    StructuredDataError,
    UnknownModelError,
    UnsupportedRequestError,
)
from sdm_client.explanations import (
    ColumnExplanations,
    Explanations,
    GradientExplanations,
)
from sdm_client.inference import InferenceConfig
from sdm_client.models import KumoRelational, KumoTabular, Model
from sdm_client.numeric_conversion import NumericConversion
from sdm_client.provider import Source
from sdm_client.query import PredictiveQuery
from sdm_client.relational_task import RelationalTask
from sdm_client.reports import (
    ColumnMetadata,
    ExplanationView,
    FeatureImportance,
    FeatureImportanceRow,
    LinkMetadata,
    LinkReport,
    MetadataReport,
    TableMetadata,
)
from sdm_client.request import Request, Split, Target, Task
from sdm_client.result import PredictionResult
from sdm_client.sanitization import (
    SanitizationReport,
    TableSanitizationReport,
    replace_infinities,
)
from sdm_client.schema import (
    Column,
    Relationship,
    RelationshipOrigin,
    Schema,
    SourceTable,
    Table,
)
from sdm_client.sources import (
    DatabricksSource,
    DuckDBSource,
    PostgresSource,
    SnowflakeSource,
    SQLiteSource,
)
from sdm_client.static_range import StaticRangeTarget
from sdm_client.summaries import ExplanationSummarizer
from sdm_client.validation import (
    QueryColumn,
    QueryEntity,
    QueryExpression,
    QueryValidationResult,
    QueryWindow,
)
from sdm_client.text2pql import Text2PQLResult

__all__ = [
    'AccuracyReport',
    'InferenceConfig',
    'ExplanationSummarizer',
    'Text2PQLResult',
    'RelationalTask',
    'StaticRangeTarget',
    'ForecastInput',
    'build_timeseries',
    'ColumnMetadata',
    'TableMetadata',
    'MetadataReport',
    'LinkMetadata',
    'LinkReport',
    'ExplanationView',
    'FeatureImportance',
    'FeatureImportanceRow',
    'SDMWarning',
    'Column',
    'FittedModel',
    'KumoRelational',
    'KumoTabular',
    'MissingExtraError',
    'Model',
    'ModelCapabilities',
    'NimRequestError',
    'PredictionResult',
    'PredictionWindow',
    'GradientExplanations',
    'ColumnExplanations',
    'Explanations',
    'PredictiveQuery',
    'QueryColumn',
    'QueryEntity',
    'QueryExpression',
    'QueryValidationResult',
    'QueryWindow',
    'Relationship',
    'RelationshipOrigin',
    'Request',
    'Schema',
    'ContextDraw',
    'ContextReport',
    'NumericConversion',
    'replace_infinities',
    'SanitizationReport',
    'TableSanitizationReport',
    'Split',
    'SDMClient',
    'Source',
    'SourceTable',
    'DatabricksSource',
    'DuckDBSource',
    'PostgresSource',
    'SQLiteSource',
    'SnowflakeSource',
    'StructuredDataError',
    'Table',
    'Target',
    'Task',
    'UnknownModelError',
    'UnsupportedRequestError',
    '__version__',
]

from sdm_client.timeseries import ForecastInput, build_timeseries
