// SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
// All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Arrow-native Tabular calls. Data-sized metadata is always an attachment.

use crate::{
    data::AttachmentId,
    ops::{HeldSchema, ModelEndpoint},
    session::{SessionKeys, TabularSessionState},
};
use schemars::JsonSchema;
use serde::{Deserialize, Serialize};

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(tag = "action", rename_all = "snake_case", deny_unknown_fields)]
pub enum ArrowTabular {
    Describe {
        input: AttachmentId,
        table: AttachmentId,
    },
    Prepare {
        input: AttachmentId,
        context: AttachmentId,
        predict: AttachmentId,
    },
    Predict {
        input: AttachmentId,
        context: AttachmentId,
        predict: AttachmentId,
    },
    Materialize {
        input: AttachmentId,
        table: AttachmentId,
    },
    MaterializePredict {
        input: AttachmentId,
        table: AttachmentId,
        predict: AttachmentId,
    },
    Fit {
        input: AttachmentId,
        context: AttachmentId,
        predict: AttachmentId,
    },
    Score {
        input: AttachmentId,
        predict: AttachmentId,
    },
    Close {
        input: AttachmentId,
    },
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct ArrowDescription {
    pub entity_table: String,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct ArrowRequest {
    pub target: String,
    pub task: String,
    pub entity_table: String,
    pub schema: Option<HeldSchema>,
    pub query: Option<String>,
    pub context_identity: Option<String>,
    #[serde(default)]
    pub inference: crate::direct::DirectInference,
    #[serde(default)]
    pub task_options: crate::direct::DirectInference,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct ArrowPrediction {
    pub request: ArrowRequest,
    pub model: String,
    pub outputs: Option<Vec<String>>,
    pub request_id: String,
    pub endpoint: Option<ModelEndpoint>,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct ArrowFit {
    pub prediction: ArrowPrediction,
    pub holdout: SessionKeys,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct ArrowSession {
    pub state: TabularSessionState,
    pub keys: SessionKeys,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct ArrowScore {
    pub session: ArrowSession,
    pub request: ArrowRequest,
    pub request_id: String,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct ArrowMaterialize {
    pub schema: HeldSchema,
    pub query: crate::question::Question,
    pub indices: Vec<crate::session::SessionKeyPart>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub context_indices: Option<Vec<crate::session::SessionKeyPart>>,
    pub num_context_samples: Option<usize>,
    #[serde(default)]
    pub task: Option<String>,
}

#[cfg(test)]
mod tests {
    use super::ArrowMaterialize;
    use serde_json::json;

    #[test]
    fn arrow_materialization_retains_query_selectors_and_accepts_plain_text() {
        for query in [
            json!("PREDICT data.y FOR EACH data.id"),
            json!({"text": "PREDICT data.y FOR EACH data.id", "via": ["data.id"]}),
            json!({"text": "PREDICT data.y FOR EACH data.id", "window_on": "typo"}),
        ] {
            let input = json!({
                "schema": {"tables": [], "links": []},
                "query": query,
                "indices": [],
                "num_context_samples": null,
            });
            let read: ArrowMaterialize = serde_json::from_value(input).unwrap();
            assert_eq!(serde_json::to_value(read).unwrap()["query"], query);
        }
    }
}
