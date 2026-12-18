// SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
// All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! A query as a host asks it: its PQL text, the `via` given with it, the
//! link columns its paths must use (`path-choice.md`), and the `window_on`
//! given with it, the table whose time its target's windows count by
//! (`window-clock.md`). The PQL text is never changed to carry either, so
//! it stays the language Kumo reads.
//!
//! On the wire a question with neither is the text alone, a JSON string,
//! as every query was before (contract 89); one with either is an object,
//! `{"text": ..., "via": [...], "window_on": ...}`. Either reads back as the
//! same question.

use schemars::JsonSchema;
use serde::{Deserialize, Deserializer, Serialize, Serializer};

/// A query's text and the link columns its paths must use, each
/// `table.column`, in order; none, and the rules choose every path.
#[derive(Debug, Clone, PartialEq, Eq, Default)]
pub struct Question {
    pub text: String,
    pub via: Vec<String>,
    /// The table whose time the target's windows count by, where the
    /// query's path holds several; none, and the one there is.
    pub window_on: Option<String>,
}

impl Question {
    /// The query `text`, with no `via`.
    pub fn text(text: impl Into<String>) -> Question {
        Question {
            text: text.into(),
            via: Vec::new(),
            window_on: None,
        }
    }
}

impl From<String> for Question {
    fn from(text: String) -> Question {
        Question::text(text)
    }
}

impl From<&String> for Question {
    fn from(text: &String) -> Question {
        Question::text(text.as_str())
    }
}

impl From<&Question> for Question {
    fn from(question: &Question) -> Question {
        question.clone()
    }
}

impl From<&str> for Question {
    fn from(text: &str) -> Question {
        Question::text(text)
    }
}

/// How a [`Question`] is written: its text alone, or its text and `via`.
#[derive(Serialize, Deserialize, JsonSchema)]
#[serde(untagged)]
#[schemars(rename = "Question")]
enum Written {
    Text(String),
    Asked {
        text: String,
        #[serde(default, skip_serializing_if = "Vec::is_empty")]
        via: Vec<String>,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        window_on: Option<String>,
    },
}

impl Serialize for Question {
    fn serialize<S: Serializer>(&self, serializer: S) -> Result<S::Ok, S::Error> {
        if self.via.is_empty() && self.window_on.is_none() {
            serializer.serialize_str(&self.text)
        } else {
            Written::Asked {
                text: self.text.clone(),
                via: self.via.clone(),
                window_on: self.window_on.clone(),
            }
            .serialize(serializer)
        }
    }
}

impl<'de> Deserialize<'de> for Question {
    fn deserialize<D: Deserializer<'de>>(deserializer: D) -> Result<Question, D::Error> {
        Ok(match Written::deserialize(deserializer)? {
            Written::Text(text) => Question::text(text),
            Written::Asked {
                text,
                via,
                window_on,
            } => Question {
                text,
                via,
                window_on,
            },
        })
    }
}

impl JsonSchema for Question {
    fn schema_name() -> std::borrow::Cow<'static, str> {
        Written::schema_name()
    }

    fn json_schema(generator: &mut schemars::SchemaGenerator) -> schemars::Schema {
        Written::json_schema(generator)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_question_with_no_via_is_its_text() {
        let question = Question::text("PREDICT x");
        let wire = serde_json::to_string(&question).unwrap();
        assert_eq!(wire, "\"PREDICT x\"");
        assert_eq!(serde_json::from_str::<Question>(&wire).unwrap(), question);
    }

    #[test]
    fn a_question_with_via_reads_back_as_it_was() {
        let question = Question {
            text: "PREDICT x".into(),
            via: vec!["orders.store_id".into()],
            window_on: None,
        };
        let wire = serde_json::to_string(&question).unwrap();
        assert_eq!(serde_json::from_str::<Question>(&wire).unwrap(), question);
    }

    #[test]
    fn a_question_with_window_on_reads_back_as_it_was() {
        let question = Question {
            text: "PREDICT x".into(),
            via: Vec::new(),
            window_on: Some("orders".into()),
        };
        let wire = serde_json::to_string(&question).unwrap();
        assert_eq!(wire, r#"{"text":"PREDICT x","window_on":"orders"}"#);
        assert_eq!(serde_json::from_str::<Question>(&wire).unwrap(), question);
    }
}
