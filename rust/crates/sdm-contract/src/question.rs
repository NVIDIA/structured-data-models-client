// SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
// All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! A query as a host asks it: its PQL text.
//!
//! On the wire a question is the text alone, a JSON string, or an object
//! holding only it, `{"text": ...}`. Either reads back as the same
//! question.

use schemars::JsonSchema;
use serde::{Deserialize, Deserializer, Serialize, Serializer};

/// A query's text.
#[derive(Debug, Clone, PartialEq, Eq, Default)]
pub struct Question {
    pub text: String,
}

impl Question {
    /// The query `text`.
    pub fn text(text: impl Into<String>) -> Question {
        Question { text: text.into() }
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

/// How a [`Question`] is written: its text alone, or an object holding
/// only its text.
#[derive(Deserialize, JsonSchema)]
#[serde(untagged, deny_unknown_fields)]
#[schemars(rename = "Question")]
enum Written {
    Text(String),
    Asked { text: String },
}

impl Serialize for Question {
    fn serialize<S: Serializer>(&self, serializer: S) -> Result<S::Ok, S::Error> {
        serializer.serialize_str(&self.text)
    }
}

impl<'de> Deserialize<'de> for Question {
    fn deserialize<D: Deserializer<'de>>(deserializer: D) -> Result<Question, D::Error> {
        Ok(match Written::deserialize(deserializer)? {
            Written::Text(text) | Written::Asked { text } => Question::text(text),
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
    fn a_question_is_written_as_its_text() {
        let question = Question::text("PREDICT x");
        let wire = serde_json::to_string(&question).unwrap();
        assert_eq!(wire, "\"PREDICT x\"");
        assert_eq!(serde_json::from_str::<Question>(&wire).unwrap(), question);
    }

    /// A question that still gives `window_on`, now removed, is refused as
    /// any other field is; the object holding only its text is read.
    ///
    /// Assumptions:
    /// - `ON` in the query text names a window's date in its place.
    #[test]
    fn a_question_with_window_on_is_refused() {
        let wire = r#"{"text":"PREDICT x","window_on":"orders"}"#;
        assert!(serde_json::from_str::<Question>(wire).is_err());
        let text = r#"{"text":"PREDICT x"}"#;
        assert_eq!(
            serde_json::from_str::<Question>(text).unwrap(),
            Question::text("PREDICT x")
        );
    }

    /// A question written as an object with a field other than `text`,
    /// such as a `via`, is refused, not read without it.
    ///
    /// Assumptions:
    /// - The object is otherwise a valid question.
    #[test]
    fn a_question_with_another_field_is_refused() {
        for wire in [
            r#"{"text":"PREDICT x","via":["orders.store_id"]}"#,
            r#"{"text":"PREDICT x","window_on":"orders","via":["orders.store_id"]}"#,
        ] {
            assert!(serde_json::from_str::<Question>(wire).is_err(), "{wire}");
        }
    }
}
