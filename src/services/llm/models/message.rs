use serde::{de::DeserializeOwned, de::Error as _, Deserialize, Deserializer, Serialize};
use serde_json::Value;
use uuid::Uuid;

use crate::{Role, ToolCall};

#[derive(Serialize, Deserialize, Debug, Clone)]
#[serde(bound(
    serialize = "T: Serialize",
    deserialize = "T: serde::de::DeserializeOwned"
))]
pub struct Message<T = String> {
    #[serde(default = "new_uuid", skip_serializing)]
    pub id: String,
    pub role: Role,
    #[serde(
        default,
        skip_serializing_if = "Option::is_none",
        deserialize_with = "deserialize_content"
    )]
    pub content: Option<T>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub thinking: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub images: Option<Vec<String>>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub tool_calls: Option<Vec<ToolCall>>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub tool_call_id: Option<String>,
}

/// Provider APIs encode assistant content as a string, including when that
/// string itself contains structured JSON. Decode both representations through
/// serde so `Message<T>` owns the output type.
fn deserialize_content<'de, D, T>(deserializer: D) -> Result<Option<T>, D::Error>
where
    D: Deserializer<'de>,
    T: serde::de::DeserializeOwned,
{
    let content = Option::<Value>::deserialize(deserializer)?;
    let Some(content) = content else {
        return Ok(None);
    };

    let decoded = match content {
        Value::String(content) => serde_json::from_value(Value::String(content.clone()))
            .or_else(|_| serde_json::from_str(&content)),
        content => serde_json::from_value(content),
    };

    decoded.map(Some).map_err(D::Error::custom)
}

impl Message {
    fn new(role: Role, content: String, tool_call_id: Option<String>) -> Self {
        Self {
            id: new_uuid(),
            role,
            content: Some(content),
            thinking: None,
            images: None,
            tool_calls: None,
            tool_call_id,
        }
    }

    pub fn system<T: Into<String>>(content: T) -> Self {
        Self::new(Role::System, content.into(), None)
    }
    pub fn developer<T: Into<String>>(content: T) -> Self {
        Self::new(Role::Developer, content.into(), None)
    }
    pub fn user<T: Into<String>>(content: T) -> Self {
        Self::new(Role::User, content.into(), None)
    }
    pub fn assistant<T: Into<String>>(content: T) -> Self {
        Self::new(Role::Assistant, content.into(), None)
    }
    pub fn tool<T, S>(content: T, tool_call_id: S) -> Self
    where
        T: Into<String>,
        S: Into<String>,
    {
        Self::new(Role::Tool, content.into(), Some(tool_call_id.into()))
    }

    pub fn with_image<T: Into<String>>(mut self, base64: T) -> Self {
        match self.images {
            Some(_) => todo!(),
            None => self.images = Some(vec![base64.into()]),
        }
        self
    }

    pub fn with_images<T: Into<String>>(mut self, base64: Vec<T>) -> Self {
        for image in base64 {
            self = self.with_image(image)
        }
        self
    }
}

impl Message {
    /// Decode the content as JSON into `T` and keep every other field.
    ///
    /// Providers send structured content as a JSON string, so the content is
    /// parsed as JSON first. If that fails the content is used as the value
    /// itself, which keeps `Message<String>` and `Message<Value>` working when
    /// the content is already the value.
    pub fn into_typed<T: DeserializeOwned>(self) -> Result<Message<T>, serde_json::Error> {
        let Message {
            id,
            role,
            content,
            thinking,
            images,
            tool_calls,
            tool_call_id,
        } = self;

        let content = match content {
            Some(text) => match serde_json::from_str::<T>(text.trim()) {
                Ok(parsed) => Some(parsed),
                Err(parse_error) => Some(
                    serde_json::from_value::<T>(Value::String(text.clone()))
                        .map_err(|_| parse_error)?,
                ),
            },
            None => None,
        };

        Ok(Message {
            id,
            role,
            content,
            thinking,
            images,
            tool_calls,
            tool_call_id,
        })
    }
}

fn new_uuid() -> String {
    Uuid::new_v4().to_string()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[derive(Debug, Deserialize, PartialEq)]
    struct Entity {
        name: String,
    }

    #[test]
    fn serde_decodes_json_string_content_into_the_message_type() {
        let message: Message<Entity> =
            serde_json::from_str(r#"{"role":"assistant","content":"{\"name\":\"Ada\"}"}"#).unwrap();

        assert_eq!(message.content, Some(Entity { name: "Ada".into() }));
    }

    #[test]
    fn serde_keeps_regular_content_as_text() {
        let message: Message =
            serde_json::from_str(r#"{"role":"assistant","content":"hello"}"#).unwrap();

        assert_eq!(message.content.as_deref(), Some("hello"));
    }
}

#[cfg(test)]
mod into_typed_tests {
    use super::*;

    #[derive(Debug, Deserialize, PartialEq)]
    struct Entity {
        name: String,
    }

    #[test]
    fn into_typed_decodes_json_content_and_keeps_metadata() {
        let message = Message::assistant(r#"{"name":"Ada"}"#);
        let id = message.id.clone();

        let typed = message.into_typed::<Entity>().unwrap();

        assert_eq!(typed.content, Some(Entity { name: "Ada".into() }));
        assert_eq!(typed.id, id);
        assert_eq!(typed.role, Role::Assistant);
    }

    #[test]
    fn into_typed_decodes_json_values_instead_of_returning_the_raw_string() {
        let typed = Message::assistant(r#"{"name":"Ada"}"#)
            .into_typed::<Value>()
            .unwrap();

        assert_eq!(typed.content, Some(serde_json::json!({ "name": "Ada" })));
    }

    #[test]
    fn into_typed_keeps_plain_text_for_string_output() {
        let typed = Message::assistant("plain text")
            .into_typed::<String>()
            .unwrap();

        assert_eq!(typed.content.as_deref(), Some("plain text"));
    }

    #[test]
    fn into_typed_reports_a_parse_error_for_broken_json() {
        let error = Message::assistant("not json")
            .into_typed::<Entity>()
            .unwrap_err();

        assert!(error.is_syntax() || error.is_data());
    }

    #[test]
    fn into_typed_keeps_missing_content_missing() {
        let mut message = Message::assistant("x");
        message.content = None;

        let typed = message.into_typed::<Entity>().unwrap();

        assert!(typed.content.is_none());
    }
}
