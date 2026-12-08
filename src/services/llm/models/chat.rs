use serde::{Deserialize, Serialize};

use crate::{
    services::llm::{
        message::Message,
        models::{base::BaseRequest, errors::InferenceClientError},
    },
    Tool, ToolCall,
};

#[derive(Serialize, Debug, Clone, Deserialize)]
pub struct ChatRequest {
    #[serde(flatten)]
    pub base: BaseRequest,
    pub messages: Vec<Message>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub tools: Option<Vec<Tool>>,
}

#[derive(Deserialize, Serialize, Debug, Clone)]
#[serde(bound(
    serialize = "T: Serialize",
    deserialize = "T: serde::de::DeserializeOwned"
))]
pub struct ChatResponse<T = String> {
    pub model: String,
    pub created_at: String,
    pub message: Message<T>,
    pub done: bool,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub done_reason: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub total_duration: Option<u64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub load_duration: Option<u64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub prompt_eval_count: Option<u32>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub prompt_eval_duration: Option<u64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub eval_count: Option<u32>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub eval_duration: Option<u64>,
}

#[derive(serde::Serialize, serde::Deserialize, Debug, Clone)]
pub struct ChatStreamChunk {
    pub model: String,
    pub created_at: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub message: Option<Message>,
    pub done: bool,

    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub done_reason: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub total_duration: Option<u64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub load_duration: Option<u64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub prompt_eval_count: Option<u32>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub prompt_eval_duration: Option<u64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub eval_count: Option<u32>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub eval_duration: Option<u64>,
}

impl ChatResponse {
    /// Decode the message content as JSON into `T`, keeping every other field.
    pub fn into_typed<T: serde::de::DeserializeOwned>(
        self,
    ) -> Result<ChatResponse<T>, serde_json::Error> {
        let message = self.message.into_typed::<T>()?;

        Ok(ChatResponse {
            model: self.model,
            created_at: self.created_at,
            message,
            done: self.done,
            done_reason: self.done_reason,
            total_duration: self.total_duration,
            load_duration: self.load_duration,
            prompt_eval_count: self.prompt_eval_count,
            prompt_eval_duration: self.prompt_eval_duration,
            eval_count: self.eval_count,
            eval_duration: self.eval_duration,
        })
    }

    /// Merge streamed chunks into the single response they describe.
    ///
    /// Content from each chunk is concatenated, tool calls are collected, and
    /// the timing and usage fields come from the terminal chunk. The terminal
    /// chunk ends the merge and its message content is not read.
    ///
    /// Returns an error when the chunks contain no chunk with `done` set,
    /// because the stream never finished.
    ///
    /// Crate-visible because [`InferenceClientError`] is not exported from the
    /// crate root.
    pub(crate) fn from_chunks(
        chunks: impl IntoIterator<Item = ChatStreamChunk>,
    ) -> Result<Self, InferenceClientError> {
        let mut content: Option<String> = None;
        let mut latest_message: Option<Message> = None;
        let mut tool_calls: Option<Vec<ToolCall>> = None;
        let mut terminal: Option<ChatStreamChunk> = None;

        for chunk in chunks {
            if chunk.done {
                terminal = Some(chunk);
                break;
            }

            if let Some(message) = &chunk.message {
                if let Some(calls) = &message.tool_calls {
                    match tool_calls.as_mut() {
                        Some(collected) => collected.extend(calls.clone()),
                        None => tool_calls = Some(calls.clone()),
                    }
                }

                if let Some(token) = &message.content {
                    match content.as_mut() {
                        Some(text) => text.push_str(token),
                        None => content = Some(token.clone()),
                    }
                }

                latest_message = Some(message.clone());
            }
        }

        let Some(chunk) = terminal else {
            return Err(InferenceClientError::Api(
                "stream ended without a final `done` chunk".into(),
            ));
        };

        let mut message = latest_message.unwrap_or_else(|| Message::assistant(String::new()));
        message.content = content;
        message.tool_calls = tool_calls;

        Ok(Self {
            model: chunk.model,
            created_at: chunk.created_at,
            message,
            done: chunk.done,
            done_reason: chunk.done_reason,
            total_duration: chunk.total_duration,
            load_duration: chunk.load_duration,
            prompt_eval_count: chunk.prompt_eval_count,
            prompt_eval_duration: chunk.prompt_eval_duration,
            eval_count: chunk.eval_count,
            eval_duration: chunk.eval_duration,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn text_chunk(content: Option<&str>, done: bool) -> ChatStreamChunk {
        ChatStreamChunk {
            model: "test-model".into(),
            created_at: "0".into(),
            message: content.map(Message::assistant),
            done,
            done_reason: None,
            total_duration: None,
            load_duration: None,
            prompt_eval_count: None,
            prompt_eval_duration: None,
            eval_count: None,
            eval_duration: None,
        }
    }

    fn tool_chunk(name: &str) -> ChatStreamChunk {
        let mut message = Message::assistant(String::new());
        message.content = None;
        message.tool_calls = Some(vec![crate::ToolCall {
            id: Some(name.into()),
            tool_type: crate::ToolType::Function,
            function: crate::ToolCallFunction {
                name: name.into(),
                arguments: serde_json::json!({}),
            },
        }]);

        ChatStreamChunk {
            message: Some(message),
            ..text_chunk(None, false)
        }
    }

    #[test]
    fn chunks_merge_into_one_response() {
        let response = ChatResponse::from_chunks([
            text_chunk(Some("Hello "), false),
            text_chunk(Some("world"), false),
            ChatStreamChunk {
                done_reason: Some("stop".into()),
                eval_count: Some(2),
                ..text_chunk(None, true)
            },
        ])
        .unwrap();

        assert_eq!(response.message.content.as_deref(), Some("Hello world"));
        assert_eq!(response.done_reason.as_deref(), Some("stop"));
        assert_eq!(response.eval_count, Some(2));
        assert!(response.done);
    }

    #[test]
    fn tool_calls_from_every_chunk_are_collected() {
        let response = ChatResponse::from_chunks([
            tool_chunk("first"),
            tool_chunk("second"),
            text_chunk(None, true),
        ])
        .unwrap();

        let calls = response.message.tool_calls.unwrap();
        assert_eq!(calls.len(), 2);
        assert_eq!(calls[0].function.name, "first");
        assert_eq!(calls[1].function.name, "second");
    }

    #[test]
    fn a_stream_without_a_terminal_chunk_is_an_error() {
        let error = ChatResponse::from_chunks([text_chunk(Some("partial"), false)]).unwrap_err();

        assert!(matches!(error, InferenceClientError::Api(_)));
    }
}
