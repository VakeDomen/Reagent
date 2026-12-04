use serde::Serialize;
use tracing::{error, span, Level, Span};
use tracing_opentelemetry::OpenTelemetrySpanExt;

use crate::services::llm::models::chat::ChatResponse;
use crate::ChatRequest;

#[derive(Debug, Serialize)]
struct UsageDetails {
    prompt_tokens: i64,
    completion_tokens: i64,
    total_tokens: i64,
}

/// Open the generation span that describes the request being sent.
pub(crate) fn generation_span(request: &ChatRequest) -> Span {
    span!(
        Level::INFO,
        "Chat Request",
        "langfuse.observation.type" = "generation",
        "langfuse.observation.model.name" = request.base.model.as_str(),
        "langfuse.observation.input" =
            serde_json::to_string(&request.messages).unwrap_or(format!("{:#?}", request.messages)),
        "langfuse.observation.model.parameters" = serde_json::to_string(&request.base.options)
            .unwrap_or(format!("{:#?}", request.base.options)),
    )
}

/// Record the content, usage, and timings of a completed response.
pub(crate) fn record_response(span: &Span, response: &ChatResponse) {
    let prompt_tokens = response.prompt_eval_count.unwrap_or(0);
    let completion_tokens = response.eval_count.unwrap_or(0);
    let total_tokens = prompt_tokens + completion_tokens;

    let usage = UsageDetails {
        prompt_tokens: prompt_tokens as i64,
        completion_tokens: completion_tokens as i64,
        total_tokens: total_tokens as i64,
    };

    span.set_attribute(
        "langfuse.observation.output",
        serde_json::to_string_pretty(&response.message.content)
            .unwrap_or(format!("{:#?}", response)),
    );
    span.set_attribute("gen_ai.completion.0.role", "assistant");
    span.set_attribute(
        "gen_ai.completion.0.content",
        response.message.content.clone().unwrap_or_default(),
    );

    span.set_attribute(
        "langfuse.observation.usage_details",
        serde_json::to_string(&usage).unwrap_or(format!("{:#?}", usage)),
    );

    if let Some(duration) = response.total_duration {
        span.set_attribute("llm.duration.total_s", (duration as f64) / 1_000_000_000.0);
    }
    if let Some(duration) = response.load_duration {
        span.set_attribute("llm.duration.load_s", (duration as f64) / 1_000_000_000.0);
    }
    if let Some(duration) = response.prompt_eval_duration {
        span.set_attribute(
            "llm.duration.prompt_eval_ms",
            (duration as f64) / 1_000_000.0,
        );
    }
    if let Some(duration) = response.eval_duration {
        span.set_attribute("llm.duration.eval_ms", (duration as f64) / 1_000_000.0);
    }

    span.set_attribute("otel.status_code", "OK");
}

/// Mark the span as failed and log the error that caused it.
pub(crate) fn record_error(span: &Span, message: &str) {
    span.set_attribute("otel.status_code", "ERROR");
    span.set_attribute("error.message", message.to_string());
    span.set_status(opentelemetry::trace::Status::Error {
        description: message.to_string().into(),
    });
    error!(%message, "chat request failed");
}
