//! HTTP error payloads, header/message sanitization, engine error mapping, and base64 helpers.

use super::config::{HEADER_SERVER_TIMING, HEADER_X_REQUEST_ID, MAX_API_ERROR_MESSAGE_CHARS};
use crate::error::{Error, ErrorKind};
use axum::Json;
use axum::http::{HeaderMap, HeaderValue, StatusCode, header};
use axum::response::{IntoResponse, Response};
use base64::Engine as _;
use serde_json::json;

#[derive(Debug, Clone)]
pub(super) struct ApiError {
    pub(super) status: StatusCode,
    pub(super) message: String,
    pub(super) param: Option<String>,
    pub(super) code: Option<String>,
    pub(super) error_type: &'static str,
    pub(super) retry_after_secs: Option<u32>,
}

impl ApiError {
    pub(super) fn bad_request(message: impl Into<String>, param: Option<&str>) -> Self {
        Self {
            status: StatusCode::BAD_REQUEST,
            message: message.into(),
            param: param.map(str::to_owned),
            code: None,
            error_type: "invalid_request_error",
            retry_after_secs: None,
        }
    }

    pub(super) fn payload_too_large(message: impl Into<String>, param: Option<&str>) -> Self {
        Self {
            status: StatusCode::PAYLOAD_TOO_LARGE,
            message: message.into(),
            param: param.map(str::to_owned),
            code: Some("payload_too_large".to_owned()),
            error_type: "invalid_request_error",
            retry_after_secs: None,
        }
    }

    pub(super) fn overloaded(message: impl Into<String>) -> Self {
        Self {
            status: StatusCode::TOO_MANY_REQUESTS,
            message: message.into(),
            param: None,
            code: Some("queue_full".to_owned()),
            error_type: "rate_limit_error",
            retry_after_secs: Some(1),
        }
    }

    pub(super) fn request_timeout(message: impl Into<String>) -> Self {
        Self {
            status: StatusCode::REQUEST_TIMEOUT,
            message: message.into(),
            param: None,
            code: Some("upload_timeout".to_owned()),
            error_type: "invalid_request_error",
            retry_after_secs: None,
        }
    }

    pub(super) fn gateway_timeout(message: impl Into<String>) -> Self {
        Self {
            status: StatusCode::GATEWAY_TIMEOUT,
            message: message.into(),
            param: None,
            code: Some("request_timeout".to_owned()),
            error_type: "server_error",
            retry_after_secs: None,
        }
    }

    pub(super) fn drain_timeout() -> Self {
        Self {
            status: StatusCode::GATEWAY_TIMEOUT,
            message: "server drain timeout expired".to_owned(),
            param: None,
            code: Some("server_drain_timeout".to_owned()),
            error_type: "server_error",
            retry_after_secs: None,
        }
    }

    pub(super) fn model_not_found(model: &str, loaded_models: &[&str]) -> Self {
        let safe_model = sanitize_for_message(model, 96);
        let available = loaded_models.join(", ");
        Self {
            status: StatusCode::NOT_FOUND,
            message: format!(
                "The model `{safe_model}` is not available on this server; loaded OpenAI API models: [{available}]"
            ),
            param: Some("model".to_owned()),
            code: Some("model_not_found".to_owned()),
            error_type: "invalid_request_error",
            retry_after_secs: None,
        }
    }

    pub(super) fn not_found() -> Self {
        Self {
            status: StatusCode::NOT_FOUND,
            message: "route not found".to_owned(),
            param: None,
            code: Some("not_found".to_owned()),
            error_type: "invalid_request_error",
            retry_after_secs: None,
        }
    }

    pub(super) fn internal(message: impl Into<String>) -> Self {
        Self {
            status: StatusCode::INTERNAL_SERVER_ERROR,
            message: message.into(),
            param: None,
            code: Some("internal_error".to_owned()),
            error_type: "server_error",
            retry_after_secs: None,
        }
    }
}

impl IntoResponse for ApiError {
    fn into_response(self) -> Response {
        let retry_after = self.retry_after_secs;
        let safe_message = sanitize_for_message(&self.message, MAX_API_ERROR_MESSAGE_CHARS);
        let body = json!({
            "error": {
                "message": safe_message,
                "type": self.error_type,
                "param": self.param,
                "code": self.code,
            }
        });
        let mut resp = (self.status, Json(body)).into_response();
        if let Some(secs) = retry_after
            && let Ok(val) = HeaderValue::from_str(&secs.to_string())
        {
            resp.headers_mut().insert(header::RETRY_AFTER, val);
        }
        resp
    }
}

pub(super) fn sanitize_client_request_id(headers: &HeaderMap) -> Option<String> {
    let raw = headers.get(&HEADER_X_REQUEST_ID)?.to_str().ok()?.trim();
    if raw.is_empty() || raw.len() > 128 {
        return None;
    }
    if raw.bytes().all(|b| b.is_ascii_graphic()) {
        Some(raw.to_owned())
    } else {
        None
    }
}

/// Escape control characters and cap client-controlled identifiers before embedding in error messages.
pub(super) fn sanitize_for_message(raw: &str, max_chars: usize) -> String {
    let mut out = String::new();
    let mut count = 0usize;
    for ch in raw.chars() {
        if count >= max_chars {
            out.push_str("...");
            break;
        }
        if ch.is_control() {
            for esc in ch.escape_default() {
                out.push(esc);
            }
        } else {
            out.push(ch);
        }
        count += 1;
    }
    out
}

pub(super) fn panic_payload_message(payload: Box<dyn std::any::Any + Send>) -> String {
    if let Some(s) = payload.downcast_ref::<&str>() {
        (*s).to_owned()
    } else if let Some(s) = payload.downcast_ref::<String>() {
        s.clone()
    } else {
        "unexpected worker panic".to_owned()
    }
}

pub(super) fn attach_request_id(resp: &mut Response, req_id: &str) {
    if let Ok(val) = HeaderValue::from_str(req_id) {
        resp.headers_mut().insert(HEADER_X_REQUEST_ID, val);
    }
}

pub(super) fn attach_server_timing(
    resp: &mut Response,
    decode_ms: f64,
    queue_ms: f64,
    compute_ms: f64,
    total_ms: f64,
) {
    let header_str = format!(
        "decode;dur={decode_ms:.2}, queue;dur={queue_ms:.2}, compute;dur={compute_ms:.2}, total;dur={total_ms:.2}"
    );
    if let Ok(val) = HeaderValue::from_str(&header_str) {
        resp.headers_mut().insert(HEADER_SERVER_TIMING, val);
    }
}

pub(super) fn map_engine_error(error: Error) -> ApiError {
    let kind = error.kind();
    let message = error.to_string();
    match kind {
        ErrorKind::InvalidInput => ApiError::bad_request(message, Some("input")),
        ErrorKind::TooLarge => ApiError::payload_too_large(message, Some("input")),
        ErrorKind::Cancelled => ApiError::gateway_timeout(message),
        ErrorKind::Internal => ApiError::internal(message),
    }
}

pub(super) fn is_body_framing_error(err: &axum::Error) -> bool {
    let mut cur: Option<&(dyn std::error::Error + 'static)> = Some(err);
    while let Some(e) = cur {
        if let Some(he) = e.downcast_ref::<hyper::Error>() {
            if he.is_parse() {
                return true;
            }
            if he.is_incomplete_message() || he.is_canceled() || he.is_closed() || he.is_timeout() {
                return false;
            }
        }
        if let Some(ioe) = e.downcast_ref::<std::io::Error>() {
            return matches!(
                ioe.kind(),
                std::io::ErrorKind::InvalidInput | std::io::ErrorKind::InvalidData
            );
        }
        cur = e.source();
    }
    false
}

pub(super) fn encode_base64(values: &[f32]) -> String {
    let mut bytes = Vec::with_capacity(values.len() * 4);
    for value in values {
        bytes.extend_from_slice(&value.to_le_bytes());
    }
    base64::engine::general_purpose::STANDARD.encode(bytes)
}

pub(super) fn parse_base64_or_data_url(
    url: &str,
    kind_label: &str,
) -> std::result::Result<(Vec<u8>, Option<String>), ApiError> {
    let (payload, mime_hint) = if let Some(rest) = url.strip_prefix("data:") {
        let comma = rest.find(',').ok_or_else(|| {
            ApiError::bad_request(
                format!("{kind_label} data URL is missing a comma separator"),
                Some("input"),
            )
        })?;
        let meta = &rest[..comma];
        if !meta.to_ascii_lowercase().contains(";base64") {
            return Err(ApiError::bad_request(
                format!("{kind_label} data URL must be base64 encoded"),
                Some("input"),
            ));
        }
        let mime = meta
            .split(';')
            .next()
            .map(str::trim)
            .filter(|s| !s.is_empty());
        (&rest[comma + 1..], mime.map(str::to_owned))
    } else {
        (url, None)
    };
    let bytes = base64::engine::general_purpose::STANDARD
        .decode(payload.trim())
        .map_err(|error| {
            ApiError::bad_request(
                format!("invalid base64 {kind_label} data: {error}"),
                Some("input"),
            )
        })?;
    if bytes.is_empty() {
        return Err(ApiError::bad_request(
            format!("{kind_label} data is empty"),
            Some("input"),
        ));
    }
    Ok((bytes, mime_hint))
}

pub(super) fn parse_data_url(url: &str) -> std::result::Result<Vec<u8>, ApiError> {
    parse_base64_or_data_url(url, "image").map(|(b, _)| b)
}
