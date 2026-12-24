//! HTTP router wiring and probe/metadata endpoints (`/health`, `/readyz`, `/metrics`, `/v1/models`, `/v1/tagger/vocabulary`).

pub(super) mod embeddings;
pub(super) mod tag;

use super::AppState;
use super::config::{GEMMA_DIMENSIONS, SIGLIP_DATABASE_MODEL_ID, SIGLIP_DIMENSIONS, TASK_NAMES};
use super::error::ApiError;
use super::metrics::render_prometheus_text;
use crate::simd::active_isa;
use axum::extract::{DefaultBodyLimit, State};
use axum::http::{StatusCode, header};
use axum::response::{IntoResponse, Response};
use axum::routing::{get, post};
use axum::{Json, Router};
use serde_json::{Value, json};
use std::sync::Arc;
use std::sync::atomic::Ordering;
use tracing::debug;

pub(super) fn build_router(state: Arc<AppState>) -> Router {
    Router::new()
        .route("/health", get(health))
        .route("/readyz", get(readyz))
        .route("/metrics", get(prometheus_metrics))
        .route("/v1/models", get(model_list))
        .route("/v1/embeddings", post(embeddings::embeddings))
        .route("/v1/tag", post(tag::tag_images))
        .route("/v1/tagger/vocabulary", get(tagger_vocabulary))
        .fallback(not_found)
        .layer(DefaultBodyLimit::disable())
        .with_state(state)
}

async fn not_found() -> ApiError {
    ApiError::not_found()
}

async fn health(State(state): State<Arc<AppState>>) -> Json<Value> {
    debug!(event = "probe", path = "/health", status = 200u16);
    let live_wg = state.live_worker_groups.load(Ordering::Relaxed);
    let status_str = if live_wg == state.worker_group_count {
        "ok"
    } else {
        "degraded"
    };
    Json(json!({
        "status": status_str,
        "models": state.models.loaded_model_ids(),
        "threads": state.total_threads,
        "worker_groups": state.worker_group_count,
        "live_worker_groups": live_wg,
        "decode_threads": state.decode_threads,
        "numa_replicas": state.numa_replicas,
        "isa": active_isa().as_str(),
        "max_batch_size": state.max_batch_size,
        "batch_window_ms": state.batch_window_ms,
        "max_body_bytes": state.max_body_bytes,
        "max_samples_per_request": state.max_samples_per_request,
        "max_image_pixels": state.max_image_pixels,
        "queue_depth": state.queue_budget.current_depth(&state.metrics),
        "max_queue_depth": state.queue_budget.max_depth,
        "queued_bytes": state.metrics.queued_bytes.load(Ordering::Relaxed),
        "max_queued_bytes": state.queue_budget.max_bytes,
        "ingress_bytes": state.metrics.ingress_bytes.load(Ordering::Relaxed),
        "max_ingress_bytes": state.ingress_budget.max_bytes,
        "decode_bytes": state.metrics.decode_bytes.load(Ordering::Relaxed),
        "max_decode_buffer_bytes": state.decode_budget.max_bytes,
        "active_connections": state.metrics.active_connections.load(Ordering::Relaxed),
        "max_connections": state.max_connections,
        "in_flight_requests": state.metrics.in_flight_requests.load(Ordering::Relaxed),
        "active_compute_jobs": state.metrics.active_compute_jobs.load(Ordering::Relaxed),
    }))
}

async fn readyz(State(state): State<Arc<AppState>>) -> Response {
    if state.live_worker_groups.load(Ordering::Acquire) == 0 {
        debug!(
            event = "probe",
            path = "/readyz",
            status = 503u16,
            reason = "degraded"
        );
        return (
            StatusCode::SERVICE_UNAVAILABLE,
            Json(json!({ "status": "degraded" })),
        )
            .into_response();
    }
    if !state.queue_budget.has_depth_capacity() || !state.ingress_budget.has_capacity() {
        debug!(
            event = "probe",
            path = "/readyz",
            status = 503u16,
            reason = "overloaded"
        );
        return (
            StatusCode::SERVICE_UNAVAILABLE,
            Json(json!({ "status": "overloaded" })),
        )
            .into_response();
    }
    debug!(event = "probe", path = "/readyz", status = 200u16);
    (StatusCode::OK, Json(json!({ "status": "ready" }))).into_response()
}

async fn prometheus_metrics(State(state): State<Arc<AppState>>) -> Response {
    debug!(event = "probe", path = "/metrics", status = 200u16);
    let body = render_prometheus_text(&state);
    (
        StatusCode::OK,
        [(
            header::CONTENT_TYPE,
            "text/plain; version=0.0.4; charset=utf-8",
        )],
        body,
    )
        .into_response()
}

async fn model_list(State(state): State<Arc<AppState>>) -> Json<Value> {
    debug!(event = "probe", path = "/v1/models", status = 200u16);
    let models = &state.models;
    let limits = json!({
        "max_body_bytes": state.max_body_bytes,
        "max_ingress_bytes": state.ingress_budget.max_bytes,
        "max_samples_per_request": state.max_samples_per_request,
        "max_queue_depth": state.queue_budget.max_depth,
        "max_queued_bytes": state.queue_budget.max_bytes,
        "max_decode_buffer_bytes": state.decode_budget.max_bytes,
        "max_connections": state.max_connections,
        "max_image_pixels": state.max_image_pixels,
        "max_batch_size": state.max_batch_size,
    });
    let mut data = Vec::with_capacity(3);
    if let Some(gemma) = &models.gemma {
        let gemma_meta = gemma.dir.metadata();
        let gemma_bound_id = format!("embeddinggemma-2:native-{}", gemma_meta.precision);
        data.push(json!({
            "id": "embeddinggemma-2",
            "object": "model",
            "created": 0,
            "owned_by": "picurate",
            "repo": gemma_meta.repo.as_deref(),
            "revision": gemma_meta.revision.as_deref(),
            "precision": gemma_meta.precision,
            "database_model_id": Value::Null,
            "bound_database_model_id": gemma_bound_id,
            "dimensions": GEMMA_DIMENSIONS,
            "default_dimensions": 768,
            "context_length": gemma.text.config().max_length,
            "image_supported": gemma.full.is_some(),
            "audio_supported": gemma.full.is_some(),
            "max_audio_seconds": state.max_audio_seconds as f64,
            "tasks": TASK_NAMES,
            "limits": limits,
        }));
    }
    if let Some(siglip) = &models.siglip {
        let siglip_meta = siglip.dir.metadata();
        let siglip_bound_id = format!(
            "{SIGLIP_DATABASE_MODEL_ID}:native-{}@{}",
            siglip_meta.precision, models.siglip_seq_len
        );
        data.push(json!({
            "id": "siglip2-so400m-patch16-naflex",
            "object": "model",
            "created": 0,
            "owned_by": "picurate",
            "repo": siglip_meta.repo.as_deref(),
            "revision": siglip_meta.revision.as_deref(),
            "precision": siglip_meta.precision,
            "database_model_id": SIGLIP_DATABASE_MODEL_ID,
            "bound_database_model_id": siglip_bound_id,
            "dimensions": SIGLIP_DIMENSIONS,
            "default_dimensions": 1152,
            "patch_budget": models.siglip_seq_len,
            "image_supported": siglip.full.is_some(),
            "audio_supported": false,
            "logit_scale": siglip.text.logit_scale() as f64,
            "logit_bias": siglip.text.logit_bias() as f64,
            "limits": limits,
        }));
    }
    if let Some(tagger) = &models.tagger {
        let meta = tagger.dir.metadata();
        let repo = meta
            .repo
            .as_deref()
            .unwrap_or("pixai-labs/pixai-tagger-v1.0");
        let rev = meta.revision.as_deref().unwrap_or("main");
        let prec = tagger.effective_precision();
        data.push(json!({
            "id": "pixai-tagger-v1.0",
            "object": "model",
            "created": 0,
            "owned_by": "picurate",
            "endpoint": "/v1/tag",
            "vocabulary_endpoint": "/v1/tagger/vocabulary",
            "repo": repo,
            "revision": rev,
            "precision": prec,
            "dtype_name": format!("native-{prec}"),
            "database_model_id": format!("{repo}@{rev}"),
            "bound_database_model_id": format!("{repo}@{rev}"),
            "image_size": tagger.model.config().img_size,
            "num_classes": tagger.model.config().num_classes,
            "image_supported": true,
            "audio_supported": false,
            "limits": limits,
        }));
    }
    Json(json!({ "object": "list", "data": data, "limits": limits }))
}

async fn tagger_vocabulary(State(state): State<Arc<AppState>>) -> Response {
    debug!(
        event = "probe",
        path = "/v1/tagger/vocabulary",
        status = 200u16
    );
    match &state.models.tagger {
        Some(tagger) => (StatusCode::OK, Json(tagger.vocab_json.clone())).into_response(),
        None => ApiError::model_not_found("pixai-tagger-v1.0", &state.models.loaded_model_ids())
            .into_response(),
    }
}
