//! Unit tests for server scheduling, budgets, typed DTO parsing, error sanitization, and UDS flock binding.

use super::budget::QueueBudget;
use super::config::{EncodingFormat, ModelKind, TagEncodingFormat};
use super::metrics::ServerMetrics;
use super::routes::embeddings::{EmbeddingsRequestDto, parse_embeddings_request};
use super::routes::tag::{ParsedTagRequest, TagRequestDto, parse_tag_request};
use super::scheduler::{
    HeavyPayload, HeavyQueueSlot, HeavyTagState, JobMeta, PendingTextRequest, SharedWorkQueue,
    SteppableJob, TokenizedTextPayload, WorkItem,
};
use super::worker::heavy_media_chunk_cap;
use crate::tagger_caption::{CaptionStyle, MetaMode, ResolutionMode, parse_replacements};
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};
use tokio::sync::oneshot;

#[test]
fn round_robin_requeue_and_proactive_prune_release_tickets() {
    let q = SharedWorkQueue::new();
    let budget = QueueBudget::new(4, 256 * 1024, 0);
    let metrics = Arc::new(ServerMetrics::default());

    let (tx1, _rx1) = oneshot::channel();
    let ab1 = Arc::new(AtomicBool::new(false));
    q.enqueue_text(PendingTextRequest {
        meta: JobMeta::new(
            "bulk-1".to_owned(),
            None,
            ab1,
            budget.try_acquire_for_test(&metrics, 4096),
        ),
        model: ModelKind::EmbeddingGemma2,
        payload: TokenizedTextPayload::Gemma {
            sample_ids: vec![vec![1, 2]; 12],
        },
        dimensions: 768,
        encoding_format: EncodingFormat::Float,
        normalize: true,
        next_idx: 0,
        vectors: Vec::new(),
        prompt_tokens: 0,
        last_batch_samples: 0,
        response: tx1,
    });

    let (tx2, _rx2) = oneshot::channel();
    let ab2 = Arc::new(AtomicBool::new(false));
    q.enqueue_text(PendingTextRequest {
        meta: JobMeta::new(
            "short-2".to_owned(),
            None,
            ab2,
            budget.try_acquire_for_test(&metrics, 4096),
        ),
        model: ModelKind::EmbeddingGemma2,
        payload: TokenizedTextPayload::Gemma {
            sample_ids: vec![vec![3, 4]],
        },
        dimensions: 768,
        encoding_format: EncodingFormat::Float,
        normalize: true,
        next_idx: 0,
        vectors: Vec::new(),
        prompt_tokens: 0,
        last_batch_samples: 0,
        response: tx2,
    });

    assert_eq!(metrics.queued_requests.load(Ordering::Relaxed), 2);

    // Pop bulk-1, advance its slice, and requeue via `requeue_text_back`: short-2 MUST pop next.
    let (Some(WorkItem::Text(_, mut popped1)), _) = q.try_pop() else {
        panic!("expected bulk-1");
    };
    assert_eq!(popped1.meta.req_id, "bulk-1");
    popped1.next_idx = 8;
    q.requeue_text_back(popped1);

    let (Some(WorkItem::Text(_, popped2)), _) = q.try_pop() else {
        panic!("expected short-2 ahead of requeued bulk-1");
    };
    assert_eq!(popped2.meta.req_id, "short-2");
    drop(popped2);
    assert_eq!(metrics.queued_requests.load(Ordering::Relaxed), 1);

    // Abandon bulk-1 while queued and verify `prune_dead()` immediately frees its QueueTicket.
    let (Some(WorkItem::Text(_, mut popped1_again)), _) = q.try_pop() else {
        panic!("expected bulk-1 remainder");
    };
    let ab_bulk = popped1_again.meta.abandoned_flag.clone();
    popped1_again.next_idx = 10;
    q.requeue_text_back(popped1_again);
    assert_eq!(metrics.queued_requests.load(Ordering::Relaxed), 1);

    ab_bulk.store(true, Ordering::Release);
    q.prune_dead();
    assert_eq!(metrics.queued_requests.load(Ordering::Relaxed), 0);
    assert_eq!(metrics.queued_bytes.load(Ordering::Relaxed), 0);
    assert_eq!(budget.available_depth_permits(), 4);
}

#[test]
fn steppable_queue_round_robins_across_slots_and_prunes_dead_jobs() {
    let q = SharedWorkQueue::new();
    let budget = QueueBudget::new(4, 256 * 1024, 0);
    let metrics = Arc::new(ServerMetrics::default());

    let make_tag_job = |id: &str, slot: HeavyQueueSlot| {
        let (tx, rx) = oneshot::channel();
        let ab = Arc::new(AtomicBool::new(false));
        (
            SteppableJob {
                meta: JobMeta::new(
                    id.to_owned(),
                    None,
                    ab.clone(),
                    budget.try_acquire_for_test(&metrics, 4096),
                ),
                slot,
                payload: HeavyPayload::Tag(HeavyTagState {
                    request: ParsedTagRequest {
                        items: Vec::new(),
                        score_floor: 0.05,
                        encoding_format: TagEncodingFormat::Sparse,
                        caption_options: None,
                        include_scored: false,
                    },
                    item_meta: Vec::new(),
                    next_idx: 0,
                    all_probs: Vec::new(),
                    response: tx,
                }),
            },
            ab,
            rx,
        )
    };

    let (j_gemma, _ab_g, _rx_g) = make_tag_job("gemma-1", HeavyQueueSlot::Gemma);
    let (j_siglip, _ab_s, _rx_s) = make_tag_job("siglip-1", HeavyQueueSlot::Siglip);
    let (j_tag, ab_t, _rx_t) = make_tag_job("tag-1", HeavyQueueSlot::Tagger);
    assert!(q.enqueue_steppable(j_gemma));
    assert!(q.enqueue_steppable(j_siglip));
    assert!(q.enqueue_steppable(j_tag));

    let (Some(WorkItem::Steppable(p1)), _) = q.try_pop() else {
        panic!("expected gemma-1");
    };
    assert_eq!(p1.meta.req_id, "gemma-1");
    q.requeue_steppable_back(p1);

    let (Some(WorkItem::Steppable(p2)), _) = q.try_pop() else {
        panic!("expected siglip-1");
    };
    assert_eq!(p2.meta.req_id, "siglip-1");
    drop(p2);

    ab_t.store(true, Ordering::Release);
    q.prune_dead();
    assert_eq!(metrics.queued_requests.load(Ordering::Relaxed), 1);

    let (Some(WorkItem::Steppable(p3)), _) = q.try_pop() else {
        panic!("expected requeued gemma-1");
    };
    assert_eq!(p3.meta.req_id, "gemma-1");
    drop(p3);
    assert_eq!(metrics.queued_requests.load(Ordering::Relaxed), 0);
}

#[test]
fn typed_tag_dto_rejects_unknown_fields_and_merges_nested_caption_options() {
    // Unknown top-level key rejected by serde `deny_unknown_fields`.
    let bad_top =
        serde_json::from_str::<TagRequestDto>(r#"{"input": "AAAA", "bogus_option": true}"#);
    assert!(bad_top.is_err());

    // Unknown nested `caption` key rejected by serde `deny_unknown_fields`.
    let bad_nested = serde_json::from_str::<TagRequestDto>(
        r#"{"input": "AAAA", "caption": {"unknown_cap": 1}}"#,
    );
    assert!(bad_nested.is_err());

    // Valid request with both top-level and nested caption fields: nested overrides top-level.
    let dto: TagRequestDto = serde_json::from_str(
        r#"{
            "input": ["AAAA"],
            "encoding_format": "caption",
            "style": "anima",
            "threshold": 0.25,
            "replacements": {"foo_bar": "baz"},
            "caption": {
                "style": "sdxl",
                "no_artist": true,
                "prefix": ["masterpiece", "best quality"]
            }
        }"#,
    )
    .expect("valid tag DTO");
    let parsed = parse_tag_request(dto, true, &["pixai-tagger-v1.0"], 64).expect("parsed tag");
    assert_eq!(parsed.encoding_format, TagEncodingFormat::Caption);
    let opts = parsed.caption_options.expect("caption options");
    assert_eq!(opts.style, CaptionStyle::Sdxl);
    assert_eq!(opts.thresholds.get("artist"), Some(&2.0));
    assert_eq!(opts.thresholds.get("general"), Some(&0.25));
    assert_eq!(opts.prefix, vec!["masterpiece", "best quality"]);
    assert_eq!(
        opts.replacements.get("foo_bar").map(String::as_str),
        Some("baz")
    );
}

#[test]
fn typed_embeddings_dto_handles_all_polymorphic_input_shapes() {
    // Array of 2 strings must NEVER deserialize via ContentPartDto tuple/seq visitor.
    let dto: EmbeddingsRequestDto = serde_json::from_str(
        r#"{"model":"siglip2-so400m-patch16-naflex","input":["a sleepy orange cat","a lighthouse"]}"#,
    )
    .expect("string array DTO");
    let empty_models = super::models::ModelSet {
        gemma: None,
        siglip: None,
        tagger: None,
        siglip_seq_len: 1024,
    };
    // Model not loaded -> 404 (confirms JSON deserialization itself succeeded cleanly).
    let err = parse_embeddings_request(dto, &empty_models, 64)
        .err()
        .expect("404");
    assert_eq!(err.status, axum::http::StatusCode::NOT_FOUND);

    // Mixed array of strings and part arrays + single part object + part array all deserialize cleanly.
    for raw in [
        r#"{"model":"embeddinggemma-2","input":"solo text"}"#,
        r#"{"model":"embeddinggemma-2","input":{"type":"text","text":"single part"}}"#,
        r#"{"model":"embeddinggemma-2","input":[{"type":"text","text":"a"},{"type":"image_url","image_url":{"url":"AAAA"}}]}"#,
        r#"{"model":"embeddinggemma-2","input":["plain",[{"type":"text","text":"wrapped"}]]}"#,
    ] {
        let parsed: Result<EmbeddingsRequestDto, _> = serde_json::from_str(raw);
        assert!(parsed.is_ok(), "failed on {raw}: {:?}", parsed.err());
    }
}

#[test]
fn cost_based_heavy_chunk_cap_scales_with_soft_tokens() {
    assert_eq!(
        heavy_media_chunk_cap(ModelKind::EmbeddingGemma2, 1120, 1024, 8),
        1
    );
    assert_eq!(
        heavy_media_chunk_cap(ModelKind::EmbeddingGemma2, 560, 1024, 8),
        1
    );
    assert_eq!(
        heavy_media_chunk_cap(ModelKind::EmbeddingGemma2, 280, 1024, 8),
        2
    );
    assert_eq!(
        heavy_media_chunk_cap(ModelKind::EmbeddingGemma2, 140, 1024, 8),
        4
    );
    assert_eq!(heavy_media_chunk_cap(ModelKind::Siglip2, 280, 1024, 8), 2);
    assert_eq!(heavy_media_chunk_cap(ModelKind::Siglip2, 280, 256, 8), 4);
}

#[test]
fn caption_and_api_error_messages_are_capped_and_escaped() {
    let huge = "A\n INFO forged=true ".repeat(5000);
    let style_err = CaptionStyle::parse(&huge).unwrap_err();
    assert!(style_err.len() < 200, "style_err len={}", style_err.len());
    assert!(!style_err.contains('\n'));

    let meta_err = MetaMode::parse(&huge).unwrap_err();
    assert!(meta_err.len() < 200);
    assert!(!meta_err.contains('\n'));

    let res_err = ResolutionMode::parse(&huge).unwrap_err();
    assert!(res_err.len() < 200);
    assert!(!res_err.contains('\n'));

    let rep_err = parse_replacements(&huge).unwrap_err();
    assert!(rep_err.len() < 200);
    assert!(!rep_err.contains('\n'));
}

#[cfg(unix)]
#[test]
fn unix_socket_flock_rejects_second_bind_on_live_lock() {
    use super::transport::BoundUnixSocket;

    let rt = tokio::runtime::Builder::new_current_thread()
        .enable_all()
        .build()
        .unwrap();
    rt.block_on(async {
        let dir = std::env::temp_dir().join(format!(
            "picurate-uds-lock-test-{}-{}",
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .unwrap()
                .as_nanos()
        ));
        std::fs::create_dir_all(&dir).unwrap();
        let sock_path = dir.join("test.sock");
        let (_listener1, guard1) = BoundUnixSocket::bind(&sock_path).unwrap();
        assert!(sock_path.exists());

        // Second bind while guard1 holds flock MUST fail without unlinking sock_path.
        let second = BoundUnixSocket::bind(&sock_path);
        assert!(second.is_err());
        assert!(sock_path.exists());

        drop(guard1);
        assert!(!sock_path.exists());

        // Re-binding after guard1 dropped succeeds cleanly.
        let (_listener2, guard2) = BoundUnixSocket::bind(&sock_path).unwrap();
        assert!(sock_path.exists());
        drop(guard2);
        let _ = std::fs::remove_dir_all(&dir);
    });
}
