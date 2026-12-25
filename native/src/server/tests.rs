//! Unit tests for server scheduling, budgets, request body reading, error sanitization, and UDS flock binding.

use super::body::ReadCtx;
use super::budget::QueueBudget;
use super::config::{EncodingFormat, MAX_API_ERROR_MESSAGE_CHARS, ModelKind, TagEncodingFormat};
use super::error::ApiError;
use super::metrics::ServerMetrics;
use super::routes::embeddings::{
    input_samples_for_test, parse_embeddings_request, read_embeddings_body,
};
use super::routes::tag::{ParsedTagRequest, parse_tag_request, read_tag_body};
use super::scheduler::{
    HeavyPayload, HeavyQueueSlot, HeavyTagState, JobMeta, PendingTextRequest, SharedWorkQueue,
    SteppableJob, TokenizedTextPayload, WorkItem,
};
use super::worker::heavy_media_chunk_cap;
use crate::engine::InputPart;
use crate::tagger_caption::{CaptionStyle, MetaMode, ResolutionMode, parse_replacements};
use axum::response::IntoResponse;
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

fn parse_tag(raw: &str) -> Result<ParsedTagRequest, ApiError> {
    let ctx = ReadCtx::unmetered(64);
    read_tag_body(raw.as_bytes(), &ctx)
        .and_then(|body| parse_tag_request(body, true, &["pixai-tagger-v1.0"], 64))
}

fn tag_error(raw: &str) -> ApiError {
    parse_tag(raw)
        .err()
        .unwrap_or_else(|| panic!("accepted {raw}"))
}

#[test]
fn tag_body_rejects_unknown_fields_and_merges_nested_caption_options() {
    let bad_top = tag_error(r#"{"input": "AAAA", "bogus_option": true}"#);
    assert_eq!(bad_top.param.as_deref(), Some("caption"));
    assert!(
        bad_top.message.contains("`bogus_option`"),
        "{}",
        bad_top.message
    );

    let bad_nested = tag_error(r#"{"input": "AAAA", "caption": {"unknown_cap": 1}}"#);
    assert_eq!(bad_nested.param.as_deref(), Some("caption"));
    assert!(
        bad_nested.message.contains("`unknown_cap`"),
        "{}",
        bad_nested.message
    );

    // A type error names its field and no internal type.
    let bad_type = tag_error(r#"{"input": ["AAAA"], "general_threshold": "0.3"}"#);
    assert_eq!(bad_type.param.as_deref(), Some("general_threshold"));
    assert_eq!(
        bad_type.message,
        "`general_threshold` must be a finite number"
    );

    // Valid request with both top-level and nested caption fields: nested overrides top-level.
    let parsed = parse_tag(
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
    .expect("parsed tag");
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
fn tag_input_yields_one_image_for_each_element() {
    let count = |raw: &str| parse_tag(raw).expect(raw).items.len();
    assert_eq!(count(r#"{"input": "AAAA"}"#), 1);
    assert_eq!(count(r#"{"input": ["AAAA", {"url": "AAAA"}]}"#), 2);
    assert_eq!(
        count(r#"{"input": [["AAAA"], {"image_url": {"url": "AAAA"}}]}"#),
        2
    );
    assert_eq!(count(r#"{"images": ["AAAA"]}"#), 1);

    // An element that is not an image is an error. It is never dropped, and an array is never
    // read as the fields of one object.
    for raw in [
        r#"{"input": ["AAAA", null]}"#,
        r#"{"input": [null, "AAAA"]}"#,
        r#"{"input": [["AAAA", "AAAA"]]}"#,
        r#"{"input": null, "images": ["AAAA"]}"#,
    ] {
        let err = tag_error(raw);
        assert_eq!(err.param.as_deref(), Some("input"), "{raw}");
        assert!(
            err.message.starts_with("tagger `input` items"),
            "{raw}: {}",
            err.message
        );
    }
    assert_eq!(
        tag_error(r#"[null, ["AAAA"]]"#).message,
        "request body must be a JSON object"
    );
    assert_eq!(
        tag_error(r#"{"input": ["AAAA"], "caption": []}"#).message,
        "`caption` must be a JSON object"
    );

    let many = format!(r#"{{"input": [{}"AAAA"]}}"#, r#""AAAA","#.repeat(64));
    assert_eq!(
        tag_error(&many).message,
        "`input` has 65 items; server limit is 64"
    );
}

/// The kind of each part of each sample: `t` text, `i` image, `a` audio.
fn input_shape(raw: &str) -> Result<Vec<String>, ApiError> {
    let samples = input_samples_for_test(raw, ModelKind::EmbeddingGemma2, 64)?;
    Ok(samples
        .iter()
        .map(|sample| {
            sample
                .parts
                .iter()
                .map(|part| match part {
                    InputPart::Text(_) => 't',
                    InputPart::Image(_) | InputPart::DownscaledImage(_) => 'i',
                    InputPart::Audio { .. } | InputPart::PreprocessedAudio(_) => 'a',
                })
                .collect()
        })
        .collect())
}

#[test]
fn embeddings_input_shapes_yield_the_documented_samples() {
    let shape = |raw: &str| input_shape(raw).unwrap_or_else(|e| panic!("{raw}: {}", e.message));
    let text = r#"{"type":"text","text":"a"}"#;
    let image = r#"{"type":"image_url","image_url":{"url":"AAAA"}}"#;
    let audio = r#"{"type":"input_audio","input_audio":{"data":"AAAA","format":"wav"}}"#;

    assert_eq!(shape(r#"{"input":"solo text"}"#), ["t"]);
    // An array of strings is one sample for each string, also for two and for three strings.
    assert_eq!(
        shape(r#"{"input":["a sleepy orange cat","a lighthouse"]}"#),
        ["t", "t"]
    );
    assert_eq!(shape(r#"{"input":["text","hello","x"]}"#), ["t", "t", "t"]);
    // One part object, and an array of part objects, are the parts of one sample.
    assert_eq!(shape(&format!(r#"{{"input":{text}}}"#)), ["t"]);
    assert_eq!(
        shape(&format!(r#"{{"input":[{text},{image},{audio}]}}"#)),
        ["tia"]
    );
    // An array of strings and part arrays is one sample for each element.
    assert_eq!(
        shape(&format!(
            r#"{{"input":["plain",[{text}],[{image},{text}]]}}"#
        )),
        ["t", "t", "it"]
    );
    // A later duplicate key replaces the earlier value.
    assert_eq!(shape(r#"{"input":["a","b"],"input":"c"}"#), ["t"]);
    // Fields of other part kinds are not read.
    assert_eq!(
        shape(r#"{"input":[[{"type":"text","text":"a","image_url":5,"input_audio":"zzz"}]]}"#),
        ["t"]
    );

    let error = |raw: &str| {
        input_shape(raw)
            .err()
            .unwrap_or_else(|| panic!("accepted {raw}"))
    };
    // No array is read as the fields of a part object or of the request.
    for (raw, message) in [
        (
            r#"{"input":["text","hello",null]}"#,
            "`input` must be a string, a content-part object/array, or an array of strings/content-part arrays",
        ),
        (
            r#"{"input":[["text","a"],["text","b"]]}"#,
            "content parts must be JSON objects",
        ),
        (
            r#"{"input":[1,2,3]}"#,
            "`input` must be a string, a content-part object/array, or an array of strings/content-part arrays",
        ),
        (r#"{"input":[]}"#, "`input` must not be an empty array"),
        (r#"{"input":[[]]}"#, "content-part array must not be empty"),
        (
            r#"{"input":null}"#,
            "`input` must be a string or an array of inputs",
        ),
        (r#"{}"#, "`input` is required"),
    ] {
        let err = error(raw);
        assert_eq!(err.message, message, "{raw}");
        assert_eq!(err.param.as_deref(), Some("input"), "{raw}");
    }

    // The sample limit is reported with the full length, and before any error inside a sample.
    let many = format!(r#"{{"input":[{}[5]]}}"#, "[],".repeat(1000));
    assert_eq!(
        error(&many).message,
        "`input` contains 1001 samples, exceeding server limit 64"
    );
}

#[test]
fn embeddings_body_errors_name_the_field() {
    let empty_models = super::models::ModelSet {
        gemma: None,
        siglip: None,
        tagger: None,
        siglip_seq_len: 1024,
    };
    let parse = |raw: &str| {
        let ctx = ReadCtx::unmetered(64);
        read_embeddings_body(raw.as_bytes(), &ctx)
            .and_then(|body| parse_embeddings_request(body, &empty_models, 64))
            .err()
            .unwrap_or_else(|| panic!("accepted {raw}"))
    };

    let positional = parse(r#"["embeddinggemma-2","hello"]"#);
    assert_eq!(positional.message, "request body must be a JSON object");
    assert_eq!(positional.status, axum::http::StatusCode::BAD_REQUEST);

    let syntax = parse(r#"{"model":"embeddinggemma-2","input":"a""#);
    assert!(
        syntax.message.starts_with("invalid JSON body: "),
        "{}",
        syntax.message
    );
    assert_eq!(syntax.param, None);

    // The model is checked first: a model that is not loaded is 404 whatever else the body has.
    let not_loaded = parse(r#"{"model":"nope","input":"a","dimensions":"768"}"#);
    assert_eq!(not_loaded.status, axum::http::StatusCode::NOT_FOUND);
    assert_eq!(not_loaded.param.as_deref(), Some("model"));

    let no_model = parse(r#"{"model":5,"input":"a"}"#);
    assert_eq!(no_model.message, "`model` must be a string");
    assert_eq!(no_model.param.as_deref(), Some("model"));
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

    // The response body of any `ApiError` is capped and has no raw control character, whatever
    // the caller put into the message.
    let rt = tokio::runtime::Builder::new_current_thread()
        .build()
        .unwrap();
    let response = ApiError::bad_request(huge.clone(), None).into_response();
    let body = rt
        .block_on(axum::body::to_bytes(response.into_body(), 1 << 20))
        .unwrap();
    let json: serde_json::Value = serde_json::from_slice(&body).unwrap();
    let message = json["error"]["message"].as_str().unwrap();
    // The cap counts the characters of the source text. The message shows a line feed as the
    // two characters `\n`.
    let expected: String = huge
        .chars()
        .take(MAX_API_ERROR_MESSAGE_CHARS)
        .collect::<String>()
        .replace('\n', "\\n")
        + "...";
    assert_eq!(message, expected);
    assert!(!message.chars().any(char::is_control));
    assert!(message.starts_with("A\\n INFO forged=true "));
}

#[cfg(unix)]
fn temp_socket_dir(tag: &str) -> std::path::PathBuf {
    // The name is short because a Unix socket path holds about 107 bytes and the temporary
    // directory can already be long.
    let dir = std::env::temp_dir().join(format!(
        "pu-{tag}-{}-{}",
        std::process::id(),
        std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap()
            .subsec_nanos()
    ));
    std::fs::create_dir_all(&dir).unwrap();
    dir
}

#[cfg(unix)]
#[test]
fn unix_socket_bind_is_refused_while_the_lockfile_is_held() {
    use super::transport::BoundUnixSocket;
    use std::os::unix::io::AsRawFd;

    let rt = tokio::runtime::Builder::new_current_thread()
        .enable_all()
        .build()
        .unwrap();
    rt.block_on(async {
        let dir = temp_socket_dir("lock");
        let sock_path = dir.join("test.sock");
        let lock_path = dir.join("test.sock.lock");

        // Leave a stale socket file: a bound socket whose listener is gone. The `connect()` probe
        // sees it as free, so only the lock can refuse the bind.
        drop(std::os::unix::net::UnixListener::bind(&sock_path).unwrap());
        assert!(sock_path.exists());

        // Another open file description holds the lock, as another server process does.
        let holder = std::fs::OpenOptions::new()
            .create(true)
            .truncate(false)
            .read(true)
            .write(true)
            .open(&lock_path)
            .unwrap();
        assert_eq!(
            unsafe { libc::flock(holder.as_raw_fd(), libc::LOCK_EX | libc::LOCK_NB) },
            0
        );

        let err = BoundUnixSocket::bind(&sock_path)
            .err()
            .expect("bind must fail while the lockfile is held");
        assert!(
            err.to_string().contains("held by another server"),
            "unexpected error: {err}"
        );
        // The refused bind must not remove the socket file of the lock holder.
        assert!(sock_path.exists());

        // With the lock released, the stale socket is replaced.
        drop(holder);
        let (_listener, guard) = BoundUnixSocket::bind(&sock_path).unwrap();
        assert!(sock_path.exists());
        drop(guard);
        assert!(!sock_path.exists());
        let _ = std::fs::remove_dir_all(&dir);
    });
}

#[cfg(unix)]
#[test]
fn unix_socket_second_bind_fails_and_keeps_the_live_socket() {
    use super::transport::BoundUnixSocket;

    let rt = tokio::runtime::Builder::new_current_thread()
        .enable_all()
        .build()
        .unwrap();
    rt.block_on(async {
        let dir = temp_socket_dir("live");
        let sock_path = dir.join("test.sock");
        let (_listener1, guard1) = BoundUnixSocket::bind(&sock_path).unwrap();
        assert!(sock_path.exists());

        let second = BoundUnixSocket::bind(&sock_path);
        assert!(second.is_err());
        assert!(sock_path.exists());

        drop(guard1);
        assert!(!sock_path.exists());

        let (_listener2, guard2) = BoundUnixSocket::bind(&sock_path).unwrap();
        assert!(sock_path.exists());
        drop(guard2);
        let _ = std::fs::remove_dir_all(&dir);
    });
}

#[cfg(unix)]
#[test]
fn unix_socket_bind_rejects_symlink_non_regular_lockfile_and_overlong_path() {
    use super::transport::BoundUnixSocket;
    use std::os::unix::fs::symlink;

    let rt = tokio::runtime::Builder::new_current_thread()
        .enable_all()
        .build()
        .unwrap();
    rt.block_on(async {
        let dir = temp_socket_dir("locksec");

        // Dangling symlink at `<socket>.lock` must be refused without creating the target.
        let dangling_sock = dir.join("d.sock");
        let victim = dir.join("victim");
        symlink(&victim, dir.join("d.sock.lock")).unwrap();
        assert!(BoundUnixSocket::bind(&dangling_sock).is_err());
        assert!(!victim.exists());
        assert!(!dangling_sock.exists());

        // Symlink to an existing file must also be refused.
        let existing_sock = dir.join("e.sock");
        let existing = dir.join("existing");
        std::fs::write(&existing, b"keep").unwrap();
        symlink(&existing, dir.join("e.sock.lock")).unwrap();
        assert!(BoundUnixSocket::bind(&existing_sock).is_err());
        assert!(!existing_sock.exists());

        // Non-regular lockfile path (directory) must be refused.
        let dir_sock = dir.join("dir.sock");
        std::fs::create_dir(dir.join("dir.sock.lock")).unwrap();
        assert!(BoundUnixSocket::bind(&dir_sock).is_err());

        // Path longer than `SUN_LEN` must fail before creating any `.lock` file.
        let long_name = format!("{}.sock", "y".repeat(120));
        let long_sock = dir.join(&long_name);
        let long_lock = dir.join(format!("{long_name}.lock"));
        assert!(BoundUnixSocket::bind(&long_sock).is_err());
        assert!(!long_lock.exists());

        let _ = std::fs::remove_dir_all(&dir);
    });
}

#[test]
fn connection_limit_accepts_full_capacity_and_rejects_excess_with_503() {
    use super::transport::{AcceptContext, MAX_CONCURRENT_REJECT_WRITERS, spawn_tcp_accept_loop};
    use axum::Router;
    use axum::routing::get;
    use std::io::{Read, Write};
    use std::net::TcpStream;
    use std::time::Duration;
    use tokio::net::TcpListener;
    use tokio::sync::{Semaphore, watch};

    let rt = tokio::runtime::Builder::new_multi_thread()
        .worker_threads(2)
        .enable_all()
        .build()
        .unwrap();
    let (addr, metrics, shutdown_tx, hard_close_tx, tcp_task, uds_handle) = rt.block_on(async {
        let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = listener.local_addr().unwrap();
        let app = Router::new().route("/ok", get(|| async { "ok" }));
        let conn_sem = Arc::new(Semaphore::new(2));
        let reject_sem = Arc::new(Semaphore::new(MAX_CONCURRENT_REJECT_WRITERS));
        let metrics = Arc::new(ServerMetrics::default());
        let (shutdown_tx, shutdown_rx) = watch::channel(false);
        let (hard_close_tx, hard_close_rx) = watch::channel(false);
        let accept_ctx = AcceptContext {
            app,
            conn_sem,
            reject_sem,
            max_connections: 2,
            metrics: metrics.clone(),
            shutdown_rx,
            hard_close_rx,
        };

        let tcp_task = spawn_tcp_accept_loop(listener, accept_ctx.clone());

        // An idle UDS listener sharing the same semaphore must not consume a connection permit.
        #[cfg(unix)]
        let uds_handle = {
            let dir = temp_socket_dir("connlim");
            let sock = dir.join("s.sock");
            let (uds_listener, uds_guard) = super::transport::BoundUnixSocket::bind(&sock).unwrap();
            let task = super::transport::spawn_uds_accept_loop(uds_listener, accept_ctx);
            Some((dir, uds_guard, task))
        };
        #[cfg(not(unix))]
        let uds_handle: Option<()> = None;

        (
            addr,
            metrics,
            shutdown_tx,
            hard_close_tx,
            tcp_task,
            uds_handle,
        )
    });

    let send_get = |stream: &mut TcpStream| -> String {
        stream
            .set_read_timeout(Some(Duration::from_secs(2)))
            .unwrap();
        stream
            .write_all(b"GET /ok HTTP/1.1\r\nHost: localhost\r\nConnection: keep-alive\r\n\r\n")
            .unwrap();
        let mut buf = [0u8; 512];
        let n = stream.read(&mut buf).unwrap();
        String::from_utf8_lossy(&buf[..n]).into_owned()
    };

    // Both permits are usable even with the idle UDS listener running.
    let mut c1 = TcpStream::connect(addr).unwrap();
    let r1 = send_get(&mut c1);
    assert!(r1.starts_with("HTTP/1.1 200 OK"), "r1={r1:?}");

    let mut c2 = TcpStream::connect(addr).unwrap();
    let r2 = send_get(&mut c2);
    assert!(r2.starts_with("HTTP/1.1 200 OK"), "r2={r2:?}");
    assert_eq!(metrics.active_connections.load(Ordering::Relaxed), 2);

    // A 3rd connection gets an immediate 503 with Retry-After and Connection: close.
    let mut c3 = TcpStream::connect(addr).unwrap();
    c3.set_read_timeout(Some(Duration::from_secs(2))).unwrap();
    c3.write_all(b"GET /ok HTTP/1.1\r\nHost: localhost\r\n\r\n")
        .unwrap();
    let mut r3_bytes = Vec::new();
    c3.read_to_end(&mut r3_bytes).unwrap();
    let r3 = String::from_utf8_lossy(&r3_bytes);
    assert!(
        r3.starts_with("HTTP/1.1 503 Service Unavailable"),
        "r3={r3:?}"
    );
    assert!(r3.contains("Retry-After: 1\r\n"), "r3={r3:?}");
    assert!(r3.contains("Connection: close\r\n"), "r3={r3:?}");
    assert!(r3.contains("\"code\":\"connection_limit\""), "r3={r3:?}");
    assert_eq!(metrics.connections_rejected.load(Ordering::Relaxed), 1);

    // Dropping one keep-alive connection frees a permit for the next client.
    drop(c1);
    let mut ok_after = false;
    for _ in 0..20 {
        let mut c4 = TcpStream::connect(addr).unwrap();
        let r4 = send_get(&mut c4);
        if r4.starts_with("HTTP/1.1 200 OK") {
            ok_after = true;
            break;
        }
        std::thread::sleep(Duration::from_millis(10));
    }
    assert!(ok_after, "freed slot must accept new connections");

    drop(c2);
    let _ = shutdown_tx.send(true);
    let _ = hard_close_tx.send(true);
    rt.block_on(async {
        tcp_task.await.unwrap();
        #[cfg(unix)]
        if let Some((dir, guard, task)) = uds_handle {
            task.await.unwrap();
            drop(guard);
            let _ = std::fs::remove_dir_all(&dir);
        }
    });
}

#[test]
fn tag_empty_override_artists_removes_predicted_artists_while_null_keeps_them() {
    use crate::tagger_caption::{TaggerVocabulary, render_caption};

    let empty_arr = parse_tag(r#"{"input": ["AAAA"], "override_artists": []}"#).unwrap();
    assert_eq!(
        empty_arr.caption_options.as_ref().unwrap().override_artists,
        Some(Vec::new())
    );

    let empty_str = parse_tag(r#"{"input": ["AAAA"], "override_artist_tag": ""}"#).unwrap();
    assert_eq!(
        empty_str.caption_options.as_ref().unwrap().override_artists,
        Some(Vec::new())
    );

    let null_val =
        parse_tag(r#"{"input": ["AAAA"], "include_caption": true, "override_artists": null}"#)
            .unwrap();
    assert_eq!(
        null_val.caption_options.as_ref().unwrap().override_artists,
        None
    );

    let omitted = parse_tag(r#"{"input": ["AAAA"], "include_caption": true}"#).unwrap();
    assert_eq!(
        omitted.caption_options.as_ref().unwrap().override_artists,
        None
    );

    let vocab = TaggerVocabulary::from_extra(
        &serde_json::json!({
            "tags": ["1girl", "alice", "orig", "some_artist", "highres", "rating:g"],
            "tags_split": [
                ["general", 1],
                ["character", 1],
                ["copyright", 1],
                ["artist", 1],
                ["meta", 1],
                ["rating", 1]
            ],
            "category_best_threshold": {"general": 0.3, "character": 0.3, "copyright": 0.3, "artist": 0.3, "meta": 0.3}
        }),
        6,
    )
    .unwrap();
    let probs = [0.95f32, 0.9, 0.9, 0.95, 0.1, 0.99];

    let rendered_empty = render_caption(
        &vocab,
        &probs,
        800,
        800,
        empty_arr.caption_options.as_ref().unwrap(),
    );
    assert!(!rendered_empty.text.contains("some artist"));
    assert!(rendered_empty.scored["artist"].is_empty());

    let rendered_null = render_caption(
        &vocab,
        &probs,
        800,
        800,
        null_val.caption_options.as_ref().unwrap(),
    );
    assert!(rendered_null.text.contains("@some artist"));
    assert_eq!(rendered_null.scored["artist"].len(), 1);
}

#[test]
fn router_middleware_attaches_request_id_and_counts_unmatched_routes() {
    use super::AppState;
    use super::budget::{DecodeBudget, DrainControl, IngressBudget};
    use super::models::ModelSet;
    use super::routes::build_router;
    use super::transport::{AcceptContext, MAX_CONCURRENT_REJECT_WRITERS, spawn_tcp_accept_loop};
    use std::io::{Read, Write};
    use std::net::TcpStream;
    use std::sync::atomic::AtomicUsize;
    use std::time::Duration;
    use tokio::net::TcpListener;
    use tokio::sync::{Semaphore, watch};

    let rt = tokio::runtime::Builder::new_multi_thread()
        .worker_threads(2)
        .enable_all()
        .build()
        .unwrap();
    let (addr, metrics, shutdown_tx, hard_close_tx, tcp_task) = rt.block_on(async {
        let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = listener.local_addr().unwrap();
        let metrics = Arc::new(ServerMetrics::default());
        let (drain, _drain_tx) = DrainControl::new();
        let state = Arc::new(AppState {
            models: Arc::new(ModelSet {
                gemma: None,
                siglip: None,
                tagger: None,
                siglip_seq_len: 1024,
            }),
            decode_pool: Arc::new(
                rayon::ThreadPoolBuilder::new()
                    .num_threads(1)
                    .build()
                    .unwrap(),
            ),
            work_queue: Arc::new(SharedWorkQueue::new()),
            ingress_budget: IngressBudget::new(1 << 20),
            decode_budget: DecodeBudget::new(1 << 20),
            tokenizer_permits: Arc::new(Semaphore::new(1)),
            queue_budget: QueueBudget::new(4, 1 << 20, 0),
            metrics: metrics.clone(),
            drain: Arc::new(drain),
            live_worker_groups: AtomicUsize::new(1),
            total_threads: 1,
            worker_group_count: 1,
            decode_threads: 1,
            numa_replicas: 1,
            siglip_seq_len: 1024,
            max_batch_size: 4,
            batch_window_ms: 0,
            max_body_bytes: 1 << 20,
            max_connections: 8,
            max_image_pixels: 1_000_000,
            max_audio_seconds: 30.0,
            max_samples_per_request: 16,
            request_timeout_ms: 0,
            slow_request_ms: 0,
        });
        let app = build_router(state);
        let (shutdown_tx, shutdown_rx) = watch::channel(false);
        let (hard_close_tx, hard_close_rx) = watch::channel(false);
        let accept_ctx = AcceptContext {
            app,
            conn_sem: Arc::new(Semaphore::new(8)),
            reject_sem: Arc::new(Semaphore::new(MAX_CONCURRENT_REJECT_WRITERS)),
            max_connections: 8,
            metrics: metrics.clone(),
            shutdown_rx,
            hard_close_rx,
        };
        let tcp_task = spawn_tcp_accept_loop(listener, accept_ctx);
        (addr, metrics, shutdown_tx, hard_close_tx, tcp_task)
    });

    let send_raw = |raw: &str| -> String {
        let mut s = TcpStream::connect(addr).unwrap();
        s.set_read_timeout(Some(Duration::from_secs(2))).unwrap();
        s.write_all(raw.as_bytes()).unwrap();
        let mut buf = Vec::new();
        s.read_to_end(&mut buf).unwrap();
        String::from_utf8_lossy(&buf).into_owned()
    };

    // Probe route echoes client X-Request-Id and does not count as unmatched.
    let probe = send_raw(
        "GET /health HTTP/1.1\r\nHost: localhost\r\nX-Request-Id: probe-req-1\r\nConnection: close\r\n\r\n",
    );
    assert!(probe.starts_with("HTTP/1.1 200 OK"), "probe={probe:?}");
    assert!(
        probe.contains("x-request-id: probe-req-1\r\n"),
        "probe={probe:?}"
    );
    assert_eq!(metrics.requests_not_found.load(Ordering::Relaxed), 0);

    // Unknown route gets an assigned X-Request-Id and increments `not_found`.
    let unknown = send_raw("GET /v1/nope HTTP/1.1\r\nHost: localhost\r\nConnection: close\r\n\r\n");
    assert!(
        unknown.starts_with("HTTP/1.1 404 Not Found"),
        "unknown={unknown:?}"
    );
    assert!(
        unknown.contains("x-request-id: r000001\r\n"),
        "unknown={unknown:?}"
    );
    assert_eq!(metrics.requests_not_found.load(Ordering::Relaxed), 1);

    // Wrong HTTP method (405) echoes client X-Request-Id and increments `not_found`.
    let wrong_method = send_raw(
        "GET /v1/embeddings HTTP/1.1\r\nHost: localhost\r\nX-Request-Id: bad-method-2\r\nConnection: close\r\n\r\n",
    );
    assert!(
        wrong_method.starts_with("HTTP/1.1 405 Method Not Allowed"),
        "wrong_method={wrong_method:?}"
    );
    assert!(
        wrong_method.contains("x-request-id: bad-method-2\r\n"),
        "wrong_method={wrong_method:?}"
    );
    assert_eq!(metrics.requests_not_found.load(Ordering::Relaxed), 2);

    // Matched route returning 404 model_not_found gets X-Request-Id without incrementing `not_found`.
    let vocab_404 = send_raw(
        "GET /v1/tagger/vocabulary HTTP/1.1\r\nHost: localhost\r\nX-Request-Id: vocab-3\r\nConnection: close\r\n\r\n",
    );
    assert!(
        vocab_404.starts_with("HTTP/1.1 404 Not Found"),
        "vocab_404={vocab_404:?}"
    );
    assert!(
        vocab_404.contains("x-request-id: vocab-3\r\n"),
        "vocab_404={vocab_404:?}"
    );
    assert_eq!(metrics.requests_not_found.load(Ordering::Relaxed), 2);

    // `/metrics` exposes the `not_found` request counter.
    let prom = send_raw("GET /metrics HTTP/1.1\r\nHost: localhost\r\nConnection: close\r\n\r\n");
    assert!(
        prom.contains("picurate_cpu_requests_total{status=\"not_found\"} 2\n"),
        "prom={prom:?}"
    );

    let _ = shutdown_tx.send(true);
    let _ = hard_close_tx.send(true);
    rt.block_on(async { tcp_task.await.unwrap() });
}
