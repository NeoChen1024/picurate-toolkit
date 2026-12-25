use super::*;
use crate::runtime::build_worker_groups;
use image::{ExtendedColorType, ImageEncoder};
use std::path::PathBuf;

const FILE_COUNT: usize = 12;
const BATCH_SIZE: usize = 2;
const POLL_TIMEOUT: Duration = Duration::from_secs(60);

/// A directory of small PNG files that is removed when the value is dropped.
struct ImageDir {
    dir: PathBuf,
    paths: Vec<String>,
}

impl ImageDir {
    fn new(label: &str) -> Self {
        let dir =
            std::env::temp_dir().join(format!("picurate-batch-io-{}-{label}", std::process::id()));
        fs::create_dir_all(&dir).unwrap();
        let mut paths = Vec::with_capacity(FILE_COUNT);
        for index in 0..FILE_COUNT {
            let mut png = Vec::new();
            image::codecs::png::PngEncoder::new(&mut png)
                .write_image(&[index as u8; 4 * 4 * 3], 4, 4, ExtendedColorType::Rgb8)
                .unwrap();
            let path = dir.join(format!("{index:02}.png"));
            fs::write(&path, png).unwrap();
            paths.push(path.to_str().unwrap().to_owned());
        }
        Self { dir, paths }
    }
}

impl Drop for ImageDir {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.dir);
    }
}

/// What a consumer sees until the end of the stream.
#[derive(Debug, Default)]
struct Drained {
    files: usize,
    errors: Vec<String>,
}

fn drain<T>(state: &PipelineState<T>, mut count_files: impl FnMut(T) -> usize) -> Drained {
    let mut seen = Drained::default();
    loop {
        match state.poll_item(POLL_TIMEOUT) {
            RecvPoll::Item(Ok(item)) => seen.files += count_files(item),
            RecvPoll::Item(Err(err)) => seen.errors.push(err.to_string()),
            RecvPoll::Eof => return seen,
            RecvPoll::Timeout => panic!("pipeline stalled after {seen:?}"),
        }
    }
}

/// Run the stream pipeline with a compute callback that panics on batch `panic_on_batch`.
fn run_stream(label: &str, group_count: usize, panic_on_batch: Option<usize>) -> Drained {
    let images = ImageDir::new(label);
    let groups = build_worker_groups(group_count, group_count).unwrap();
    assert_eq!(groups.len(), group_count);
    let batches = AtomicUsize::new(0);
    let state = spawn_stream_pipeline(
        images.paths.clone(),
        groups,
        vec![Arc::new(())],
        vec![0; group_count],
        BATCH_SIZE,
        1,
        4,
        2,
        "test-stream-decode",
        AlphaPolicy::CompositeGrey128,
        |image: &RgbImage| Ok(image.rgb.len()),
        |_model: &(), metas: Vec<DecodedFileMeta>, failures: Vec<FileFailure>| {
            metas.len() + failures.len()
        },
        move |_model: &(),
              _group: &WorkerGroup,
              _cancel: Arc<AtomicBool>,
              metas: Vec<DecodedFileMeta>,
              _items: Vec<usize>,
              failures: Vec<FileFailure>| {
            if Some(batches.fetch_add(1, Ordering::SeqCst)) == panic_on_batch {
                panic!("simulated compute panic");
            }
            Ok(metas.len() + failures.len())
        },
    )
    .unwrap();
    drain(&state, |batch| batch.unwrap())
}

#[test]
fn stream_pipeline_reports_a_dead_compute_thread_instead_of_a_clean_end() {
    // One compute thread: its death closes the batch queue and stops the coordinator early.
    // Two compute threads: the survivor drains the queue, so only the join result shows the loss.
    for group_count in [1, 2] {
        let label = format!("stream-panic-{group_count}");
        let seen = run_stream(&label, group_count, Some(1));
        assert!(
            seen.files < FILE_COUNT,
            "{group_count} groups: the batch of the dead thread cannot be delivered: {seen:?}"
        );
        assert_eq!(seen.errors.len(), 1, "{group_count} groups: {seen:?}");
        assert!(
            seen.errors[0].contains("terminated unexpectedly"),
            "{group_count} groups: {seen:?}"
        );
    }
}

#[test]
fn stream_pipeline_without_a_fault_delivers_every_file_and_ends_cleanly() {
    for group_count in [1, 2] {
        let seen = run_stream(&format!("stream-clean-{group_count}"), group_count, None);
        assert_eq!(seen.files, FILE_COUNT, "{group_count} groups");
        assert!(seen.errors.is_empty(), "{group_count} groups: {seen:?}");
    }
}

#[test]
fn prefetch_pipeline_reports_a_dead_coordinator_and_ends_cleanly_without_a_fault() {
    for panic_on_batch in [Some(1), None] {
        let images = ImageDir::new(&format!("prefetch-{}", panic_on_batch.is_some()));
        let batches = AtomicUsize::new(0);
        let state = spawn_prefetch_pipeline(
            images.paths.clone(),
            BATCH_SIZE,
            2,
            1,
            2,
            "test-prefetch-decode",
            "test",
            AlphaPolicy::CompositeGrey128,
            |image: &RgbImage| Ok(image.rgb.len()),
            move |metas: Vec<DecodedFileMeta>, _items: Vec<usize>, failures: Vec<FileFailure>| {
                if Some(batches.fetch_add(1, Ordering::SeqCst)) == panic_on_batch {
                    panic!("simulated batch assembly panic");
                }
                metas.len() + failures.len()
            },
        )
        .unwrap();
        let seen = drain(&state, |files| files);
        if panic_on_batch.is_some() {
            assert!(seen.files < FILE_COUNT, "{seen:?}");
            assert_eq!(seen.errors.len(), 1, "{seen:?}");
            assert!(
                seen.errors[0].contains("terminated unexpectedly"),
                "{seen:?}"
            );
        } else {
            assert_eq!(seen.files, FILE_COUNT);
            assert!(seen.errors.is_empty(), "{seen:?}");
        }
    }
}
