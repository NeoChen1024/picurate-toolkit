use super::*;

#[test]
fn internal_stop_on_compute_panic_still_reports_unexpected_termination() {
    // Guards `RI-02`: setting `stop` inside the coordinator when a compute thread dies and
    // closes `pre_rx` must NOT suppress `PipelineState`'s error reporting (only `shutdown()`
    // sets `user_cancelled`).
    let stop = Arc::new(AtomicBool::new(false));
    let completed = Arc::new(AtomicBool::new(false));
    let (out_tx, out_rx) = sync_channel::<u32>(2);
    let stop_worker = Arc::clone(&stop);
    let completed_worker = Arc::clone(&completed);

    let worker = thread::spawn(move || {
        let (pre_tx, pre_rx) = sync_channel::<u32>(1);
        let compute = thread::spawn(move || {
            let _ = pre_rx.recv();
            panic!("simulated compute worker panic");
        });
        let _ = pre_tx.send(1);
        // Wait for compute thread to panic and drop `pre_rx`, causing `pre_tx.send` to fail.
        let _ = compute.join();
        assert!(pre_tx.send(2).is_err());
        stop_worker.store(true, Ordering::Release);
        drop(out_tx);
        // `all_ok` is false, so `completed_worker` is not set.
        let _ = completed_worker;
    });

    let state = PipelineState::new(out_rx, stop, completed, worker);
    match state.poll_item(Duration::from_secs(5)) {
        RecvPoll::Item(Err(err)) => {
            assert!(err.to_string().contains("terminated unexpectedly"));
        }
        other => panic!(
            "expected Item(Err), got unexpected poll variant ({:?})",
            matches!(other, RecvPoll::Eof)
        ),
    }
}
