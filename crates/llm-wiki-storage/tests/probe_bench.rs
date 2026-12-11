//! Measurement for the FTS5 availability probe. Not part of the normal suite.
//!
//! Baseline before the process-level cache: 5_000 calls in 795 ms
//! (~159 µs/call, release). After the cache: 5_000 calls in 1.2 µs.
//!
//! Run with:
//! cargo test -p llm-wiki-storage --test probe_bench --release -- --ignored --nocapture

use std::time::Instant;

#[test]
#[ignore = "benchmark; run with --release --ignored --nocapture"]
fn bench_probe_fts5() {
    let conn = llm_wiki_storage::open_in_memory().unwrap();
    assert!(llm_wiki_storage::probe_fts5(&conn));

    let iterations = 5_000;
    let started = Instant::now();
    for _ in 0..iterations {
        assert!(llm_wiki_storage::probe_fts5(&conn));
    }
    let elapsed = started.elapsed();
    println!(
        "probe_fts5: {iterations} calls in {elapsed:?} => {:?}/call",
        elapsed / iterations
    );
}
