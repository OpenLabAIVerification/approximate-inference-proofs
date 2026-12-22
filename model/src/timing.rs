//! Wall-clock spans for the artifact's side of the `ni` prover:
//! witness generation and instance loading. The same switch and behaviour as `bitz::timing`
//! (which the artifact's crates cannot depend on): off unless `BITZ_TIMING=1`; with it off a span
//! reads no clock and builds no label. Nothing here changes a computed value.

use std::sync::{Mutex, OnceLock};
use std::time::Instant;

static ENABLED: OnceLock<bool> = OnceLock::new();
static LOG: Mutex<Vec<(String, f64)>> = Mutex::new(Vec::new());

/// Whether `BITZ_TIMING=1`.
pub fn enabled() -> bool {
    *ENABLED.get_or_init(|| std::env::var("BITZ_TIMING").is_ok_and(|v| v == "1"))
}

/// Records its label's elapsed time when dropped.
#[must_use = "a span records when it is dropped"]
pub struct Span(Option<(String, Instant)>);

impl Drop for Span {
    fn drop(&mut self) {
        if let Some((label, t)) = self.0.take() {
            add(label, t.elapsed().as_secs_f64());
        }
    }
}

/// A span with a fixed label.
pub fn span(label: &str) -> Span {
    Span(enabled().then(|| (label.to_string(), Instant::now())))
}

/// A span whose label is built only when timing is on.
pub fn span_with(label: impl FnOnce() -> String) -> Span {
    Span(enabled().then(|| (label(), Instant::now())))
}

/// Add seconds under a label (summed over repeats).
pub fn add(label: String, secs: f64) {
    let mut log = LOG.lock().unwrap();
    match log.iter_mut().find(|(l, _)| *l == label) {
        Some((_, s)) => *s += secs,
        None => log.push((label, secs)),
    }
}

/// The spans so far, in first-occurrence order.
pub fn entries() -> Vec<(String, f64)> {
    LOG.lock().unwrap().clone()
}
