//! Wall-clock spans of the prover, for profiling.
//!
//! Off unless the environment variable `BITZ_TIMING=1` is set when the process first asks; then
//! every [`span`] adds its elapsed seconds to a global list under its label, summed over repeats,
//! in the order labels first occur. With the variable unset a span is one cached load and no
//! clock read, and the label closure is not called. Nothing here touches the transcript.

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

fn add(label: String, secs: f64) {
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

/// Empty the list (between runs in one process).
pub fn reset() {
    LOG.lock().unwrap().clear();
}

/// The spans as a JSON object, or `null` when off. `serde_json` sorts the keys; the labels carry
/// numeric prefixes so that the sorted order is the prover's.
pub fn json() -> serde_json::Value {
    if !enabled() {
        return serde_json::Value::Null;
    }
    serde_json::Value::Object(entries().into_iter().map(|(l, s)| (l, serde_json::json!((s * 1e4).round() / 1e4))).collect())
}
