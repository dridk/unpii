use std::sync::atomic::{AtomicUsize, Ordering};

use std::collections::HashMap;
use std::ffi::CString;

use pyo3::exceptions::{PyRuntimeError, PyRuntimeWarning, PyValueError};
use pyo3::prelude::*;
use rayon::prelude::*;
use unpii_core::{Engine, MaskMode, MaskOptions, PiiCategory, Span};

/// 0 means use all available cores (rayon default).
static MAX_THREADS: AtomicUsize = AtomicUsize::new(0);

/// Python-visible Span object
#[pyclass(name = "Span")]
#[derive(Clone)]
struct PySpan {
    #[pyo3(get)]
    start: usize,
    #[pyo3(get)]
    end: usize,
    #[pyo3(get)]
    category: String,
}

#[pymethods]
impl PySpan {
    fn __repr__(&self) -> String {
        format!(
            "Span(start={}, end={}, category=\"{}\")",
            self.start, self.end, self.category
        )
    }
}

impl From<Span> for PySpan {
    fn from(s: Span) -> Self {
        PySpan {
            start: s.start,
            end: s.end,
            category: s.category.placeholder().trim_matches('<').trim_matches('>').to_string(),
        }
    }
}

/// Label of the spans produced by `extra` words.
const EXTRA_LABEL: &str = "PII";

fn parse_opts(
    engine: &Engine,
    style: &str,
    mode: &str,
    ignore_groups: Option<Vec<String>>,
    extra: Option<Vec<String>>,
    replacements: Option<HashMap<String, String>>,
) -> PyResult<MaskOptions> {
    let mask_mode = MaskMode::from_str(style);
    let paranoid = mode == "paranoid";
    let ignore = ignore_groups
        .unwrap_or_default()
        .iter()
        .map(|s| PiiCategory::from_label(s))
        .collect();

    Ok(MaskOptions {
        mode: mask_mode,
        paranoid,
        ignore_groups: ignore,
        extra: extra.unwrap_or_default(),
        replacements: parse_replacements(engine, replacements.unwrap_or_default())?,
    })
}

/// Keys are group labels (case-insensitive) of the language, or `PII` for the
/// `extra` words. An unknown key is a `ValueError`: a typo must not be silent.
fn parse_replacements(
    engine: &Engine,
    replacements: HashMap<String, String>,
) -> PyResult<HashMap<PiiCategory, String>> {
    let mut out = HashMap::with_capacity(replacements.len());
    for (label, text) in replacements {
        let category = PiiCategory::from_label(&label);
        let known = engine.groups().contains(&category) || category.label() == EXTRA_LABEL;
        if !known {
            let mut available: Vec<String> = engine.groups().iter().map(|c| c.label()).collect();
            available.push(EXTRA_LABEL.to_string());
            return Err(PyValueError::new_err(format!(
                "unknown group {:?} in replacements (available: {})",
                label,
                available.join(", ")
            )));
        }
        out.insert(category, text);
    }
    Ok(out)
}

/// Engine of an embedded language; an unknown code is a `ValueError`.
fn engine_for(lang: &str) -> PyResult<&'static Engine> {
    Engine::for_lang(lang).map_err(PyValueError::new_err)
}

/// A panic in the engine becomes a regular `RuntimeError` (catchable with
/// `except Exception`) instead of pyo3's `PanicException`.
fn internal_error(msg: String) -> PyErr {
    PyRuntimeError::new_err(format!("unpii internal error: {msg}"))
}

#[pyfunction]
#[pyo3(signature = (text, *, style="placeholder", mode="standard", ignore_groups=None, extra=None, lang="fr", replacements=None))]
fn mask(
    text: &str,
    style: &str,
    mode: &str,
    ignore_groups: Option<Vec<String>>,
    extra: Option<Vec<String>>,
    lang: &str,
    replacements: Option<HashMap<String, String>>,
) -> PyResult<String> {
    let engine = engine_for(lang)?;
    let opts = parse_opts(engine, style, mode, ignore_groups, extra, replacements)?;
    engine.try_mask(text, &opts).map_err(internal_error)
}

#[pyfunction]
#[pyo3(signature = (text, *, mode="standard", ignore_groups=None, extra=None, lang="fr"))]
fn find_spans(
    text: &str,
    mode: &str,
    ignore_groups: Option<Vec<String>>,
    extra: Option<Vec<String>>,
    lang: &str,
) -> PyResult<Vec<PySpan>> {
    let engine = engine_for(lang)?;
    let opts = parse_opts(engine, "placeholder", mode, ignore_groups, extra, None)?;
    let spans = engine.try_find_spans(text, &opts).map_err(internal_error)?;

    // Build byte-offset → char-offset lookup table
    let mut byte_to_char = vec![0usize; text.len() + 1];
    for (char_idx, (byte_idx, _)) in text.char_indices().enumerate() {
        byte_to_char[byte_idx] = char_idx;
    }
    let total_chars = text.chars().count();
    byte_to_char[text.len()] = total_chars;

    Ok(spans
        .into_iter()
        .map(|s| {
            let char_start = byte_to_char[s.start];
            let char_end = byte_to_char[s.end];
            PySpan {
                start: char_start,
                end: char_end,
                category: s.category.placeholder().trim_matches('<').trim_matches('>').to_string(),
            }
        })
        .collect())
}

#[pyfunction]
#[pyo3(signature = (texts, *, mask_from_columns=None, extra=None, style="placeholder", mode="standard", ignore_groups=None, lang="fr", replacements=None))]
#[allow(clippy::too_many_arguments)]
fn mask_batch(
    py: Python<'_>,
    texts: Vec<Option<String>>,
    mask_from_columns: Option<Vec<Vec<Option<String>>>>,
    extra: Option<Vec<String>>,
    style: &str,
    mode: &str,
    ignore_groups: Option<Vec<String>>,
    lang: &str,
    replacements: Option<HashMap<String, String>>,
) -> PyResult<Vec<Option<String>>> {
    let engine = engine_for(lang)?;
    let base_opts = parse_opts(engine, style, mode, ignore_groups, extra, replacements)?;
    let mask_cols = mask_from_columns.unwrap_or_default();

    let results = py.allow_threads(|| {
        // Per row: Ok(None) for a null input, Err(msg) when the engine panicked.
        let do_parallel = || -> Vec<Result<Option<String>, String>> {
            if mask_cols.is_empty() {
                texts
                    .par_iter()
                    .map(|opt_val| {
                        opt_val
                            .as_deref()
                            .map(|value| engine.try_mask(value, &base_opts))
                            .transpose()
                    })
                    .collect()
            } else {
                texts
                    .par_iter()
                    .enumerate()
                    .map(|(idx, opt_val)| {
                        opt_val
                            .as_deref()
                            .map(|value| {
                                let mut opts = base_opts.clone();
                                for col in &mask_cols {
                                    if let Some(Some(word)) = col.get(idx) {
                                        if !word.is_empty() {
                                            opts.extra.push(word.clone());
                                        }
                                    }
                                }
                                engine.try_mask(value, &opts)
                            })
                            .transpose()
                    })
                    .collect()
            }
        };

        let n = MAX_THREADS.load(Ordering::Relaxed);
        if n > 0 {
            let pool = rayon::ThreadPoolBuilder::new()
                .num_threads(n)
                .build()
                .expect("Failed to build rayon thread pool");
            pool.install(do_parallel)
        } else {
            do_parallel()
        }
    });

    // A failed row becomes None (never the unmasked text), the rest of the batch is kept.
    let mut failed: Vec<(usize, String)> = Vec::new();
    let out: Vec<Option<String>> = results
        .into_iter()
        .enumerate()
        .map(|(idx, res)| match res {
            Ok(value) => value,
            Err(msg) => {
                failed.push((idx, msg));
                None
            }
        })
        .collect();

    if let Some((_, first_msg)) = failed.first() {
        let shown: Vec<String> = failed.iter().take(10).map(|(i, _)| i.to_string()).collect();
        let more = if failed.len() > shown.len() { ", ..." } else { "" };
        let msg = format!(
            "unpii: {} text(s) could not be masked and were replaced by None \
             (row index: {}{}). First error: {}",
            failed.len(),
            shown.join(", "),
            more,
            first_msg
        );
        let msg = CString::new(msg.replace('\0', " ")).expect("NUL bytes were removed");
        PyErr::warn(py, &py.get_type::<PyRuntimeWarning>(), &msg, 1)?;
    }

    Ok(out)
}

#[pyfunction]
#[pyo3(signature = (n,))]
fn set_max_threads(n: usize) -> PyResult<()> {
    MAX_THREADS.store(n, Ordering::Relaxed);
    Ok(())
}

#[pyfunction]
fn get_max_threads() -> usize {
    MAX_THREADS.load(Ordering::Relaxed)
}

/// Codes of the languages embedded in the library.
#[pyfunction]
fn languages() -> Vec<&'static str> {
    Engine::languages()
}

/// PII groups a language can detect, sorted.
#[pyfunction]
#[pyo3(signature = (lang="fr"))]
fn groups(lang: &str) -> PyResult<Vec<String>> {
    Ok(engine_for(lang)?.groups().iter().map(|c| c.label()).collect())
}

#[pymodule]
fn unpii(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_function(wrap_pyfunction!(mask, m)?)?;
    m.add_function(wrap_pyfunction!(find_spans, m)?)?;
    m.add_function(wrap_pyfunction!(mask_batch, m)?)?;
    m.add_function(wrap_pyfunction!(languages, m)?)?;
    m.add_function(wrap_pyfunction!(groups, m)?)?;
    m.add_function(wrap_pyfunction!(set_max_threads, m)?)?;
    m.add_function(wrap_pyfunction!(get_max_threads, m)?)?;
    m.add_class::<PySpan>()?;
    Ok(())
}
