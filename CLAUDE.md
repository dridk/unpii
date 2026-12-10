# unpii - Medical Text Anonymization

## Project Overview

High-performance Python library for anonymizing medical text documents at scale (millions of docs). French is the complete language, English is regex-only (no word lists).
Rust core (PyO3/maturin) with rayon parallelism. Rules externalized in YAML.

## Architecture

- `crates/unpii-core/` — Pure Rust library (no Python/Polars dependency)
- `crates/unpii-python/` — cdylib: PyO3 bindings (`mask`, `find_spans`, `mask_batch`)
- `python/unpii/` — Python package (re-exports, `mask_series`/`mask_dataframe` wrappers)
- `python/unpii/cli/` — `unpii` command (argparse, entry point `unpii.cli:main`). One subcommand = one module exposing `add_parser(subparsers)` and `run(args) -> int`, registered in `COMMANDS` (`anonymize`, `spans`; `bench` planned). Heavy imports go inside `run`.
- `lang/fr/` — French rules (rules.yaml, names.txt, cities.txt, regions.txt, whitelist.txt)
- `lang/en/` — English rules (rules.yaml only, no word lists: PERSON, BIRTH_DATE, LOCATION, PHONE, EMAIL, DATE, IBAN, URL). Street/title abbreviations are deliberately case-sensitive or restricted (MS, MR, CT, Dr are medical terms).
- `tests/python/` — pytest test suite

## Build & Test

```bash
cargo test -p unpii-core
uv sync
uv run maturin develop
uv run pytest tests/python/ -v
```

## Key Design Decisions

### Rules & Data
- Rules in YAML (`lang/<code>/rules.yaml`), keyword lists in plain text files — all embedded in binary via `include_str!()`, zero I/O at runtime.
- A language declares only the groups it supports; `Engine::groups()` / `unpii.groups(lang)` lists them. Never hardcode the group list (the CLI validates `--ignore` against it).
- A keyword file referenced in rules.yaml but not embedded is a build error of the engine.
- Each group (PERSON, PHONE, EMAIL, DATE, BIRTH_DATE, LOCATION, ZIP_CODE, SSN, IBAN, URL, NUMBER) has `standard` and `paranoid` levels. Paranoid is a superset of standard.
- Blacklist files (names.txt, cities.txt) are per-group. Whitelist (whitelist.txt) is global.

### Capture Convention
- No capturing group `()` in regex → mask the entire match.
- With capturing groups → mask only the captured groups (not `(?:...)`).
- The regex itself carries the masking intent, no extra config needed.

### Engine
- Embedded languages are listed in the static `LANGUAGES` table (`engine.rs`), each with its own `OnceLock<Engine>`: YAML parsed, regex compiled, Aho-Corasick built once per language at first use, `&'static` thereafter.
- `Engine::for_lang(code)` selects the engine (case-insensitive, unknown code → `Err`); `Engine::default_engine()` is `fr`. No global "current language": the language is a per-call `lang=` parameter (Python) / `--lang` (CLI).
- Adding a language = `lang/<code>/` + one entry in `LANGUAGES`.

### DataFrame Integration
- No Polars expression plugin. Instead: `anonymize_batch` (Rust/PyO3) processes `Vec<Option<String>>` with rayon parallelism.
- Python wrappers `anonymize_series` and `anonymize_dataframe` convert Polars Series to lists, call `anonymize_batch`, wrap results back.
- Polars is an optional dependency — `anonymize` and `anonymize_batch` work without it.

### Masking Pipeline
1. Regex detection (per group, per mode)
2. Blacklist (Aho-Corasick) → additional spans
3. Whitelist (Aho-Corasick) → remove spans overlapping whitelisted words
4. Filter by `ignore_groups`
5. Resolve overlapping spans (keep longest)
6. Mask from end to start (`*****` or `<CATEGORY>`)

## Python API

```python
import unpii

unpii.anonymize("Dr Martin au 06 12 34 56 78")
unpii.anonymize(text, style="stars", mode="paranoid", ignore_groups=["PHONE"])
unpii.anonymize(text, mask=["Dupont"])  # custom words → <PII>
unpii.find_spans(text)  # dry-run, returns list[Span]
unpii.anonymize(text, lang="en")  # lang= on every function, default "fr"; unknown → ValueError
unpii.languages()       # ["fr", "en"]
unpii.groups("en")      # groups declared by that language

# DataFrame
df = unpii.anonymize_dataframe(df, "text")
df = unpii.anonymize_dataframe(df, "text", mask_from_columns=["nom", "ville"], mask=["Dupont"])
```

## Dependencies

**unpii-core**: `regex`, `aho-corasick`, `serde`, `serde_yaml`
**unpii-python**: `unpii-core`, `pyo3`, `rayon`

## Rust Regex Crate Limitations
- No backreferences or variable-length lookbehinds.
- Use non-capturing groups `(?:...)` and structure regex so the match/captures are exactly what to mask.
