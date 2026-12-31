# unpii - Medical Text PII Masking (pseudonymization)

## Project Overview

High-performance Python library for masking PII in medical text documents at scale (millions of docs). This is pseudonymization, not anonymization: never use the word "anonymize" in the API or the docs. French is the complete language, English is regex-only (no word lists).
Rust core (PyO3/maturin) with rayon parallelism. Rules externalized in YAML.

## Architecture

- `crates/unpii-core/` — Pure Rust library (no Python/Polars dependency)
- `crates/unpii-python/` — cdylib: PyO3 bindings (`mask`, `find_spans`, `mask_batch`)
- `python/unpii/` — Python package (re-exports, `mask_series`/`mask_dataframe` wrappers)
- `python/unpii/bench.py` — `bench` / `bench_to_dataframe`: per-label detection metrics against annotated JSONL (`{"text", "spans": [{"start", "end", "label"}]}`), stdlib only. Beside the strict columns (same label, IoU), `masked` and `detected`/`spurious`/`precision_any` (a detection is spurious when it overlaps no annotated span at all) do not depend on the label: they are the ones to read for pseudonymization. `per_doc=` receives the counts (`COUNTS`) of each document, whose sums are the rows. `bench/convert_ai4privacy.py` produces that format from ai4privacy. `bench/annotate_privacy_filter.py` produces it from a folder of `.txt` files annotated locally by openai/privacy-filter (silver reference, needs `transformers>=5.6` + `torch`). `bench/llm_annote.py` produces it from the same kind of folder with an LLM behind an OpenAI-compatible server (qwen3 on LiteLLM, ollama; `--url`, `--port`, `--api-key`, `--model` or `LLM_URL`/`LLM_PORT`/`LLM_API_KEY`/`LLM_MODEL`): standalone, stdlib only, asks for the `unpii.groups` of `--lang` as `{text, label}` pairs and finds the offsets itself (`parse_entities`, `clean`, `locate`), one `.json` per document (`--workers` in parallel, an existing one is skipped so a run resumes), concatenated into the JSONL at the end (exit code 1 if documents are missing); the texts are sent to that server. `unpii.bench.score(data, detect, known)` is the same scoring for any detector; `bench/bench_eds_pseudo.py` uses it to print the `unpii bench` table for eds-pseudo alone (needs `edsnlp` + `eds-pseudo` + `torch`); `bench/bench_openai.py` does the same for openai/privacy-filter, reusing `decode`/`viterbi` from `annotate_privacy_filter.py` (needs `transformers>=5.6` + `torch`); `bench/bench_openmed.py` does it for OpenMed (`openmed.extract_pii`, default model of `--lang`), and with `-o` annotates a folder of `.txt` files as JSONL instead (needs `openmed[hf]`, Python >= 3.11.5); `bench/bench_presidio.py` does it for Microsoft Presidio (`AnalyzerEngine` with its predefined recognizers of `--lang` and a spaCy model, contained results dropped as its anonymizer does; needs `presidio-analyzer` + the spaCy model wheel). `bench/bench_all.py FILE` compares all of them (`CONFIGS`: unpii standard/paranoid, presidio, eds-rules, eds-hybrid, openmed-large, openai) in one table: `TOTAL` detection row plus docs/s, measured once per tool with its batch run (its batch API; for openai, model and Viterbi decoding on batches, `load_model` / `viterbi_batch`), one document at a time only when that run fails (`batch` column: `yes`/`no`; median and quartiles over `--repeat` passes). Each tool gets its best settings, found the same way for all: the fastest of `BATCH_SIZES` on the first `SWEEP_DOCS` documents (`best_batch_size`; a size that fails, out of GPU memory, ends the search; `--batch-size` sets one size for all), and the start of the worker processes (Presidio, edsnlp: `starts_workers`) measured on one document (`start s`) and taken out of every pass; such a tool is timed on passes of at least `MIN_STARTS` times that start, the documents repeated as needed (`copies_for_start`, `copies` in the report), for the batch sizes too. edsnlp beside a GPU takes its CPU workers and largest batch from the table of its documentation by GPU memory (`eds_gpu_sizing`). `TOKENIZERS_PARALLELISM=false` only for edsnlp; each configuration runs in its own `uv run --with ...` subprocess (`--worker`), reusing the `load`/`to_spans` of the per-tool scripts. `-o FILE` also writes a JSON report (full results per label, every timed pass, package versions, model, machine, options, unpii commit, size of the documents; counts only, no document text), rewritten after each tool, and beside it `<FILE stem>.docs.jsonl`, the counts per document of each tool (one line per tool, for a bootstrap over documents). Each worker logs its progress on stderr (`[bench] ` lines: command, model loading, scored pass every 10 s, each timed pass), shown live by the orchestrator and kept in the report (`log`). `--timeout SECONDS` stops a tool that runs longer, with its worker processes (own session, `stop_group`), and reports it as failed with its last step; no limit by default. Presidio gets `n_process` = one per `PRESIDIO_GB_PER_PROCESS` GB of available memory, at most `--workers` (explicit `--workers` taken as given): spaCy waits for ever for an `n_process` worker that was killed.
- `python/unpii/cli/` — `unpii` command (argparse, entry point `unpii.cli:main`). One subcommand = one module exposing `add_parser(subparsers)` and `run(args) -> int`, registered in `COMMANDS` (`mask`, `spans`, `bench`). Heavy imports go inside `run`.
- `lang/fr/` — French rules (rules.yaml, names.txt, cities.txt, regions.txt, countries.txt, common_words.txt, whitelist.txt)
- `lang/en/` — English rules (rules.yaml only, no word lists: PERSON, BIRTH_DATE, LOCATION, PHONE, EMAIL, DATE, IBAN, URL). Street/title abbreviations are deliberately case-sensitive or restricted (MS, MR, CT, Dr are medical terms).
- `tests/python/` — pytest test suite

## Build & Test

```bash
cargo test -p unpii-core
uv sync
uv run maturin develop --release  # without --release: a debug build, 14 times slower
uv run pytest tests/python/ -v
```

## Key Design Decisions

### Rules & Data
- Rules in YAML (`lang/<code>/rules.yaml`), keyword lists in plain text files — all embedded in binary via `include_str!()`, zero I/O at runtime.
- A language declares only the groups it supports; `Engine::groups()` / `unpii.groups(lang)` lists them. Never hardcode the group list (the CLI validates `--ignore` against it).
- A keyword file referenced in rules.yaml but not embedded is a build error of the engine.
- Each group (PERSON, PHONE, EMAIL, DATE, BIRTH_DATE, LOCATION, ZIP_CODE, SSN, IBAN, URL, NUMBER) has `standard` and `paranoid` levels. Paranoid is a superset of standard.
- Blacklist files (names.txt, cities.txt) are per-group. Whitelist (whitelist.txt) is global.
- Blacklist matching depends on the mode. Standard: the word must start with a capital letter in the text (`Martin`, `MARTIN`, not `martin`), and a word listed in `common_words_files` (root key of rules.yaml; names/cities that are also ordinary words: `bonne`, `passage`) is skipped at the start of a sentence or line. Paranoid: case-insensitive, no exception. `extra` words are always case-insensitive.
- A PERSON list hit takes the capitalized words that follow it on the same line, up to two, in both modes (`Interne : Adrien Leclerc`, `Sabine De Sousa`). In standard this is done in the engine after the whitelist: not over a whitelisted word, not before a field label (`Zoé Sexe : F`), and not when the hit lies inside a longer detection of another group (`Sierra Leone`). Standard also takes the all-uppercase word just before the hit on the same line (`SCHUTZ Sacha`, format `NOM Prénom`), unless that word is whitelisted, detected as another group (`BREST Adrien`), or the hit itself is all in capitals (`HOPITAL DE MASSY`: a line of capitals says nothing).
- Paranoid favours recall on names over everything else: a PERSON list hit takes the capitalized words that follow it (`Roger Zzyx`, `Roger B.`), and a title masks the next word whatever its case, then the capitalized words, then one lowercase word after two name words or a particle (`docteur bouton`, `Mme Le coz`, `Dr Anna Gomez aparicio`). Judge it on the `masked` column of the bench, not on precision.
- Standard rules beyond the lists rely on an explicit label, never on the shape alone: identifiers are `NUMBER` only after `IPP`/`IEP`/`N° de séjour`/`Dossier :`… (bare digit runs are paranoid), a 10-digit number with an unknown prefix is a `PHONE` only after `Tél`/`Fax`/`Portable`, a person field (`Patient :`, `Personne de confiance :`, `Dicté par`) or a signature line (name + `, Interne des Hôpitaux` / function on the next line) needs two capitalized words, and an address without a known street type is taken only when anchored on the zip code (`Adresse : … 76170`, `83 petite rue X\n57950 Y`). When a title follows the label, the regex matches without capturing so the title rule alone applies (`Signataire : Dr <PERSON>`).
- Short dates (DD/MM, year alone, month alone) need a leading date word in standard (`le 18/07`, `en 2018`); the bare forms are paranoid only (`8/10` is usually a score, `2000` a lab value).

### Capture Convention
- No capturing group `()` in regex → mask the entire match.
- With capturing groups → mask only the captured groups (not `(?:...)`).
- The regex itself carries the masking intent, no extra config needed.

### Engine
- Embedded languages are listed in the static `LANGUAGES` table (`engine.rs`), each with its own `OnceLock<Engine>`: YAML parsed, regex compiled, Aho-Corasick built once per language at first use, `&'static` thereafter.
- `Engine::for_lang(code)` selects the engine (case-insensitive, unknown code → `Err`); `Engine::default_engine()` is `fr`. No global "current language": the language is a per-call `lang=` parameter (Python) / `--lang` (CLI).
- Adding a language = `lang/<code>/` + one entry in `LANGUAGES`.

### DataFrame Integration
- No Polars expression plugin. Instead: `mask_batch` (Rust/PyO3) processes `Vec<Option<String>>` with rayon parallelism.
- Python wrappers `mask_series` and `mask_dataframe` convert Polars Series to lists, call `mask_batch`, wrap results back.
- Polars is an optional dependency — `mask` and `mask_batch` work without it.

### Masking Pipeline
1. Regex detection (per group, per mode)
2. Blacklist (Aho-Corasick) → additional spans (capitalized words only in standard, see above)
3. Whitelist (Aho-Corasick) → remove spans overlapping whitelisted words, except spans of standard regex patterns (explicit context: `Dr Bouchard`, `Nom : Fournier` stay masked)
4. Filter by `ignore_groups`
5. Resolve overlapping spans: merged into their union (no detected character is ever left unmasked), category of the longest
6. Mask each span: the text given for its group in `replacements` if any, else `*****` or `<CATEGORY>`. Neighbouring spans of a replaced group separated only by spaces get one replacement (`Jean Dupont` → `Dupont`).

## Python API

```python
import unpii

unpii.mask("Dr Martin au 06 12 34 56 78")
unpii.mask(text, style="stars", mode="paranoid", ignore_groups=["PHONE"])
unpii.mask(text, extra=["Dupont"])  # custom words → <PII>
unpii.mask(text, replacements={"PERSON": "Dupont"})  # fixed text instead of <PERSON>; other groups follow style; "PII" = extra words; unknown group → ValueError (also mask_batch, mask_series, mask_dataframe, CLI --replace GROUP=TEXT)
unpii.find_spans(text)  # dry-run, returns list[Span]
unpii.mask(text, lang="en")  # lang= on every function, default "fr"; unknown → ValueError
unpii.languages()       # ["fr", "en"]
unpii.groups("en")      # groups declared by that language

# DataFrame
df = unpii.mask_dataframe(df, "text")
df = unpii.mask_dataframe(df, "text", mask_from_columns=["nom", "ville"], extra=["Dupont"])
```

## Dependencies

**unpii-core**: `regex`, `aho-corasick`, `serde`, `serde_yaml`
**unpii-python**: `unpii-core`, `pyo3`, `rayon`

## Rust Regex Crate Limitations
- No backreferences or variable-length lookbehinds.
- Use non-capturing groups `(?:...)` and structure regex so the match/captures are exactly what to mask.
