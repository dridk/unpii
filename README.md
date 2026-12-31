# unpii

[![PyPI](https://img.shields.io/pypi/v/unpii?style=flat-square&color=0d5ba6)](https://pypi.org/project/unpii/)
[![Python 3.10+](https://img.shields.io/badge/python-3.10%2B-0d5ba6?style=flat-square&logo=python&logoColor=white)](https://pypi.org/project/unpii/)
[![Build status](https://img.shields.io/github/actions/workflow/status/dridk/unpii/ci.yml?style=flat-square&branch=main&label=build)](https://github.com/dridk/unpii/actions/workflows/ci.yml)
![Built with Rust](https://img.shields.io/badge/built%20with-Rust-0d5ba6?style=flat-square&logo=rust&logoColor=white)
[![License: MIT](https://img.shields.io/badge/license-MIT-0d5ba6?style=flat-square)](#license)

**Strip personal data out of medical text. Fast enough for millions of documents.**

LLMs are good at masking personal data, but far too slow and costly to run over millions of documents.
`unpii` takes the opposite route: a set of regex rules and dictionaries, compiled once and run by a
Rust core on every CPU core. No model, no GPU, and a whole data warehouse goes through quickly.

```bash
echo "Dr Martin né le 12/03/1945, joignable au 06 12 34 56 78" | uvx unpii mask
# → Dr <PERSON> né le <BIRTH_DATE>, joignable au <PHONE>
```

- **Fast**: a Rust core that spreads the work over every CPU core.
- **No LLM**: only regex rules and predefined word lists. No model, no GPU, no network.
- **Medical whitelist**: terms like *Parkinson*, *Alzheimer* or *Verneuil* are never masked.
- **Configurable**: rules live in plain YAML, one folder per language. French is complete, English is regex-only for now.
- **Polars-friendly**: fits into a data science workflow, one call to mask a DataFrame column.

## Install

```bash
pip install unpii            # library + `unpii` command
pip install "unpii[polars]"  # with DataFrame support
```

## Python

```python
import unpii

text = "Dr Martin au 06 12 34 56 78"

unpii.mask(text)                           # → "Dr <PERSON> au <PHONE>"
unpii.mask(text, style="stars")            # → "Dr ***** au *****"
unpii.mask(text, ignore_groups=["PHONE"])  # → "Dr <PERSON> au 06 12 34 56 78"
unpii.mask(text, replacements={"PERSON": "Dupont"})  # → "Dr Dupont au <PHONE>"
```

**You already know the patient's name?** Pass it. Matching is case-insensitive, on whole words:

```python
unpii.mask("Patiente Zorglub, suivie à la clinique Santé Plus", extra=["zorglub", "Santé Plus"])
# → "Patiente <PII>, suivie à la clinique <PII>"
```

**Rather mask too much than too little?** Use `mode="paranoid"`:

```python
text = "Dossier 1234567, voir https://example.org"

unpii.mask(text)                   # → "Dossier 1234567, voir https://example.org"
unpii.mask(text, mode="paranoid")  # → "Dossier <NUMBER>, voir <URL>"
```

**Want to see what would be masked?** `find_spans` is a dry run:

```python
unpii.find_spans("Dr Martin au 06 12 34 56 78")
# → [Span(start=3, end=9, category="PERSON"), Span(start=13, end=27, category="PHONE")]
```

**Not French?** Pick the rules with `lang=` (French is the default). Each language is compiled
once, on first use, so switching between them costs nothing:

```python
unpii.languages()   # → ["fr", "en"]
unpii.groups("en")  # → ["BIRTH_DATE", "DATE", "EMAIL", "IBAN", "LOCATION", "PERSON", "PHONE", "URL"]

unpii.mask("Dr. Smith, DOB: 04/17/1952, 742 Evergreen Terrace, Springfield, OR 97477", lang="en")
# → "Dr. <PERSON>, DOB: <BIRTH_DATE>, <LOCATION>"
```

`lang=` is accepted by every function, `mask_dataframe` included. English has no name or
place lists yet: a person or an address is found from its context (*Dr. Smith*, *Name: …*,
*123 Main Street*), not from the word alone, so *"I saw John in Boston"* is left as is.

## DataFrames

Mask a whole [Polars](https://pola.rs) column, in parallel:

```python
import polars as pl
import unpii

df = pl.DataFrame({
    "text": ["Zorglub est ici", "Bulgroz va bien"],
    "nom":  ["zorglub", "bulgroz"],
})

df = unpii.mask_dataframe(df, "text", mask_from_columns=["nom"], new_column="masked")
# ┌─────────────────┬─────────┬───────────────┐
# │ text            ┆ nom     ┆ masked        │
# ╞═════════════════╪═════════╪═══════════════╡
# │ Zorglub est ici ┆ zorglub ┆ <PII> est ici │
# │ Bulgroz va bien ┆ bulgroz ┆ <PII> va bien │
# └─────────────────┴─────────┴───────────────┘
```

Rows are processed in parallel on all cores by default. You can set the number of threads:

```python
unpii.set_max_threads(4)  # 0 = all cores
unpii.get_max_threads()   # → 4
```

## Command line

```bash
unpii mask report.txt > report_masked.txt  # one file to stdout
unpii mask *.txt -o out/                   # many files in parallel, one output each
unpii spans report.txt                     # dry run: START-END, CATEGORY, text
unpii mask --style stars --mode paranoid --ignore PHONE --extra Dupont report.txt
unpii mask --lang en report.txt            # English rules (default: fr)
unpii mask --replace PERSON=Dupont --replace "PHONE=01 23 45 67 89" report.txt
```

Each file is one document, and stdin is read when no file is given.
Input files are never modified: with several files `-o DIR` is required, and
`unpii` refuses to write over an input. See `unpii <command> --help` for all options.

## Benchmark

`unpii bench` scores detection against an annotated JSONL file, one document
per line, with character offsets and unpii groups as labels:

```json
{"text": "Dr Martin au 06 12 34 56 78", "spans": [{"start": 3, "end": 9, "label": "PERSON"}, {"start": 13, "end": 27, "label": "PHONE"}]}
```

```bash
unpii bench data.jsonl                     # one row of metrics per label
unpii bench data.jsonl --mode paranoid --json
unpii bench data.jsonl --csv > metrics.csv # raw rates (0-1), empty field when undefined
unpii bench data.jsonl --errors errors.csv # every false positive and false negative, with its context
```

```python
unpii.bench("data.jsonl")                  # list of dicts, one per label + TOTAL
unpii.bench(docs, mode="paranoid")         # or an iterable of {"text", "spans"} dicts
unpii.bench_to_dataframe("data.jsonl")     # same rows as a Polars DataFrame
errors = []
unpii.bench("data.jsonl", errors=errors)   # fills the list, one dict per error
```

- `tp`, `fp`, `fn`, `precision`, `recall`, `f1`: a detection matches an annotated
  span of the same label when they overlap enough (IoU ≥ 0.5, see `iou=`).
- `masked`: share of annotated spans entirely covered by detections, whatever
  their label. A name masked as `<LOCATION>` is a miss for `PERSON` but is masked.
- `detected`, `spurious`, `precision_any`: the detections of that label, those
  that overlap no annotated span at all, and the share that are not spurious.
  It is a precision that depends neither on the label nor on the boundaries:
  an address detected with its zip code, or a zip code found inside an
  annotated address, costs nothing there. With `masked` it is the pair to read
  for pseudonymization, where the label does not matter.
- `per_doc=`: a list that receives the same counts for each document, for a
  bootstrap over documents.
- A label the language does not declare (`OTHER`, ...) only gets `support` and
  `masked`, and detections over it are not counted as false positives.
- `--errors` / `errors=`: one row per error (`kind` is `fp` or `fn`) with the
  document number, the span and its `context`. `reason` tells why: `missed` or
  `spurious` (nothing on the other side), `label` (found under another label,
  given in `other_label`), `boundary` (same label, limits too different; the
  other span is in `other_text`).

`bench/convert_ai4privacy.py` writes this format from
[ai4privacy/pii-masking-300k](https://huggingface.co/datasets/ai4privacy/pii-masking-300k):

```bash
uv run --with datasets python bench/convert_ai4privacy.py -o fr.jsonl
unpii bench fr.jsonl
```

`bench/convert_parhaf.py` does the same for
[HealthDataHub/PARHAF-pseudo-annotated](https://huggingface.co/datasets/HealthDataHub/PARHAF-pseudo-annotated),
509 French clinical reports of fictional patients annotated by hand (mostly
names and dates). Its categories without an unpii group (`FAMILY_STATUS`,
`PATIENT_SOCIAL_IDENTITY`, ...) keep their name and are only reported for `masked`.
A first name followed by a last name is merged into one `PERSON` span:

```bash
uv run --with datasets python bench/convert_parhaf.py -o parhaf.jsonl
unpii bench parhaf.jsonl
```

`bench/annotate_privacy_filter.py` annotates your own `.txt` files (a folder,
searched recursively) with [openai/privacy-filter](https://huggingface.co/openai/privacy-filter),
run locally. The result is a silver reference, not a ground truth: the model is
primarily English and has no `ZIP_CODE`, `SSN`, `IBAN` or `NUMBER`, and its
dates do not tell birth dates apart. The output holds the raw texts:

```bash
uv run --with 'transformers>=5.6' --with torch python bench/annotate_privacy_filter.py notes/ -o silver.jsonl
unpii bench silver.jsonl
```

`bench/bench_openmed.py` runs [OpenMed](https://github.com/maziyarpanahi/openmed)
locally (its default PII model for `--lang`). On an annotated JSONL file it prints
the `unpii bench` table for OpenMed; with `-o` it annotates your `.txt` files
into that format instead (a silver reference too, holding the raw texts):

```bash
uv run --with 'openmed[hf]' python bench/bench_openmed.py parhaf.jsonl
uv run --with 'openmed[hf]' python bench/bench_openmed.py notes/ -o silver.jsonl
```

`bench/bench_presidio.py` prints the same table for
[Presidio](https://github.com/microsoft/presidio), run locally with the
recognizers it ships for `--lang` and a spaCy model (given as a wheel, spaCy
models are not on PyPI). In French that is the spaCy NER plus generic regexes:
no `BIRTH_DATE`, `ZIP_CODE`, `SSN` or `NUMBER`, and only numeric dates:

```bash
FR_MODEL='fr_core_news_lg @ https://github.com/explosion/spacy-models/releases/download/fr_core_news_lg-3.8.0/fr_core_news_lg-3.8.0-py3-none-any.whl'
uv run --with presidio-analyzer --with "$FR_MODEL" python bench/bench_presidio.py parhaf.jsonl
```

`bench/bench_all.py` runs all of them on one annotated JSONL file and prints a
single comparison: detection (the `TOTAL` row of each tool) and speed in
documents per second, as median and quartiles over `--repeat` passes. Each tool
is timed the fastest way it offers, with its batch API (openai/privacy-filter
ships none: its model and decoding are run on batches of documents), and with
its best settings, found the same way for all: the fastest batch size among
`BATCH_SIZES`, all the cores, and the start of the worker processes measured
apart (`start s`) and left out of the docs/s; for that to be reliable, a tool
that starts workers is timed on passes at least `MIN_STARTS` times longer than
that start, the documents repeated as needed. The notes below the table give
the settings of each tool. It covers
unpii (standard and paranoid), Presidio (French spaCy model), eds-pseudo (rules
alone and hybrid), OpenMed (large French model) and openai/privacy-filter. Each
tool runs in its own `uv run --with ...` environment, models on the GPU when
there is one:

```bash
uv run python bench/bench_all.py parhaf.jsonl
uv run python bench/bench_all.py parhaf.jsonl --tools unpii-standard,presidio --repeat 3
uv run python bench/bench_all.py parhaf.jsonl --detail          # plus the table per label of each tool
```

Without uv, `bench/requirements.txt` installs every tool in one environment
(Python >= 3.11.5) and `--installed` runs them with the current Python:

```bash
pip install -r bench/requirements.txt
pip install .                                   # unpii, built from the checkout (needs Rust)
python bench/bench_all.py data.jsonl --installed
```

## What gets masked

The French rules (`lang="fr"`):

| Category | Standard | Added by `paranoid` |
|----------|----------|---------------------|
| `PERSON` | Title + name, labelled fields (*Nom :*, *Patient :*, *Personne de confiance :*, *Dicté par*), signature blocks (*Marc Zzyx, Interne des Hôpitaux*), known first and last names written with a capital letter | UPPERCASE / Titlecase patterns, initials, known names in lowercase, capitalized words after a known name, any word after a title whatever its case |
| `PHONE` | French phone numbers, any 10-digit number after *Tél :* / *Fax :* / *Portable :* | International numbers |
| `EMAIL` | Valid emails | Anything with `@` |
| `DATE` | DD/MM/YYYY, literal months, ISO, MM/YYYY; DD/MM, year or month alone after a date word (*le 18/07*, *en 2018*) | DD/MM and year alone, without context |
| `BIRTH_DATE` | *né(e) le* + date, *date de naissance* + date | |
| `LOCATION` | Street number + type + name, *Adresse :* field or number + words right before a zip code, known cities, regions and countries written with a capital letter | Street type + name, without number, known places in lowercase |
| `ZIP_CODE` | 5 digits + city name | |
| `SSN` | French social security number (NIR) | |
| `IBAN` | French IBAN | |
| `URL` | | http(s) URLs |
| `NUMBER` | Labelled identifiers (*IPP : 47199736*, *N° de séjour : …*, *Dossier : …*, RPPS, FINESS) | 5+ consecutive digits |
| `PII` | Your own words, passed with `extra=` | |

Each match is replaced by `<CATEGORY>`, or by `*****` with `style="stars"`.
`replacements={"PERSON": "Dupont", "PHONE": "01 23 45 67 89"}` writes a text of your own in place of the listed groups, to keep the text readable; the other groups follow `style`.
A full name detected as several neighbouring matches gets the text once. An unknown group is a `ValueError`.
Medical eponyms are protected by a whitelist: a listed name or a paranoid pattern never masks them.
An explicit context still does: *maladie de Parkinson* is kept, *Dr Parkinson* is masked.

In standard mode a word of the lists is masked only when it starts with a capital letter
(*Martin*, *MARTIN*, not *martin*). A listed word that is also an ordinary French word
(*Bonne*, *Claire*, *Passage*) is not masked at the start of a sentence, where the capital
letter proves nothing. `mode="paranoid"` masks the lists whatever the case.

## Good to know

- **Failures never leak**: if a row cannot be processed, `mask_dataframe` writes a null for it
  (never the unmasked text), keeps going, and emits a `RuntimeWarning` with the row indexes.
  `mask` and `find_spans` raise a `RuntimeError`.
- **No guarantee**: rule-based detection misses things. Review a sample of your own data before sharing it.
- **Pseudonymization, not anonymization**: `unpii` masks direct identifiers, but what is left of the
  text (clinical context, rare events, relative dates) can still point to a person. Under the GDPR the
  output is pseudonymized data, and it remains personal data.

## Contributing

Detection is driven by plain files in [`lang/fr/`](lang/fr):
improve a rule, add a name, protect a medical term, or start your own language.

| File | What it holds |
|------|---------------|
| `rules.yaml` | Regex patterns, grouped by category (`PERSON`, `PHONE`, `DATE`…) and by level (`standard`, `paranoid`) |
| `names.txt` | First and last names, one per line, masked as `PERSON` |
| `cities.txt`, `regions.txt`, `countries.txt` | Places, one per line, masked as `LOCATION` |
| `common_words.txt` | Words of the lists above that are also ordinary words: not masked at the start of a sentence in standard mode |
| `whitelist.txt` | Medical terms that must never be masked |

A rule in `rules.yaml` looks like this:

```yaml
BIRTH_DATE:
  standard:
    patterns:
      # mask only the date, not "né le"
      - '(?i:née? le)\s+(\d{2}/\d{2}/\d{4})'
```

- Without a capturing group `( )`, the whole match is masked.
- With capturing groups, only the captured parts are masked. Use `(?: )` to group without masking.
- Patterns use the Rust [regex syntax](https://docs.rs/regex/latest/regex/#syntax): no backreferences, no lookaround.
- A category can also point to word lists with `blacklist_files`.

Then rebuild and run the tests (you need a [Rust toolchain](https://rustup.rs) installed, not Rust skills):

```bash
uv sync
uv run maturin develop --release  # without --release: a debug build, 14 times slower
uv run pytest tests/python/ -v
```

**Another language?** Create `lang/<code>/` with a `rules.yaml` (word lists are optional, see
[`lang/en/`](lang/en) for a minimal one), then add an entry for it to the `LANGUAGES` table in
[`crates/unpii-core/src/engine.rs`](crates/unpii-core/src/engine.rs). It is then available as
`lang="<code>"` and `--lang <code>`.

## License

MIT

## See also

- [micropot/incognito](https://github.com/micropot/incognito), which inspired this project
- [aphp/eds-pseudo](https://github.com/aphp/eds-pseudo)
- [microsoft/presidio](https://github.com/microsoft/presidio)
