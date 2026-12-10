<p align="center">
  <a href="https://github.com/dridk/unpii">
    <picture>
      <source srcset="https://raw.githubusercontent.com/dridk/unpii/main/assets/logo-dark.svg" media="(prefers-color-scheme: dark)">
      <source srcset="https://raw.githubusercontent.com/dridk/unpii/main/assets/logo-light.svg" media="(prefers-color-scheme: light)">
      <img src="https://raw.githubusercontent.com/dridk/unpii/main/assets/logo-light.svg" alt="unpii" width="260">
    </picture>
  </a>
</p>
<p align="center">Strip personal data out of French medical text.<br>Fast enough for millions of documents.</p>
<p align="center">
  <a href="https://pypi.org/project/unpii/"><img alt="PyPI" src="https://img.shields.io/pypi/v/unpii?style=flat-square&color=0d5ba6"></a>
  <a href="https://pypi.org/project/unpii/"><img alt="Python 3.10+" src="https://img.shields.io/badge/python-3.10%2B-0d5ba6?style=flat-square&logo=python&logoColor=white"></a>
  <a href="https://github.com/dridk/unpii/actions/workflows/ci.yml"><img alt="Build status" src="https://img.shields.io/github/actions/workflow/status/dridk/unpii/ci.yml?style=flat-square&branch=main&label=build"></a>
  <img alt="Built with Rust" src="https://img.shields.io/badge/built%20with-Rust-0d5ba6?style=flat-square&logo=rust&logoColor=white">
  <a href="#license"><img alt="License: MIT" src="https://img.shields.io/badge/license-MIT-0d5ba6?style=flat-square"></a></p>

---

```text
Dr Martin, né le 12/03/1958, joignable au 06 12 34 56 78 ou martin@chu-brest.fr. Maladie de Parkinson.
                                        ↓
Dr <PERSON>, né le <BIRTH_DATE>, joignable au <PHONE> ou <EMAIL>. Maladie de Parkinson.
```

- **Fast**: Rust core, every core used on batches, no I/O at runtime.
- **Medical-aware**: *Parkinson*, *Alzheimer*, *Verneuil*… stay readable.
- **Predictable**: rules and dictionaries, no model, no GPU, no network.
- **Simple**: one function in Python, one command in the terminal.

## Try it now

No install needed, with [uv](https://docs.astral.sh/uv/):

```bash
echo "je suis Raymond" | uvx unpii anonymize
# → je suis <PERSON>
```

## Install

```bash
pip install unpii            # library + `unpii` command
pip install "unpii[polars]"  # with DataFrame support
```

## Python

```python
import unpii

text = "Dr Martin au 06 12 34 56 78"

unpii.anonymize(text)                           # → "Dr <PERSON> au <PHONE>"
unpii.anonymize(text, style="stars")            # → "Dr ***** au *****"
unpii.anonymize(text, ignore_groups=["PHONE"])  # → "Dr <PERSON> au 06 12 34 56 78"
```

**You already know the patient's name?** Pass it. Matching is case-insensitive, on whole words:

```python
unpii.anonymize("Patiente Zorglub, suivie à la clinique Santé Plus", mask=["zorglub", "Santé Plus"])
# → "Patiente <PII>, suivie à la clinique <PII>"
```

**Rather mask too much than too little?** Use `mode="paranoid"`:

```python
text = "Dossier 1234567, voir https://example.org"

unpii.anonymize(text)                   # → "Dossier 1234567, voir https://example.org"
unpii.anonymize(text, mode="paranoid")  # → "Dossier <NUMBER>, voir <URL>"
```

**Want to see what would be masked?** `find_spans` is a dry run:

```python
unpii.find_spans("Dr Martin au 06 12 34 56 78")
# → [Span(start=3, end=9, category="PERSON"), Span(start=13, end=27, category="PHONE")]
```

## DataFrames

Anonymize a whole [Polars](https://pola.rs) column, in parallel:

```python
import polars as pl
import unpii

df = pl.DataFrame({
    "text": ["Zorglub est ici", "Bulgroz va bien"],
    "nom":  ["zorglub", "bulgroz"],
})

df = unpii.anonymize_dataframe(df, "text", mask_from_columns=["nom"], new_column="anon")
# ┌─────────────────┬─────────┬───────────────┐
# │ text            ┆ nom     ┆ anon          │
# ╞═════════════════╪═════════╪═══════════════╡
# │ Zorglub est ici ┆ zorglub ┆ <PII> est ici │
# │ Bulgroz va bien ┆ bulgroz ┆ <PII> va bien │
# └─────────────────┴─────────┴───────────────┘
```

- `mask_from_columns`: words to mask **per row**, taken from other columns (patient name, city…).
- `mask`: words to mask on **every row** (the doctor who signed all the reports…).
- `new_column`: where to write the result. Without it, the column is overwritten.
- `style`, `mode` and `ignore_groups` work as in `anonymize`.

No Polars? `anonymize_batch` does the same on plain lists:

```python
unpii.anonymize_batch(["Dr Martin ici", "Email: a@b.fr"])
# → ["Dr <PERSON> ici", "Email: <EMAIL>"]
```

`anonymize_series` is also available to work on a Polars Series directly.

## Command line

```bash
unpii anonymize report.txt > report_anon.txt   # one file to stdout
unpii anonymize *.txt -o out/                  # many files in parallel, one output each
unpii spans report.txt                         # dry run: START-END, CATEGORY, text
unpii anonymize --style stars --mode paranoid --ignore PHONE --mask Dupont report.txt
```

Each file is one document, and stdin is read when no file is given.
Input files are never modified: with several files `-o DIR` is required, and
`unpii` refuses to write over an input. See `unpii <command> --help` for all options.

## What gets masked

| Category | Standard | Added by `paranoid` |
|----------|----------|---------------------|
| `PERSON` | Title + name, known first and last names | UPPERCASE / Titlecase patterns, initials |
| `PHONE` | French phone numbers | International numbers |
| `EMAIL` | Valid emails | Anything with `@` |
| `DATE` | DD/MM/YYYY, literal months, ISO | |
| `BIRTH_DATE` | *né(e) le* + date, *date de naissance* + date | |
| `LOCATION` | Street number + type + name, known cities and regions | Street type + name, without number |
| `ZIP_CODE` | 5 digits + city name | |
| `SSN` | French social security number (NIR) | |
| `IBAN` | French IBAN | |
| `URL` | | http(s) URLs |
| `NUMBER` | | 5+ consecutive digits |
| `PII` | Your own words, passed with `mask=` | |

Each match is replaced by `<CATEGORY>`, or by `*****` with `style="stars"`.
Medical eponyms are protected by a whitelist, whatever rule matched them.

## Good to know

- **Threads**: batch functions use all cores by default. `unpii.set_max_threads(4)` limits them, `0` restores the default.
- **Failures never leak**: if a text cannot be processed, `anonymize_batch` returns `None` for it
  (never the unmasked text), keeps going, and emits a `RuntimeWarning` with the row indexes.
  `anonymize` and `find_spans` raise a `RuntimeError`.
- **No guarantee**: rule-based detection misses things. Review a sample of your own data before sharing it.

## API

```python
anonymize(text, *, style="placeholder", mode="standard", ignore_groups=None, mask=None) -> str
find_spans(text, *, mode="standard", ignore_groups=None, mask=None) -> list[Span]  # .start .end .category

anonymize_batch(texts, *, mask_from_columns=None, mask=None, style=..., mode=..., ignore_groups=None) -> list[str | None]
anonymize_dataframe(df, column, *, mask_from_columns=None, mask=None, new_column=None, style=..., mode=..., ignore_groups=None) -> DataFrame
anonymize_series(series, *, mask_from_columns=None, mask=None, style=..., mode=..., ignore_groups=None) -> Series

set_max_threads(n)  # 0 = all cores
get_max_threads() -> int
```

## License

MIT

## See also

- [micropot/incognito](https://github.com/micropot/incognito), which inspired this project
- [microsoft/presidio](https://github.com/microsoft/presidio)
