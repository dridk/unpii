from __future__ import annotations

from .unpii import mask_batch


def mask_series(
    series,
    *,
    mask_from_columns: list | None = None,
    extra: list[str] | None = None,
    style: str = "placeholder",
    mode: str = "standard",
    ignore_groups: list[str] | None = None,
    lang: str = "fr",
    replacements: dict[str, str] | None = None,
):
    """Mask PII in a Polars Series. Returns a new Series.

    Args:
        series: Polars Series of strings.
        mask_from_columns: List of Polars Series whose values are added as
            extra words to mask, per row.
        extra: Global list of words to mask on every row.
        style: "placeholder" or "stars".
        mode: "standard" or "paranoid".
        ignore_groups: PII categories to skip.
        lang: Language of the rules, one of ``unpii.languages()``.
        replacements: Text written in place of a group instead of what
            ``style`` gives, e.g. ``{"PERSON": "Dupont"}``. ``"PII"`` is the
            group of the extra words.
    """
    import polars as pl

    texts = series.to_list()

    col_lists = None
    if mask_from_columns:
        col_lists = [col.to_list() for col in mask_from_columns]

    results = mask_batch(
        texts,
        mask_from_columns=col_lists,
        extra=extra,
        style=style,
        mode=mode,
        ignore_groups=ignore_groups,
        lang=lang,
        replacements=replacements,
    )

    return pl.Series(series.name, results)


def mask_dataframe(
    df,
    column: str,
    *,
    mask_from_columns: list[str] | None = None,
    extra: list[str] | None = None,
    new_column: str | None = None,
    style: str = "placeholder",
    mode: str = "standard",
    ignore_groups: list[str] | None = None,
    lang: str = "fr",
    replacements: dict[str, str] | None = None,
):
    """Mask PII in a DataFrame column. Returns a new DataFrame.

    Args:
        df: Polars DataFrame.
        column: Name of the text column to mask.
        mask_from_columns: Column names whose values are added as words
            to mask, per row.
        extra: Global list of words to mask on every row.
        new_column: Output column name. Defaults to overwriting the source column.
        style: "placeholder" or "stars".
        mode: "standard" or "paranoid".
        ignore_groups: PII categories to skip.
        lang: Language of the rules, one of ``unpii.languages()``.
        replacements: Text written in place of a group instead of what
            ``style`` gives, e.g. ``{"PERSON": "Dupont"}``. ``"PII"`` is the
            group of the extra words.
    """
    col_series = None
    if mask_from_columns:
        col_series = [df[col] for col in mask_from_columns]

    masked = mask_series(
        df[column],
        mask_from_columns=col_series,
        extra=extra,
        style=style,
        mode=mode,
        ignore_groups=ignore_groups,
        lang=lang,
        replacements=replacements,
    )

    target = new_column or column
    return df.with_columns(masked.alias(target))
