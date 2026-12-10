from importlib.metadata import version

from .unpii import (
    mask, find_spans, mask_batch, Span, languages, groups,
    set_max_threads, get_max_threads,
)
from .dataframe import mask_series, mask_dataframe

__version__ = version("unpii")
__all__ = [
    "mask",
    "find_spans",
    "mask_batch",
    "mask_series",
    "mask_dataframe",
    "Span",
    "languages",
    "groups",
    "set_max_threads",
    "get_max_threads",
    "__version__",
]
