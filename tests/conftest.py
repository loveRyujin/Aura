"""Shared pytest configuration."""

from __future__ import annotations

import atexit
import warnings

_SWIG_WARNING_REGEX = r"builtin type (?:SwigPy|swigvarlink).*has no __module__ attribute"


def _suppress_swig_shutdown_warning() -> None:
    """Keep SWIG shutdown DeprecationWarnings silenced after pytest restores filters."""
    warnings.filterwarnings(
        "ignore",
        message=_SWIG_WARNING_REGEX,
        category=DeprecationWarning,
    )


_suppress_swig_shutdown_warning()
atexit.register(_suppress_swig_shutdown_warning)
