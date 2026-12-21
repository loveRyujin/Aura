"""Aura - A modern TUI PDF reader with AI assistant."""

import warnings

# PyMuPDF's SWIG extension types lack __module__ on Python 3.14, triggering
# upstream DeprecationWarnings on import and interpreter shutdown.
warnings.filterwarnings(
    "ignore",
    message=r"builtin type (?:SwigPy|swigvarlink).*has no __module__ attribute",
    category=DeprecationWarning,
)

__version__ = "0.2.2"
