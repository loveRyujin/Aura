"""Rich/Textual markup escaping helper shared across UI modules."""

from __future__ import annotations

import re

from rich.markup import escape as _rich_escape_markup

_UNESCAPED_BRACKET_RE = re.compile(r"(?<!\\)\[")


def escape_markup(text: str) -> str:
    """Escape Rich/Textual markup tags and unclosed opening brackets."""
    return _UNESCAPED_BRACKET_RE.sub(r"\\[", _rich_escape_markup(text))
