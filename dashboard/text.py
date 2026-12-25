"""Text from outside, made safe to show as Markdown."""

from __future__ import annotations

import re

#: Characters that mean something to Markdown or to Streamlit's additions to it. A colon next
#: to a word can start or end ":red[...]", ":smile:" or ":material/home:", whose slash needs
#: escaping too; an ampersand counts only in an entity.
_MARKDOWN = re.compile(r"[\\`*_\[\]<$~|]|(?<=\w):|:(?=[\w+-])|(?<=:material)/|&(?=#?\w+;)")
#: Characters that count only at the start of a line: lists, headings, quotes.
_LINE_MARKER = re.compile(r"^(?:(?P<sign>[-+=>#])|(?P<number>\d+)(?=[.)]))")


def plain(text: object) -> str:
    """Text from a judge, a provider or a visitor, escaped so Markdown shows it as written.

    Judges quote the outputs they grade. Rendered as Markdown, such text could draw a page
    heading, an icon, or an image that the visitor's browser fetches from another site.
    """
    lines = []
    for line in str(text).splitlines():
        escaped = _MARKDOWN.sub(r"\\\g<0>", line.strip())
        lines.append(
            _LINE_MARKER.sub(lambda m: f"{m[0]}\\" if m["number"] else f"\\{m[0]}", escaped)
        )
    return "  \n".join(lines)
