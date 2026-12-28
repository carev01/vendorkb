"""The heading nearest above a quote. The chunker merges small neighbouring sections into one chunk
and keeps the first one's path (``chunker.chunk_markdown``): a merged section starts, after a blank
line, with its own heading as a plain line. A quote from the third section is then shown under the
first one's heading; ``nearest`` finds the heading it really sits under, to be shown beside it.

The stored text does not say which lines were headings, so this goes by their shape: short,
unpunctuated, between a blank line and text that starts anew (not a hard-wrapped sentence)."""
from __future__ import annotations

import re

MAX_HEADING = 90
_LINK = re.compile(r"\[([^\]]*)\]\([^)]*\)")
_MARKUP = re.compile(r"[*_`\\¶]|(?<!\w)#")
_NOT_A_HEADING = re.compile(r"^(?:[-+>|!<•·○▪❗]|\*\s|\d+[.)\\]|[a-z]\.|(?:note|tip|important|warning|"
                            r"caution|example|last updated)\b)", re.IGNORECASE)


def _plain(line: str) -> str:
    return " ".join(_MARKUP.sub("", _LINK.sub(r"\1", line)).split())


def _is_heading(line: str, following: str) -> bool:
    raw, text = line.strip(), _plain(line)
    return (3 <= len(text) <= MAX_HEADING and "|" not in raw and "](" not in raw
            and not _NOT_A_HEADING.match(raw) and not text[0].islower()
            and text[-1] not in ".:;,?!)"
            # the next line carries on a wrapped sentence: indented prose or a lowercase start
            and not following[0].islower()
            and not (following[0].isspace() and following.strip()[0].isalnum()))


def nearest(text: str, quote: str, section_path: list[str]) -> str | None:
    """The heading nearest above ``quote`` in its chunk's ``text`` when ``section_path`` does not
    already hold it; None otherwise, or when the quote is not found."""
    at = text.find(quote)
    if at < 0:
        return None
    lines = text.split("\n")
    row = text.count("\n", 0, at)  # the line the quote starts on
    # line 0 is the title, line 1 the trail or blank: never a merged section's heading
    for i in range(row - 1, 1, -1):
        if (not lines[i - 1].strip() and lines[i + 1].strip()
                and _is_heading(lines[i], lines[i + 1])):
            heading = _plain(lines[i])
            known = {_plain(p).casefold() for p in section_path}
            return None if heading.casefold() in known else heading
    return None
