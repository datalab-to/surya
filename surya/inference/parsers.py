"""Parsers for the three task outputs."""

from __future__ import annotations

import json
import re
from dataclasses import dataclass
from typing import List, Tuple
from uuid import uuid4


from surya.logging import get_logger

logger = get_logger()


# ---- Layout (LAYOUT_PROMPT) -------------------------------------------------


@dataclass
class ParsedLayoutBlock:
    label: str
    bbox: Tuple[float, float, float, float]  # 0-1000 normalized
    count: int  # multiple of 50, model's token estimate


_JSON_ARRAY_RE = re.compile(r"\[.*\]", re.DOTALL)


def _strip_fences(text: str) -> str:
    cleaned = text.strip()
    if cleaned.startswith("```"):
        cleaned = re.sub(r"^```[a-zA-Z]*\n", "", cleaned)
        cleaned = re.sub(r"\n```\s*$", "", cleaned)
    return cleaned


def _coerce_bbox(bbox) -> Tuple[float, float, float, float]:
    if isinstance(bbox, str):
        cleaned = re.sub(r"<\|(\d+)\|>", r" \1 ", bbox)
        parts = [float(x) for x in cleaned.replace(",", " ").split()]
    else:
        parts = [float(x) for x in bbox]
    if len(parts) != 4:
        raise ValueError(f"Bad bbox: {bbox!r}")
    return (parts[0], parts[1], parts[2], parts[3])


def _coerce_count(value) -> int:
    if value is None:
        return 0
    try:
        return max(0, int(value))
    except (TypeError, ValueError):
        return 0


def parse_layout(text: str) -> List[ParsedLayoutBlock]:
    """Pull the JSON array out of LAYOUT_PROMPT output and convert to typed blocks.

    Tolerates code fences, missing fields, and stringified bboxes.
    """
    cleaned = _strip_fences(text)
    m = _JSON_ARRAY_RE.search(cleaned)
    if not m:
        raise ValueError(f"No JSON array found in layout output: {text[:500]!r}")
    raw = json.loads(m.group(0))
    out: List[ParsedLayoutBlock] = []
    for item in raw:
        try:
            bbox = _coerce_bbox(item["bbox"])
        except (KeyError, ValueError) as e:
            logger.warning(f"Skipping layout block with bad bbox: {e}")
            continue
        label = str(item.get("label", "block"))
        count = _coerce_count(item.get("count"))
        out.append(ParsedLayoutBlock(label=label, bbox=bbox, count=count))
    return out


# ---- Block HTML (BLOCK_PROMPT for full table path / general block path) ---

_CELL_OPEN_RE = re.compile(r"<(?:td|th|tr)(?=[\s>/])", re.I)
_CELL_CLOSE_RE = re.compile(r"</(?:td|th|tr)\s*>", re.I)
_DANGEROUS_TAG_BLOCK_RE = re.compile(
    r"<(script|iframe|object|embed|style|applet)\b[^>]*>.*?</\1\s*>",
    re.I | re.DOTALL,
)
_DANGEROUS_TAG_SINGLE_RE = re.compile(
    r"</?(?:script|iframe|object|embed|style|link|meta|base|applet)\b[^<>]*>",
    re.I,
)
_EVENT_HANDLER_ATTR_RE = re.compile(
    r"""\s+on[a-z0-9_]+\s*=\s*(?:"[^"]*"|'[^']*'|[^\s"'=<>`]+)""",
    re.I,
)
_JS_URL_ATTR_RE = re.compile(
    r"""\s+(?:href|src|action|formaction|xlink:href)\s*=\s*(?:"\s*(?:javascript|vbscript|data\s*:\s*text/html)[^"]*"|'\s*(?:javascript|vbscript|data\s*:\s*text/html)[^']*'|(?:\s*(?:javascript|vbscript|data\s*:\s*text/html)[^\s"'=<>`]*))""",
    re.I,
)


def sanitize_ocr_html(html: str) -> str:
    """Strip executable tags, inline event handlers, and javascript:/data:text/html URLs from model HTML."""
    if not html:
        return html
    cleaned = _DANGEROUS_TAG_BLOCK_RE.sub("", html)
    cleaned = _DANGEROUS_TAG_SINGLE_RE.sub("", cleaned)
    cleaned = _EVENT_HANDLER_ATTR_RE.sub("", cleaned)
    cleaned = _JS_URL_ATTR_RE.sub("", cleaned)
    return cleaned


def _has_unclosed_cells(html: str) -> bool:
    """True when td/th/tr opens outnumber their closers (compact models omit </td></th></tr>)."""
    return len(_CELL_OPEN_RE.findall(html)) > len(_CELL_CLOSE_RE.findall(html))


def clean_block_html(html: str) -> str:
    """Clean and sanitize model-emitted HTML for a single block."""
    cleaned = _strip_fences(html).strip()
    if "<|" in cleaned or _has_unclosed_cells(
        cleaned
    ):  # compact markers or omitted </td></th></tr> (Surya 2.5)
        from surya.inference.compact import decode as _decode_compact

        cleaned = _decode_compact(cleaned)
    if any(tag in cleaned.lower() for tag in ("<table", "<td", "<th")):
        from surya.inference.merged_cells import convert_merged_cells

        cleaned = convert_merged_cells(cleaned)
    return sanitize_ocr_html(cleaned)


# ---- Full-page fallback (HIGH_ACCURACY_BBOX_PROMPT) -----------------------


@dataclass
class ParsedFullPageBlock:
    label: str
    bbox: Tuple[float, float, float, float]  # 0-1000 normalized
    html: str  # inner HTML of the wrapping div
    truncated: bool = False  # True when the block's tags are visibly unbalanced (output cut off by the token cap)


_PARTIAL_COMPACT_HEADER_RE = re.compile(
    r"<\|[A-Za-z-]+\|>(?:<\|\d{1,4}\|>){0,3}$|<\|[^<>|]*$"
)
_BALANCED_TAGS = (
    "div",
    "table",
    "math",
    "pre",
    "code",
    "p",
    "h1",
    "h2",
    "h3",
    "h4",
    "h5",
    "ul",
    "ol",
    "li",
)


def html_looks_truncated(html: str) -> bool:
    """Heuristic only (the server's finish_reason is authoritative): an open structural tag with no closing tag,
    a half-written tag, or a half-written compact block header at the end."""
    for tag in _BALANCED_TAGS:
        opens = len(re.findall(rf"<{tag}(?=[\s>/])", html, flags=re.I))
        if opens > len(re.findall(rf"</{tag}\s*>", html, flags=re.I)):
            return True
    return bool(re.search(r"<[^<>]*$", html)) or bool(
        _PARTIAL_COMPACT_HEADER_RE.search(html)
    )


def parse_full_page_html(text: str) -> List[ParsedFullPageBlock]:
    """Parse output of HIGH_ACCURACY_BBOX_PROMPT — top-level <div data-bbox=...
    data-label=...>inner HTML</div> blocks. Returns one entry per top-level div."""
    from bs4 import BeautifulSoup, Comment

    cleaned = _strip_fences(text).strip()
    raw_partial_header = bool(_PARTIAL_COMPACT_HEADER_RE.search(cleaned))
    if "<|" in cleaned:  # compact block headers (Surya 2.5): restore the div HTML first
        from surya.inference.compact import decode as _decode_compact

        cleaned = _decode_compact(cleaned)
    truncated = raw_partial_header or html_looks_truncated(cleaned)
    if not cleaned:
        return []
    # The model outputs a sequence of top-level divs (no surrounding root).
    # BeautifulSoup parses fine without one.
    # Preserve case-sensitive SVG attributes and literal math operators while
    # parsing the surrounding divs. Restore before applying the sanitizer.
    foreign = []
    marker = uuid4().hex

    def protect(match):
        foreign.append(match[0])
        return f"{marker}{len(foreign) - 1}_"

    protected = re.sub(
        r"<(math|svg)\b[^>]*>.*?</\1\s*>", protect, cleaned, flags=re.I | re.S
    )
    soup = BeautifulSoup(protected, "html.parser")
    divs = soup.find_all("div", recursive=False)
    out: List[ParsedFullPageBlock] = []
    for div in divs:
        label = div.get("data-label")
        bbox_str = div.get("data-bbox")
        if not label or not bbox_str:
            continue
        try:
            parts = [float(x) for x in bbox_str.split()]
        except ValueError:
            continue
        if len(parts) != 4:
            continue
        # Strip nested data-bbox attrs from the inner HTML so downstream
        # consumers don't see model debug info on every child element.
        for tag in div.find_all(attrs={"data-bbox": True}):
            del tag["data-bbox"]
        for tag in div.find_all(attrs={"data-label": True}):
            del tag["data-label"]
        # str() on a bs4 Comment drops its "<!--" delimiters, so rebuild them.
        inner = "".join(
            f"<!--{c}-->" if isinstance(c, Comment) else str(c) for c in div.contents
        ).strip()
        if foreign:
            inner = re.sub(marker + r"(\d+)_", lambda m: foreign[int(m[1])], inner)
        # Per block, so an unclosed <table> in one block cannot swallow the next block.
        if any(tag in inner.lower() for tag in ("<table", "<td", "<th")):
            from surya.inference.merged_cells import convert_merged_cells

            inner = convert_merged_cells(inner)
        inner = sanitize_ocr_html(inner)
        out.append(
            ParsedFullPageBlock(
                label=str(label),
                bbox=(parts[0], parts[1], parts[2], parts[3]),
                html=inner,
            )
        )
    if out and truncated:
        out[-1].truncated = True
    return out


def denorm_bbox(bbox, img_w: int, img_h: int, scale: int = 1000):
    x0, y0, x1, y1 = bbox
    return (
        x0 / scale * img_w,
        y0 / scale * img_h,
        x1 / scale * img_w,
        y1 / scale * img_h,
    )
