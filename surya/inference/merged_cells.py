"""Resolve parent and ghost table cells into bounded HTML spans."""

import re
from bisect import bisect_left
from collections import defaultdict
from heapq import heappop, heappush
from uuid import uuid4

from bs4 import BeautifulSoup, Tag

_MAX_COLSPAN = 1000
_MAX_ROWSPAN = 65534
_MARKERS = ("data-cs", "data-rs", "data-kind")
_EXTRA = 8
_FOREIGN_RE = re.compile(r"<(math|svg)\b[^>]*>.*?</\1\s*>", re.I | re.S)
_COMMENT_RE = re.compile(r"<!--.*?-->", re.S)
_TABLE_TAG_RE = re.compile(r"</?table(?=[\s/>])[^>]*>", re.I)
_STRAY_CELL_TAG_RE = re.compile(r"<t[dh](?=[\s/>])[^>]*>", re.I)


def _row_groups(table):
    run = []
    for child in table.children:
        if not isinstance(child, Tag):
            continue
        if child.name == "tr":
            run.append(child)
            continue
        if run:
            yield run
            run = []
        if child.name in ("thead", "tbody", "tfoot"):
            yield child.find_all("tr", recursive=False)
    if run:
        yield run


def _parse_span_attr(raw):
    if raw is None:
        return None
    raw = raw.strip()
    digits = raw.removeprefix("-")
    if not digits.isascii() or not digits.isdigit():
        return None
    if raw.startswith("-"):
        return 1
    digits = digits.lstrip("0") or "0"
    return _MAX_ROWSPAN if len(digits) > 5 else min(int(digits), _MAX_ROWSPAN)


def _declared(cell, key, inferred):
    if key not in cell.attrs and ("data-cs" in cell.attrs or "data-rs" in cell.attrs):
        return 1
    n = _parse_span_attr(cell.get(key))
    return inferred if n is None else max(1, n)


def _is_empty_ghost(cell):
    return cell.get("data-kind") == "ghost" and (
        not cell.contents
        or (
            not cell.get_text(strip=True)
            and not cell.find(["img", "input", "math", "svg", "table"])
        )
    )


def _set_spans(cell, width, height):
    for key, n in (("colspan", width), ("rowspan", height)):
        if n == 1:
            cell.attrs.pop(key, None)
        else:
            cell[key] = str(n)


def _cell_spans(cell, remaining):
    width = min(_parse_span_attr(cell.get("colspan")) or 1, _MAX_COLSPAN)
    height = _parse_span_attr(cell.get("rowspan"))
    height = min(remaining if height == 0 else height or 1, remaining, _MAX_ROWSPAN)
    return width, height


def _in_row_group(cell):
    row = cell.parent
    if row is None or row.name != "tr":
        return False
    group = row.parent
    if group is None:
        return False
    return group.name == "table" or (
        group.name in ("thead", "tbody", "tfoot")
        and group.parent is not None
        and group.parent.name == "table"
    )


class _Occupancy:
    """Sweep merged intervals using their sorted endpoints.

    Adding or expiring a disjoint rectangle toggles its two endpoints.
    Shared endpoints cancel, so even a long contiguous run costs one skip.
    Lazy heap deletion and one expiration per span keep total work O(N log N).
    """

    def __init__(self):
        self.edges = set()
        self.heap = []
        self.events = defaultdict(list)
        self.passed = []

    def _toggle(self, x):
        if x in self.edges:
            self.edges.remove(x)
        else:
            self.edges.add(x)
            heappush(self.heap, x)

    def begin(self, r):
        self.col = 0
        for x in self.passed:
            if x in self.edges:
                heappush(self.heap, x)
        self.passed.clear()
        for x in self.events.pop(r, ()):
            self._toggle(x)

    def _next(self):
        while self.heap and self.heap[0] not in self.edges:
            heappop(self.heap)
        return self.heap[0] if self.heap else None

    def _pass_edge(self):
        x = heappop(self.heap)
        while self.heap and self.heap[0] == x:
            heappop(self.heap)
        self.passed.append(x)
        return x

    def place(self, r, width, height):
        if self._next() == self.col:
            self._pass_edge()
            self._next()  # Discard cancelled endpoints inside the interval.
            self.col = self._pass_edge()
        start = self.col
        stop = self._next()
        self.col = start + width if stop is None else min(start + width, stop)
        if height > 1:
            self.events[r + 1].extend((start, self.col))
            self.events[r + height].extend((start, self.col))
        return start, self.col - start


def _layout(grid, *, provisional=False):
    slots = _Occupancy()
    offsets = []
    row_widths = []
    for r, row in enumerate(grid):
        slots.begin(r)
        columns = []
        row_width = 0
        remaining = len(grid) - r
        for cell in row:
            width = height = 1
            if cell.attrs and not (
                provisional and cell.get("data-kind") in ("parent", "ghost")
            ):
                width, height = _cell_spans(cell, remaining)
            x, width = slots.place(r, width, height)
            if provisional:
                columns.append(x)
                row_width = max(row_width, x + width)
            elif cell.attrs:
                _set_spans(cell, width, height)
        if provisional:
            offsets.append(columns)
            row_widths.append(row_width)
    return (offsets, row_widths) if provisional else None


def _claim_spans(grid, empty):
    columns, row_widths = _layout(grid, provisional=True)
    nominal = last = 0
    for r, row in enumerate(empty):
        ghosts = sum(row)
        if len(row) >= 2 * ghosts:
            nominal = max(nominal, row_widths[r])
        if len(row) > ghosts:
            last = r + 1

    # Reserve every horizontal claim before allowing vertical contention.
    free = [row.copy() for row in empty]
    parents = []
    for r, row in enumerate(grid):
        for c, cell in enumerate(row):
            if cell.get("data-kind") != "parent":
                continue
            x = columns[r][c]
            limit = min(_MAX_COLSPAN, _declared(cell, "data-cs", len(row)))
            if nominal and row_widths[r] > nominal:
                limit = min(limit, max(1, nominal - x))
            width = 1
            while (
                width < limit
                and c + width < len(row)
                and empty[r][c + width]
                and columns[r][c + width] == x + width
            ):
                free[r][c + width] = False
                width += 1
            parents.append((r, c, width))

    def extend_down(r, x, width, height, end):
        while r + height < min(end, len(grid)) and height < _MAX_ROWSPAN:
            y = r + height
            i = bisect_left(columns[y], x)
            if (
                i + width > len(grid[y])
                or columns[y][i] != x
                or columns[y][i + width - 1] != x + width - 1
                or not all(free[y][i : i + width])
            ):
                break
            free[y][i : i + width] = [False] * width
            height += 1
        return height

    claims = []
    for r, c, width in parents:
        limit = min(_MAX_ROWSPAN, _declared(grid[r][c], "data-rs", len(grid)))
        height = extend_down(r, columns[r][c], width, 1, r + limit)
        claims.append((r, c, width, height))

    # Absorb excess ghosts only along implicit or declared multi-slot axes.
    for r, c, width, height in claims:
        cell = grid[r][c]
        x = columns[r][c]
        implicit = "data-cs" not in cell.attrs and "data-rs" not in cell.attrs
        if implicit or (_parse_span_attr(cell.get("data-cs")) or 0) > 1:
            width_cap = nominal or x + width + _EXTRA
            while x + width < width_cap and width < _MAX_COLSPAN:
                strip = []
                for y in range(r, r + height):
                    i = bisect_left(columns[y], x + width)
                    if (
                        i == len(grid[y])
                        or columns[y][i] != x + width
                        or not free[y][i]
                    ):
                        break
                    strip.append((y, i))
                else:
                    for y, i in strip:
                        free[y][i] = False
                    width += 1
                    continue
                break
        if implicit or (_parse_span_attr(cell.get("data-rs")) or 0) > 1:
            height = extend_down(r, x, width, height, max(last, r + height + _EXTRA))
        _set_spans(cell, width, height)


def _convert_table(table):
    for rows in _row_groups(table):
        grid = [[c for c in row.children if c.name in ("td", "th")] for row in rows]
        if any(
            c.attrs and any(k in c.attrs for k in _MARKERS) for row in grid for c in row
        ):
            empty = [[_is_empty_ghost(c) for c in row] for row in grid]
            if any(c.get("data-kind") == "parent" for row in grid for c in row):
                _claim_spans(grid, empty)
            for r, row in enumerate(grid):
                kept = []
                for c, cell in enumerate(row):
                    if empty[r][c]:
                        continue
                    if cell.get("data-kind") == "ghost":
                        _set_spans(cell, 1, 1)
                    kept.append(cell)
                if len(kept) != len(row):
                    # Give BS4 the exact child index to avoid repeated linear searches.
                    tr = rows[r]
                    removed = {id(cell) for cell, drop in zip(row, empty[r]) if drop}
                    for i in range(len(tr.contents) - 1, -1, -1):
                        if id(tr.contents[i]) in removed:
                            tr.contents[i].extract(_self_index=i)
                    grid[r] = kept
        _layout(grid)


def _clean_stray_cell(cell):
    if "colspan" in cell.attrs or "rowspan" in cell.attrs:
        if cell.get("data-kind") in ("parent", "ghost"):
            _set_spans(cell, 1, 1)
        else:
            _set_spans(cell, *_cell_spans(cell, 1))
    for key in _MARKERS:
        cell.attrs.pop(key, None)


def _clean_stray_open_tag(raw_tag):
    soup = BeautifulSoup(raw_tag, "html.parser")
    cell = soup.find(["td", "th"])
    if cell is None or not cell.attrs:
        return raw_tag
    _clean_stray_cell(cell)
    rendered = str(soup)
    close = f"</{cell.name}>"
    return rendered[: -len(close)] if rendered.endswith(close) else rendered


def _convert_fragment(fragment):
    # html.parser would mangle LaTeX like "a<b" and SVG case inside <math>/<svg>.
    # Swap them for opaque text tokens and restore the original markup after parsing.
    foreign = []
    marker = ""
    lower = fragment.lower()
    if "<math" in lower or "<svg" in lower:
        marker = uuid4().hex

        def protect(match):
            foreign.append(match[0])
            return f"{marker}{len(foreign) - 1}_"

        fragment = _FOREIGN_RE.sub(protect, fragment)
    soup = BeautifulSoup(fragment, "html.parser")
    for table in soup.find_all("table"):
        _convert_table(table)
    # A single descendant sweep also reaches malformed cells outside direct rows.
    for cell in soup.find_all(["td", "th"]):
        if not cell.attrs:
            continue
        if not _in_row_group(cell):
            _clean_stray_cell(cell)
        else:
            for key in _MARKERS:
                cell.attrs.pop(key, None)
    out = str(soup)
    if foreign:
        out = re.sub(marker + r"(\d+)_", lambda m: foreign[int(m[1])], out)
    return out


def _convert_gap(segment, masked_segment):
    if not _STRAY_CELL_TAG_RE.search(masked_segment):
        return segment
    parts = []
    cursor = 0
    for match in _STRAY_CELL_TAG_RE.finditer(masked_segment):
        parts.append(segment[cursor : match.start()])
        parts.append(_clean_stray_open_tag(segment[match.start() : match.end()]))
        cursor = match.end()
    parts.append(segment[cursor:])
    return "".join(parts)


def convert_merged_cells(html: str) -> str:
    """Normalize table fragments and stray cells while preserving surrounding markup."""
    lower = html.lower()
    if "<table" not in lower and "<td" not in lower and "<th" not in lower:
        return html
    parts = []
    depth = cursor = 0
    # Blank out comments and foreign blocks so literal tags inside them never open tables.
    masked = html
    if "<!--" in masked:
        masked = _COMMENT_RE.sub(lambda m: " " * len(m[0]), masked)
    if "<math" in lower or "<svg" in lower:
        masked = _FOREIGN_RE.sub(lambda m: " " * len(m[0]), masked)
    for match in _TABLE_TAG_RE.finditer(masked):
        if match[0].startswith("</"):
            if not depth:
                continue
            depth -= 1
        else:
            if not depth:
                parts.append(
                    _convert_gap(
                        html[cursor : match.start()],
                        masked[cursor : match.start()],
                    )
                )
                start = match.start()
            if not match[0].endswith("/>"):
                depth += 1
        if not depth:
            cursor = match.end()
            parts.append(_convert_fragment(html[start:cursor]))
    if depth:
        parts.append(_convert_fragment(html[start:]))
    else:
        parts.append(_convert_gap(html[cursor:], masked[cursor:]))
    return "".join(parts)
