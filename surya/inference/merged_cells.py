"""Merged table cells: Surya 2.5 writes a merged cell as a `data-kind="parent"` cell followed by
`data-kind="ghost"` cells with `data-cs` / `data-rs`; this turns them into HTML5-valid
`colspan` / `rowspan` attributes."""

from bs4 import BeautifulSoup, Tag

# Fallback extra columns Pass 2 may absorb horizontally when every row in a table is
# ghost-dominated (no normal data rows to establish a nominal table width).
PASS2_FALLBACK_EXTRA_COLS = 8
_GHOST_MEDIA_TAGS = ("img", "input", "math", "svg")
_GHOST_ATTRS = ("data-cs", "data-rs", "data-kind")


def _own_rows(table: Tag) -> list[Tag]:
    """Return only `<tr>` elements belonging directly to `table` (isolating nested tables)."""
    return [tr for tr in table.find_all("tr") if tr.find_parent("table") is table]


def _direct_cells(tr: Tag) -> list[Tag]:
    return list(tr.find_all(["td", "th"], recursive=False))


def _parse_span_attr(raw: object) -> int | None:
    """Parse an integer span attribute, clamping values <= 1 to 1.

    Returns `None` for missing, empty, or non-integer values.
    """
    if raw is None or isinstance(raw, (list, tuple)):
        return None
    trimmed = str(raw).strip()
    if not trimmed or "_" in trimmed:
        return None
    try:
        return max(1, int(trimmed))
    except ValueError:
        return None


def _declared_span(cell: Tag, attr: str, inferred: int) -> int:
    """Resolve declared `data-cs` or `data-rs` bound on a parent cell.

    If the parent declares at least one of `data-cs`/`data-rs`, an omitted sibling axis
    defaults to `1` so a single-axis parent does not claim ghosts on the other axis.
    If neither attribute is present, or if `attr` is malformed, falls back to `inferred`.
    """
    has_any = cell.get("data-cs") is not None or cell.get("data-rs") is not None
    raw = cell.get(attr)
    if raw is not None:
        parsed = _parse_span_attr(raw)
        return parsed if parsed is not None else inferred
    return 1 if has_any else inferred


def _has_visible_content(cell: Tag) -> bool:
    if cell.get_text(strip=True):
        return True
    return cell.find(_GHOST_MEDIA_TAGS) is not None


def _is_empty_ghost(cell: Tag | None) -> bool:
    return (
        cell is not None
        and cell.get("data-kind") == "ghost"
        and not _has_visible_content(cell)
    )


def _strip_ghost_attrs(cell: Tag) -> None:
    for key in _GHOST_ATTRS:
        cell.attrs.pop(key, None)


def _parse_html5_colspan(raw: object) -> int:
    parsed = _parse_span_attr(raw)
    return parsed if parsed is not None else 1


def _parse_html5_rowspan(raw: object, max_rs: int) -> int:
    if raw is None or isinstance(raw, (list, tuple)):
        return 1
    trimmed = str(raw).strip()
    if not trimmed or "_" in trimmed:
        return 1
    try:
        val = int(trimmed)
    except ValueError:
        return 1
    if val == 0:
        return max(1, max_rs)
    return max(1, val)


def _clamp_html5_occupancy(rows: list[Tag]) -> None:
    """Enforce WHATWG HTML5 2D slot-occupancy validity over a table's own rows.

    Tracks per-row `[start, end)` column intervals occupied by cells from earlier rows with
    `rowspan > 1`, clamps out-of-bounds `rowspan` to `num_rows - r_idx`, and shrinks any
    `colspan`/`rowspan` that would overlap an already-occupied slot.
    """
    num_rows = len(rows)
    occupied: list[list[tuple[int, int]]] = [[] for _ in range(num_rows)]

    for r_idx, tr in enumerate(rows):
        col = 0
        max_rs = num_rows - r_idx
        for cell in _direct_cells(tr):
            while True:
                hit = next((e for s, e in occupied[r_idx] if s <= col < e), None)
                if hit is None:
                    break
                col = hit

            cs = _parse_html5_colspan(cell.get("colspan"))
            rs = _parse_html5_rowspan(cell.get("rowspan"), max_rs)

            next_occ = min((s for s, _ in occupied[r_idx] if s > col), default=None)
            clamped_cs = max(1, min(cs, next_occ - col)) if next_occ is not None else cs

            safe_rs = max(1, min(rs, max_rs))
            row_end = col + clamped_cs
            for dr in range(1, safe_rs):
                if any(s < row_end and col < e for s, e in occupied[r_idx + dr]):
                    safe_rs = dr
                    break

            if clamped_cs != cs:
                if clamped_cs > 1:
                    cell["colspan"] = str(clamped_cs)
                else:
                    cell.attrs.pop("colspan", None)
            if safe_rs != rs:
                if safe_rs > 1:
                    cell["rowspan"] = str(safe_rs)
                else:
                    cell.attrs.pop("rowspan", None)

            for dr in range(1, safe_rs):
                occupied[r_idx + dr].append((col, row_end))
            col = row_end


def _convert_table(table: Tag) -> None:
    """Convert one `<table>` in place using bounded 2D ghost-cell resolution and an HTML5 clamp."""
    rows = _own_rows(table)
    if not rows:
        return

    num_rows = len(rows)
    grid_rows = [_direct_cells(tr) for tr in rows]
    max_cols = max((len(r) for r in grid_rows), default=0)
    if max_cols == 0:
        return

    grid: list[list[Tag | None]] = [
        [grid_rows[r][c] if c < len(grid_rows[r]) else None for c in range(max_cols)]
        for r in range(num_rows)
    ]

    # Pre-pass: reserve contiguous right ghosts (`owned_h`) up to `declared_data_cs - 1`.
    owned_h = [[False] * max_cols for _ in range(num_rows)]
    for r_idx in range(num_rows):
        for c_idx in range(max_cols):
            parent = grid[r_idx][c_idx]
            if parent is None or parent.get("data-kind") != "parent":
                continue
            limit = _declared_span(parent, "data-cs", max_cols) - 1
            c = c_idx + 1
            while c < max_cols and limit > 0 and _is_empty_ghost(grid[r_idx][c]):
                owned_h[r_idx][c] = True
                c += 1
                limit -= 1

    # Pass 1: bounded declared claim (`min(geom, declared)`) with `not processed` on both axes.
    processed = [[False] * max_cols for _ in range(num_rows)]
    parents: list[tuple[int, int, int, int]] = []

    for r_idx in range(num_rows):
        for c_idx in range(max_cols):
            cell = grid[r_idx][c_idx]
            if cell is None or processed[r_idx][c_idx]:
                continue

            if cell.get("data-kind") != "parent":
                if not _is_empty_ghost(cell):
                    processed[r_idx][c_idx] = True
                continue

            geom_cs = 1
            c = c_idx + 1
            while (
                c < max_cols
                and not processed[r_idx][c]
                and _is_empty_ghost(grid[r_idx][c])
            ):
                geom_cs += 1
                c += 1
            colspan = min(geom_cs, _declared_span(cell, "data-cs", geom_cs))

            max_rs = _declared_span(cell, "data-rs", num_rows)
            rowspan = 1
            r = r_idx + 1
            while (
                r < num_rows
                and rowspan < max_rs
                and all(
                    c_idx + dc < max_cols
                    and not owned_h[r][c_idx + dc]
                    and not processed[r][c_idx + dc]
                    and _is_empty_ghost(grid[r][c_idx + dc])
                    for dc in range(colspan)
                )
            ):
                rowspan += 1
                r += 1

            parents.append((r_idx, c_idx, colspan, rowspan))
            for dr in range(rowspan):
                for dc in range(colspan):
                    if r_idx + dr < num_rows and c_idx + dc < max_cols:
                        processed[r_idx + dr][c_idx + dc] = True

    # Pass 2: bounded unclaimed-ghost absorption for under-declared long spans.
    # Nominal width is the widest non-ghost-dominated row (`non_ghosts >= ghosts`), capping
    # horizontal absorption so runaway ghost loops cannot inflate `colspan`.
    nominal_width = 0
    for row in grid_rows:
        ghosts = sum(1 for c in row if _is_empty_ghost(c))
        if len(row) - ghosts >= ghosts:
            nominal_width = max(nominal_width, len(row))

    final_parents: list[tuple[int, int, int, int]] = []
    for r_idx, c_idx, cs, rs in parents:
        parent = grid[r_idx][c_idx]
        if parent is None:
            continue
        has_dcs = parent.get("data-cs") is not None
        has_drs = parent.get("data-rs") is not None

        if has_dcs or not has_drs:
            width_cap = (
                min(nominal_width, max_cols)
                if nominal_width > 0
                else min(max_cols, c_idx + cs + PASS2_FALLBACK_EXTRA_COLS)
            )
            while c_idx + cs < width_cap and all(
                not processed[r_idx + dr][c_idx + cs]
                and _is_empty_ghost(grid[r_idx + dr][c_idx + cs])
                for dr in range(rs)
            ):
                for dr in range(rs):
                    processed[r_idx + dr][c_idx + cs] = True
                cs += 1

        if has_drs or not has_dcs:
            while r_idx + rs < num_rows and all(
                c_idx + dc < max_cols
                and not processed[r_idx + rs][c_idx + dc]
                and _is_empty_ghost(grid[r_idx + rs][c_idx + dc])
                for dc in range(cs)
            ):
                for dc in range(cs):
                    processed[r_idx + rs][c_idx + dc] = True
                rs += 1

        final_parents.append((r_idx, c_idx, cs, rs))

    for r_idx, c_idx, cs, rs in final_parents:
        parent = grid[r_idx][c_idx]
        if parent is None:
            continue
        if cs > 1:
            parent["colspan"] = str(cs)
        else:
            parent.attrs.pop("colspan", None)
        if rs > 1:
            parent["rowspan"] = str(rs)
        else:
            parent.attrs.pop("rowspan", None)
        _strip_ghost_attrs(parent)

    # Pass 3: remove empty ghosts (preserve nonempty ghosts as plain cells), strip residual
    # ghost attributes from all cells, and clamp HTML5 slot occupancy.
    for tr in rows:
        for cell in _direct_cells(tr):
            if _is_empty_ghost(cell):
                cell.extract()
                continue
            _strip_ghost_attrs(cell)

    _clamp_html5_occupancy(rows)


def convert_merged_cells(html: str) -> str:
    """Turn parent/ghost merged cells into HTML5-valid `colspan`/`rowspan` tables.

    Args:
        html: HTML string with parent/ghost cells and `data-cs`/`data-rs` attributes.

    Returns:
        Modified HTML with HTML5-valid `colspan`/`rowspan` attributes and no residual
        `data-kind`/`data-cs`/`data-rs` attributes.
    """
    soup = BeautifulSoup(html, "html.parser")
    for table in soup.find_all("table"):
        if table.parent is None:
            continue
        _convert_table(table)
    return str(soup)
