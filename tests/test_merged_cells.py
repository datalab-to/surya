"""Unit tests for `surya.inference.merged_cells.convert_merged_cells` (no GPU required)."""

from bs4 import BeautifulSoup

from surya.inference.merged_cells import convert_merged_cells
from surya.inference.parsers import clean_block_html


def _assert_valid_html5_tables(html: str) -> None:
    """Assert zero HTML5 slot overlaps, zero out-of-bounds rowspans, and zero residual ghost attrs."""
    soup = BeautifulSoup(html, "html.parser")
    for table in soup.find_all("table"):
        rows = [tr for tr in table.find_all("tr") if tr.find_parent("table") is table]
        num_rows = len(rows)
        occ: list[list[bool]] = [[] for _ in range(num_rows)]

        for r_idx, tr in enumerate(rows):
            col = 0
            for cell in tr.find_all(["td", "th"], recursive=False):
                for attr in ("data-kind", "data-cs", "data-rs"):
                    assert attr not in cell.attrs, (
                        f"residual {attr} in output table: {html}"
                    )

                while col < len(occ[r_idx]) and occ[r_idx][col]:
                    col += 1

                cs = max(1, int(cell.get("colspan", 1)))
                raw_rs = int(cell.get("rowspan", 1))
                rs = num_rows - r_idx if raw_rs == 0 else max(1, raw_rs)
                assert r_idx + rs <= num_rows, (
                    f"out-of-bounds rowspan={rs} at row {r_idx}/{num_rows}: {html}"
                )

                for dr in range(rs):
                    need = col + cs
                    if len(occ[r_idx + dr]) < need:
                        occ[r_idx + dr].extend([False] * (need - len(occ[r_idx + dr])))
                    for dc in range(cs):
                        assert not occ[r_idx + dr][col + dc], (
                            f"HTML5 slot overlap at ({r_idx + dr}, {col + dc}): {html}"
                        )
                        occ[r_idx + dr][col + dc] = True
                col += cs


def test_section_row_under_multirow_header_preserves_spans():
    """Header rowspans must not extend into a full-width section row's horizontal ghosts."""
    html = (
        "<table>"
        "<tr>"
        '<th data-kind="parent" data-rs="2">Species</th>'
        '<th data-kind="parent" data-cs="2">Group A</th><th data-kind="ghost"></th>'
        '<th data-kind="parent" data-rs="2">Total</th>'
        "</tr>"
        "<tr>"
        '<th data-kind="ghost"></th>'
        "<th>N</th><th>%</th>"
        '<th data-kind="ghost"></th>'
        "</tr>"
        "<tr>"
        '<td data-kind="parent" data-cs="4">Section 1</td>'
        '<td data-kind="ghost"></td><td data-kind="ghost"></td><td data-kind="ghost"></td>'
        "</tr>"
        "<tr><td>Row A</td><td>10</td><td>50</td><td>20</td></tr>"
        "</table>"
    )
    out = convert_merged_cells(html)
    assert out == (
        "<table>"
        '<tr><th rowspan="2">Species</th><th colspan="2">Group A</th><th rowspan="2">Total</th></tr>'
        "<tr><th>N</th><th>%</th></tr>"
        '<tr><td colspan="4">Section 1</td></tr>'
        "<tr><td>Row A</td><td>10</td><td>50</td><td>20</td></tr>"
        "</table>"
    )
    _assert_valid_html5_tables(out)


def test_vertical_rowspan_ghost_adjacent_to_lower_parent():
    """Lower parent must not steal an adjacent vertical ghost, and horizontal owners win contention."""
    html = (
        "<table>"
        "<tr>"
        '<th data-kind="parent" data-rs="3">Item</th>'
        "<th>Sub</th>"
        '<th data-kind="parent" data-rs="3">Note</th>'
        "</tr>"
        "<tr>"
        '<td data-kind="ghost"></td>'
        '<td data-kind="parent" data-rs="2">A</td>'
        '<td data-kind="ghost"></td>'
        "</tr>"
        "<tr>"
        '<td data-kind="ghost"></td>'
        '<td data-kind="ghost"></td>'
        '<td data-kind="ghost"></td>'
        "</tr>"
        "</table>"
    )
    out = convert_merged_cells(html)
    assert out == (
        "<table>"
        '<tr><th rowspan="3">Item</th><th>Sub</th><th rowspan="3">Note</th></tr>'
        '<tr><td rowspan="2">A</td></tr>'
        "<tr></tr>"
        "</table>"
    )
    _assert_valid_html5_tables(out)

    # Horizontal priority (`owned_h`) on contention at (1, 3):
    contended = (
        "<table>"
        "<tr>"
        "<th>C0</th><th>C1</th><th>C2</th>"
        '<th data-kind="parent" data-rs="2">Metric</th>'
        "</tr>"
        "<tr>"
        "<td>x</td>"
        '<td data-kind="parent" data-cs="3">Summary across columns</td>'
        '<td data-kind="ghost"></td><td data-kind="ghost"></td>'
        "</tr>"
        "</table>"
    )
    out_contended = convert_merged_cells(contended)
    assert out_contended == (
        "<table>"
        "<tr><th>C0</th><th>C1</th><th>C2</th><th>Metric</th></tr>"
        '<tr><td>x</td><td colspan="3">Summary across columns</td></tr>'
        "</table>"
    )
    _assert_valid_html5_tables(out_contended)


def test_over_declared_spans_and_oob_rowspan_clamped():
    """Over-declared data-cs/data-rs stop at real cells, and OOB rowspans clamp to table height."""
    html = (
        "<table>"
        "<tr>"
        '<td data-kind="parent" data-rs="21">Assets</td>'
        '<td data-kind="parent" data-cs="5">Header</td>'
        '<td data-kind="ghost"></td>'
        '<td data-kind="parent" data-rs="20">Net</td>'
        "</tr>"
        '<tr><td data-kind="ghost"></td><td>a1</td><td>a2</td><td data-kind="ghost"></td></tr>'
        '<tr><td data-kind="ghost"></td><td>b1</td><td>b2</td><td data-kind="ghost"></td></tr>'
        '<tr><td>Liabilities</td><td>c1</td><td>c2</td><td data-kind="ghost"></td></tr>'
        "</table>"
    )
    out = convert_merged_cells(html)
    assert out == (
        "<table>"
        '<tr><td rowspan="3">Assets</td><td colspan="2">Header</td><td rowspan="4">Net</td></tr>'
        "<tr><td>a1</td><td>a2</td></tr>"
        "<tr><td>b1</td><td>b2</td></tr>"
        "<tr><td>Liabilities</td><td>c1</td><td>c2</td></tr>"
        "</table>"
    )
    _assert_valid_html5_tables(out)

    # Plain non-ghost table with OOB rowspan is also clamped by HTML5 occupancy validation.
    plain_oob = (
        '<table><tr><td rowspan="10">A</td><td>B</td></tr><tr><td>C</td></tr></table>'
    )
    out_plain = convert_merged_cells(plain_oob)
    assert out_plain == (
        '<table><tr><td rowspan="2">A</td><td>B</td></tr><tr><td>C</td></tr></table>'
    )
    _assert_valid_html5_tables(out_plain)


def test_under_declared_long_spans_absorbed_in_pass2():
    """Under-declared long spans absorb adjacent unclaimed ghosts along their declared axis."""
    # Under-declared vertical span (24 -> 25 rows):
    vert_rows = ['<tr><td data-kind="parent" data-rs="24">Group</td><td>r0</td></tr>']
    vert_rows.extend(
        f'<tr><td data-kind="ghost"></td><td>r{r}</td></tr>' for r in range(1, 25)
    )
    out_vert = convert_merged_cells("<table>" + "".join(vert_rows) + "</table>")
    assert '<td rowspan="25">Group</td>' in out_vert
    _assert_valid_html5_tables(out_vert)

    # Under-declared horizontal span (30 -> 31 columns):
    horiz = (
        "<table>"
        '<tr><th data-kind="parent" data-rs="2">Station</th>'
        '<th data-kind="parent" data-cs="30">Day of month</th>'
        + '<th data-kind="ghost"></th>'
        * 30
        + '<th data-kind="parent" data-rs="2">Total</th></tr>'
        '<tr><th data-kind="ghost"></th>'
        + "".join(f"<th>{d}</th>" for d in range(1, 32))
        + '<th data-kind="ghost"></th></tr>'
        "<tr><td>Site A</td>"
        + "".join(f"<td>{d}</td>" for d in range(1, 32))
        + "<td>100</td></tr></table>"
    )
    out_horiz = convert_merged_cells(horiz)
    assert '<th colspan="31">Day of month</th>' in out_horiz
    _assert_valid_html5_tables(out_horiz)

    # Under-declared 2D span (`data-cs="2" data-rs="2"` with 3x3 ghost block):
    two_d = (
        "<table>"
        '<tr><th data-kind="parent" data-cs="2" data-rs="2">Block</th>'
        '<th data-kind="ghost"></th><th data-kind="ghost"></th><th>R0</th></tr>'
        '<tr><td data-kind="ghost"></td><td data-kind="ghost"></td><td data-kind="ghost"></td><td>R1</td></tr>'
        '<tr><td data-kind="ghost"></td><td data-kind="ghost"></td><td data-kind="ghost"></td><td>R2</td></tr>'
        "<tr><td>a</td><td>b</td><td>c</td><td>d</td></tr>"
        "</table>"
    )
    out_2d = convert_merged_cells(two_d)
    assert out_2d == (
        "<table>"
        '<tr><th colspan="3" rowspan="3">Block</th><th>R0</th></tr>'
        "<tr><td>R1</td></tr>"
        "<tr><td>R2</td></tr>"
        "<tr><td>a</td><td>b</td><td>c</td><td>d</td></tr>"
        "</table>"
    )
    _assert_valid_html5_tables(out_2d)


def test_nested_table_rows_remain_isolated():
    """Outer and inner tables resolve only their own direct `<tr>` elements."""
    html = (
        "<table>"
        '<tr><th data-kind="parent" data-cs="2">Outer</th><th data-kind="ghost"></th></tr>'
        "<tr>"
        "<td>"
        "<table>"
        '<tr><td data-kind="parent" data-rs="2">Inner</td><td>i1</td></tr>'
        '<tr><td data-kind="ghost"></td><td>i2</td></tr>'
        "</table>"
        "</td>"
        "<td>o2</td>"
        "</tr>"
        "</table>"
    )
    out = convert_merged_cells(html)
    assert out == (
        "<table>"
        '<tr><th colspan="2">Outer</th></tr>'
        "<tr>"
        "<td><table>"
        '<tr><td rowspan="2">Inner</td><td>i1</td></tr>'
        "<tr><td>i2</td></tr>"
        "</table></td>"
        "<td>o2</td>"
        "</tr>"
        "</table>"
    )
    _assert_valid_html5_tables(out)


def test_runaway_ghost_loop_ragged_overlap_clamp_and_nonempty_ghosts():
    """Runaway ghost tails are width-capped, ragged HTML5 overlaps clamp, and nonempty ghosts survive."""
    # Multi-row table with 4-col normal rows and a 479-ghost runaway tail:
    multi = (
        "<table>"
        "<tr><th>C1</th><th>C2</th><th>C3</th><th>C4</th></tr>"
        '<tr><td data-kind="parent" data-cs="2">Loop</td>'
        + '<td data-kind="ghost"></td>'
        * 479
        + "</tr>"
        "<tr><td>1</td><td>2</td><td>3</td><td>4</td></tr>"
        "</table>"
    )
    out_multi = convert_merged_cells(multi)
    assert out_multi == (
        "<table>"
        "<tr><th>C1</th><th>C2</th><th>C3</th><th>C4</th></tr>"
        '<tr><td colspan="4">Loop</td></tr>'
        "<tr><td>1</td><td>2</td><td>3</td><td>4</td></tr>"
        "</table>"
    )
    _assert_valid_html5_tables(out_multi)

    # Single-row ghost-only runaway loop (fallback cap: cs + 8 = 10):
    single = (
        '<table><tr><td data-kind="parent" data-cs="2">Loop</td>'
        + '<td data-kind="ghost"></td>' * 479
        + "</tr></table>"
    )
    out_single = convert_merged_cells(single)
    assert out_single == '<table><tr><td colspan="10">Loop</td></tr></table>'
    _assert_valid_html5_tables(out_single)

    # Ragged row where removing an orphan ghost shifts a `rowspan="2"` cell left into HTML5
    # slot (1, 2); the final HTML5 occupancy clamp shrinks row 2's `colspan="3"` to `colspan="2"`.
    ragged = (
        "<table>"
        '<tr><th data-kind="parent" data-cs="3">Top</th>'
        '<th data-kind="ghost"></th><th data-kind="ghost"></th><th>R</th></tr>'
        '<tr><td>a</td><td>b</td><td data-kind="ghost"></td>'
        '<td data-kind="parent" data-rs="2">Shift</td></tr>'
        '<tr><td data-kind="parent" data-cs="3">Wide</td>'
        '<td data-kind="ghost"></td><td data-kind="ghost"></td><td data-kind="ghost"></td></tr>'
        "</table>"
    )
    out_ragged = convert_merged_cells(ragged)
    assert out_ragged == (
        "<table>"
        '<tr><th colspan="3">Top</th><th>R</th></tr>'
        '<tr><td>a</td><td>b</td><td rowspan="2">Shift</td></tr>'
        '<tr><td colspan="2">Wide</td></tr>'
        "</table>"
    )
    _assert_valid_html5_tables(out_ragged)

    # Nonempty ghosts (text or embedded media) are preserved as plain cells without
    # double-counting them into a parent's span; stray ghost attrs are stripped.
    nonempty = (
        "<table><tr>"
        '<td data-kind="parent" data-cs="2">P</td>'
        '<td data-kind="ghost">   </td>'
        '<td data-kind="ghost">keep</td>'
        '<td data-kind="ghost"><img src="x.png"/></td>'
        '<td data-cs="9" data-rs="9" data-kind="stray">plain</td>'
        "</tr></table>"
    )
    out_nonempty = convert_merged_cells(nonempty)
    assert out_nonempty == (
        "<table><tr>"
        '<td colspan="2">P</td>'
        "<td>keep</td>"
        '<td><img src="x.png"/></td>'
        "<td>plain</td>"
        "</tr></table>"
    )
    _assert_valid_html5_tables(out_nonempty)

    adjacent = (
        "<table>"
        '<tr><td data-kind="parent" data-cs="2">P</td><td data-kind="ghost">keep</td></tr>'
        "<tr><td>a</td><td>b</td></tr>"
        "</table>"
    )
    out_adjacent = convert_merged_cells(adjacent)
    assert (
        out_adjacent
        == "<table><tr><td>P</td><td>keep</td></tr><tr><td>a</td><td>b</td></tr></table>"
    )
    _assert_valid_html5_tables(out_adjacent)


def test_legacy_undeclared_malformed_and_compact_integration():
    """Parents without data-cs/data-rs infer from geometry; compact block HTML stays valid."""
    legacy = (
        "<table>"
        '<tr><th data-kind="parent">H</th><th data-kind="ghost"></th><th>X</th></tr>'
        '<tr><td data-kind="ghost"></td><td data-kind="ghost"></td><td>Y</td></tr>'
        "</table>"
    )
    out_legacy = convert_merged_cells(legacy)
    assert out_legacy == (
        "<table>"
        '<tr><th colspan="2" rowspan="2">H</th><th>X</th></tr>'
        "<tr><td>Y</td></tr>"
        "</table>"
    )
    _assert_valid_html5_tables(out_legacy)

    malformed = (
        "<table><tr>"
        '<td data-kind="parent" data-cs="bad">A</td><td data-kind="ghost"></td>'
        '<td data-kind="parent" data-cs="0">B</td><td data-kind="ghost"></td>'
        "</tr></table>"
    )
    out_malformed = convert_merged_cells(malformed)
    assert out_malformed == (
        '<table><tr><td colspan="2">A</td><td colspan="2">B</td></tr></table>'
    )
    _assert_valid_html5_tables(out_malformed)

    # Compact HTML with omitted closing tags routed through `clean_block_html`:
    compact = (
        '<table><tr><td>a<td data-rs="2" data-kind="parent">B'
        '<tr><td>c<td data-kind="ghost">'
        '<tr><td data-cs="2" data-kind="parent">Total<td data-kind="ghost"></table>'
    )
    out_compact = clean_block_html(compact)
    soup = BeautifulSoup(out_compact, "html.parser")
    rows = [
        [
            (c.get_text(), int(c.get("colspan", 1)), int(c.get("rowspan", 1)))
            for c in tr.find_all("td")
        ]
        for tr in soup.find_all("tr")
    ]
    assert rows == [[("a", 1, 1), ("B", 1, 2)], [("c", 1, 1)], [("Total", 2, 1)]]
    _assert_valid_html5_tables(out_compact)
