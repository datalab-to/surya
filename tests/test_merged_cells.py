"""Unit tests for `surya.inference.merged_cells.convert_merged_cells` (no GPU required)."""

import random
import time

import pytest
from bs4 import BeautifulSoup

from surya.inference.merged_cells import convert_merged_cells
from surya.inference.parsers import clean_block_html, parse_full_page_html


def _assert_valid_html5_tables(html: str) -> None:
    """Assert zero HTML5 slot overlaps, zero out-of-bounds rowspans, and zero residual ghost attrs."""
    soup = BeautifulSoup(html, "html.parser")
    assert not soup.select(
        "td[data-kind],th[data-kind],td[data-cs],th[data-cs],td[data-rs],th[data-rs]"
    )
    groups = []
    for table in soup.find_all("table"):
        direct = []
        for child in table.find_all(recursive=False):
            if child.name == "tr":
                if not direct:
                    groups.append(direct)
                direct.append(child)
            else:
                direct = []
                if child.name in ("thead", "tbody", "tfoot"):
                    groups.append(child.find_all("tr", recursive=False))
    for rows in groups:
        num_rows = len(rows)
        occ: list[list[bool]] = [[] for _ in range(num_rows)]

        for r_idx, tr in enumerate(rows):
            col = 0
            for cell in tr.find_all(["td", "th"], recursive=False):
                for attr, limit in (("colspan", 1000), ("rowspan", 65534)):
                    if attr in cell.attrs:
                        raw = cell[attr]
                        assert str(int(raw)) == raw and 2 <= int(raw) <= limit

                while col < len(occ[r_idx]) and occ[r_idx][col]:
                    col += 1

                cs = int(cell.get("colspan", 1))
                rs = int(cell.get("rowspan", 1))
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
    assert out_malformed == ('<table><tr><td colspan="2">A</td><td>B</td></tr></table>')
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


_GHOST = '<td data-kind="ghost"></td>'


def test_group_boundaries_and_zero():
    rows = '<tr><td rowspan="0">a</td></tr><tr><td rowspan="9">b</td></tr>'
    html = (
        "<table>"
        + rows
        + "".join(f"<{g}>{rows}</{g}>" for g in ("thead", "tbody", "tbody", "tfoot"))
        + rows
        + "</table>"
    )
    output = convert_merged_cells(html)
    assert output.count('rowspan="2"') == 6
    _assert_valid_html5_tables(output)


def test_plain_clamp_and_stray_markers():
    html = '<TABLE><tr><td rowspan="4" data-rs="3">x</td><td colspan="abc"></td><td colspan="-3"></td><td colspan="99999"></td></tr></TABLE>'
    assert (
        clean_block_html(html)
        == '<table><tr><td>x</td><td></td><td></td><td colspan="1000"></td></tr></table>'
    )
    assert (
        clean_block_html('<table><tr><td rowspan="3"></td></tr></table>')
        == "<table><tr><td></td></tr></table>"
    )


def test_explicit_single_axes_and_stale_spans():
    for value in ("1", "0", "-5"):
        html = f'<table><tr><td data-kind="parent" data-cs="{value}" data-rs="{value}" colspan="4" rowspan="3">a</td>{_GHOST}</tr><tr>{_GHOST}</tr></table>'
        assert (
            convert_merged_cells(html) == "<table><tr><td>a</td></tr><tr></tr></table>"
        )


def test_physical_columns_and_nested_content():
    html = f'<table><tr><td colspan="2">x</td><td data-kind="parent" data-rs="2">y</td></tr><tr><td>a</td><td>b</td>{_GHOST}</tr></table>'
    assert '<td rowspan="2">y' in convert_merged_cells(html)
    html = '<table><tr><td data-kind="ghost" colspan="9"><table><tr><td data-rs="2"></td></tr></table></td></tr></table>'
    assert (
        convert_merged_cells(html)
        == "<table><tr><td><table><tr><td></td></tr></table></td></tr></table>"
    )
    _assert_valid_html5_tables(
        convert_merged_cells(
            '<table><tr><td><td data-kind="parent" data-cs="2">x</table>'
        )
    )


def test_ascii_span_saturation_and_vertical_limit():
    for value, width in [("٢", 3), ("9" * 5000, 3)]:
        html = f'<table><tr><td data-kind="parent" data-cs="{value}">a</td>{_GHOST * 2}</tr></table>'
        assert f'colspan="{width}"' in convert_merged_cells(html)
    html = (
        '<table><tr><td data-kind="parent" data-rs="2">a</td></tr>'
        + f"<tr>{_GHOST}</tr>" * 100
        + "</table>"
    )
    assert 'rowspan="10"' in convert_merged_cells(html)


def test_ragged_runaway():
    normal = "<tr>" + "<td>x</td>" * 4 + "</tr>"
    html = (
        "<table>"
        + normal * 500
        + '<tr><td data-kind="parent" data-cs="99999">a</td>'
        + _GHOST * 20000
        + "</tr></table>"
    )
    start = time.perf_counter()
    result = convert_merged_cells(html)
    assert time.perf_counter() - start < 1.5
    assert 'colspan="4"' in result


def test_large_plain_clamp():
    row = "<tr>" + '<td rowspan="0" colspan="1000"></td>' * 50 + "</tr>"
    start = time.perf_counter()
    result = convert_merged_cells("<table>" + row * 1000 + "</table>")
    assert time.perf_counter() - start < 5
    assert result.count('rowspan="1000"') == 50
    assert result.count('colspan="1000"') == 50000


def test_seeded_group_geometry():
    rng = random.Random(607)

    def cell():
        kind = rng.choice(["parent", "ghost", "plain"])
        key = rng.choice(
            ["colspan", "rowspan"] if kind == "plain" else ["data-cs", "data-rs"]
        )
        value = rng.choice(["0", "1", "2", "3", "-1", "bad", "07"])
        marker = "" if kind == "plain" else f' data-kind="{kind}"'
        content = "" if kind == "ghost" else "x"
        return f'<td{marker} {key}="{value}">{content}</td>'

    for _ in range(500):
        groups = []
        for group in ("", "thead", "tbody", "tbody", "tfoot", ""):
            rows = "".join(
                "<tr>" + "".join(cell() for _ in range(rng.randrange(6))) + "</tr>"
                for _ in range(rng.randrange(1, 5))
            )
            groups.append(f"<{group}>{rows}</{group}>" if group else rows)
        result = convert_merged_cells("<table>" + "".join(groups) + "</table>")
        _assert_valid_html5_tables(result)


def test_table_only_conversion_and_visible_ghosts():
    prefix = '<math>x < y</math><svg viewBox="0 0 1 1"><linearGradient/></svg>'
    assert convert_merged_cells(prefix) == prefix
    html = '<table><tr><td data-kind="ghost">&nbsp;</td><td data-kind="ghost">\u200b</td></tr></table>'
    assert (
        convert_merged_cells(prefix + html + prefix)
        == prefix + "<table><tr><td>\u200b</td></tr></table>" + prefix
    )


def test_plain_rowspan_shifts_vertical_claim():
    html = f'<table><tr><td rowspan="2">x</td><td data-kind="parent" data-rs="2">y</td></tr><tr>{_GHOST}</tr></table>'
    assert (
        convert_merged_cells(html)
        == '<table><tr><td rowspan="2">x</td><td rowspan="2">y</td></tr><tr></tr></table>'
    )


def test_math_and_svg_inside_table_cells_are_preserved_verbatim():
    assert (
        clean_block_html("<table><tr><td><math>a<b</math></td></tr></table>")
        == "<table><tr><td><math>a<b</math></td></tr></table>"
    )
    assert (
        clean_block_html("<table><tr><td><math>p < 0.001</math></td></tr></table>")
        == "<table><tr><td><math>p < 0.001</math></td></tr></table>"
    )
    svg = '<svg viewBox="0 0 1 1"><linearGradient/></svg>'
    assert (
        clean_block_html(f"<table><tr><td>{svg}</td></tr></table>")
        == f"<table><tr><td>{svg}</td></tr></table>"
    )


def test_math_in_ghost_cell_still_counts_as_visible_content():
    html = '<table><tr><td data-kind="ghost"><math>x</math></td><td>y</td></tr></table>'
    out = convert_merged_cells(html)
    assert "<math>x</math>" in out
    assert out.count("<td") == 2


def test_unclosed_table_does_not_swallow_later_full_page_blocks():
    text = (
        '<div data-label="Table" data-bbox="0 0 100 100"><table><tr><td>a</td></tr></div>'
        '<div data-label="Text" data-bbox="0 100 100 200"><p>hello</p><math>x < y</math></div>'
    )
    blocks = parse_full_page_html(text)
    assert [b.label for b in blocks] == ["Table", "Text"]
    assert "<p>hello</p>" in blocks[1].html
    assert "<math>x < y</math>" in blocks[1].html
    assert "<table" not in blocks[1].html


def test_commented_table_does_not_open_a_table():
    text = (
        '<div data-label="Text" data-bbox="0 0 100 50"><!-- <table> --><p>hi</p></div>'
        '<div data-label="Text" data-bbox="0 50 100 100"><math>x < y</math></div>'
    )
    blocks = parse_full_page_html(text)
    assert [b.label for b in blocks] == ["Text", "Text"]
    assert blocks[0].html == "<!-- <table> --><p>hi</p>"
    assert blocks[1].html == "<math>x < y</math>"


@pytest.mark.parametrize(
    ("html", "expected"),
    [
        pytest.param(
            '<table><tr><th colspan="4">Banner</th></tr>'
            f'<tr><td data-kind="parent" data-cs="4">Section</td>{_GHOST * 3}</tr></table>',
            '<table><tr><th colspan="4">Banner</th></tr>'
            '<tr><td colspan="4">Section</td></tr></table>',
            id="plain-colspan-banner-above-ghost-section",
        ),
        pytest.param(
            '<table><tr><td rowspan="2">A</td><td rowspan="2">B</td><td>C</td><td>D</td></tr>'
            f'<tr><td data-kind="parent" data-cs="500">Loop</td>{_GHOST * 499}</tr></table>',
            '<table><tr><td rowspan="2">A</td><td rowspan="2">B</td><td>C</td><td>D</td></tr>'
            '<tr><td colspan="2">Loop</td></tr></table>',
            id="leading-rowspan-pass1-physical-cap",
        ),
        pytest.param(
            '<table><tr><td rowspan="2">A</td><td rowspan="2">B</td><td>C</td><td>D</td></tr>'
            f'<tr><td data-kind="parent" data-cs="2">Loop</td>{_GHOST * 20}</tr></table>',
            '<table><tr><td rowspan="2">A</td><td rowspan="2">B</td><td>C</td><td>D</td></tr>'
            '<tr><td colspan="2">Loop</td></tr></table>',
            id="leading-rowspan-pass2-physical-cap",
        ),
    ],
)
def test_physical_nominal_width_and_caps(html, expected):
    out = convert_merged_cells(html)
    assert out == expected
    _assert_valid_html5_tables(out)


def test_multi_row_group_ghost_isolation_and_removal():
    html = (
        "<table>"
        '<thead><tr><th data-kind="parent" data-cs="2">H</th><th data-kind="ghost"></th></tr>'
        '<tr><th data-kind="parent" data-rs="3">Sub</th><th>B</th></tr></thead>'
        f'<tbody><tr>{_GHOST}<td data-kind="parent" data-rs="2">G1</td></tr>'
        f'<tr><td data-kind="parent" data-cs="2">S1</td>{_GHOST}</tr></tbody>'
        f'<tbody><tr><td data-kind="parent" data-cs="2">G2</td>{_GHOST}</tr>'
        f"<tr>{_GHOST}{_GHOST}</tr></tbody>"
        "</table>"
    )
    out = convert_merged_cells(html)
    assert out == (
        "<table>"
        '<thead><tr><th colspan="2">H</th></tr><tr><th>Sub</th><th>B</th></tr></thead>'
        '<tbody><tr><td>G1</td></tr><tr><td colspan="2">S1</td></tr></tbody>'
        '<tbody><tr><td colspan="2">G2</td></tr><tr></tr></tbody>'
        "</table>"
    )
    _assert_valid_html5_tables(out)

    many_groups = (
        "<table>" + f"<tbody><tr>{_GHOST}{_GHOST}</tr></tbody>" * 2000 + "</table>"
    )
    out_many = convert_merged_cells(many_groups)
    assert "data-kind" not in out_many
    assert out_many.count("<tbody><tr></tr></tbody>") == 2000


@pytest.mark.parametrize(
    ("html", "expected"),
    [
        pytest.param("<table></table>", "<table></table>", id="empty-table"),
        pytest.param(
            "<table><tr></tr></table>",
            "<table><tr></tr></table>",
            id="empty-row",
        ),
        pytest.param(
            '<div><td colspan="5" rowspan="3" data-kind="parent" data-cs="4">x</td>'
            '<td data-kind="ghost"></td><td colspan="5" rowspan="3">y</td></div>',
            '<div><td>x</td><td></td><td colspan="5">y</td></div>',
            id="stray-cells-outside-table",
        ),
        pytest.param(
            '<table><td colspan="5" rowspan="3">y</td></table>',
            '<table><td colspan="5">y</td></table>',
            id="stray-cell-direct-child-of-table",
        ),
        pytest.param(
            '<div><td colspan="5" rowspan="3">a</td><table><tr><td>b</td></tr></table></div>',
            '<div><td colspan="5">a</td><table><tr><td>b</td></tr></table></div>',
            id="stray-cell-inside-div-wrapping-table",
        ),
    ],
)
def test_empty_tables_and_stray_cells(html, expected):
    out = convert_merged_cells(html)
    assert out == expected
    _assert_valid_html5_tables(out)
    assert clean_block_html(html) == expected
