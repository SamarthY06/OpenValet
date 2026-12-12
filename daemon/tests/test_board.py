"""The board: validator (hostile input in, canonical markup out) and the pending/applied state."""

from __future__ import annotations

import json

import pytest

from macd import board as B
from macd.board import Board, BoardError, parse_call, parse_draw, parse_write


def draw(svg: str) -> str:
    return parse_draw(svg)[0]


def offer(b: Board, turn: int = 1, **args: str) -> int:
    ops, _ = parse_call(args)
    return b.offer(turn, *ops)


# ----------------------------------------------------------------------------- draw: what is kept


def test_canonical_output_orders_attributes_and_drops_habits():
    out, ignored = parse_draw('<rect class="accent thick" height="50" width="100" y="20" x="10" fill="red" '
                              'stroke="#000" stroke-width="2" style="fill:red" id="a"/>')
    assert out == '<rect x="10" y="20" width="100" height="50" class="accent thick"/>'
    assert ignored == []  # habit attributes go without a word


def test_every_allowed_element_round_trips():
    src = ('<g><path d="M 0 0 L 10 10"/><line x1="0" y1="0" x2="5" y2="5"/><polyline points="0,0 5,5"/>'
           '<polygon points="0,0 5,5 5,0"/><rect x="1" y="1" width="2" height="2"/><circle cx="1" cy="1" r="1"/>'
           '<ellipse cx="1" cy="1" rx="2" ry="1"/><text x="1" y="1">a<tspan dx="2">b</tspan></text></g>')
    assert draw(src) == src


def test_other_attributes_are_dropped_and_named():
    out, ignored = parse_draw('<circle cx="5" cy="5" r="2" onclick="x()" href="http://e" data-a="1" onclick2="y"/>')
    assert out == '<circle cx="5" cy="5" r="2"/>'
    assert ignored == ["onclick", "href", "data-a", "onclick2"]


def test_unknown_class_tokens_are_dropped():
    assert draw('<line x1="0" y1="0" x2="1" y2="1" class="arrow evil accent arrow"/>') == \
        '<line x1="0" y1="0" x2="1" y2="1" class="arrow accent"/>'
    assert draw('<line x1="0" y1="0" x2="1" y2="1" class="x y"/>') == '<line x1="0" y1="0" x2="1" y2="1"/>'


def test_numbers_are_clamped():
    assert draw('<rect x="-99999" y="99999" width="-5" height="1e2" rx="0.126"/>'.replace('height="1e2" ', "")) == \
        '<rect x="-2000" y="3000" rx="0.13" width="0"/>'
    assert draw('<text x="0" y="0" font-size="500" opacity="7">a</text>') == \
        '<text x="0" y="0" font-size="72" opacity="1">a</text>'
    assert draw('<text x="0" y="0" font-size="1" opacity="-1">a</text>') == \
        '<text x="0" y="0" font-size="16" opacity="0">a</text>'
    assert draw(f'<circle cx="{"9" * 400}" cy="12px" r=".5"/>') == '<circle cx="3000" cy="12" r="0.5"/>'


@pytest.mark.parametrize("value", ["NaN", "inf", "Infinity", "1e3", "0x10", "10%", "1 2", "calc(1)", "", "١٢"])
def test_numbers_outside_the_grammar_are_rejected(value):
    with pytest.raises(BoardError, match="plain number"):
        parse_draw(f'<circle cx="{value}" cy="1" r="1"/>')


def test_path_is_tokenised_and_clamped():
    assert draw('<path d="M10-20L.5.5,99999 7z"/>') == '<path d="M 10 -20 L 0.5 0.5 3000 7 z"/>'
    assert draw('<path d="m 1,2 c 3 4 5 6 7 8 a 5 5 0 0 1 3 3 Z"/>') == \
        '<path d="m 1 2 c 3 4 5 6 7 8 a 5 5 0 0 1 3 3 Z"/>'


@pytest.mark.parametrize("d", ["M 0 0 url(#a)", "M 0 0 L 1e9 1", "L 0 0", "M 0 0; x", "javascript:1", "  ",
                               "M 0 0 L 5", "M 0 0 L", "M 0 0 Z 1", "M 100 100 a50 50 0 01100 0", "M 0 0 C 1 2 3 4 5"])
def test_bad_paths_are_rejected(d):
    with pytest.raises(BoardError):
        parse_draw(f'<path d="{d}"/>')


def test_path_length_limit():
    with pytest.raises(BoardError, match="2000"):
        parse_draw(f'<path d="M 0 0{" L 1 1" * 400}"/>')


def test_points():
    assert draw('<polyline points="0,0 10 20,30,40"/>') == '<polyline points="0,0 10,20 30,40"/>'
    assert draw('<polygon points="99999,-99999 1,1"/>') == '<polygon points="3000,-2000 1,1"/>'
    for bad in ("1,2 3", "a,b", "1,2;3,4", "5"):
        with pytest.raises(BoardError):
            parse_draw(f'<polyline points="{bad}"/>')


def test_transform_allowlist():
    assert draw('<g transform="translate(10,20) rotate(45) scale(2 0.5)"><rect x="0" y="0"/></g>') == \
        '<g transform="translate(10 20) rotate(45) scale(2 0.5)"><rect x="0" y="0"/></g>'
    assert draw('<g transform="rotate(30, 100, 100)"><rect x="0" y="0"/></g>') == \
        '<g transform="rotate(30 100 100)"><rect x="0" y="0"/></g>'
    for bad in ("matrix(1 0 0 1 0 0)", "skewX(10)", "scale(100)", "scale(0)", "scale(-1)", "translate(1 2 3)",
                "rotate(1 2)", "translate(a)", "translate(1) url(x)", "scale()", "scale(2", "scale(1e2)"):
        with pytest.raises(BoardError):
            parse_draw(f'<g transform="{bad}"><rect x="0" y="0"/></g>')


def test_nested_scale_cannot_multiply_past_the_bound():
    ok = '<g transform="scale(5)"><g transform="scale(2)"><rect x="0" y="0"/></g></g>'
    assert draw(ok) == ok
    with pytest.raises(BoardError, match="scale"):
        parse_draw('<g transform="scale(5)"><g transform="scale(5)"><rect x="0" y="0"/></g></g>')
    with pytest.raises(BoardError, match="scale"):
        parse_draw('<g transform="scale(0.2)"><rect x="0" y="0" transform="scale(0.2)"/></g>')
    with pytest.raises(BoardError, match="scale"):
        parse_draw('<rect x="0" y="0" transform="scale(4) scale(4)"/>')


def test_text_is_kept_as_text_and_escaped():
    assert draw('<text x="1" y="2" text-anchor="middle">a &lt;script&gt; &amp;  b\n c</text>') == \
        '<text x="1" y="2" text-anchor="middle">a &lt;script&gt; &amp; b c</text>'
    out, ignored = parse_draw('<text x="1" y="2" text-anchor="url(x)">a</text>')
    assert out == '<text x="1" y="2">a</text>' and ignored == ["text-anchor"]
    with pytest.raises(BoardError, match="120"):
        parse_draw(f'<text x="1" y="2">{"a" * 121}</text>')
    with pytest.raises(BoardError, match="120"):
        parse_draw(f'<text x="1" y="2">{"a" * 100}<tspan>{"b" * 30}</tspan></text>')


def test_svg_namespace_is_accepted_and_a_wrapper_is_explained():
    assert draw('<s:rect xmlns:s="http://www.w3.org/2000/svg" x="1" y="1"/>') == '<rect x="1" y="1"/>'
    assert draw('<g xmlns="http://www.w3.org/2000/svg"><rect x="1" y="1"/></g>') == '<g><rect x="1" y="1"/></g>'
    with pytest.raises(BoardError, match="without an svg wrapper"):
        parse_draw('<svg viewBox="0 0 800 500"><rect x="1" y="1"/></svg>')


# ----------------------------------------------------------------------------- draw: hostile input


@pytest.mark.parametrize("svg", [
    "<script>alert(1)</script>",
    "<foreignObject><div>x</div></foreignObject>",
    '<image href="http://evil/x.png"/>',
    '<a href="http://evil"><rect x="0" y="0"/></a>',
    '<use href="#x"/>',
    "<style>*{fill:red}</style>",
    '<animate attributeName="x"/>',
    '<rect xmlns="http://evil" x="0" y="0"/>',
    '<x:script xmlns:x="http://www.w3.org/1999/xhtml">1</x:script>',
    '<g><g><g><g><rect x="0" y="0"/></g></g></g></g>',
    '<rect x="0" y="0"><circle cx="1" cy="1" r="1"/></rect>',
    '<g><tspan>a</tspan></g>',
    '<text x="0" y="0"><rect x="0" y="0"/></text>',
    '<text x="0" y="0"><tspan><tspan>a</tspan></tspan></text>',
])
def test_disallowed_structure_is_rejected(svg):
    with pytest.raises(BoardError):
        parse_draw(svg)


def test_unknown_element_names_the_allowed_set():
    with pytest.raises(BoardError) as e:
        parse_draw('<image href="x"/>')
    assert "<image> is not allowed" in str(e.value)
    assert "g, path, line, polyline, polygon, rect, circle, ellipse, text, tspan" in str(e.value)


@pytest.mark.parametrize("svg", [
    '<!DOCTYPE x [<!ENTITY a "aaaa">]><text x="0" y="0">&a;</text>',
    '<?xml version="1.0"?><rect x="0" y="0"/>',
    '<!-- c --><rect x="0" y="0"/>',
    '<text x="0" y="0"><![CDATA[<script>]]></text>',
    '<?xml-stylesheet href="http://evil"?><rect x="0" y="0"/>',
])
def test_markup_declarations_are_rejected_before_parsing(svg):
    with pytest.raises(BoardError, match="plain shape elements"):
        parse_draw(svg)


@pytest.mark.parametrize("svg", [
    '<rect x="0" y="0">', '<rect x=0/>', '</svg><script/><svg>', '<text x="0" y="0">&undefined;</text>',
    '<rect xlink:href="x"/>', '<rect x="0"\x00/>', "just words", "",
])
def test_malformed_or_empty_input_is_rejected(svg):
    with pytest.raises(BoardError):
        parse_draw(svg)


def test_nothing_that_could_carry_a_url_survives():
    hostile = ('<g onload="fetch(1)" style="background:url(http://e)" clip-path="url(#c)" filter="url(http://e)" '
               'mask="url(#m)"><rect x="0" y="0" fill="url(http://e/x)" class="url(http://e) accent"/>'
               '<text x="1" y="1" font-family="url(http://e)">http://shown.as/text</text></g>')
    out, ignored = parse_draw(hostile)
    assert out == '<g><rect x="0" y="0" class="accent"/><text x="1" y="1">http://shown.as/text</text></g>'
    assert ignored == ["onload", "clip-path", "filter", "mask"]
    assert "url(" not in out and "=\"http" not in out


def test_per_call_limits():
    forty = '<rect x="0" y="0"/>' * B.MAX_ELEMENTS
    assert draw(forty).count("<rect") == 40
    with pytest.raises(BoardError, match="Too many elements"):
        parse_draw(forty + '<rect x="0" y="0"/>')
    with pytest.raises(BoardError, match="too large"):
        parse_draw('<text x="0" y="0">a</text>' + " " * B.MAX_DRAW_BYTES)
    deep = "<g>" * 500 + "</g>" * 500
    with pytest.raises(BoardError):
        parse_draw(deep)


def test_ignored_names_are_bounded():
    attrs = " ".join(f'a{i}{"x" * 40}="1"' for i in range(20))
    _, ignored = parse_draw(f'<rect x="0" y="0" {attrs}/>')
    assert len(ignored) <= 8 and all(len(n) <= 24 for n in ignored)


# ----------------------------------------------------------------------------- write, title, call


def test_write_lines_and_styles():
    assert parse_write("# Heading\n- one\n* two\nplain  text\n\n   \n## Sub") == [
        {"style": "heading", "text": "Heading"}, {"style": "bullet", "text": "one"},
        {"style": "bullet", "text": "two"}, {"style": "plain", "text": "plain text"},
        {"style": "heading", "text": "Sub"}]
    assert parse_write("-5 is negative\n#hashtag") == [{"style": "plain", "text": "-5 is negative"},
                                                        {"style": "plain", "text": "#hashtag"}]
    assert parse_write("a\x00\x1b[31mb\u202ec <b>") == [{"style": "plain", "text": "a[31mbc <b>"}]


def test_write_limits():
    assert len(parse_write("\n".join(["x"] * 12))) == 12
    with pytest.raises(BoardError, match="12 lines"):
        parse_write("\n".join(["x"] * 13))
    with pytest.raises(BoardError, match="600"):
        parse_write("x" * 601)
    with pytest.raises(BoardError, match="empty"):
        parse_write(" \n\t\n")


def test_call_shapes():
    assert parse_call({"write": "hi"}) == ([{"op": "add", "block": {"id": "", "kind": "text", "lines": [
        {"style": "plain", "text": "hi"}]}}], [])
    ops, ignored = parse_call({"draw": '<rect x="1" y="1" bogus="1"/>', "into": " b2 ", "title": " A  title\n"})
    assert ops == [{"op": "title", "title": "A title"}, {"op": "layer", "id": "b2", "svg": '<rect x="1" y="1"/>'}]
    assert ignored == ["bogus"]
    assert parse_call({"erase": "all"}) == ([{"op": "clear"}], [])
    assert parse_call({"erase": "b3", "title": "T"}) == ([{"op": "erase", "id": "b3"}, {"op": "title", "title": "T"}],
                                                        [])
    assert parse_call({"title": "Only", "draw": "", "write": None}) == ([{"op": "title", "title": "Only"}], [])


@pytest.mark.parametrize("args, match", [
    ({}, "Nothing to do"),
    ({"draw": '<rect x="0" y="0"/>', "write": "x"}, "one of draw, write or erase"),
    ({"write": "x", "erase": "b1"}, "one of draw, write or erase"),
    ({"write": "x", "into": "b1"}, "into goes with draw"),
    ({"title": "x" * 81}, "80"),
    ({"write": 5}, "must be text"),
    ({"draw": ["<rect/>"]}, "must be text"),
])
def test_bad_calls(args, match):
    with pytest.raises(BoardError, match=match):
        parse_call(args)


# ----------------------------------------------------------------------------- Board


def test_offer_is_pending_until_applied_and_events_match_the_wire_format():
    b = Board()
    s1 = offer(b, title="Light", draw='<rect x="1" y="1"/>')
    s2 = offer(b, write="# Notes\n- one")
    s3 = offer(b, draw='<circle cx="1" cy="1" r="1"/>', into="b1")
    assert (s1, s2, s3) == (2, 3, 4) and b.pending == 4
    assert b.snapshot() == {"rev": 0, "title": "", "blocks": []}
    assert b.outline() == 'Board "Light": b1 figure (2 layers), b2 text "Notes".'

    assert b.apply_through(s1) == [
        {"event": "board", "op": "title", "title": "Light", "rev": 1},
        {"event": "board", "op": "add", "rev": 2, "block": {"id": "b1", "kind": "figure",
                                                            "layers": ['<rect x="1" y="1"/>']}}]
    assert b.apply_through(s1) == [] and b.apply_through(0) == []  # idempotent
    assert b.apply_through(s3) == [
        {"event": "board", "op": "add", "rev": 3, "block": {"id": "b2", "kind": "text", "lines": [
            {"style": "heading", "text": "Notes"}, {"style": "bullet", "text": "one"}]}},
        {"event": "board", "op": "layer", "rev": 4, "id": "b1", "svg": '<circle cx="1" cy="1" r="1"/>'}]
    assert b.pending == 0
    snap = b.snapshot()
    assert snap["rev"] == 4 and snap["title"] == "Light"
    assert snap["blocks"] == [
        {"id": "b1", "kind": "figure", "layers": ['<rect x="1" y="1"/>', '<circle cx="1" cy="1" r="1"/>']},
        {"id": "b2", "kind": "text", "lines": [{"style": "heading", "text": "Notes"},
                                               {"style": "bullet", "text": "one"}]}]
    json.dumps(snap)


def test_events_and_snapshot_do_not_alias_the_state():
    b = Board()
    ev = b.apply_through(offer(b, draw='<rect x="1" y="1"/>'))
    ev[0]["block"]["layers"].append("x")
    b.snapshot()["blocks"].clear()
    assert b.snapshot()["blocks"] == [{"id": "b1", "kind": "figure", "layers": ['<rect x="1" y="1"/>']}]


def test_erase_and_clear():
    b = Board()
    b.apply_through(offer(b, title="T", write="one"))
    b.apply_through(offer(b, write="two"))
    assert b.apply_through(offer(b, erase="b1")) == [{"event": "board", "op": "erase", "rev": 4, "id": "b1"}]
    assert b.outline() == 'Board "T": b2 text "two".'
    # clear wipes the title too, and says so with a title event a client can apply blindly
    assert b.apply_through(offer(b, erase="all")) == [{"event": "board", "op": "clear", "rev": 5},
                                                      {"event": "board", "op": "title", "title": "", "rev": 6}]
    assert b.snapshot() == {"rev": 6, "title": "", "blocks": []} and b.outline() == "Board: empty."
    assert b.apply_through(offer(b, erase="all")) == [{"event": "board", "op": "clear", "rev": 7}]
    assert offer(b, write="again") and b.outline() == 'Board: b3 text "again".'  # ids are not reused


def test_into_and_erase_must_name_an_existing_block():
    b = Board()
    offer(b, write="text block")
    offer(b, draw='<rect x="1" y="1"/>')
    for args, match in (({"erase": "b9"}, 'no block "b9"'), ({"erase": "*"}, "no block with that id"),
                        ({"erase": "b1, b2"}, "no block with that id"),
                        ({"draw": '<rect x="1" y="1"/>', "into": "b1"}, "written block"),
                        ({"draw": '<rect x="1" y="1"/>', "into": "#b2"}, "no block with that id")):
        with pytest.raises(BoardError, match=match) as e:
            offer(b, **args)
        assert "<" not in str(e.value) and "*" not in str(e.value)
    assert b.pending == 2  # a refused call records nothing


def test_all_and_block_ids_are_read_without_regard_to_case():
    b = Board()
    offer(b, draw="<circle cx='5' cy='5' r='2'/>")
    offer(b, draw="<line x1='0' y1='0' x2='5' y2='5'/>", into=" B1 ")
    assert [e["op"] for e in b.apply_through(offer(b, erase="All"))] == ["add", "layer", "clear"]


def test_a_marker_definition_is_answered_with_the_arrow_class():
    with pytest.raises(BoardError, match='class="arrow"'):
        parse_draw('<defs><marker id="a"><path d="M 0 0 L 4 2 L 0 4"/></marker></defs>')
    with pytest.raises(BoardError, match="&lt;"):
        parse_draw("<text x='1' y='1'>a < b</text>")


def test_pending_steps_count_for_later_calls():
    b = Board()
    offer(b, draw='<rect x="1" y="1"/>')
    offer(b, draw='<rect x="2" y="2"/>', into="b1")  # the figure is not visible yet, but it was offered
    offer(b, erase="b1")
    with pytest.raises(BoardError, match="no block"):
        offer(b, draw='<rect x="3" y="3"/>', into="b1")


def test_drop_pending_by_turn_and_all():
    b = Board()
    a = offer(b, 1, write="turn one")
    offer(b, 2, write="turn two")
    c = offer(b, 2, draw='<rect x="1" y="1"/>')
    assert b.drop_pending(2) == 2 and b.pending == 1
    assert b.apply_through(c) == [{"event": "board", "op": "add", "rev": 1, "block": {
        "id": "b1", "kind": "text", "lines": [{"style": "plain", "text": "turn one"}]}}]
    assert b.apply_through(c) == [] and a == 1
    offer(b, 3, write="x")
    offer(b, 4, write="y")
    assert b.drop_pending() == 2 and b.drop_pending() == 0 and b.pending == 0
    assert offer(b, 5, write="z") > c  # a seq is never handed out twice, so an old closure applies nothing new
    assert b.outline() == 'Board: b1 text "turn one", b6 text "z".'


def test_a_step_whose_target_is_gone_applies_as_nothing():
    b = Board()
    b.apply_through(offer(b, 1, draw='<rect x="1" y="1"/>'))
    layer = offer(b, 2, draw='<rect x="2" y="2"/>', into="b1")
    b._state.blocks.clear()  # cannot happen through offer; apply must still not raise
    assert b.apply_through(layer) == [] and b.rev == 1


def test_block_layer_and_size_limits():
    b = Board()
    for _ in range(B.MAX_BLOCKS):
        offer(b, write="x")
    with pytest.raises(BoardError, match="full"):
        offer(b, write="one too many")
    offer(b, erase="b1")
    offer(b, draw='<rect x="1" y="1"/>')
    for _ in range(B.MAX_LAYERS - 1):
        offer(b, draw='<rect x="1" y="1"/>', into="b41")
    with pytest.raises(BoardError, match="12 layers"):
        offer(b, draw='<rect x="1" y="1"/>', into="b41")


def test_whole_board_size_cap(monkeypatch):
    monkeypatch.setattr(B, "MAX_BOARD_BYTES", 2000)
    b = Board()
    big = '<path d="M 0 0' + " L 100 100" * 90 + '"/>'
    offer(b, draw=big)
    offer(b, draw=big, into="b1")
    before = b.pending
    with pytest.raises(BoardError, match="full"):
        offer(b, title="still counted", draw=big)
    assert b.pending == before and b.outline() == "Board: b1 figure (2 layers)."  # all or nothing
    b.apply_through(99)
    assert len(json.dumps(b.snapshot())) < 2000 + 100


def test_snapshot_stays_far_under_the_control_line_limit():
    b = Board()
    big = '<path d="M 0 0' + " L 1234.56 1234.56" * 110 + '"/>'
    with pytest.raises(BoardError, match="full"):
        for i in range(B.MAX_BLOCKS):
            offer(b, draw=big * 3)
            for _ in range(B.MAX_LAYERS - 1):
                offer(b, draw=big * 3, into=f"b{i + 1}")
    b.apply_through(10 ** 9)
    assert len(json.dumps(b.snapshot()).encode()) <= B.MAX_BOARD_BYTES + 200 < 4 * 1024 * 1024


def test_clear_for_a_new_conversation():
    b = Board()
    assert b.clear() == [] and b.rev == 0  # nothing visible: nothing to publish
    offer(b, write="pending only")
    assert b.clear() == [] and b.pending == 0
    b.apply_through(offer(b, title="T", write="shown"))
    offer(b, write="never shown")
    assert b.clear() == [{"event": "board", "op": "clear", "rev": 3},
                         {"event": "board", "op": "title", "title": "", "rev": 4}]
    assert b.snapshot() == {"rev": 4, "title": "", "blocks": []} and b.pending == 0
    assert offer(b, write="fresh") and b.outline() == 'Board: b1 text "fresh".'


def test_no_attribute_outgrows_what_the_app_accepts():
    """The app's page drops an attribute longer than its own limit, so a step the daemon accepted
    would silently not be drawn. Whatever passes here stays under B.MAX_ATTR_CHARS."""
    widest = " ".join(["-1999.99,-1999.99"] * B.MAX_POINTS)
    for svg in (f'<polyline points="{widest}"/>',
                '<path d="M0 0' + "h1" * ((B.MAX_PATH_CHARS - 4) // 2) + '"/>',
                '<path d="M0 0' + "z" * (B.MAX_PATH_CHARS - 4) + '"/>',
                '<path d="M.5.5' + "l.5.5" * ((B.MAX_PATH_CHARS - 5) // 5) + '"/>',
                '<g transform="' + "scale(1)" * (B.MAX_TRANSFORM_CHARS // 8) + '"><rect x="0" y="0"/></g>'):
        out = draw(svg)
        assert max(len(v) for v in out.split('"')[1::2]) <= B.MAX_ATTR_CHARS
    with pytest.raises(BoardError, match="fewer points"):
        draw('<polyline points="' + " ".join(["1,2"] * (B.MAX_POINTS + 1)) + '"/>')
    with pytest.raises(BoardError, match="transform is limited"):
        draw('<g transform="' + "translate(1 1) " * 20 + '"><rect x="0" y="0"/></g>')
