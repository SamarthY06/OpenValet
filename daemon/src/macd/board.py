"""The board Mac draws and writes on while it talks. Pure: no I/O, no asyncio.

Two halves:
- the validator: what the model sends (`draw` SVG shapes, `write` lines, a title) becomes canonical
  markup built here from allowlists. The input is hostile (a web page the model read can steer
  it), so nothing of the model's own string reaches the app: every element, attribute and number
  is parsed and written out again, and nothing that could carry a URL or script is kept.
- `Board`: the single owner of the state. A step is first *offered* (pending, in order) and
  shows only once it is *applied*, which the orchestrator times to the voice. Applying returns
  the control events to publish:

      {"event": "board", "op": "add",   "rev": int, "block": BLOCK}
      {"event": "board", "op": "layer", "rev": int, "id": str, "svg": str}
      {"event": "board", "op": "erase", "rev": int, "id": str}
      {"event": "board", "op": "clear", "rev": int}
      {"event": "board", "op": "title", "rev": int, "title": str}
      BLOCK = {"id": str, "kind": "figure", "layers": [str]}
            | {"id": str, "kind": "text", "lines": [{"style": str, "text": str}]}

  `rev` goes up by one per event. `clear` wipes the blocks and the title; when there was a
  title, a `title` event with "" follows it so a client need not know that.
"""

from __future__ import annotations

import copy
import html
import json
import re
from dataclasses import dataclass, field
from typing import Any
from xml.etree import ElementTree as ET

WIDTH, HEIGHT = 800, 500  # the fixed space every figure is drawn in
ELEMENTS = ("g", "path", "line", "polyline", "polygon", "rect", "circle", "ellipse", "text", "tspan")
CLASSES = ("accent", "accent2", "muted", "fill", "soft", "dashed", "thick", "thin", "arrow")
# The app checks what it receives against limits of its own (BoardLimits in the app's protocol
# module and the constants in its board page). Those must stay at least as wide as these, or a
# step the daemon accepted is one the app cannot show.
MAX_ELEMENTS = 40
MAX_DRAW_BYTES = 6 * 1024
MAX_PATH_CHARS = 2000
MAX_POINTS = 200  # per polyline or polygon
MAX_TRANSFORM_CHARS = 200
MAX_ATTR_CHARS = 4096  # no attribute the daemon sends is longer; the app's page drops longer ones
MAX_TEXT_CHARS = 120
MAX_G_DEPTH = 3
MAX_BLOCKS = 40
MAX_LAYERS = 12
MAX_BOARD_BYTES = 512 * 1024
MAX_WRITE_LINES = 12
MAX_WRITE_CHARS = 600
MAX_TITLE_CHARS = 80
SCALE_MIN, SCALE_MAX = 0.1, 10.0

_COORD = (-2000.0, 3000.0)
_SIZE = (0.0, 3000.0)
# attribute -> clamp range; the order here is the order attributes are written in
_NUMBERS: dict[str, tuple[float, float]] = {
    "x": _COORD, "y": _COORD, "x1": _COORD, "y1": _COORD, "x2": _COORD, "y2": _COORD, "cx": _COORD, "cy": _COORD,
    "r": _SIZE, "rx": _SIZE, "ry": _SIZE, "width": _SIZE, "height": _SIZE, "dx": _COORD, "dy": _COORD,
    "font-size": (16.0, 72.0), "opacity": (0.0, 1.0),
}
_ORDER = (*_NUMBERS, "d", "points", "transform", "text-anchor", "class")
# written by habit; the board styles everything itself, so these go without a word
_HABIT = frozenset({"fill", "stroke", "stroke-width", "stroke-linecap", "stroke-linejoin", "style", "font-family",
                    "font-weight", "id", "xmlns"})
_SVG_NS = "http://www.w3.org/2000/svg"
_NUM = r"[+-]?(?:[0-9]+\.?[0-9]*|\.[0-9]+)"
_NUMBER = re.compile(_NUM + r"(?:px)?\Z")
_PATH_TOKEN = re.compile(rf"\s*(?:([MmLlHhVvCcSsQqTtAaZz])|({_NUM}))[\s,]*")
_PATH_ARGS = {"m": 2, "l": 2, "h": 1, "v": 1, "c": 6, "s": 4, "q": 4, "t": 2, "a": 7, "z": 0}
_POINT_TOKEN = re.compile(rf"[\s,]*({_NUM})[\s,]*")
_TRANSFORM = re.compile(r"\s*(translate|rotate|scale)\s*\(([^()]*)\)[\s,]*")
_TRANSFORM_ARGS = {"translate": (1, 2), "rotate": (1, 3), "scale": (1, 2)}
_SPACE = re.compile(r"\s+")
_ID = re.compile(r"b[0-9]{1,6}\Z")
_ALLOWED = ", ".join(ELEMENTS)


class BoardError(ValueError):
    """A board call that cannot be used; the message tells the model what to change."""


# ----------------------------------------------------------------------------- numbers


def _fmt(v: float) -> str:
    s = f"{v:.2f}".rstrip("0").rstrip(".")
    return "0" if s in ("-0", "") else s


def _clamp(text: str, lo: float, hi: float) -> float:
    return min(hi, max(lo, float(text)))  # digits only, so never NaN; "9" * 400 is inf and clamps


def _number(name: str, value: str, lo: float, hi: float) -> str:
    value = value.strip()
    if not _NUMBER.match(value):
        raise BoardError(f"{name} must be a plain number such as 120 or 37.5.")
    return _fmt(_clamp(value.removesuffix("px"), lo, hi))


def _path(value: str) -> str:
    if len(value) > MAX_PATH_CHARS:
        raise BoardError(f"A path's d is limited to {MAX_PATH_CHARS} characters. Split the shape into several paths.")
    out: list[str] = []
    counts: list[tuple[str, int]] = []  # each command and how many numbers follow it
    pos = 0
    while pos < len(value):
        m = _PATH_TOKEN.match(value, pos)
        if m is None:
            if not value[pos:].strip():
                break
            raise BoardError("d may only hold path commands (M L H V C S Q T A Z) and plain numbers.")
        if m.group(1):
            counts.append((m.group(1), 0))
        elif counts:
            counts[-1] = (counts[-1][0], counts[-1][1] + 1)
        out.append(m.group(1) or _fmt(_clamp(m.group(2), *_COORD)))
        pos = m.end()
    if not out or out[0] not in ("M", "m"):
        raise BoardError("d must start with an M command.")
    for cmd, n in counts:  # a short or run-together command draws something else, or nothing
        need = _PATH_ARGS[cmd.lower()]
        if n != need and (need == 0 or n == 0 or n % need):
            raise BoardError(f"In d, {cmd} takes {need} numbers at a time and has {n}. Put a space between every "
                             "number, the two flags of an arc included.")
    return " ".join(out)


def _points(value: str) -> str:
    nums: list[str] = []
    pos = 0
    while pos < len(value):
        m = _POINT_TOKEN.match(value, pos)
        if m is None:
            if not value[pos:].strip(" \t\r\n,"):
                break
            raise BoardError('points may only hold plain numbers, for example "10,20 30,40".')
        nums.append(_fmt(_clamp(m.group(1), *_COORD)))
        pos = m.end()
    if len(nums) < 2 or len(nums) % 2:
        raise BoardError("points needs pairs of numbers: x,y x,y.")
    if len(nums) > 2 * MAX_POINTS:
        raise BoardError(f"points holds at most {MAX_POINTS} points. Use fewer points (a curve needs far less), or "
                         "split the line in two.")
    return " ".join(f"{x},{y}" for x, y in zip(nums[::2], nums[1::2], strict=True))


def _transform(value: str, scale: tuple[float, float]) -> tuple[str, tuple[float, float]]:
    """Canonical transform and the scale it leaves in force. The product of nested scales stays
    inside the same bounds as a single one, so a small shape cannot be blown up over the board."""
    if len(value) > MAX_TRANSFORM_CHARS:
        raise BoardError(f"transform is limited to {MAX_TRANSFORM_CHARS} characters.")
    out: list[str] = []
    sx, sy = scale
    pos = 0
    while pos < len(value):
        m = _TRANSFORM.match(value, pos)
        if m is None:
            if not value[pos:].strip():
                break
            raise BoardError("transform may only use translate(x y), rotate(deg) or rotate(deg cx cy), and scale(s).")
        name, raw = m.group(1), [a for a in re.split(r"[\s,]+", m.group(2).strip()) if a]
        lo, hi = _TRANSFORM_ARGS[name]
        if not lo <= len(raw) <= hi or (name == "rotate" and len(raw) == 2) or not all(_NUMBER.match(a) for a in raw):
            raise BoardError(f"transform {name}() needs plain numbers: translate(x y), rotate(deg), scale(s).")
        args = [_clamp(a.removesuffix("px"), *_COORD) for a in raw]
        if name == "scale":
            fx, fy = args[0], args[-1]
            sx, sy = sx * fx, sy * fy
            if not all(SCALE_MIN - 1e-9 <= f <= SCALE_MAX + 1e-9 for f in (fx, fy, sx, sy)):
                raise BoardError(f"scale must stay between {_fmt(SCALE_MIN)} and {_fmt(SCALE_MAX)}, nested scales "
                                 "multiplied together. Draw the shape at the size you want instead.")
        out.append(f"{name}({' '.join(_fmt(a) for a in args)})")
        pos = m.end()
    return " ".join(out), (sx, sy)


# ----------------------------------------------------------------------------- draw


def _local(name: str) -> tuple[str, str]:
    """('{ns}tag' or 'tag') -> (namespace, local name)."""
    if name.startswith("{"):
        ns, _, local = name[1:].partition("}")
        return ns, local
    return "", name


def _clean_text(s: str | None) -> str:
    return _SPACE.sub(" ", "".join(ch for ch in s or "" if ch.isprintable() or ch.isspace()))


@dataclass
class _Draw:
    count: int = 0
    ignored: list[str] = field(default_factory=list)

    def element(self, el: ET.Element, depth: int, scale: tuple[float, float], parent: str) -> str:
        ns, tag = _local(el.tag if isinstance(el.tag, str) else "?")
        if ns not in ("", _SVG_NS) or tag not in ELEMENTS:
            hint = (" Send the shapes only, without an svg wrapper." if tag == "svg" else
                    ' For an arrowhead put class="arrow" on the line or path.' if tag in ("defs", "marker") else "")
            raise BoardError(f"<{tag[:20]}> is not allowed.{hint} Allowed elements: {_ALLOWED}.")
        if (tag == "tspan") != (parent == "text"):
            raise BoardError("tspan goes directly inside text, and text holds only words and tspan.")
        if parent not in ("", "g", "text"):
            raise BoardError(f"<{parent}> cannot hold other elements. Use g to group shapes.")
        self.count += 1
        if self.count > MAX_ELEMENTS:
            raise BoardError(f"Too many elements in one call (at most {MAX_ELEMENTS}). Draw less, or add the rest "
                             "as another layer with into.")
        if tag == "g" and depth >= MAX_G_DEPTH:
            raise BoardError(f"g can be nested at most {MAX_G_DEPTH} deep.")
        attrs, scale = self.attributes(el, scale)
        head = "<" + tag + "".join(f' {k}="{html.escape(attrs[k], quote=True)}"' for k in _ORDER if k in attrs)
        if tag in ("text", "tspan"):
            body = html.escape(_clean_text(el.text), quote=False)
            for child in el:
                body += self.element(child, depth, scale, tag) + html.escape(_clean_text(child.tail), quote=False)
            if tag == "text":
                body = body.strip()
                if len(_clean_text("".join(el.itertext())).strip()) > MAX_TEXT_CHARS:
                    raise BoardError(f"A text element holds at most {MAX_TEXT_CHARS} characters. Shorten the label, "
                                     "or put sentences in a write block.")
            return f"{head}>{body}</{tag}>"
        body = "".join(self.element(child, depth + (tag == "g"), scale, tag) for child in el)
        return f"{head}>{body}</{tag}>" if body else f"{head}/>"

    def attributes(self, el: ET.Element, scale: tuple[float, float]) -> tuple[dict[str, str], tuple[float, float]]:
        out: dict[str, str] = {}
        for raw, value in el.attrib.items():
            ns, name = _local(raw)
            if ns or name not in _ORDER:
                if (ns or name not in _HABIT) and name[:24] not in self.ignored:
                    self.ignored.append(name[:24])
            elif name in _NUMBERS:
                out[name] = _number(name, value, *_NUMBERS[name])
            elif name == "d":
                out[name] = _path(value)
            elif name == "points":
                out[name] = _points(value)
            elif name == "transform":
                text, scale = _transform(value, scale)
                if text:
                    out[name] = text
            elif name == "text-anchor":
                if value.strip() in ("start", "middle", "end"):
                    out[name] = value.strip()
                elif name not in self.ignored:
                    self.ignored.append(name)
            else:  # class: known tokens only, each once
                tokens = [t for t in dict.fromkeys(value.split()) if t in CLASSES]
                if tokens:
                    out[name] = " ".join(tokens)
        return out, scale


def parse_draw(svg: str) -> tuple[str, list[str]]:
    """Model SVG shapes -> (canonical inner markup, names of attributes that were ignored).
    Raises BoardError with what to change."""
    if len(svg.encode("utf-8", "replace")) > MAX_DRAW_BYTES:
        raise BoardError(f"draw is too large (at most {MAX_DRAW_BYTES // 1024} KB per call). Draw less, and add the "
                         "rest as another layer with into.")
    if "<!" in svg or "<?" in svg:
        raise BoardError("Send plain shape elements only: no comments, no DOCTYPE, no <?xml ...?> line, no CDATA.")
    try:
        root = ET.fromstring(f"<svg>{svg}</svg>")
    except (ET.ParseError, ValueError):
        raise BoardError("draw is not well-formed XML. Close every element, quote every attribute value, and write "
                         "& as &amp; and < as &lt; in text.") from None
    walk = _Draw()
    out = "".join(walk.element(child, 0, (1.0, 1.0), "") for child in root)
    if not out:
        raise BoardError(f"draw holds no shapes. Allowed elements: {_ALLOWED}.")
    return out, walk.ignored[:8]


# ----------------------------------------------------------------------------- write, title, call


def _plain(s: str) -> str:
    """One line of plain text: control characters out, runs of spaces collapsed."""
    return _SPACE.sub(" ", "".join(ch for ch in s if ch.isprintable() or ch in " \t")).strip()


def parse_write(text: str) -> list[dict[str, str]]:
    """`write` -> [{"style": "heading" | "bullet" | "plain", "text": str}]."""
    if len(text) > MAX_WRITE_CHARS:
        raise BoardError(f"write is limited to {MAX_WRITE_CHARS} characters. Keep the block short, or split it in two.")
    lines: list[dict[str, str]] = []
    for raw in text.splitlines():
        line = _plain(raw)
        style = "plain"
        if m := re.match(r"#{1,6}\s+", line):
            style, line = "heading", line[m.end():]
        elif m := re.match(r"[-*\u2022]\s+", line):
            style, line = "bullet", line[m.end():]
        if line:
            lines.append({"style": style, "text": line})
    if not lines:
        raise BoardError("write is empty.")
    if len(lines) > MAX_WRITE_LINES:
        raise BoardError(f"write is limited to {MAX_WRITE_LINES} lines. Split it into two blocks.")
    return lines


def parse_call(args: dict[str, Any]) -> tuple[list[dict[str, Any]], list[str]]:
    """One `board` tool call -> (ops in the order they apply, ignored attribute names).
    Ops are the wire events without `event` and `rev`; a new block has no id until `Board.offer`."""
    given: dict[str, str] = {}
    for key in ("draw", "write", "erase", "into", "title"):
        value = args.get(key)
        if value is None or value == "":
            continue
        if not isinstance(value, str):
            raise BoardError(f"{key} must be text.")
        given[key] = value
    actions = [k for k in ("draw", "write", "erase") if k in given]
    if len(actions) > 1:
        raise BoardError("Use one of draw, write or erase per call. Make a second call for the other.")
    if not actions and "title" not in given:
        raise BoardError("Nothing to do: give draw, write, erase or title.")
    if "into" in given and "draw" not in given:
        raise BoardError("into goes with draw: it adds a layer to an existing figure.")
    ops: list[dict[str, Any]] = []
    ignored: list[str] = []
    if "erase" in given:
        target = given["erase"].strip().lower()
        ops.append({"op": "clear"} if target == "all" else {"op": "erase", "id": target})
    if "title" in given:
        title = _plain(given["title"])
        if len(title) > MAX_TITLE_CHARS:
            raise BoardError(f"title is limited to {MAX_TITLE_CHARS} characters.")
        ops.append({"op": "title", "title": title})
    if "draw" in given:
        svg, ignored = parse_draw(given["draw"])
        if "into" in given:
            ops.append({"op": "layer", "id": given["into"].strip().lower(), "svg": svg})
        else:
            ops.append({"op": "add", "block": {"id": "", "kind": "figure", "layers": [svg]}})
    elif "write" in given:
        ops.append({"op": "add", "block": {"id": "", "kind": "text", "lines": parse_write(given["write"])}})
    return ops, ignored


# ----------------------------------------------------------------------------- state


@dataclass
class _State:
    title: str = ""
    blocks: list[dict[str, Any]] = field(default_factory=list)

    def find(self, block_id: str) -> dict[str, Any] | None:
        return next((b for b in self.blocks if b["id"] == block_id), None)

    def apply(self, op: dict[str, Any]) -> list[dict[str, Any]]:
        """Apply one op; returns what changed as wire ops (nothing if its target is gone)."""
        kind = op["op"]
        if kind == "title":
            self.title = op["title"]
        elif kind == "add":
            self.blocks.append(copy.deepcopy(op["block"]))
        elif kind == "clear":
            had_title, self.title, self.blocks = bool(self.title), "", []
            return [op, {"op": "title", "title": ""}] if had_title else [op]
        else:
            block = self.find(op["id"])
            if block is None:
                return []
            if kind == "layer":
                block["layers"].append(op["svg"])
            else:
                self.blocks.remove(block)
        return [op]

    def describe(self) -> str:
        head = f'Board "{self.title}"' if self.title else "Board"
        parts = []
        for b in self.blocks:
            if b["kind"] == "figure":
                n = len(b["layers"])
                parts.append(f"{b['id']} figure ({n} layer{'' if n == 1 else 's'})")
            else:
                parts.append(f'{b["id"]} text "{b["lines"][0]["text"][:40]}"')
        return f"{head}: {', '.join(parts) if parts else 'empty'}."

    def size(self) -> int:
        return len(json.dumps({"title": self.title, "blocks": self.blocks}, ensure_ascii=False).encode())


@dataclass
class _Pending:
    seq: int
    turn_id: int
    op: dict[str, Any]


class Board:
    """Applied blocks, the title, `rev`, and one ordered list of steps that are not visible yet."""

    def __init__(self) -> None:
        self.rev = 0
        self._state = _State()
        self._pending: list[_Pending] = []
        self._seq = 0
        self._ids = 0

    @property
    def pending(self) -> int:
        return len(self._pending)

    def _projected(self) -> _State:
        """The board as the model has been told it is: applied plus pending."""
        state = copy.deepcopy(self._state)
        for p in self._pending:
            state.apply(p.op)
        return state

    def offer(self, turn_id: int, *ops: dict[str, Any]) -> int:
        """Queue the ops of one call (all or none) and return the seq of the last one. A new block
        gets its id here, written into the op. Raises BoardError when the board cannot take them."""
        state = self._projected()
        ids = self._ids
        for op in ops:
            kind = op["op"]
            if kind in ("layer", "erase"):
                block = state.find(op["id"])
                if block is None:
                    name = f'"{op["id"]}"' if _ID.match(op["id"]) else "with that id"
                    raise BoardError(f"There is no block {name}. {state.describe()}")
                if kind == "layer" and block["kind"] != "figure":
                    raise BoardError(f"{op['id']} is a written block. into needs a figure.")
                if kind == "layer" and len(block["layers"]) >= MAX_LAYERS:
                    raise BoardError(f"{op['id']} already has {MAX_LAYERS} layers. Start a new figure.")
            elif kind == "add":
                if len(state.blocks) >= MAX_BLOCKS:
                    raise BoardError(f"The board is full ({MAX_BLOCKS} blocks). Erase a block, or erase all, first.")
                ids += 1
                op["block"]["id"] = f"b{ids}"
            state.apply(op)
        if state.size() > MAX_BOARD_BYTES:
            raise BoardError("The board is full. Erase a block, or erase all, first.")
        self._ids = ids
        for op in ops:
            self._seq += 1
            self._pending.append(_Pending(self._seq, turn_id, op))
        return self._seq

    def apply_through(self, seq: int) -> list[dict[str, Any]]:
        """Make every pending step up to `seq` visible, in order; returns the events to publish.
        Idempotent: a seq that was already applied (or dropped) yields nothing."""
        events: list[dict[str, Any]] = []
        while self._pending and self._pending[0].seq <= seq:
            for op in self._state.apply(self._pending.pop(0).op):
                self.rev += 1
                events.append({"event": "board", **copy.deepcopy(op), "rev": self.rev})
        return events

    def drop_pending(self, turn_id: int | None = None) -> int:
        """Forget steps that never appeared (all of them, or one turn's); returns how many."""
        keep = [p for p in self._pending if turn_id is not None and p.turn_id != turn_id]
        dropped = len(self._pending) - len(keep)
        self._pending = keep
        return dropped

    def clear(self) -> list[dict[str, Any]]:
        """A new conversation: nothing pending, nothing on the board. Returns the events to publish
        (none when the board was already empty)."""
        self._pending = []
        self._ids = 0
        if not self._state.blocks and not self._state.title:
            return []
        self._seq += 1
        self._pending.append(_Pending(self._seq, 0, {"op": "clear"}))
        return self.apply_through(self._seq)

    def snapshot(self) -> dict[str, Any]:
        """What is visible now: {"rev", "title", "blocks"} (the `board_get` reply)."""
        return {"rev": self.rev, "title": self._state.title, "blocks": copy.deepcopy(self._state.blocks)}

    def outline(self) -> str:
        """The board in one line for the model, pending steps included."""
        return self._projected().describe()
