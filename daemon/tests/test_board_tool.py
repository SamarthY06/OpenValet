"""The `board` tool end to end on the daemon side: who is offered it, what the handler records and
returns, the brain events around a call, the prompt lines and bundled skill, and `board_get`."""

from __future__ import annotations

import asyncio
import json
from pathlib import Path
from typing import Any

import pytest
from claude_agent_sdk import (
    StreamEvent,
    TextBlock,
    ToolResultBlock,
    ToolUseBlock,
    UserMessage,
)
from test_claude_brain_unit import (
    MockClient,
    assistant,
    collect,
    delta,
    init,
    make_brain,
    result,
)

from macd import board as B
from macd import config
from macd.board import Board
from macd.brain import claude_brain as cb
from macd.brain import mac_tools as mt
from macd.brain import prompts
from macd.brain.gate import ConfirmationGate
from macd.contracts import BrainEventKind as K

__all__ = ["make_brain"]  # the fixture (mocked SDK client)

RECT = '<rect x="100" y="100" width="200" height="120"/>'


def text_of(res: dict[str, Any]) -> str:
    return res["content"][0]["text"]


def tools(board: Board | None, *, turn: int = 1, refusal: str | None = None,
          seen: list[int] | None = None) -> mt.MacTools:
    return mt.MacTools(gate=ConfirmationGate(), current_turn=lambda: turn, memory_check=lambda t, a: (False, ""),
                       on_say=lambda t: None, on_confirm=lambda *a: None, board=board,
                       board_refusal=lambda t: refusal, on_board=(seen.append if seen is not None else None))


def names(t: mt.MacTools) -> set[str]:
    return {s.name for s in t.tools()}


# ----------------------------------------------------------------------------- the handler


async def test_a_call_queues_the_step_and_says_what_is_on_the_board() -> None:
    board, seen = Board(), []
    t = tools(board, seen=seen)
    res = await t.board({"title": "Shapes", "draw": RECT})
    assert not res.get("is_error")
    assert text_of(res) == 'Board "Shapes": b1 figure (1 layer). New: b1.'
    assert seen == [2] and board.pending == 2  # the title and the figure; the brain is told the last seq
    assert board.snapshot() == {"rev": 0, "title": "", "blocks": []}  # nothing is visible until it is applied
    res = await t.board({"write": "# Rule\n- a short line that is here to be looked at twice"})
    assert text_of(res).endswith('b2 text "Rule". New: b2.') and seen == [2, 3]
    res = await t.board({"draw": '<circle cx="200" cy="160" r="20" class="accent"/>', "into": "b1"})
    assert "b1 figure (2 layers)" in text_of(res) and text_of(res).endswith("Added to b1.")
    res = await t.board({"erase": "b2"})
    assert text_of(res).endswith("Erased b2.") and "b2" not in text_of(res).split(". Erased")[0]
    res = await t.board({"title": "Only a title"})
    assert text_of(res).endswith("Title set.") and 'Board "Only a title"' in text_of(res)
    res = await t.board({"erase": "all"})
    assert text_of(res).endswith("Erased everything.")
    assert [e["op"] for e in board.apply_through(seen[-1])] == ["title", "add", "add", "layer", "erase", "title", "clear", "title"]


async def test_dropped_attributes_are_named_and_habits_are_not() -> None:
    board = Board()
    res = await tools(board).board({"draw": '<rect x="1" y="2" width="30" height="40" stroke="red" fill="none" onclick="x()" data-k="v"/>'})
    assert not res.get("is_error")
    head, _, note = text_of(res).partition("\n")
    assert head.endswith("New: b1.")
    assert note.startswith("Ignored attributes") and "onclick" in note and "data-k" in note
    assert "stroke" not in note and "fill" not in note and "\u2014" not in note
    [ev] = board.apply_through(1)
    assert ev["block"]["layers"] == ['<rect x="1" y="2" width="30" height="40"/>']
    res = await tools(board).board({"draw": '<line x1="1" y1="2" x2="30" y2="40" marker-end="url(#a)"/>'})
    assert text_of(res).endswith("For an arrowhead or dashes use class: arrow, dashed.")


@pytest.mark.parametrize("args,why", [
    ({}, "Nothing to do"),
    ({"draw": RECT, "write": "both"}, "one of"),
    ({"draw": "<script>alert(1)</script>"}, "script"),
    ({"draw": '<image href="https://example.com/x.png"/>'}, "image"),
    ({"draw": RECT, "into": "b9"}, "b9"),
    ({"erase": "b9"}, "b9"),
    ({"write": "\n".join(["line"] * 13)}, "12"),
    ({"draw": "<rect"}, ""),
])
async def test_a_bad_call_is_a_tool_error_and_records_nothing(args: dict[str, str], why: str) -> None:
    board, seen = Board(), []
    res = await tools(board, seen=seen).board(args)
    assert res.get("is_error") and why in text_of(res)
    # the call is still reported as over (0: it added nothing), so later sentences stay in step with later calls
    assert board.pending == 0 and seen == [0] and board.outline().startswith("Board")


@pytest.mark.parametrize("turn,refusal,expect", [
    (0, None, "no conversation"),
    (3, "the user is on the phone and cannot see it. Explain in words instead.", "on the phone"),
    (3, "the Mac app is not open, so there is nothing to show it on. Explain in words instead.", "not open"),
])
async def test_a_refused_call_records_nothing(turn: int, refusal: str | None, expect: str) -> None:
    board, seen = Board(), []
    res = await tools(board, turn=turn, refusal=refusal, seen=seen).board({"draw": RECT})
    assert res.get("is_error") and text_of(res).startswith("The board is not available: ") and expect in text_of(res)
    assert board.pending == 0 and seen == [0]


async def test_a_bad_call_is_reported_as_bad_even_when_the_board_is_unavailable() -> None:
    res = await tools(Board(), refusal="the Mac app is not open.").board({"draw": "<script/>"})
    assert res.get("is_error") and "not available" not in text_of(res)


def test_the_tool_is_offered_only_with_a_board_and_its_description_carries_the_format() -> None:
    assert "board" not in names(tools(None))
    spec = next(s for s in tools(Board()).tools() if s.name == "board")
    assert set(spec.input_schema["properties"]) == {"draw", "write", "into", "erase", "title"}
    assert not spec.input_schema.get("required")
    for word in ("800", "500", "draw", "write", "erase", "into", "title", "class", *B.CLASSES, *B.ELEMENTS):
        assert word in spec.description, word
    assert "\u2014" not in spec.description and "\u2013" not in spec.description
    assert len(spec.description) < 1300


# ----------------------------------------------------------------------------- the brain


def test_only_the_voice_brain_given_a_board_has_the_tool(tmp_path: Path) -> None:
    def brain(**kw: Any) -> cb.ClaudeBrain:
        return cb.ClaudeBrain(config.Config(), ConfirmationGate(), cwd=tmp_path / "ws", **kw)

    given = {"board": Board(), "board_refusal": lambda t: None}
    assert "board" in names(brain(**given).tools)
    assert "board" not in names(brain().tools)
    assert "board" not in names(brain(**cb.CHAT_PROFILE, **given).tools)
    assert "board" not in names(brain(**cb.TASK_PROFILE, **given).tools)


def test_the_skill_plugin_and_prompt_lines_come_with_the_tool(tmp_path: Path) -> None:
    plain = cb.ClaudeBrain(config.Config(), ConfirmationGate(), cwd=tmp_path / "a").build_options(None)
    assert not plain.plugins and "mcp__mac__board" not in plain.system_prompt["append"]
    opts = cb.ClaudeBrain(config.Config(), ConfirmationGate(), cwd=tmp_path / "b", board=Board()).build_options(None)
    [plugin] = opts.plugins
    root = Path(plugin["path"])
    assert plugin["type"] == "local" and root.is_absolute()
    manifest = json.loads((root / ".claude-plugin" / "plugin.json").read_text())
    assert manifest["name"] == "mac"  # the prompt names the skill mac:whiteboard
    skill = (root / "skills" / "whiteboard" / "SKILL.md").read_text()
    assert skill.startswith("---\nname: whiteboard\n")
    assert "mac:whiteboard" in opts.system_prompt["append"] and "mcp__mac__board" in opts.system_prompt["append"]


def test_prompt_is_unchanged_without_the_tool_and_consistent_with_it(tmp_path: Path) -> None:
    cfg = config.Config()
    plain = prompts.persona_prompt(cfg, memory_path=tmp_path / "m.md")
    assert "Keep diagrams and code in a\nworkspace file and describe them in words." in plain
    assert "board" not in plain.lower()
    with_board = prompts.persona_prompt(cfg, memory_path=tmp_path / "m.md", tools={"board"})
    assert "Keep diagrams and code" not in with_board and "Draw diagrams on the board" in with_board
    assert "## The board" in with_board and "mac:whiteboard" in with_board and "Skill" in with_board
    assert "never in the same step as another tool" in with_board
    added = set(with_board.splitlines()) - set(plain.splitlines())
    assert 0 < len(added) <= 10 and all("\u2014" not in line and "\u2013" not in line for line in added)
    for channel in ("chat", "task"):  # never offered there; the lines are voice lines
        other = prompts.persona_prompt(cfg, memory_path=tmp_path / "m.md", channel=channel, tools={"board"})
        assert "## The board" not in other


def tool_start(name: str) -> StreamEvent:
    return StreamEvent(uuid="u", session_id="s", event={
        "type": "content_block_start", "index": 1,
        "content_block": {"type": "tool_use", "id": "t1", "name": name, "input": {}}})


async def test_text_before_a_board_call_is_spoken_and_the_step_is_ordered_with_it(make_brain) -> None:
    board = Board()

    async def r(c: MockClient, p: str) -> None:
        c.push(init(), delta("Let me put that on the board. "), tool_start(cb.BOARD_TOOL))
        await asyncio.sleep(0.05)
        res = await brain.tools.board({"draw": RECT})
        c.push(assistant(TextBlock("Let me put that on the board. "), ToolUseBlock("t1", cb.BOARD_TOOL, {"draw": RECT})),
               UserMessage(content=[ToolResultBlock("t1", text_of(res))]),
               delta("Here is the box."), assistant(TextBlock("Here is the box.")), result())

    brain = make_brain(r, board=board, board_refusal=lambda t: None)
    await brain.start()
    await brain.ask(5, "show me")
    evs = await collect(brain)
    await brain.close()
    flow = [(e.kind, e.text, {k: v for k, v in e.data.items() if k in ("speak_held", "tool_follows", "phase", "seq")})
            for e in evs if e.kind in (K.TEXT, K.BOARD, K.TOOL_START, K.TOOL_END)]
    assert flow == [(K.TEXT, "Let me put that on the board. ", {}), (K.TEXT, "", {"speak_held": True}),
                    (K.BOARD, "", {"phase": "drawing"}), (K.BOARD, "", {"seq": 1}), (K.TEXT, "Here is the box.", {})]
    assert all(e.turn_id == 5 for e in evs) and board.pending == 1  # no HUD step line for the board tool
    assert MockClient.instances[0].options.plugins[0]["type"] == "local"
    assert "mcp__mac__board" in MockClient.instances[0].options.system_prompt["append"]


async def test_text_before_any_other_tool_is_still_a_step_line(make_brain) -> None:
    def r(c: MockClient, p: str) -> None:
        c.push(init(), delta("Checking the weather."), tool_start("WebSearch"),
               assistant(ToolUseBlock("t1", "WebSearch", {"query": "weather"})),
               UserMessage(content=[ToolResultBlock("t1", "sunny")]), delta("Sunny."), result())

    brain = make_brain(r, board=Board(), board_refusal=lambda t: None)
    await brain.start()
    await brain.ask(1, "weather")
    evs = await collect(brain)
    await brain.close()
    marks = [e.data for e in evs if e.kind == K.TEXT and not e.text]
    assert marks == [{"tool_follows": True}] and not [e for e in evs if e.kind == K.BOARD]
    assert [e.tool_name for e in evs if e.kind == K.TOOL_START] == ["WebSearch"]


async def test_a_board_call_outside_a_turn_is_refused_and_emits_nothing(make_brain) -> None:
    board = Board()
    brain = make_brain(lambda c, p: None, board=board, board_refusal=lambda t: None)
    res = await brain.tools.board({"draw": RECT})
    assert res.get("is_error") and "not available" in text_of(res)
    assert board.pending == 0 and brain._out.empty()


# ----------------------------------------------------------------------------- daemon wiring


def test_the_local_daemon_wires_the_board_and_says_why_it_cannot_show() -> None:
    from test_remote_brain import _daemon

    d = _daemon("local")
    brain = d._make_brain(ConfirmationGate())
    assert "board" in names(brain.tools) and brain.tools.board_state is d.board
    assert "still starting" in d._board_refusal(1)

    class Control:
        board_viewer_count = 0  # clients that asked for the board: the app, not a CLI watching events

    class Orch:
        def board_refusal(self, turn_id: int) -> str | None:
            return None if turn_id == 1 else "that request is no longer running."

    d.orch, d.control = Orch(), Control()
    assert "app is not open" in d._board_refusal(1)
    Control.board_viewer_count = 1
    assert d._board_refusal(1) is None and "no longer running" in d._board_refusal(2)


# ----------------------------------------------------------------------------- control


async def test_board_get_returns_the_snapshot() -> None:
    from macd.board import parse_call
    from macd.control import Hooks, handle_command

    class Orch:
        board = Board()

    orch = Orch()
    hooks = Hooks(status=dict, remote_end=None)
    assert await handle_command(orch, hooks, "board_get", {}) == {"rev": 0, "title": "", "blocks": []}  # type: ignore[arg-type]
    ops, _ = parse_call({"title": "T", "write": "# Head\nplain"})
    orch.board.apply_through(orch.board.offer(1, *ops))
    pending, _ = parse_call({"draw": RECT})
    orch.board.offer(1, *pending)  # queued, not visible: not in the snapshot
    assert await handle_command(orch, hooks, "board_get", {}) == {  # type: ignore[arg-type]
        "rev": 2, "title": "T", "blocks": [{"id": "b1", "kind": "text", "lines": [
            {"style": "heading", "text": "Head"}, {"style": "plain", "text": "plain"}]}]}
