"""The board in step with the voice, and the `spoken` event (the app's live transcript).

A step the brain queued becomes visible at the earliest of: the start of the first sentence of
the same turn queued after it, or the speech queue going idle. Never twice, never out of order."""

from __future__ import annotations

import asyncio
import json
import logging
import time
from collections.abc import AsyncIterator
from typing import Any

import pytest
from orch_fakes import FakeOutput, FakeTTS, wait_until
from test_orchestrator import Rig, _barge, _over, make_rig, pause, start_turn, teardown

from macd import phrases as P
from macd.board import parse_call
from macd.contracts import (
    BrainErrorKind,
    BrainEventKind,
    ListenerEvent,
    ListenerEventKind,
    WindowReason,
)
from macd.orchestrator import BARGE_NOTE, BOARD_DRAW_GRACE_S, board_note

BOARD, TEXT = BrainEventKind.BOARD, BrainEventKind.TEXT
FIRST, SECOND = "First sentence here.", "Second sentence here."


@pytest.fixture
async def slow() -> AsyncIterator[Rig]:
    """Each spoken line is 0.5 s of PCM played in 0.5 s: long enough to act while it plays."""
    tts = FakeTTS(samples=8_000)
    r, task = await make_rig(outputs={"local": FakeOutput(tts, play_s=0.5)})
    r.brain.alive = True
    try:
        yield r
    finally:
        await teardown(r, task)


async def quiet_turn(r: Rig, text: str = "explain it") -> int:
    """A running turn whose filler has been spoken: nothing queued, nothing playing."""
    tid = await start_turn(r, text, [pause()])
    await wait_until(lambda: r.speech.pending(tid) == 0 and not r.speech.speaking, msg="filler")
    r.events.clear()
    return tid


def say_now(r: Rig, tid: int, sentence: str) -> None:
    """What the brain wrote before a board call: spoken, not held back as a step line."""
    r.inject(TEXT, tid, text=sentence + " ")
    r.inject(TEXT, tid, data={"speak_held": True})


def step(r: Rig, tid: int, **args: str) -> int:
    """What the board tool does: queue the step, then tell the orchestrator its seq."""
    ops, _ = parse_call(args)
    seq = r.orch.board.offer(tid, *ops)
    r.inject(BOARD, tid, data={"seq": seq})
    return seq


def trace(r: Rig) -> list[str]:
    out = []
    for e in r.events:
        if e["event"] == "spoken":
            out.append(f"say:{e['text']}")
        elif e["event"] == "board":
            out.append(f"board:{e['op']}" + (f":{e['rev']}" if "rev" in e else ""))
    return out


def board_events(r: Rig) -> list[dict[str, Any]]:
    return [e for e in r.events if e["event"] == "board"]


async def playing(r: Rig, sentence: str) -> None:
    await wait_until(lambda: f"say:{sentence}" in trace(r), msg=f"{sentence!r} playing")


# ----------------------------------------------------------------------------- when a step appears


async def test_a_step_shows_at_once_when_nothing_is_being_said(slow: Rig) -> None:
    tid = await quiet_turn(slow)
    assert not slow.orch.turn.acted
    slow.inject(BOARD, tid, data={"phase": "drawing"})
    step(slow, tid, title="Shapes", write="# One\n- two")
    await wait_until(lambda: len(board_events(slow)) == 3)
    assert board_events(slow) == [
        {"event": "board", "op": "drawing"},
        {"event": "board", "op": "title", "title": "Shapes", "rev": 1},
        {"event": "board", "op": "add", "rev": 2, "block": {"id": "b1", "kind": "text", "lines": [
            {"style": "heading", "text": "One"}, {"style": "bullet", "text": "two"}]}}]
    assert slow.orch.turn.acted  # the request is under way: later speech steers it
    assert slow.orch.board.snapshot()["rev"] == 2


async def test_a_step_waits_for_the_start_of_the_next_sentence(slow: Rig) -> None:
    tid = await quiet_turn(slow)
    say_now(slow, tid, FIRST)
    await playing(slow, FIRST)
    seq = step(slow, tid, write="shown with the second sentence")
    await wait_until(lambda: slow.orch.turn.board_seq == seq)
    assert board_events(slow) == [] and slow.orch.board.pending == 1  # the first sentence is still being said
    say_now(slow, tid, SECOND)
    await playing(slow, SECOND)
    assert trace(slow) == [f"say:{FIRST}", f"say:{SECOND}", "board:add:1"]
    assert FIRST in slow.spoken and SECOND not in slow.spoken  # as the sentence starts, not after it
    slow.inject(BrainEventKind.DONE, tid)
    await wait_until(lambda: slow.orch.turn is None)
    assert trace(slow).count("board:add:1") == 1 and len(board_events(slow)) == 1  # never twice


async def test_a_step_shows_when_the_voice_goes_quiet(slow: Rig) -> None:
    tid = await quiet_turn(slow)
    say_now(slow, tid, FIRST)
    await playing(slow, FIRST)
    seq = step(slow, tid, draw='<circle cx="400" cy="250" r="80"/>')
    await wait_until(lambda: slow.orch.turn.board_seq == seq)
    assert board_events(slow) == [] and slow.speech.speaking
    await wait_until(lambda: board_events(slow))
    assert trace(slow) == [f"say:{FIRST}", "board:add:1"] and FIRST in slow.spoken
    assert slow.orch.turn is not None and not slow.orch.turn.brain_done  # no need for the turn to end


async def test_a_step_whose_sentence_was_purged_still_shows(slow: Rig) -> None:
    tid = await quiet_turn(slow)
    say_now(slow, tid, FIRST)
    await playing(slow, FIRST)
    step(slow, tid, write="kept")
    say_now(slow, tid, SECOND)  # queued behind the first, carrying the step
    await wait_until(lambda: slow.speech.pending(tid) == 2)
    slow.speech.flush_turn(tid)
    await wait_until(lambda: board_events(slow))
    await asyncio.sleep(0.05)
    assert trace(slow) == [f"say:{FIRST}", "board:add:1"] and SECOND not in slow.spoken


async def test_steps_keep_their_order_across_sentences(slow: Rig) -> None:
    tid = await quiet_turn(slow)
    say_now(slow, tid, FIRST)
    await playing(slow, FIRST)
    step(slow, tid, draw='<rect x="10" y="10" width="50" height="50"/>')
    step(slow, tid, draw='<circle cx="30" cy="30" r="5"/>', into="b1")
    say_now(slow, tid, SECOND)
    step(slow, tid, write="after the second")
    slow.inject(TEXT, tid, text="Third sentence here. ")
    slow.inject(BrainEventKind.DONE, tid)
    await wait_until(lambda: slow.orch.turn is None, timeout=4)
    assert trace(slow) == [f"say:{FIRST}", f"say:{SECOND}", "board:add:1", "board:layer:2",
                           "say:Third sentence here.", "board:add:3"]
    assert slow.orch.board.pending == 0


def shown(r: Rig) -> list[str]:
    return [t for t in trace(r) if t != "board:drawing"]


async def test_two_calls_in_one_message_each_show_with_the_sentence_after_them(slow: Rig) -> None:
    tid = await quiet_turn(slow)
    say_now(slow, tid, FIRST)
    slow.inject(BOARD, tid, data={"phase": "drawing"})
    say_now(slow, tid, SECOND)  # written while the first call has not run yet
    slow.inject(BOARD, tid, data={"phase": "drawing"})
    step(slow, tid, write="first step")  # the tools run once the whole message is there
    step(slow, tid, write="second step")
    await wait_until(lambda: "board:add:1" in trace(slow), timeout=4)
    assert shown(slow) == [f"say:{FIRST}", f"say:{SECOND}", "board:add:1"] and SECOND not in slow.spoken
    await wait_until(lambda: "board:add:2" in trace(slow), timeout=4)
    assert shown(slow)[-1] == "board:add:2"


async def test_a_call_that_failed_does_not_bring_the_next_step_forward(slow: Rig) -> None:
    tid = await quiet_turn(slow)
    say_now(slow, tid, FIRST)
    slow.inject(BOARD, tid, data={"phase": "drawing"})
    slow.inject(BOARD, tid, data={"seq": 0})  # refused or malformed: over, nothing added
    say_now(slow, tid, SECOND)
    slow.inject(BOARD, tid, data={"phase": "drawing"})
    step(slow, tid, write="belongs after the second sentence")
    await playing(slow, SECOND)
    assert shown(slow) == [f"say:{FIRST}", f"say:{SECOND}"]
    assert slow.orch.board.pending == 1  # it waits for what is said after its own call
    await wait_until(lambda: "board:add:1" in trace(slow), timeout=4)


async def test_a_sentence_that_was_not_streamed_is_still_said_before_its_step(slow: Rig) -> None:
    tid = await quiet_turn(slow)
    slow.inject(TEXT, tid, text=FIRST + " ")  # no stream events: nothing marked it as said before a step
    step(slow, tid, write="after the sentence")
    await wait_until(lambda: board_events(slow), timeout=4)
    assert trace(slow) == [f"say:{FIRST}", "board:add:1"]


async def test_a_step_shows_when_the_sentence_before_it_fails_to_play(slow: Rig) -> None:
    tid = await quiet_turn(slow)

    async def boom(text: str) -> Any:
        raise RuntimeError("voice crashed")

    slow.speech.tts.synthesize = boom  # type: ignore[union-attr,method-assign]
    say_now(slow, tid, FIRST)
    step(slow, tid, write="not left waiting")
    await wait_until(lambda: board_events(slow))
    assert trace(slow) == ["board:add:1"] and slow.orch.turn is not None


async def test_a_line_that_jumps_the_queue_carries_no_step(slow: Rig) -> None:
    tid = await quiet_turn(slow)
    say_now(slow, tid, FIRST)
    await playing(slow, FIRST)
    seq = step(slow, tid, write="not yet")
    await wait_until(lambda: slow.orch.turn.board_seq == seq)
    slow.orch._speak(slow.orch.turn, "Hold on.", "filler", priority=True)
    say_now(slow, tid, SECOND)
    await playing(slow, SECOND)
    assert trace(slow) == [f"say:{FIRST}", "say:Hold on.", f"say:{SECOND}", "board:add:1"]


# ----------------------------------------------------------------------------- cuts and cancels


async def test_a_steer_cut_keeps_the_steps(slow: Rig) -> None:
    tid = await quiet_turn(slow)
    say_now(slow, tid, "one two three four five six seven eight.")
    await playing(slow, "one two three four five six seven eight.")
    step(slow, tid, write="survives the cut")
    await asyncio.sleep(0.2)  # the reply is audible: what the user says now is a reaction to it
    _barge(slow)
    await wait_until(lambda: slow.speech.paused, msg="paused")
    assert board_events(slow) == []  # a pause is not the voice going quiet
    _over(slow, "no wait, count backwards")
    await wait_until(lambda: slow.brain.steers)
    await wait_until(lambda: board_events(slow))
    assert slow.brain.steers[-1][1].endswith(BARGE_NOTE + " no wait, count backwards")
    assert "board step" not in slow.brain.steers[-1][1]
    assert [e["op"] for e in board_events(slow)] == ["add"] and slow.orch.turn.id == tid
    assert slow.orch.board.pending == 0 and slow.orch._board_dropped == 0


async def test_stop_drops_the_steps_and_the_next_ask_says_how_many(slow: Rig) -> None:
    tid = await quiet_turn(slow)
    say_now(slow, tid, "one two three four five six seven eight.")
    await playing(slow, "one two three four five six seven eight.")
    step(slow, tid, write="never shown")
    step(slow, tid, draw='<rect x="10" y="10" width="50" height="50"/>')
    _barge(slow)
    await wait_until(lambda: slow.speech.paused, msg="paused")
    slow.mic.say("stop", window=WindowReason.SPEAKING)
    await wait_until(lambda: P.STOPPED in slow.spoken, timeout=4)
    assert slow.orch.board.pending == 0 and board_events(slow) == []
    slow.inject(BOARD, tid, data={"seq": 2})  # the tool's event arrives after the cancel: stale
    slow.scripts["what is on it"] = [pause()]
    slow.mic.say("what is on it", woke=True)
    await wait_until(lambda: len(slow.brain.asks) == 2)
    asked = slow.brain.asks[-1][1]
    assert asked.startswith("[Your last reply was cut off") and board_note(2, "Board: empty.") in asked
    assert board_note(2) == "[2 board steps from your last reply never appeared on the board.]"
    await asyncio.sleep(0.3)
    assert board_events(slow) == [] and slow.orch.board.snapshot()["blocks"] == []
    assert slow.orch._board_dropped == 0  # told once


async def test_a_merged_request_shows_the_steps_already_drawn(slow: Rig) -> None:
    tid = await quiet_turn(slow)
    say_now(slow, tid, FIRST)
    await playing(slow, FIRST)
    step(slow, tid, write="for the first half of the request")  # waits for a sentence that will never play
    await wait_until(lambda: slow.orch.turn.board_seq == 1)
    assert board_events(slow) == []
    await slow.orch._merge(slow.orch.turn, "with a red roof", "local", 0.0)
    await wait_until(lambda: len(slow.brain.asks) == 2)
    assert "board step" not in slow.brain.asks[-1][1]  # nothing was lost, so nothing to tell
    assert [e["op"] for e in board_events(slow)] == ["add"]
    assert slow.orch.board.pending == 0 and slow.orch._board_dropped == 0
    assert len(slow.orch.board.snapshot()["blocks"]) == 1


async def test_a_step_that_finishes_after_the_interruption_is_dropped_and_said(slow: Rig) -> None:
    tid = await quiet_turn(slow)
    say_now(slow, tid, FIRST)
    await playing(slow, FIRST)
    await slow.orch._merge(slow.orch.turn, "with a red roof", "local", 0.0)
    await wait_until(lambda: len(slow.brain.asks) == 2)
    step(slow, tid, write="too late: it could land on top of the new reply")
    await wait_until(lambda: slow.orch._board_dropped == 1)
    assert board_events(slow) == [] and slow.orch.board.pending == 0


async def test_an_error_drops_the_steps(slow: Rig) -> None:
    tid = await quiet_turn(slow)
    say_now(slow, tid, FIRST)
    await playing(slow, FIRST)
    step(slow, tid, write="never shown")
    slow.inject(BrainEventKind.ERROR, tid, error_kind=BrainErrorKind.INTERNAL)
    await wait_until(lambda: slow.orch.turn is None, timeout=4)
    assert board_events(slow) == [] and slow.orch.board.pending == 0 and slow.orch._board_dropped == 1


async def test_a_new_turn_never_shows_an_earlier_turns_strays(slow: Rig) -> None:
    ops, _ = parse_call({"write": "left behind"})
    slow.orch.board.offer(99, *ops)
    asked = board_note(1, "Board: empty.") + " explain it"
    slow.scripts[asked] = [pause()]
    slow.mic.say("explain it", woke=True)
    await wait_until(lambda: slow.brain.asks and slow.brain.asks[-1][1] == asked, msg="ask")
    await wait_until(lambda: not slow.speech.speaking)
    assert slow.orch.board.pending == 0 and board_events(slow) == []
    assert board_note(1) == "[1 board step from your last reply never appeared on the board.]"
    assert board_note(0) == "" and board_note(0, "Board: empty.") == ""
    assert board_note(1, "Board: b1 figure (1 layer).") == (
        "[1 board step from your last reply never appeared on the board. Board: b1 figure (1 layer).]")


async def test_a_new_conversation_clears_the_board(slow: Rig) -> None:
    tid = await quiet_turn(slow)
    step(slow, tid, title="Kept until reset", write="shown")
    await wait_until(lambda: len(board_events(slow)) == 2)
    step_events = len(slow.events)
    await slow.orch.reset()
    assert [e for e in slow.events[step_events:] if e["event"] == "board"] == [
        {"event": "board", "op": "clear", "rev": 3}, {"event": "board", "op": "title", "title": "", "rev": 4}]
    assert slow.orch.board.snapshot() == {"rev": 4, "title": "", "blocks": []}
    slow.events.clear()
    await slow.orch.reset()  # an empty board: nothing to publish (the app opens the board on any change)
    assert board_events(slow) == []


# ----------------------------------------------------------------------------- who may draw


async def test_the_board_is_refused_for_a_finished_or_phone_turn(slow: Rig) -> None:
    assert "no longer running" in slow.orch.board_refusal(1)
    tid = await quiet_turn(slow)
    assert slow.orch.board_refusal(tid) is None
    assert "no longer running" in slow.orch.board_refusal(tid + 1)
    slow.orch.turn.origin = "remote"  # a phone session: the user cannot see the Mac
    assert "phone" in slow.orch.board_refusal(tid)
    slow.inject(BOARD, tid, data={"phase": "drawing"})
    slow.inject(BrainEventKind.DONE, tid)
    await wait_until(lambda: slow.orch.turn is None)
    assert board_events(slow) == []  # nor does the app open the board for a call that will be refused
    assert "no longer running" in slow.orch.board_refusal(tid)


# ----------------------------------------------------------------------------- spoken


async def test_spoken_is_published_once_per_line_as_it_starts(slow: Rig) -> None:
    tid = await start_turn(slow, "explain it", [pause()])
    await wait_until(lambda: slow.speech.pending(tid) == 0 and not slow.speech.speaking)
    filler = [e for e in slow.events if e["event"] == "spoken"]
    assert len(filler) == 1 and filler[0]["kind"] == "filler" and filler[0]["turn_id"] == tid
    assert filler[0]["text"] in slow.spoken
    slow.events.clear()
    say_now(slow, tid, FIRST + " " + SECOND)
    await playing(slow, FIRST)
    assert [e for e in slow.events if e["event"] == "spoken"] == [
        {"event": "spoken", "text": FIRST, "kind": "answer", "turn_id": tid}]  # the second has not started
    await playing(slow, SECOND)
    slow.orch.say("A system line.")
    await wait_until(lambda: "A system line." in slow.spoken)
    assert [e for e in slow.events if e["event"] == "spoken"] == [
        {"event": "spoken", "text": FIRST, "kind": "answer", "turn_id": tid},
        {"event": "spoken", "text": SECOND, "kind": "answer", "turn_id": tid},
        {"event": "spoken", "text": "A system line.", "kind": "say", "turn_id": 0}]
    # the transcript event is unchanged: one per reply sentence, when it is queued
    assert [e["text"] for e in slow.events if e["event"] == "transcript" and e["role"] == "assistant"] == [FIRST, SECOND]


async def test_spoken_once_across_a_pause_and_resume(slow: Rig) -> None:
    tid = await quiet_turn(slow)
    answer = "one two three four five six seven eight."
    say_now(slow, tid, answer)
    await playing(slow, answer)
    _barge(slow)
    await wait_until(lambda: slow.speech.paused, msg="paused")
    slow.mic.push(ListenerEvent(ListenerEventKind.NO_SPEECH, "local", window=WindowReason.SPEAKING))
    await wait_until(lambda: not slow.speech.paused and not slow.speech.speaking and slow.out.cancelled_at, timeout=4)
    assert trace(slow) == [f"say:{answer}"]  # the rest of the line is the same line


async def test_without_a_voice_lines_and_steps_show_as_they_are_made(slow: Rig) -> None:
    tid = await quiet_turn(slow)
    slow.orch.set_voice(False, "no speech models")  # nothing will play: the screen is all there is
    say_now(slow, tid, FIRST + " " + SECOND)
    step(slow, tid, write="shown without waiting for a sentence to start")
    await wait_until(lambda: len(trace(slow)) == 3, msg="shown")
    slow.orch.say("A system line.")
    assert trace(slow) == [f"say:{FIRST}", f"say:{SECOND}", "board:add:1", "say:A system line."]
    await wait_until(lambda: slow.speech.pending(tid) == 0 and not slow.speech.speaking, timeout=4)
    assert len(trace(slow)) == 4  # a line that does play after all is not shown twice


async def test_no_still_on_it_while_a_step_is_being_drawn(slow: Rig) -> None:
    tid = await quiet_turn(slow)
    turn = slow.orch.turn
    before = time.monotonic()
    slow.inject(BOARD, tid, data={"phase": "drawing"})
    await wait_until(lambda: turn.last_speech >= before + BOARD_DRAW_GRACE_S, msg="grace")
    step(slow, tid, write="done")
    await wait_until(lambda: turn.board_seq == 1)
    assert turn.last_speech < time.monotonic() + 0.1  # the step is there: the silence clock runs again


async def test_an_earcon_is_not_spoken_text(slow: Rig) -> None:
    await quiet_turn(slow)
    slow.orch._play_earcon("tick", "local")
    await wait_until(lambda: any(s.startswith("<earcon") for s in slow.out.spoken))
    assert trace(slow) == []


# ----------------------------------------------------------------------------- logs


class RecordingLog:
    dropped = 0

    def __init__(self) -> None:
        self.records: list[dict[str, Any]] = []

    def emit(self, type: str, turn_id: int | None = None, **fields: Any) -> bool:
        self.records.append({"type": type, "turn_id": turn_id, **fields})
        return True


async def test_the_event_log_gets_shapes_never_content(slow: Rig, caplog: pytest.LogCaptureFixture) -> None:
    caplog.set_level(logging.DEBUG)
    log = slow.orch.eventlog = RecordingLog()  # type: ignore[assignment]
    tid = await quiet_turn(slow)
    say_now(slow, tid, "Zebra alpha sentence.")
    await playing(slow, "Zebra alpha sentence.")
    step(slow, tid, title="Zebratitle", draw='<text x="10" y="40">Zebralabel</text>')
    step(slow, tid, write="Zebrawritten")
    slow.orch.say("Zebra system line.")
    await wait_until(lambda: len(board_events(slow)) == 3 and "Zebra system line." in slow.spoken, timeout=4)
    step(slow, tid, write="Zebradropped")
    step(slow, tid, erase="b1")
    await wait_until(lambda: len(board_events(slow)) == 5)
    dumped = json.dumps(log.records)
    assert "Zebra" not in dumped and "spoken" not in {r["type"] for r in log.records}
    board = [r for r in log.records if r["type"] == "board"]
    assert [(r["op"], r["rev"], r["block"]) for r in board] == [
        ("title", 1, None), ("add", 2, "b1"), ("add", 3, "b2"), ("add", 4, "b3"), ("erase", 5, "b1")]
    assert all(set(r) == {"type", "turn_id", "op", "rev", "block", "bytes"} and r["turn_id"] == tid
               and isinstance(r["bytes"], int) for r in board)
    step(slow, tid, write="Zebralost")
    slow.speech.say(tid, "Keeps the turn busy.", "answer")
    await wait_until(lambda: slow.orch.turn.board_seq == 6)
    await slow.orch.reset()
    drops = [r for r in log.records if r["type"] == "board_drop"]
    assert drops == [{"type": "board_drop", "turn_id": tid, "count": 1}]
    assert all("Zebra" not in json.dumps(r) for r in log.records if r["type"].startswith("board"))
    for word in ("Zebratitle", "Zebralabel", "Zebrawritten", "Zebradropped", "Zebralost", "Zebra system line"):
        assert word not in caplog.text
