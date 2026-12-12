#!/usr/bin/env python3
"""Fake macd for end-to-end testing of Mac.app's AudioLink + ControlClient (stdlib only).

Serves $MAC_HOME/run/audio.sock and $MAC_HOME/run/control.sock, waits for the app to
connect, then runs checks:

  1. HELLO received (JSON with version/input_device/aec)
  2. MIC frames: rate ≈ 50/s, every payload 640 bytes
  3. PLAY 0.5 s quiet tone (24 kHz, amplitude 0.05) in 20 ms chunks + END → DRAINED
     (and DRAINED arrives no earlier than ~the audio duration)
  4. END with no PLAY → immediate DRAINED
  5. FLUSH(id) mid-stream → DRAINED(id) quickly
  6. FLUSH(0) mid-stream → DRAINED for the open stream
  7. off switch: state=off → MIC frames stop + HELLO(input "none"); state=idle →
     fresh HELLO with a real input device and MIC frames resume at ~50/s
  8. control: app sends {"cmd":"subscribe"}; we push state/transcript events and log
     any commands the app sends (replying ok; remote_link gets a fake url)
  9. an engine rebuild in the middle of speech (AEC coming on) keeps the rest of the audio:
     DRAINED only after the whole stream could have played
 10. the UI thread held for 5 s (event `e2e_stall`, honoured only with MAC_E2E=1): echo
     cancelling still comes on at once, straight from the socket's reader thread
 11. board and live transcript: the app asks `board_get` on connect; we push `spoken` lines
     and `board` events (a title, a figure, a layer, a text block and one hostile layer) and
     skip one revision, so the app has to ask `board_get` again. With MAC_E2E_BOARD=1 the app
     feeds its board page off screen and logs what the page kept (e2e.sh checks that line).

--amp 0 plays digital silence instead of the quiet tone (same code path, nothing to hear).

Usage:
  MAC_HOME=$(mktemp -d) python3 scripts/fake_daemon.py [--timeout 60] [--amp 0.05] [--hold]
  then launch the app with the same MAC_HOME and MAC_SUPERVISE=0 MAC_AEC_IDLE_S=3 MAC_E2E=1
  MAC_E2E_BOARD=1
  (scripts/e2e.sh does both, against build/OpenValet.app)

Exit code 0 if all checks pass. --hold keeps serving (for manual UI poking) after checks.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import socket
import struct
import sys
import threading
import time
from pathlib import Path

MIC, PLAY, FLUSH, DRAINED, END, HELLO = 1, 2, 3, 4, 5, 6
NAMES = {1: "MIC", 2: "PLAY", 3: "FLUSH", 4: "DRAINED", 5: "END", 6: "HELLO"}


# The board (check 11). Layers are the daemon's canonical inner SVG; the last one is what the
# daemon would never send: the app's board page must drop all of it but the two plain shapes.
BOARD_FIGURE = ('<circle cx="400" cy="200" r="70" class="accent2 soft"/>'
                '<line x1="400" y1="90" x2="400" y2="40" class="accent2"/>'
                '<text x="400" y="330" text-anchor="middle">Sunny</text>')
BOARD_LAYER = ('<g class="muted"><path d="M 150 420 Q 400 380 650 420" class="dashed"/>'
               '<line x1="560" y1="300" x2="470" y2="240" class="arrow"/></g>')
BOARD_HOSTILE = ('<script>window.pwned = 1</script>'
                 '<foreignObject width="100" height="100"><div xmlns="http://www.w3.org/1999/xhtml">x</div></foreignObject>'
                 '<a href="https://example.invalid/"><circle cx="10" cy="10" r="5"/></a>'
                 '<image href="https://example.invalid/x.png" width="10" height="10"/><use href="#arrow"/>'
                 '<rect x="40" y="40" width="90" height="60" onload="window.pwned = 2" style="fill: red" class="accent evil"/>'
                 '<rect x="600" y="60" width="120" height="60" rx="8" class="thin"/>')
BOARD_TEXT = [{"style": "heading", "text": "Today"}, {"style": "bullet", "text": "Sunny, 21 degrees"},
              {"style": "plain", "text": "No rain expected."}]
# What the page must end up with: b1 (3 + 3 + 2 shapes), b2 and b3; see e2e.sh.


def frame(t: int, payload: bytes) -> bytes:
    return struct.pack("<BI", t, len(payload)) + payload


def u32(v: int) -> bytes:
    return struct.pack("<I", v)


def tone(seconds: float, rate: int = 24000, freq: float = 440.0, amp: float = 0.05) -> bytes:
    n = int(seconds * rate)
    return b"".join(
        struct.pack("<h", int(amp * 32767 * math.sin(2 * math.pi * freq * i / rate))) for i in range(n)
    )


def log(*a: object) -> None:
    print(f"[fake {time.strftime('%H:%M:%S')}]", *a, flush=True)


class AudioSide:
    def __init__(self) -> None:
        self.conn: socket.socket | None = None
        self.hello: dict | None = None
        self.hellos: list[dict] = []
        self.mic_times: list[float] = []
        self.mic_sizes: set[int] = set()
        self.mic_last: bytes = b""
        self.drained: dict[int, float] = {}
        self.cv = threading.Condition()
        self.wlock = threading.Lock()

    def send(self, t: int, payload: bytes) -> None:
        assert self.conn
        with self.wlock:
            self.conn.sendall(frame(t, payload))

    def reader(self, conn: socket.socket) -> None:
        buf = b""
        while True:
            try:
                chunk = conn.recv(65536)
            except OSError:
                break
            if not chunk:
                break
            buf += chunk
            while len(buf) >= 5:
                t, n = struct.unpack_from("<BI", buf)
                if n > 4 * 1024 * 1024:
                    log("FRAME TOO LARGE", n)
                    return
                if len(buf) < 5 + n:
                    break
                p, buf = buf[5 : 5 + n], buf[5 + n :]
                with self.cv:
                    if t == MIC:
                        self.mic_times.append(time.monotonic())
                        self.mic_sizes.add(len(p))
                        self.mic_last = p
                    elif t == HELLO:
                        self.hello = json.loads(p)
                        self.hellos.append(self.hello)
                        log("HELLO", self.hello)
                    elif t == DRAINED:
                        sid = struct.unpack("<I", p)[0]
                        self.drained[sid] = time.monotonic()
                        log("DRAINED", sid)
                    else:
                        log("unexpected frame", NAMES.get(t, t))
                    self.cv.notify_all()
        log("audio connection closed")

    def wait(self, pred, timeout: float) -> bool:
        with self.cv:
            return self.cv.wait_for(pred, timeout)


class ControlSide:
    def __init__(self) -> None:
        self.conn: socket.socket | None = None
        self.cmds: list[dict] = []
        self.status_polls = 0
        self.voice_engine = "kokoro"      # B2: status.voice_engine is "kokoro" | "clone"
        self.settings: dict = {           # settings_get / settings_set (B2's flat dotted keys)
            "name": "Mac", "user_name": "", "results_dir": "~/Documents/Mac",
            "wake.phrases": ["hey mac", "ok mac"], "listen.followup_s": 6.0, "tts.voice": "af_heart",
            "tts.speed": 1.0, "tts.lang": "en-us", "tts.engine": "kokoro", "brain.idle_shutdown_min": 10,
            "brain.chrome": True, "brain.setting_sources": ["user"], "remote.enabled": False,
            "clone_sample": None, "stt_languages": ["en"],
        }
        self.voices = [
            {"id": "af_heart", "name": "Heart", "lang": "en-us", "gender": "f"},
            {"id": "af_bella", "name": "Bella", "lang": "en-us", "gender": "f"},
            {"id": "am_adam", "name": "Adam", "lang": "en-us", "gender": "m"},
            {"id": "bf_emma", "name": "Emma", "lang": "en-gb", "gender": "f"},
            {"id": "bm_george", "name": "George", "lang": "en-gb", "gender": "m"},
            {"id": "ff_siwis", "name": "Siwis", "lang": "fr", "gender": "f"},
        ]
        self.clone_sample: str | None = None
        self.board: dict = {"rev": 0, "title": "", "blocks": []}   # what `board_get` answers
        self.board_lock = threading.Lock()
        self.cv = threading.Condition()
        self.wlock = threading.Lock()

    def send(self, obj: dict) -> None:
        if not self.conn:
            return
        with self.wlock:
            self.conn.sendall((json.dumps(obj) + "\n").encode())

    def board_op(self, op: str, send: bool = True, **fields: object) -> None:
        """One change to the board: applied here, then sent as a `board` event. With send=False
        the app never hears of this revision, so the next event reaches it with a gap."""
        with self.board_lock:
            b = self.board
            b["rev"] += 1
            if op == "add":
                b["blocks"].append(fields["block"])
            elif op == "layer":
                next(x for x in b["blocks"] if x["id"] == fields["id"])["layers"].append(fields["svg"])
            elif op == "title":
                b["title"] = fields["title"]
            line = {"event": "board", "op": op, "rev": b["rev"], **fields}
            if send:
                self.send(line)

    def reader(self, conn: socket.socket) -> None:
        f = conn.makefile("rb")
        for line in f:
            try:
                msg = json.loads(line)
            except ValueError:
                log("bad control line", line[:100])
                continue
            log("control cmd", msg)
            with self.cv:
                self.cmds.append(msg)
                self.cv.notify_all()
            reply: dict = {"id": msg.get("id"), "ok": True, "data": {}}
            if msg.get("cmd") == "remote_link":
                reply["data"] = {"url": "https://meet.livekit.io/custom?liveKitUrl=wss://fake&token=TEST"}
            elif msg.get("cmd") == "status":
                # 1st poll: brain not probed yet (no block → UI must show "unknown", never ✓);
                # later polls: the realistic block (B2's shape).
                self.status_polls += 1
                reply["data"] = {"state": "idle", "voice": True, "voice_reason": "",
                                 "voice_engine": self.voice_engine, "clone_sample": self.clone_sample,
                                 "remote": {"active": False, "present": False, "verified": False, "pin": None}}
                if self.status_polls > 1:
                    mode = os.environ.get("MAC_FAKE_CONNECT", "connected")
                    auth = {"signed_out": "signed_out", "missing": "missing", "api_key": "api_key"}.get(mode, "ok")
                    reply["data"]["brain"] = {"alive": True, "auth": auth,
                                              "chrome": "connected" if mode == "connected" else "disconnected", "kind": "FakeBrain"}
            elif msg.get("cmd") == "remote_end":
                reply["data"] = {"ended": True}
            elif msg.get("cmd") == "board_get":
                with self.board_lock:
                    reply["data"] = json.loads(json.dumps(self.board))
            elif msg.get("cmd") == "connect_check":
                # Keys as ConnectCheck.parse expects. MAC_FAKE_CONNECT = connected (default) |
                # signed_out | missing | api_key | chrome_off lets the UI be screenshotted in each state.
                mode = os.environ.get("MAC_FAKE_CONNECT", "connected")
                deep = bool(msg.get("deep"))
                signed = mode in ("connected", "api_key", "chrome_off")
                claude = {"installed": mode != "missing", "version": "" if mode == "missing" else "2.1.3",
                          "min_ok": mode != "missing", "signed_in": "yes" if signed else ("unknown" if mode == "missing" else "no"),
                          "auth_method": "api_key" if mode == "api_key" else ("claude.ai" if signed else ""),
                          "fix": {"signed_out": "Run claude in Terminal and sign in.",
                                  "missing": "Install Claude Code from claude.com/claude-code."}.get(mode, "")}
                chrome_ok = mode == "connected"
                chrome = {"browser_running": mode != "chrome_off", "extension_installed": True, "native_host": chrome_ok,
                          "enabled_by_default": chrome_ok, "connected": chrome_ok,
                          "connected_state": "connected" if chrome_ok else ("unavailable_api_key" if mode == "api_key" else "not_connected"),
                          "fix": "Open Chrome, then check again." if mode == "chrome_off" else ""}
                reply["data"] = {"claude": claude, "chrome": chrome, "ready": signed and chrome_ok}
                if deep:
                    threading.Timer(1.2, self.send, args=(reply,)).start()   # the real check asks Claude (up to ~90 s)
                    continue
            elif msg.get("cmd") == "settings_get":
                reply["data"] = dict(self.settings)
            elif msg.get("cmd") == "settings_set":
                applied, errors = {}, {}
                for k, v in (msg.get("changes") or {}).items():
                    if k == "name":
                        v = str(v).strip()
                        if not (1 <= len(v) <= 32) or not all(c.isalnum() or c in " -" for c in v):
                            errors[k] = "name must be 1–32 letters, digits, spaces or dashes"
                            continue
                        applied["wake.phrases"] = [f"hey {v.lower()}", f"ok {v.lower()}"]
                    elif k == "tts.speed":
                        if not (0.5 <= float(v) <= 2.0):
                            errors[k] = "tts.speed must be between 0.5 and 2"
                            continue
                        v = round(float(v), 2)
                    elif k == "listen.followup_s" and not (0 <= float(v) <= 60):
                        errors[k] = "followup_s must be between 0 and 60"
                        continue
                    elif k == "brain.idle_shutdown_min" and not (1 <= int(v) <= 720):
                        errors[k] = "idle_shutdown_min must be between 1 and 720"
                        continue
                    applied[k] = v
                self.settings.update(applied)
                reply["data"] = {"applied": applied, "errors": errors}
            elif msg.get("cmd") == "voices_list":
                reply["data"] = {"voices": list(self.voices)}
            elif msg.get("cmd") == "voice_preview":
                vid = msg.get("voice")
                if not any(v["id"] == vid for v in self.voices):
                    reply = {"id": msg.get("id"), "ok": False, "error": f"cannot preview voice '{vid}': unknown voice"}
                else:
                    reply["data"] = {"queued": True, "voice": vid, "text": "Hi, I'm Mac. This is how I sound."}
            elif msg.get("cmd") in ("voice_clone", "voice_reset"):
                # Voice cloning takes a moment: reply after 1 s from a side thread.
                path = msg.get("path")
                if msg.get("cmd") == "voice_clone" and (not isinstance(path, str) or not os.path.exists(path)):
                    reply = {"id": msg.get("id"), "ok": False, "error": "Sample file not found."}
                else:
                    if msg.get("cmd") == "voice_clone":
                        self.voice_engine, self.clone_sample = "clone", path
                        self.settings.update({"tts.engine": "clone", "clone_sample": path})
                    else:
                        self.voice_engine, self.clone_sample = "kokoro", None
                        self.settings.update({"tts.engine": "kokoro", "clone_sample": None})
                    sample = os.path.basename(self.clone_sample) if self.clone_sample else None
                    reply["data"] = {"engine": self.voice_engine, "clone_sample": self.clone_sample,
                                     "voice_engine": {"engine": self.voice_engine, "sample": sample}}
                threading.Timer(1.0, self.send, args=(reply,)).start()
                continue
            self.send(reply)
        log("control connection closed")


def board_checks(control: ControlSide, check) -> None:
    """Check 11. The app asked for the board when it connected; then Mac "says" two lines and
    draws. One revision is never sent, so the app must ask for the board again."""
    def board_gets() -> int:
        return sum(1 for c in control.cmds if c.get("cmd") == "board_get")

    with control.cv:
        control.cv.wait_for(lambda: board_gets() >= 1, 10)
        n_get = board_gets()
    check("board_get_on_connect", n_get >= 1, f"{n_get} board_get")
    control.send({"event": "spoken", "text": "It's sunny and 21 degrees.", "kind": "answer", "turn_id": 1})
    control.send({"event": "board", "op": "drawing"})
    control.board_op("title", title="Weather today")
    control.board_op("add", block={"id": "b1", "kind": "figure", "layers": [BOARD_FIGURE]})
    control.board_op("layer", id="b1", svg=BOARD_LAYER)
    control.board_op("add", block={"id": "b2", "kind": "text", "lines": BOARD_TEXT})
    control.board_op("layer", id="b1", svg=BOARD_HOSTILE)
    time.sleep(0.5)
    control.board_op("add", send=False, block={"id": "b3", "kind": "text", "lines": [{"style": "plain", "text": "Unsent."}]})
    control.board_op("title", title="Weather, drawn")
    with control.cv:
        got = control.cv.wait_for(lambda: board_gets() > n_get, 10)
    check("board_refetch_on_gap", got, f"{board_gets() - n_get} board_get after a skipped revision")
    control.send({"event": "spoken", "text": "Mac is ready.", "kind": "say", "turn_id": 0})
    time.sleep(0.5)


def serve(path: Path, on_conn) -> socket.socket:
    if path.exists():
        path.unlink()
    s = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
    s.bind(str(path))
    os.chmod(path, 0o600)
    s.listen(4)

    def loop() -> None:
        while True:
            try:
                c, _ = s.accept()
            except OSError:
                return
            on_conn(c)

    threading.Thread(target=loop, daemon=True).start()
    return s


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--timeout", type=float, default=60)
    ap.add_argument("--hold", action="store_true")
    ap.add_argument("--mic-seconds", type=float, default=5.0)
    ap.add_argument("--amp", type=float, default=0.05, help="tone amplitude; 0 = digital silence")
    args = ap.parse_args()

    home = Path(os.environ.get("MAC_HOME", "")).expanduser()
    if not str(home) or str(home) == ".":
        print("set MAC_HOME", file=sys.stderr)
        return 2
    run = home / "run"
    run.mkdir(parents=True, exist_ok=True)
    os.chmod(run, 0o700)

    audio, control = AudioSide(), ControlSide()

    def on_audio(c: socket.socket) -> None:
        log("audio client connected")
        audio.conn = c
        audio.send(HELLO, json.dumps({"version": 1, "role": "macd", "sample_rate": 16000}).encode())
        threading.Thread(target=audio.reader, args=(c,), daemon=True).start()

    def on_control(c: socket.socket) -> None:
        log("control client connected")
        control.conn = c
        threading.Thread(target=control.reader, args=(c,), daemon=True).start()

    servers = [serve(run / "audio.sock", on_audio), serve(run / "control.sock", on_control)]
    log(f"listening in {run}")
    results: dict[str, object] = {}
    ok = True

    def check(name: str, cond: bool, detail: object) -> None:
        nonlocal ok
        ok &= bool(cond)
        results[name] = {"pass": bool(cond), "detail": detail}
        log(("PASS " if cond else "FAIL ") + name, detail)

    # --- connect + HELLO
    got = audio.wait(lambda: audio.hello is not None, args.timeout)
    check("hello", got and {"version", "input_device", "aec"} <= set(audio.hello or {}), audio.hello)
    if not got:
        print(json.dumps(results, indent=2))
        return 1

    # --- control subscribe + events
    with control.cv:
        control.cv.wait_for(lambda: any(c.get("cmd") == "subscribe" for c in control.cmds), 10)
    check("control_subscribe", any(c.get("cmd") == "subscribe" for c in control.cmds),
          [c.get("cmd") for c in control.cmds])
    with control.cv:
        control.cv.wait_for(lambda: any(c.get("cmd") == "status" for c in control.cmds), 10)
    check("control_status_polled", any(c.get("cmd") == "status" for c in control.cmds),
          [c.get("cmd") for c in control.cmds])
    with control.cv:
        control.cv.wait_for(lambda: any(c.get("cmd") == "connect_check" for c in control.cmds), 10)
    with control.cv:
        control.cv.wait_for(lambda: any(c.get("cmd") == "power" for c in control.cmds), 10)
    pw = [c for c in control.cmds if c.get("cmd") == "power"]
    check("power_screen_state_on_connect", bool(pw) and pw[0].get("event") in ("screen_locked", "screen_unlocked"), pw[:1])
    cc = [c for c in control.cmds if c.get("cmd") == "connect_check"]
    check("connect_check_on_connect", bool(cc) and cc[0].get("deep") is False, cc[:1])
    # (a second poll — with the brain block — is checked at the end of the run)
    for ev in (
        {"event": "state", "state": "listening"},
        {"event": "transcript", "role": "user", "text": "what's the weather like", "final": True},
        {"event": "state", "state": "thinking"},
        {"event": "activity", "text": "Opening weather.com"},
        {"event": "state", "state": "speaking"},
        {"event": "transcript", "role": "assistant", "text": "It's sunny and 21 degrees."},
        {"event": "remote", "active": True, "pin": "1234", "identity": "phone"},
        {"event": "remote", "active": False, "pin": ""},
        {"event": "notify", "title": "fake_daemon test", "body": "Click to reveal the Mac folder", "path": str(home)},
    ):
        control.send(ev)
        time.sleep(0.15)

    board_checks(control, check)

    # --- AEC policy: the state events above went idle→listening→thinking→speaking, so the
    # engine must now run WITH voice processing (HELLO aec=true, real input device).
    got = audio.wait(lambda: any(h.get("input_device") not in (None, "none") and h.get("aec") for h in audio.hellos), 10)
    check("aec_on_during_turn", got, audio.hellos[-1] if audio.hellos else None)
    # --- MIC rate (measure only once the engine is up: HELLO with a real input device)
    audio.wait(lambda: any(h.get("input_device") not in (None, "none") for h in audio.hellos), 10)
    time.sleep(1.0)  # let the engine settle
    with audio.cv:
        start_n = len(audio.mic_times)
    t0 = time.monotonic()
    time.sleep(args.mic_seconds)
    with audio.cv:
        n = len(audio.mic_times) - start_n
        sizes = sorted(audio.mic_sizes)
    rate = n / (time.monotonic() - t0)
    check("mic_rate", 45 <= rate <= 55, f"{n} frames in {args.mic_seconds:.1f}s = {rate:.1f}/s")
    check("mic_payload_640", sizes == [640], sizes)
    with audio.cv:
        last = audio.mic_last
    samples = struct.unpack(f"<{len(last)//2}h", last) if last else ()
    rms = math.sqrt(sum(x * x for x in samples) / max(1, len(samples))) / 32768
    log(f"info: last mic frame RMS = {rms:.5f} (0.0 exactly = silence: mic permission not granted or muted)")

    # --- PLAY + END → DRAINED
    pcm = tone(0.5, amp=args.amp)
    chunk = 24000 * 2 // 50  # 20 ms
    t_play = time.monotonic()
    for i in range(0, len(pcm), chunk):
        audio.send(PLAY, u32(1) + u32(24000) + pcm[i : i + chunk])
    audio.send(END, u32(1))
    got = audio.wait(lambda: 1 in audio.drained, 10)
    dt = audio.drained.get(1, time.monotonic()) - t_play
    check("play_end_drained", got and dt >= 0.45, f"DRAINED(1) after {dt:.3f}s (audio 0.500s)")

    # --- END without PLAY
    t = time.monotonic()
    audio.send(END, u32(7))
    got = audio.wait(lambda: 7 in audio.drained, 3)
    check("end_without_play", got, f"{(audio.drained.get(7, t) - t)*1000:.0f} ms")

    # --- FLUSH(id)
    pcm3 = tone(3.0, freq=330, amp=args.amp)
    for i in range(0, len(pcm3), chunk):
        audio.send(PLAY, u32(2) + u32(24000) + pcm3[i : i + chunk])
    time.sleep(0.3)
    t = time.monotonic()
    audio.send(FLUSH, u32(2))
    got = audio.wait(lambda: 2 in audio.drained, 3)
    lat = audio.drained.get(2, t) - t
    check("flush_id_drained", got and lat < 0.5, f"DRAINED(2) {lat*1000:.0f} ms after FLUSH(2)")

    # --- FLUSH(0)
    for i in range(0, len(pcm3), chunk):
        audio.send(PLAY, u32(3) + u32(16000) + pcm3[i : i + chunk])
    time.sleep(0.3)
    t = time.monotonic()
    audio.send(FLUSH, u32(0))
    got = audio.wait(lambda: 3 in audio.drained, 3)
    lat = audio.drained.get(3, t) - t
    check("flush_all_drained", got and lat < 0.5, f"DRAINED(3) {lat*1000:.0f} ms after FLUSH(0)")

    # PLAY for a flushed stream must be ignored (no second DRAINED, no crash)
    audio.send(PLAY, u32(3) + u32(24000) + pcm[:chunk])
    with audio.cv:
        n_hello = len(audio.hellos)
    control.send({"event": "state", "state": "idle"})
    # idle → AEC stays on for MAC_AEC_IDLE_S (3 s in e2e; 60 s in real life), THEN a single
    # rebuild without voice processing: a fresh HELLO with aec=false and a real device.
    time.sleep(1.0)
    with audio.cv:
        early = len(audio.hellos) > n_hello
    check("aec_kept_right_after_idle", not early, "no rebuild in the first second of idle")
    got = audio.wait(lambda: len(audio.hellos) > n_hello and audio.hellos[-1].get("aec") is False
                     and audio.hellos[-1].get("input_device") not in (None, "none"), 15)
    check("aec_off_when_idle", got, audio.hellos[-1] if audio.hellos else None)
    time.sleep(1.0)
    with audio.cv:
        before = len(audio.mic_times)
    time.sleep(1.0)
    with audio.cv:
        alive = len(audio.mic_times) > before + 30
    check("still_streaming_after_tests", alive, f"{len(audio.mic_times) - before} mic frames in 1 s after AEC-off rebuild")

    def aec_on_since(n: int) -> bool:
        return any(h.get("aec") and h.get("input_device") not in (None, "none") for h in audio.hellos[n:])

    def aec_off_since(n: int) -> bool:
        return any(h.get("aec") is False and h.get("input_device") not in (None, "none") for h in audio.hellos[n:])

    def idle_until_aec_off(step: str) -> None:
        """Back to idle, and wait for the engine to come back without voice processing."""
        with audio.cv:
            n = len(audio.hellos)
        control.send({"event": "state", "state": "idle"})
        if not audio.wait(lambda: aec_off_since(n), 15):
            check(f"aec_off_before_{step}", False, "no HELLO with aec=false within 15 s of idle")
        time.sleep(0.5)

    # --- a rebuild in the middle of speech keeps the rest of it. AEC is off here; 3 s of audio
    # is queued with its END, and 0.5 s in the state goes to `thinking` (engine rebuilt with
    # voice processing). The stream must drain only after all of it could have played.
    with audio.cv:
        n_hello = len(audio.hellos)
    t_play = time.monotonic()
    for i in range(0, len(pcm3), chunk):
        audio.send(PLAY, u32(20) + u32(24000) + pcm3[i : i + chunk])
    audio.send(END, u32(20))
    time.sleep(0.5)
    control.send({"event": "state", "state": "thinking"})
    got = audio.wait(lambda: 20 in audio.drained, 12)
    dt = audio.drained.get(20, time.monotonic()) - t_play
    check("rebuild_keeps_speech", got and aec_on_since(n_hello) and 2.95 <= dt <= 8.0,
          f"DRAINED(20) after {dt:.3f}s (audio 3.000s, AEC rebuild at 0.5s)")
    # ... and a FLUSH sent while the engine is being rebuilt stops the speech as soon as the
    # rebuild is over (it is not played out on the new engine).
    idle_until_aec_off("flush_during_rebuild")
    with audio.cv:
        n_hello = len(audio.hellos)
    for i in range(0, len(pcm3), chunk):
        audio.send(PLAY, u32(21) + u32(24000) + pcm3[i : i + chunk])
    time.sleep(0.4)
    control.send({"event": "state", "state": "thinking"})
    time.sleep(0.15)
    t = time.monotonic()
    audio.send(FLUSH, u32(21))
    with audio.cv:
        mid = not aec_on_since(n_hello)  # the rebuild's HELLO had not come yet when FLUSH went out
    got = audio.wait(lambda: 21 in audio.drained, 3)
    lat = audio.drained.get(21, t) - t
    check("flush_during_rebuild", got and lat < 2.0,
          f"DRAINED(21) {lat*1000:.0f} ms after FLUSH(21), sent {'during' if mid else 'after'} the rebuild (audio 3.000s)")

    # --- echo cancelling never waits for the UI: hold the app's main thread for 5 s, then say
    # `thinking`. The engine must come back with voice processing while the UI is still stuck.
    idle_until_aec_off("ui_stuck")
    with audio.cv:
        n_hello = len(audio.hellos)
    control.send({"event": "e2e_stall", "seconds": 5.0})
    time.sleep(0.3)
    t = time.monotonic()
    control.send({"event": "state", "state": "thinking"})
    got = audio.wait(lambda: aec_on_since(n_hello), 4)
    lat = time.monotonic() - t
    check("aec_on_while_ui_stuck", got and lat < 4, f"voice processing on {lat:.2f}s after `thinking`, UI thread held for 5 s")
    time.sleep(5.5)  # the stall ends; the watchdog's lines are checked by e2e.sh
    idle_until_aec_off("churn")

    # --- rapid state churn: 20× idle→listening→thinking→speaking→idle in 6 s. The engine
    # must keep streaming and must never log a failed start (checked via the app's HELLOs:
    # input_device must never become "none").
    with audio.cv:
        n_hello = len(audio.hellos); n0 = len(audio.mic_times)
    for i in range(20):
        for st in ("listening", "thinking", "speaking", "idle"):
            control.send({"event": "state", "state": st}); time.sleep(0.075)
    time.sleep(3.0)
    with audio.cv:
        new_hellos = audio.hellos[n_hello:]; n1 = len(audio.mic_times)
    dead = [h for h in new_hellos if h.get("input_device") in (None, "none")]
    rate = (n1 - n0) / 9.0
    check("rapid_toggle_no_failed_start", not dead and rate > 30,
          f"{len(new_hellos)} HELLOs during churn, none with input none; {rate:.1f} frames/s over the churn window")

    # --- off switch: state=off must release the engine (no MIC frames), state=idle resumes
    with audio.cv:
        n_hello = len(audio.hellos)
    control.send({"event": "state", "state": "off"})
    got = audio.wait(lambda: len(audio.hellos) > n_hello and audio.hellos[-1].get("input_device") == "none", 5)
    check("off_hello_none", got, audio.hellos[-1] if audio.hellos else None)
    time.sleep(1.0)  # in-flight frames settle
    with audio.cv:
        n_off = len(audio.mic_times)
    time.sleep(1.5)
    with audio.cv:
        n_off2 = len(audio.mic_times)
        n_hello = len(audio.hellos)
    check("off_mic_stopped", n_off2 == n_off, f"{n_off2 - n_off} MIC frames in 1.5 s while off")
    control.send({"event": "state", "state": "idle"})
    got = audio.wait(lambda: len(audio.hellos) > n_hello and audio.hellos[-1].get("input_device") not in (None, "none"), 5)
    check("on_fresh_hello", got, audio.hellos[-1] if audio.hellos else None)
    time.sleep(1.0)
    with audio.cv:
        n_on = len(audio.mic_times)
    t0 = time.monotonic()
    time.sleep(2.0)
    with audio.cv:
        n_on2 = len(audio.mic_times)
    rate = (n_on2 - n_on) / (time.monotonic() - t0)
    check("on_mic_resumed", 45 <= rate <= 55, f"{rate:.1f} frames/s after turning on")

    with control.cv:
        control.cv.wait_for(lambda: control.status_polls >= 2, 12)
    check("status_polled_both_shapes", control.status_polls >= 2,
          f"{control.status_polls} status polls (1st without brain block, then with auth=ok/chrome=connected)")

    print(json.dumps({"ok": ok, "results": results, "commands": control.cmds}, indent=2), flush=True)
    if args.hold:
        log("holding (Ctrl-C to exit)")
        try:
            while True:
                time.sleep(1)
        except KeyboardInterrupt:
            pass
    for s in servers:
        s.close()
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
