"""board/rsp-assistant: wake name, model list, resampling, tools, and one whole session against a
stand-in Gemini Live server; and the microphone tap it reads in board/rsp-stt.py."""
import asyncio
import base64
import importlib.machinery
import importlib.util
import json
import os
import re
import socket
import stat
import sys
import threading
import time
import uuid

import numpy as np
import pytest

from conftest import BOARD_DIR


def load(monkeypatch, tmp_path, **env):
    """Import the extensionless script with test settings."""
    defaults = {"ASSIST_STATE": str(tmp_path / "state.json"), "GEMINI_API_KEY": "test-key",
                "ASSIST_CHIME": "0", "OPENROUTER_API_KEY": ""}
    for k, v in {**defaults, **env}.items():
        monkeypatch.setenv(k, v)
    name = f"rsp_assistant_test_{uuid.uuid4().hex}"
    loader = importlib.machinery.SourceFileLoader(name, str(BOARD_DIR / "rsp-assistant"))
    spec = importlib.util.spec_from_file_location(name, str(BOARD_DIR / "rsp-assistant"), loader=loader)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_wake_name_is_found_and_stripped(monkeypatch, tmp_path):
    A = load(monkeypatch, tmp_path)
    for text, rest in (("Computer, what's 17 times 23?", "what's 17 times 23"),
                       ("what time is it, computer?", "what time is it"),
                       ("Hey computers, ask opus about tides.", "Hey, ask opus about tides"),
                       ("Computer.", "")):
        span = A.find_name(text, ["computer"], A.FUZZY)
        assert span, text
        assert A.strip_name(text, span) == rest
    for text in ("I left it on the counter.", "The commuter train", "Commute was fine", ""):
        assert A.find_name(text, ["computer"], A.FUZZY) is None, text


def test_models_parse_and_default_survives_a_restart(monkeypatch, tmp_path):
    A = load(monkeypatch, tmp_path, ASSIST_MODELS="claude=anthropic/x  Qwen=local:qwen3 bad =",
             ASSIST_DEFAULT_MODEL="claude")
    assert A.MODELS == {"claude": "anthropic/x", "qwen": "local:qwen3"}
    assert A.default_model() == "claude"
    A.save_state({"model": "qwen"})
    assert load(monkeypatch, tmp_path, ASSIST_MODELS="claude=anthropic/x qwen=local:qwen3").default_model() == "qwen"
    A.save_state({"model": "gone"})                     # a model no longer configured
    assert A.default_model() == "claude"


@pytest.mark.parametrize("chunk", [1, 7, 480, 4801])
def test_resampler_is_continuous_across_chunks(monkeypatch, tmp_path, chunk):
    A = load(monkeypatch, tmp_path, ASSIST_GAIN="0.5")
    r = A.Resampler()
    t = np.arange(24000) / 24000
    x = (10000 * np.sin(2 * np.pi * 1000 * t)).astype("<i2").tobytes()
    y = np.frombuffer(b"".join(r(x[i:i + 2 * chunk]) for i in range(0, len(x), 2 * chunk)), "<i2").astype(float)
    assert len(y) == 16000
    body = y[200:-200]
    assert abs(np.abs(body).max() - 5000) < 150                      # gain applied, no overshoot
    assert np.abs(np.diff(body)).max() < 5000 * 2 * np.pi * 1000 / 16000 * 1.05   # no clicks
    spectrum = np.abs(np.fft.rfft(y[1000:15000]))
    assert abs(np.argmax(spectrum) * 16000 / 14000 - 1000) < 3


def test_resampler_removes_what_16k_cannot_carry(monkeypatch, tmp_path):
    A = load(monkeypatch, tmp_path, ASSIST_GAIN="1")
    t = np.arange(24000) / 24000
    x = (10000 * np.sin(2 * np.pi * 10000 * t)).astype("<i2").tobytes()   # would alias to 6 kHz
    y = np.frombuffer(A.Resampler()(x), "<i2").astype(float)
    assert np.sqrt((y[200:-200] ** 2).mean()) < 10000 / np.sqrt(2) / 30    # at least ~30 dB down


class FakeWS:
    def __init__(self):
        self.sent = []

    async def send(self, text):
        self.sent.append(json.loads(text))


def run_tool(A, session, call):
    ws = FakeWS()
    asyncio.run(session.tool(ws, call))
    (msg,) = ws.sent
    (resp,) = msg["toolResponse"]["functionResponses"]
    assert resp["id"] == call["id"] and resp["name"] == call["name"]
    return resp["response"]


def test_tools_pick_models_change_the_default_and_end(monkeypatch, tmp_path):
    A = load(monkeypatch, tmp_path, ASSIST_MODELS="claude=a/claude gpt=o/gpt", ASSIST_DEFAULT_MODEL="claude")
    asked = []
    monkeypatch.setattr(A, "ask", lambda model, task, history: asked.append((model, task, history)) or f"{model} says 391")
    s = A.Session("hi")
    s.dialog.append(("person", "what is 17 times 23"))
    r = run_tool(A, s, {"id": "1", "name": "ask_model", "args": {"task": "17 x 23"}})
    assert r == {"result": "claude says 391", "model": "claude", "scheduling": "WHEN_IDLE"}
    assert asked[0][0] == "claude" and "person: what is 17 times 23" in asked[0][2]
    r = run_tool(A, s, {"id": "2", "name": "ask_model", "args": {"task": "17 x 23", "model": "GPT "}})
    assert r["result"] == "gpt says 391"
    r = run_tool(A, s, {"id": "3", "name": "ask_model", "args": {"task": "x", "model": "hal"}})
    assert "No model called hal" in r["error"] and "claude, gpt" in r["error"]
    r = run_tool(A, s, {"id": "4", "name": "set_model", "args": {"model": "gpt"}})
    assert "now gpt" in r["result"] and A.default_model() == "gpt"
    assert json.load(open(tmp_path / "state.json")) == {"model": "gpt"}
    s.turn = 3
    r = run_tool(A, s, {"id": "5", "name": "end_conversation", "args": {}})
    assert r["scheduling"] == "SILENT" and s.ending and s.last_turn == 3
    assert not s.pending


def test_backend_failure_is_reported_to_the_voice(monkeypatch, tmp_path):
    A = load(monkeypatch, tmp_path, ASSIST_MODELS="claude=a/claude")
    def boom(*a):
        raise TimeoutError("timed out")
    monkeypatch.setattr(A, "ask", boom)
    r = run_tool(A, A.Session(""), {"id": "1", "name": "ask_model", "args": {"task": "x"}})
    assert "claude could not answer" in r["error"]


def test_local_model_goes_to_the_llama_server_without_thinking(monkeypatch, tmp_path):
    import http.server
    seen = {}

    class H(http.server.BaseHTTPRequestHandler):
        def log_message(self, *a):
            pass

        def do_POST(self):
            seen["path"] = self.path
            seen["auth"] = self.headers.get("Authorization")
            seen["body"] = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            out = json.dumps({"choices": [{"message": {"content": " Three hundred ninety-one. "}}]}).encode()
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(out)))
            self.end_headers()
            self.wfile.write(out)

    srv = http.server.HTTPServer(("127.0.0.1", 0), H)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    try:
        A = load(monkeypatch, tmp_path, ASSIST_MODELS="qwen=local:qwen3.8-27b",
                 ASSIST_LOCAL_URL=f"http://127.0.0.1:{srv.server_port}/v1", OPENROUTER_API_KEY="secret")
        assert A.ask("qwen", "17 x 23", "") == "Three hundred ninety-one."
    finally:
        srv.shutdown()
    assert seen["path"] == "/v1/chat/completions" and seen["auth"] is None      # no OpenRouter key sent
    assert seen["body"]["model"] == "qwen3.8-27b"
    assert seen["body"]["chat_template_kwargs"] == {"enable_thinking": False}
    assert "17 x 23" in seen["body"]["messages"][1]["content"]


# ---- one whole session --------------------------------------------------------------------
def fake_aplay(tmp_path):
    """An aplay that consumes its input at real time and appends it to played.raw."""
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()
    path = bin_dir / "aplay"
    path.write_text(f"""#!{sys.executable}
import sys, time
rate = int(sys.argv[sys.argv.index("-r") + 1])
out = open({str(tmp_path / "played.raw")!r}, "ab")
t0, n = time.monotonic(), 0
while True:
    b = sys.stdin.buffer.read(rate // 50 * 2)
    if not b:
        break
    out.write(b); out.flush(); n += len(b)
    time.sleep(max(0, t0 + n / (2 * rate) - time.monotonic()))
""")
    path.chmod(path.stat().st_mode | stat.S_IEXEC)
    return bin_dir


def test_whole_session_against_a_stand_in_gemini(monkeypatch, tmp_path):
    websockets = pytest.importorskip("websockets")
    from websockets.asyncio.server import serve

    tap = socket.socket()
    tap.bind(("127.0.0.1", 0))
    tap.listen(1)
    mic_sent = []

    def feed_tap():
        conn, _ = tap.accept()
        try:
            while True:
                conn.sendall(np.full(480, 1000, "<i2").tobytes())       # 30 ms of "speech"
                time.sleep(0.03)
        except OSError:
            pass

    threading.Thread(target=feed_tap, daemon=True).start()
    log = {"setup": None, "text": None, "tool": None, "audio_while_speaking": 0, "audio": 0}
    speaking = [False]

    async def gemini(ws):
        log["setup"] = json.loads(await ws.recv())["setup"]
        await ws.send(json.dumps({"setupComplete": {}}))
        log["clock"] = json.loads(await ws.recv())["clientContent"]
        log["text"] = json.loads(await ws.recv())["realtimeInput"]["text"]
        reply = base64.b64encode(np.full(24000 // 2, 3000, "<i2").tobytes()).decode()   # 0.5 s
        speaking[0] = True
        await ws.send(json.dumps({"serverContent": {"modelTurn": {"parts": [{"inlineData": {"data": reply}}]},
                                                    "outputTranscription": {"text": "Let me check."}}}))
        await ws.send(json.dumps({"toolCall": {"functionCalls": [
            {"id": "c1", "name": "ask_model", "args": {"task": "17 x 23", "model": "gpt"}}]}}))
        await ws.send(json.dumps({"serverContent": {"turnComplete": True}}))
        async for message in ws:
            m = json.loads(message)
            if "toolResponse" in m:
                response = m["toolResponse"]["functionResponses"][0]
                if response["id"] != "c1":
                    continue                     # the answer to end_conversation
                log["tool"] = response
                await ws.send(json.dumps({"toolCall": {"functionCalls": [
                    {"id": "c2", "name": "end_conversation", "args": {}}]}}))
                await ws.send(json.dumps({"serverContent": {"modelTurn": {"parts": [{"inlineData": {"data": reply}}]},
                                                            "turnComplete": True}}))
                await ws.send(json.dumps({"serverContent": {"modelTurn": {"parts": [{"inlineData": {"data": reply}}]},
                                                            "turnComplete": True}}))   # after goodbye: not played
            elif "realtimeInput" in m:
                pcm = np.frombuffer(base64.b64decode(m["realtimeInput"]["audio"]["data"]), "<i2")
                log["audio"] += 1
                mic_sent.append(int(np.abs(pcm).max()))

    async def main(A):
        async with serve(gemini, "127.0.0.1", 0) as server:
            port = server.sockets[0].getsockname()[1]
            A.GEMINI_URL = f"ws://127.0.0.1:{port}/"
            await asyncio.wait_for(A.converse("ask gpt what 17 times 23 is"), 30)

    monkeypatch.setenv("PATH", f"{fake_aplay(tmp_path)}{os.pathsep}{os.environ['PATH']}")
    A = load(monkeypatch, tmp_path, ASSIST_TAP=f"127.0.0.1:{tap.getsockname()[1]}", ASSIST_IDLE="3",
             ASSIST_MODELS="claude=a/claude gpt=o/gpt", ASSIST_SEARCH="0", ASSIST_GAIN="1")
    monkeypatch.setattr(A, "ask", lambda model, task, history: f"{model}: three hundred ninety-one")
    asyncio.run(main(A))
    tap.close()

    s = log["setup"]
    assert s["model"] == "models/gemini-4-live"
    assert [f["name"] for f in s["tools"][0]["functionDeclarations"]] == [
        "ask_model", "set_model", "frank", "home", "end_conversation", "not_for_me"]
    assert all(f["behavior"] == "NON_BLOCKING" for f in s["tools"][0]["functionDeclarations"])
    assert "gpt" in s["systemInstruction"]["parts"][0]["text"]
    assert log["clock"]["turnComplete"] is False         # context only: no reply to it
    assert log["clock"]["turns"][0]["parts"][0]["text"].startswith("(It is now ")
    assert log["text"] == "ask gpt what 17 times 23 is"
    assert log["tool"]["response"] == {"result": "gpt: three hundred ninety-one", "model": "gpt",
                                       "scheduling": "WHEN_IDLE"}
    played = np.frombuffer((tmp_path / "played.raw").read_bytes(), "<i2")
    loud = (np.abs(played) > 1000).sum() / 16000
    assert 0.9 < loud < 1.1                    # two half-second replies at 16 kHz; the third was dropped
    assert log["audio"] > 20
    assert 0 in mic_sent and 1000 in mic_sent  # silence while it spoke, the microphone otherwise


class FakeTap:
    """rsp-stt's tap: 30 ms blocks of a constant level, which the test can change."""

    def __init__(self, level=0):
        self.level = level
        self.srv = socket.socket()
        self.srv.bind(("127.0.0.1", 0))
        self.srv.listen(4)
        self.addr = "127.0.0.1:%d" % self.srv.getsockname()[1]
        threading.Thread(target=self.serve, daemon=True).start()

    def serve(self):
        while True:
            try:
                conn, _ = self.srv.accept()
            except OSError:
                return
            threading.Thread(target=self.feed, args=(conn,), daemon=True).start()

    def feed(self, conn):
        t0, n = time.monotonic(), 0
        try:
            while True:
                conn.sendall(np.full(480, self.level, "<i2").tobytes())
                n += 1
                time.sleep(max(0, t0 + n * 0.03 - time.monotonic()))
        except OSError:
            pass


class FakeEvents:
    """rsp-stt's /events: the test pushes (event, data). Each connection gets every event pushed
    so far, then the new ones, until close()."""

    def __init__(self):
        import http.server
        self.q = []
        self.cond = threading.Condition()
        self.closed = False
        outer = self

        class H(http.server.BaseHTTPRequestHandler):
            def log_message(self, *a):
                pass

            def do_GET(self):
                self.send_response(200)
                self.send_header("Content-Type", "text/event-stream")
                self.end_headers()
                sent = 0
                while not outer.closed:
                    with outer.cond:
                        outer.cond.wait_for(lambda: len(outer.q) > sent, 1)
                        new = outer.q[sent:]
                    for kind, d in new:
                        self.wfile.write(("event: %s\ndata: %s\n\n" % (kind, json.dumps(d))).encode())
                    self.wfile.flush()
                    sent += len(new)

        self.srv = http.server.ThreadingHTTPServer(("127.0.0.1", 0), H)
        self.srv.daemon_threads = True
        threading.Thread(target=self.srv.serve_forever, daemon=True).start()
        self.url = "http://127.0.0.1:%d/events" % self.srv.server_port

    def push(self, kind, d):
        with self.cond:
            self.q.append((kind, d))
            self.cond.notify_all()

    def close(self):
        """End every stream and stop listening."""
        with self.cond:
            self.closed = True
            self.cond.notify_all()
        self.srv.shutdown()
        self.srv.server_close()


def audio_of(m):
    return np.frombuffer(base64.b64decode(m["realtimeInput"]["audio"]["data"]), "<i2")


def test_early_transcript_wakes_on_the_ready_session_and_it_hears_what_followed(monkeypatch, tmp_path):
    """The wake path: rsp-stt's early transcript starts the conversation on the session opened
    beforehand; the whole sentence goes in the wake note; the microphone sends silence until the
    model's first sound, then goes from where the wake utterance ended, including what was said
    before the session started; the final transcript of the same words wakes nothing."""
    pytest.importorskip("websockets")
    from websockets.asyncio.server import serve

    tap, sse = FakeTap(500), FakeEvents()
    conns = []                                  # per connection: when set up, what came after
    mark = {}
    listener = {}                               # serve()'s thread reading the events, and how it ended

    async def gemini(ws):
        c = {"opened": time.time(), "texts": [], "audio": [], "sound_at": None}
        conns.append(c)
        json.loads(await ws.recv())
        await ws.send(json.dumps({"setupComplete": {}}))
        async for message in ws:
            m = json.loads(message)
            if "realtimeInput" in m and "text" in m["realtimeInput"]:
                c["texts"].append((time.time(), m["realtimeInput"]["text"]))
                reply = base64.b64encode(np.full(24000 // 4, 3000, "<i2").tobytes()).decode()
                c["sound_at"] = c["sound_at"] or time.time()
                await ws.send(json.dumps({"serverContent": {"modelTurn": {"parts": [{"inlineData": {"data": reply}}]}}}))
                await ws.send(json.dumps({"toolCall": {"functionCalls": [{"id": "e", "name": "end_conversation"}]}}))
                await ws.send(json.dumps({"serverContent": {"turnComplete": True}}))
            elif "realtimeInput" in m:
                a = audio_of(m)
                c["audio"].append((time.time(), len(a), int(a.max())))

    async def main(A):
        async with serve(gemini, "127.0.0.1", 0) as server:
            A.GEMINI_URL = "ws://127.0.0.1:%d/" % server.sockets[0].getsockname()[1]
            task = asyncio.create_task(A.serve())
            for _ in range(100):                     # the ready session
                await asyncio.sleep(0.05)
                if conns:
                    break
            await asyncio.sleep(1.0)                 # and some microphone in memory
            sse.push("utterance", {"text": "I left it on the counter", "end_at": time.time()})
            tap.level = 2000                         # what the person says after the wake words
            end_at = mark["end_at"] = time.time()
            await asyncio.sleep(0.6)                 # the early transcript takes its time
            sse.push("utterance_early", {"text": "Computer, what's the time", "end_at": end_at})
            await asyncio.sleep(0.3)
            sse.push("utterance", {"text": "Computer, what's the time in Tokyo?", "end_at": end_at})
            for _ in range(200):
                await asyncio.sleep(0.05)
                if len(conns) >= 2:
                    break
            await asyncio.sleep(0.5)
            sse.push("utterance", {"text": "Computer, what's the time in Tokyo?", "end_at": end_at})  # late copy
            await asyncio.sleep(1.0)
            task.cancel()

    monkeypatch.setenv("PATH", f"{fake_aplay(tmp_path)}{os.pathsep}{os.environ['PATH']}")
    A = load(monkeypatch, tmp_path, ASSIST_TAP=tap.addr, ASSIST_EVENTS=sse.url, ASSIST_WARM_S="60",
             ASSIST_IDLE="3", ASSIST_SEARCH="0")
    listen = A.listen

    def watched_listen(*args):
        listener["thread"] = threading.current_thread()
        try:
            listen(*args)
        except BaseException as e:
            listener["error"] = repr(e)
            raise

    monkeypatch.setattr(A, "listen", watched_listen)
    try:
        asyncio.run(main(A))
        # serve() has ended and its loop is closed; rsp-stt goes on talking. The listener must
        # stop without handing this to the closed loop (RESPEAKER-50: it raised there, in
        # whichever test ran a minute later, after the stream timed out and the stand-in
        # replayed every event to the new connection).
        sse.push("utterance", {"text": "Computer, are you there?", "end_at": time.time()})
        listener["thread"].join(5)
        assert "error" not in listener, listener["error"]
        assert not listener["thread"].is_alive(), "the listener outlived serve()"
    finally:
        sse.close()
        tap.srv.close()

    texts = [t for c in conns for t in c["texts"]]
    assert [t for _, t in texts] == [A.wake_note("Computer, what's the time")]   # one wake, from the early transcript
    first = conns[0]
    assert first["texts"], "the session opened before the wake was not the one used"
    assert first["opened"] < mark["end_at"]
    assert len(conns) == 2                                         # a new ready session afterwards
    audio = first["audio"]
    assert audio and all(peak != 500 for _, _, peak in audio)      # nothing from before the wake words ended
    assert all(peak == 0 for t, _, peak in audio if t < first["sound_at"])   # silence until it answered
    t0 = min(t for t, _, peak in audio if peak == 2000)
    replayed = sum(n for t, n, peak in audio if t - t0 < 0.1 and peak == 2000) / 16000
    assert replayed >= 0.4                                         # what was said while it started


def test_the_event_reader_stops_when_told(monkeypatch, tmp_path):
    """While rsp-stt is unreachable the reader waits to reconnect; told to stop, it returns
    at once instead of retrying for ever."""
    port = socket.socket()
    port.bind(("127.0.0.1", 0))
    url = "http://127.0.0.1:%d/events" % port.getsockname()[1]
    port.close()                                # nothing listens there
    A = load(monkeypatch, tmp_path)
    stop, got = threading.Event(), []
    reader = threading.Thread(target=lambda: got.extend(A.events(url, "", stop)), daemon=True)
    reader.start()
    time.sleep(0.5)                             # refused; waiting 3 s to try again
    stop.set()
    reader.join(1)
    assert not reader.is_alive() and got == []


def test_the_listener_hands_nothing_to_the_loop_once_stopped(monkeypatch, tmp_path):
    """serve() ends by setting `stop` while it holds `gate`, and its loop closes after that: an
    event the listener is handing over then finishes first, and none follows. The stand-in loop
    is slow just after the listener has looked at `stop`, so the order is the same on every run."""
    A = load(monkeypatch, tmp_path)
    on_its_way, late = threading.Event(), []

    class Loop:
        closed = False

        def call_soon_threadsafe(self, f, *args):
            on_its_way.set()
            time.sleep(0.3)
            if self.closed:
                late.append(args[0])

    def events(url, token, stop):              # rsp-stt goes on talking
        yield from (("utterance", {}), ("utterance_early", {}), ("speech_start", {}))

    monkeypatch.setattr(A, "events", events)
    loop, stop, gate = Loop(), threading.Event(), threading.Lock()
    listener = threading.Thread(target=A.listen, args=(loop, None, stop, gate), daemon=True)
    listener.start()
    assert on_its_way.wait(5)
    with gate:                                  # what serve() does as it ends...
        stop.set()
    loop.closed = True                          # ...before its loop closes
    listener.join(2)
    assert late == [] and not listener.is_alive()


def test_no_sound_goes_to_a_session_loop_after_the_microphone_is_closed(monkeypatch, tmp_path):
    """A session closes the microphone and then its event loop may close: once close() has
    returned, the tap thread must not hand that loop another block (a real loop raises there,
    and the tap thread would die). The stand-in loop is slow just where the old code let go of
    the lock, so the order is the same on every run."""
    tap = FakeTap(500)
    A = load(monkeypatch, tmp_path, ASSIST_TAP=tap.addr)
    on_its_way, late = threading.Event(), []

    class Loop:
        closed = False

        def call_soon_threadsafe(self, f, *args):
            on_its_way.set()
            time.sleep(0.3)
            if self.closed:
                late.append(len(args[0]))

    loop = Loop()
    mic = A.Mic(tap.addr)
    try:
        mic.open(loop, time.time())
        assert on_its_way.wait(5), "no sound from the tap"
        mic.close()                             # the session ends...
        loop.closed = True                      # ...and its loop closes
        time.sleep(0.6)
        assert late == []
    finally:
        tap.srv.close()


def test_a_person_talking_over_the_board_is_heard_and_stops_the_reply(monkeypatch, tmp_path):
    pytest.importorskip("websockets")
    from websockets.asyncio.server import serve

    tap = FakeTap(700)
    current = [None]
    got = {"during": [], "stopped_at": None}

    async def gemini(ws):
        json.loads(await ws.recv())
        await ws.send(json.dumps({"setupComplete": {}}))
        talking = False
        async for message in ws:
            m = json.loads(message)
            if "realtimeInput" in m and "text" in m["realtimeInput"]:
                reply = base64.b64encode(np.full(24000 * 3, 3000, "<i2").tobytes()).decode()   # 3 s
                await ws.send(json.dumps({"serverContent": {"modelTurn": {"parts": [{"inlineData": {"data": reply}}]},
                                                            "turnComplete": True}}))
                await asyncio.sleep(0.6)
                current[0].on_event("speech_start", {})                # rsp-stt: a person besides the board
                talking = True
            elif "realtimeInput" in m and talking:
                a = audio_of(m)
                got["during"].append((len(a), int(a.max()), time.time()))
                if sum(n for n, p, _ in got["during"] if p == 700) >= 16000 and got["stopped_at"] is None:
                    got["stopped_at"] = time.time()
                    await ws.send(json.dumps({"voiceActivity": {"type": "ACTIVITY_START"}}))
                    await ws.send(json.dumps({"toolCall": {"functionCalls": [{"id": "e", "name": "end_conversation"}]}}))

    async def main(A):
        async with serve(gemini, "127.0.0.1", 0) as server:
            A.GEMINI_URL = "ws://127.0.0.1:%d/" % server.sockets[0].getsockname()[1]
            mic = A.Mic(tap.addr)
            await asyncio.sleep(1.0)
            await asyncio.wait_for(A.converse("tell me a story", mic=mic, current=current), 20)

    monkeypatch.setenv("PATH", f"{fake_aplay(tmp_path)}{os.pathsep}{os.environ['PATH']}")
    A = load(monkeypatch, tmp_path, ASSIST_TAP=tap.addr, ASSIST_WARM_S="0", ASSIST_IDLE="3",
             ASSIST_SEARCH="0", ASSIST_GAIN="1")
    asyncio.run(main(A))
    tap.srv.close()

    assert got["stopped_at"], "the person's voice did not reach Gemini while the board spoke"
    t0 = next(t for _, peak, t in got["during"] if peak == 700)
    at_once = sum(n for n, peak, t in got["during"] if peak == 700 and t - t0 < 0.1)
    assert at_once >= 0.6 * 16000                                  # from before rsp-stt heard them
    played = np.frombuffer((tmp_path / "played.raw").read_bytes(), "<i2")
    assert (np.abs(played) > 1000).sum() / 16000 < 2.0            # the 3 s reply was cut short


def test_without_barge_the_board_does_not_listen_while_it_speaks(monkeypatch, tmp_path):
    """ASSIST_BARGE=0: someone talks while the board speaks (the tap goes from the room's 700 to
    900, and rsp-stt reports speech_start); nothing of it reaches Gemini, which gets silence. The
    stand-in reads the microphone as it comes; blocks the board sent before the reply began can
    still reach it late on a loaded host, and they carry the room's level, not the person's
    (RESPEAKER-79: the test failed once so, and read only blocks queued before speech_start)."""
    pytest.importorskip("websockets")
    from websockets.asyncio.server import serve

    tap = FakeTap(700)
    current = [None]
    during = []

    async def answer(ws):
        reply = base64.b64encode(np.full(24000, 3000, "<i2").tobytes()).decode()    # 1 s
        await ws.send(json.dumps({"serverContent": {"modelTurn": {"parts": [{"inlineData": {"data": reply}}]},
                                                    "turnComplete": True}}))
        await ws.send(json.dumps({"toolCall": {"functionCalls": [{"id": "e", "name": "end_conversation"}]}}))
        await asyncio.sleep(0.3)
        tap.level = 900                                   # someone talks over the board
        current[0].on_event("speech_start", {})
        await asyncio.sleep(0.3)
        during.append(True)

    async def gemini(ws):
        json.loads(await ws.recv())
        await ws.send(json.dumps({"setupComplete": {}}))
        answering = []
        async for message in ws:                          # read as it comes, also while answering
            m = json.loads(message)
            if "realtimeInput" in m and "text" in m["realtimeInput"]:
                answering.append(asyncio.create_task(answer(ws)))
            elif "realtimeInput" in m and during and len(during) < 10:
                during.append(int(audio_of(m).max()))

    async def main(A):
        async with serve(gemini, "127.0.0.1", 0) as server:
            A.GEMINI_URL = "ws://127.0.0.1:%d/" % server.sockets[0].getsockname()[1]
            await asyncio.wait_for(A.converse("hi", mic=A.Mic(tap.addr), current=current), 20)

    monkeypatch.setenv("PATH", f"{fake_aplay(tmp_path)}{os.pathsep}{os.environ['PATH']}")
    A = load(monkeypatch, tmp_path, ASSIST_TAP=tap.addr, ASSIST_WARM_S="0", ASSIST_IDLE="3",
             ASSIST_SEARCH="0", ASSIST_BARGE="0")
    asyncio.run(main(A))
    tap.srv.close()
    assert during[1:].count(0) >= 3 and 900 not in during


def test_a_ready_session_that_google_closed_is_replaced(monkeypatch, tmp_path):
    pytest.importorskip("websockets")
    from websockets.asyncio.server import serve
    opened = []

    async def gemini(ws):
        opened.append(time.time())
        json.loads(await ws.recv())
        await ws.send(json.dumps({"setupComplete": {}}))
        if len(opened) == 1:
            await ws.close(1008, "Session closed due to client inactivity.")
            return
        async for _ in ws:
            pass

    async def main(A):
        async with serve(gemini, "127.0.0.1", 0) as server:
            A.GEMINI_URL = "ws://127.0.0.1:%d/" % server.sockets[0].getsockname()[1]
            warm = A.Warm()
            keep = asyncio.create_task(warm.keep())
            await asyncio.sleep(2.5)
            ws, how = await warm.take()
            assert how == "ready" and A.is_open(ws)
            keep.cancel()
            await ws.close()

    A = load(monkeypatch, tmp_path, ASSIST_WARM_S="60")
    asyncio.run(main(A))
    assert len(opened) == 2


# ---- Frank slow or left behind (RESPEAKER-59) ------------------------------------------------
WAKE = "ask frank when the dentist is"
REQUEST = {"mode": "ask", "text": "when is the dentist"}


class StandInHub:
    """rsp-hub as the board sees it: Frank is reachable, and each frank request is answered
    after `delay` seconds (None: never)."""
    ANSWER = "The dentist is on Tuesday."

    def __init__(self, delay):
        self.delay, self.requests, self.replied, self.tasks = delay, [], [], []

    async def handler(self, ws):
        json.loads(await ws.recv())                                  # hello
        await ws.send(json.dumps({"type": "prefetch", "text": "", "frank": True}))
        async for raw in ws:
            m = json.loads(raw)
            if m.get("type") == "frank":
                self.requests.append((time.time(), m))
                if self.delay is not None:
                    self.tasks.append(asyncio.create_task(self.reply(ws, m["id"])))

    async def reply(self, ws, rid):
        await asyncio.sleep(self.delay)
        await ws.send(json.dumps({"type": "frank_reply", "id": rid, "text": self.ANSWER}))
        self.replied.append(time.time())


async def speak(ws, seconds):
    """The voice says something that lasts `seconds`."""
    data = base64.b64encode(np.full(int(24000 * seconds), 3000, "<i2").tobytes()).decode()
    await ws.send(json.dumps({"serverContent": {"modelTurn": {"parts": [{"inlineData": {"data": data}}]}}}))


async def call(ws, cid, name, args=None):
    await ws.send(json.dumps({"toolCall": {"functionCalls": [{"id": cid, "name": name, "args": args or {}}]}}))


async def complete(ws):
    await ws.send(json.dumps({"serverContent": {"turnComplete": True}}))


def converse_with_frank(monkeypatch, tmp_path, on_text, on_response, hub_delay, after=None, prepare=None,
                        stop_after=None, **env):
    """One conversation against a stand-in Gemini, which runs on_text(ws, n, text) for the n-th text
    it receives and on_response(ws, response) for each tool response, and a stand-in hub whose
    Frank answers after hub_delay seconds. prepare(A) runs once the module is loaded;
    after(link, hub) once the conversation is over, before the hub link closes. stop_after:
    cancel the conversation from outside after that many seconds, as serve() stopping does. Returns the module, the hub and what the stand-in Gemini saw:
    texts, tool responses and microphone blocks with the clock time they arrived, and when the
    session closed."""
    pytest.importorskip("websockets")
    import websockets
    from websockets.asyncio.server import serve

    tap, hub = FakeTap(0), StandInHub(hub_delay)
    seen = {"texts": [], "responses": [], "mic": [], "setup": None, "closed_at": None}
    reactions = []

    async def gemini(ws):
        seen["setup"] = json.loads(await ws.recv())["setup"]
        await ws.send(json.dumps({"setupComplete": {}}))
        try:
            async for message in ws:
                m, now = json.loads(message), time.time()
                given = m.get("realtimeInput", {})
                if "text" in given:
                    seen["texts"].append((now, given["text"]))
                    reactions.append(asyncio.create_task(on_text(ws, len(seen["texts"]) - 1, given["text"])))
                elif "audio" in given:
                    seen["mic"].append(now)
                elif "toolResponse" in m:
                    (r,) = m["toolResponse"]["functionResponses"]
                    seen["responses"].append((now, r))
                    reactions.append(asyncio.create_task(on_response(ws, r)))
        except websockets.ConnectionClosed:
            pass
        finally:
            seen["closed_at"] = time.time()

    async def main(A):
        async with serve(hub.handler, "127.0.0.1", 0) as hs, serve(gemini, "127.0.0.1", 0) as gs:
            A.GEMINI_URL = "ws://127.0.0.1:%d/" % gs.sockets[0].getsockname()[1]
            link = A.HubLink("ws://127.0.0.1:%d" % hs.sockets[0].getsockname()[1], "t")
            task = asyncio.create_task(link.run())
            for _ in range(100):
                await asyncio.sleep(0.05)
                if link.frank:
                    break
            mic = A.Mic(tap.addr)
            conversation = asyncio.create_task(A.converse(WAKE, mic=mic, hub=link))
            if stop_after is None:
                await asyncio.wait_for(conversation, 20)
            else:
                await asyncio.sleep(stop_after)
                conversation.cancel()
                with pytest.raises(asyncio.CancelledError):
                    await conversation
            seen["mic_open"] = mic.sub is not None
            seen["session_tasks"] = [name for name in (getattr(t.get_coro(), "__qualname__", "")
                                                       for t in asyncio.all_tasks() if not t.done())
                                     if name.startswith("Session.")]
            if after is not None:
                await after(link, hub)
            seen["waiting"] = dict(link.waiting)
            task.cancel()
            for t in reactions + hub.tasks:
                t.cancel()
            await asyncio.gather(task, *reactions, *hub.tasks, return_exceptions=True)

    monkeypatch.setenv("PATH", f"{fake_aplay(tmp_path)}{os.pathsep}{os.environ['PATH']}")
    A = load(monkeypatch, tmp_path, ASSIST_TAP=tap.addr, ASSIST_WARM_S="0", ASSIST_SEARCH="0", **env)
    if prepare is not None:
        prepare(A)
    try:
        asyncio.run(main(A))
    finally:
        tap.srv.close()
    return A, hub, seen


def notes(A, seen):
    return [(t, text) for t, text in seen["texts"][1:] if text == A.SLOW_NOTE]


@pytest.mark.parametrize("slow", ["1.5", "0"])
def test_no_note_when_frank_answers_in_time_or_the_setting_is_0(monkeypatch, tmp_path, capsys, slow):
    """Answered before the slow time: no note. ASSIST_FRANK_SLOW_S=0: never one, though the
    answer takes 2.5 s with the board quiet."""
    async def on_text(ws, n, text):
        if n == 0:
            await speak(ws, 0.3)
            await call(ws, "f", "frank", REQUEST)
            await complete(ws)

    async def on_response(ws, r):
        if r["name"] != "frank":
            return
        await asyncio.sleep(2.0)                     # quiet, past the slow time, before goodbye
        await call(ws, "e", "end_conversation")
        await complete(ws)

    A, hub, seen = converse_with_frank(monkeypatch, tmp_path, on_text, on_response,
                                       hub_delay=0.5 if slow != "0" else 2.5,
                                       ASSIST_FRANK_SLOW_S=slow, ASSIST_IDLE="5")
    assert [text for _, text in seen["texts"]] == [WAKE]
    frank = [r for _, r in seen["responses"] if r["name"] == "frank"]
    assert len(frank) == 1 and frank[0]["response"]["result"] == StandInHub.ANSWER
    assert "told the person" not in capsys.readouterr().err


def test_a_slow_frank_is_noted_once_at_a_quiet_moment_and_still_answers(monkeypatch, tmp_path, capsys):
    """Still unanswered at the slow time (1 s) while the board speaks for 2 s: one note, sent once
    the board is quiet, not repeated in the quiet that follows, and the answer still arrives as
    the call's result afterwards."""
    spoke = {}

    async def on_text(ws, n, text):
        if n == 0:
            spoke["from"] = time.time()
            await speak(ws, 2.0)                         # "I'm checking with Frank ..."
            await call(ws, "f", "frank", REQUEST)
            await complete(ws)
        else:
            await speak(ws, 0.3)                         # "Frank needs a little longer."
            await complete(ws)

    async def on_response(ws, r):
        if r["name"] != "frank":
            return
        await speak(ws, 0.3)
        await call(ws, "e", "end_conversation")
        await complete(ws)

    A, hub, seen = converse_with_frank(monkeypatch, tmp_path, on_text, on_response, hub_delay=6.0,
                                       ASSIST_FRANK_SLOW_S="1", ASSIST_IDLE="5")
    found = notes(A, seen)
    assert len(found) == 1 and len(seen["texts"]) == 2, seen["texts"]
    noted_at, note = found[0]
    assert note.startswith("(Note from the speaker, not from the person:")
    assert not {"dentist", "when", "ask"} & set(re.findall(r"\w+", note.lower()))
    assert noted_at >= spoke["from"] + 2.0               # not while the board was speaking
    (asked_at, _), = hub.requests
    assert noted_at - asked_at < 4.0                     # ...but at the first quiet moment after
    (answered_at, r), = [(t, r) for t, r in seen["responses"] if r["name"] == "frank"]
    assert r["response"]["result"] == StandInHub.ANSWER
    assert answered_at > noted_at and answered_at - noted_at > 2.0   # quiet time passed with no second note
    assert capsys.readouterr().err.count("told the person") == 1


@pytest.mark.parametrize("name", ["frank", "ask_model"])
def test_goodbye_ends_the_wait(monkeypatch, tmp_path, capsys, name):
    """end_conversation while a frank or ask_model call is open: the session closes within 2 s as
    with nothing pending, the falling chime plays, the microphone is closed, and the late answer
    changes nothing."""
    late = threading.Event()
    bye = {}

    def slow_model(model, task, history):
        late.wait(4.0)
        return "a late answer"

    async def on_text(ws, n, text):
        if n == 0:
            await speak(ws, 0.3)
            await call(ws, "w", name, REQUEST if name == "frank" else {"task": "17 x 23"})
            await complete(ws)
            await asyncio.sleep(1.0)
            bye["at"] = time.time()
            await speak(ws, 0.1)                         # "Goodbye."
            await call(ws, "e", "end_conversation")
            await complete(ws)

    async def on_response(ws, r):
        pass

    async def after(link, hub):
        for _ in range(100):                             # Frank's late answer reaches the board
            await asyncio.sleep(0.05)
            if hub.replied:
                break
        await asyncio.sleep(0.3)

    try:
        A, hub, seen = converse_with_frank(monkeypatch, tmp_path, on_text, on_response, hub_delay=4.0,
                                           after=after, prepare=lambda A: monkeypatch.setattr(A, "ask", slow_model),
                                           ASSIST_FRANK_SLOW_S="30", ASSIST_IDLE="5", ASSIST_CHIME="1",
                                           ASSIST_MODELS="claude=a/claude")
    finally:
        late.set()
    err = capsys.readouterr().err
    assert seen["closed_at"] - bye["at"] < 2.0           # closed as with nothing pending
    chime = A.chime_pcm([(880, 0.12), (660, 0.25)])
    assert chime in (tmp_path / "played.raw").read_bytes()
    assert not seen["mic_open"] and max(seen["mic"]) <= seen["closed_at"]
    assert seen["session_tasks"] == []                   # nothing of the session runs on
    assert [r["name"] for _, r in seen["responses"]] == ["end_conversation"]   # no late result
    assert seen["waiting"] == {}
    assert "%s: cancelled, the conversation ended (" % name in err
    if name == "frank":
        assert hub.replied and hub.replied[0] > seen["closed_at"]   # the reply came, and was dropped
        assert "frank answered" not in err


@pytest.mark.parametrize("name", ["frank", "ask_model"])
@pytest.mark.parametrize("order", ["same message", "later message"])
def test_a_call_made_with_or_after_goodbye_does_not_hold_the_session(monkeypatch, tmp_path, capsys, order, name):
    """Gemini makes a frank or ask_model call in the same toolCall as end_conversation, or in one
    after it: the call is dropped before it starts, never reaches the hub or a model, and the
    session closes as with nothing pending (review of eea53a1: it stayed open for ever)."""
    args = REQUEST if name == "frank" else {"task": "17 x 23"}
    asked, bye = [], {}

    async def on_text(ws, n, text):
        if n == 0:
            await speak(ws, 0.1)                         # "Goodbye."
            bye["at"] = time.time()
            if order == "same message":
                await ws.send(json.dumps({"toolCall": {"functionCalls": [
                    {"id": "e", "name": "end_conversation", "args": {}}, {"id": "w", "name": name, "args": args}]}}))
            else:
                await call(ws, "e", "end_conversation")
                await asyncio.sleep(0.05)
                await call(ws, "w", name, args)
            await complete(ws)

    async def on_response(ws, r):
        pass

    A, hub, seen = converse_with_frank(monkeypatch, tmp_path, on_text, on_response, hub_delay=0.5,
                                       prepare=lambda A: monkeypatch.setattr(
                                           A, "ask", lambda *a: asked.append(a) or "391"),
                                       ASSIST_FRANK_SLOW_S="30", ASSIST_IDLE="5", ASSIST_MODELS="claude=a/claude")
    assert seen["closed_at"] - bye["at"] < 2.0
    assert hub.requests == [] and asked == []
    assert [r["name"] for _, r in seen["responses"]] == ["end_conversation"]
    assert seen["session_tasks"] == []
    assert "%s: cancelled, the conversation ended (" % name in capsys.readouterr().err


def test_a_call_gemini_cancels_after_the_idle_time_leaves_a_whole_idle_window(monkeypatch, tmp_path):
    """A frank call ran past ASSIST_IDLE with nobody speaking, then Gemini cancels it: right
    after the cancellation, watch() must not find the conversation idle, or it closes it at
    once (review of eea53a1). Checked at the moment watch() could next look, before the
    cancelled task runs again."""
    A = load(monkeypatch, tmp_path, ASSIST_IDLE="1")
    box = {}

    class Hub:
        async def ask_frank(self, mode, text):
            await asyncio.Event().wait()                 # Frank never answers

        def send(self, m):
            pass

    class Gemini(FakeWS):
        async def __aiter__(self):
            s = box["session"]
            yield json.dumps({"toolCall": {"functionCalls": [{"id": "f", "name": "frank", "args": REQUEST}]}})
            await asyncio.sleep(1.3)                     # past the idle time, nothing heard
            yield json.dumps({"toolCallCancellation": {"ids": ["f"]}})
            box["idle"] = not s.pending and time.monotonic() - s.active > A.IDLE

    async def main():
        s = box["session"] = A.Session("hi", hub=Hub())
        s.ws, s.closed_error = Gemini(), ConnectionError
        await s.receive(s.ws)
        await asyncio.sleep(0.05)

    asyncio.run(main())
    assert box["idle"] is False


def test_no_note_once_frank_has_answered(monkeypatch, tmp_path):
    """Frank's answer is in and its result is on its way to Gemini, slowly: the note that Frank
    is slow must not go out now (review of eea53a1)."""
    A = load(monkeypatch, tmp_path, ASSIST_FRANK_SLOW_S="0.1", ASSIST_NUDGE_GAP_MS="0")

    class Hub:
        async def ask_frank(self, mode, text):
            return StandInHub.ANSWER

        def send(self, m):
            pass

    class Gemini(FakeWS):
        async def send(self, text):
            m = json.loads(text)
            if "toolResponse" in m:
                self.sending.set()
                await self.release.wait()
            self.sent.append(m)

    async def main():
        s = A.Session("hi", hub=Hub())
        s.player = type("Quiet", (), {"playing": lambda self: False})()
        s.ws, s.closed_error = Gemini(), ConnectionError
        s.ws.sending, s.ws.release = asyncio.Event(), asyncio.Event()
        s.waits["f"] = {"name": "frank", "since": time.monotonic() - 1.0, "noted": False}
        s.pending["f"] = task = asyncio.create_task(s.tool(s.ws, {"id": "f", "name": "frank", "args": REQUEST}))
        await s.ws.sending.wait()                        # the answer is in; its result is being sent
        await s.note_slow()
        s.ws.release.set()
        await task
        return s.ws.sent

    sent = asyncio.run(main())
    assert [m for m in sent if "realtimeInput" in m] == []
    assert [m["toolResponse"]["functionResponses"][0]["response"]["result"] for m in sent] == [StandInHub.ANSWER]


def test_a_conversation_stopped_from_outside_leaves_no_task(monkeypatch, tmp_path):
    """serve() stopping (SIGTERM) cancels the conversation while a frank call is open: the
    session's tasks, the call's included, are cancelled and finished with it (review nit on
    eea53a1: talk() cancelled them only when the session ended by itself)."""
    async def on_text(ws, n, text):
        if n == 0:
            await speak(ws, 0.1)
            await call(ws, "f", "frank", REQUEST)
            await complete(ws)

    async def on_response(ws, r):
        pass

    A, hub, seen = converse_with_frank(monkeypatch, tmp_path, on_text, on_response, hub_delay=None,
                                       stop_after=1.0, ASSIST_FRANK_SLOW_S="0", ASSIST_IDLE="5")
    assert len(hub.requests) == 1                        # the call was open
    assert seen["session_tasks"] == []
    assert not seen["mic_open"]


def test_a_call_gemini_cancels_is_forgotten_and_never_noted(monkeypatch, tmp_path):
    """Gemini cancels an open frank call: the board stops waiting for it and never sends the
    note for it, though the slow time passes with the board quiet."""
    A = load(monkeypatch, tmp_path, ASSIST_FRANK_SLOW_S="0.2", ASSIST_NUDGE_GAP_MS="0")

    class Hub:
        async def ask_frank(self, mode, text):
            await asyncio.Event().wait()                 # Frank never answers

        def send(self, m):
            pass

    class Gemini(FakeWS):
        async def __aiter__(self):
            yield json.dumps({"toolCall": {"functionCalls": [{"id": "f", "name": "frank", "args": REQUEST}]}})
            await asyncio.sleep(0.05)
            yield json.dumps({"toolCallCancellation": {"ids": ["f"]}})

    async def main():
        s = A.Session("hi", hub=Hub())
        s.player = type("Quiet", (), {"playing": lambda self: False})()
        s.ws, s.closed_error = Gemini(), ConnectionError
        await s.receive(s.ws)
        await asyncio.sleep(0.3)                         # past the slow time
        await s.note_slow()
        return s

    s = asyncio.run(main())
    assert s.waits == {} and s.pending == {}
    assert s.ws.sent == []                               # no note, no result


def test_an_open_frank_call_keeps_the_conversation_past_the_idle_time(monkeypatch, tmp_path):
    """No goodbye: an open call keeps the conversation open past ASSIST_IDLE (1 s), as before,
    and the answer arrives 3 s later."""
    async def on_text(ws, n, text):
        if n == 0:
            await speak(ws, 0.3)
            await call(ws, "f", "frank", REQUEST)
            await complete(ws)

    async def on_response(ws, r):
        if r["name"] != "frank":
            return
        await speak(ws, 0.3)
        await call(ws, "e", "end_conversation")
        await complete(ws)

    A, hub, seen = converse_with_frank(monkeypatch, tmp_path, on_text, on_response, hub_delay=3.0,
                                       ASSIST_FRANK_SLOW_S="0", ASSIST_IDLE="1")
    (asked_at, _), = hub.requests
    (answered_at, r), = [(t, r) for t, r in seen["responses"] if r["name"] == "frank"]
    assert r["response"]["result"] == StandInHub.ANSWER and answered_at - asked_at >= 2.9
    assert seen["closed_at"] > answered_at


def test_the_instruction_does_not_promise_half_a_minute(monkeypatch, tmp_path):
    A = load(monkeypatch, tmp_path)
    text = " ".join(A.instructions().split())
    assert "half a minute" not in text
    assert "checking with Frank, which usually takes some seconds and sometimes about a minute" in text


def test_a_cancelled_call_that_unwinds_late_leaves_a_new_call_with_its_id_alone(monkeypatch, tmp_path):
    """Gemini cancels an open frank call and reuses its id for a new one before the cancelled
    task has unwound: the old task's finally must not remove the new call (review of 0f2be28)."""
    A = load(monkeypatch, tmp_path, ASSIST_FRANK_SLOW_S="0")
    box = {}

    class Hub:
        async def ask_frank(self, mode, text):
            await asyncio.Event().wait()                 # Frank never answers

        def send(self, m):
            pass

    class Gemini(FakeWS):
        async def __aiter__(self):
            s = box["session"]
            yield json.dumps({"toolCall": {"functionCalls": [{"id": "f", "name": "frank", "args": REQUEST}]}})
            await asyncio.sleep(0.05)                    # the call waits for Frank
            box["old"] = s.pending["f"]
            yield json.dumps({"toolCallCancellation": {"ids": ["f"]}})
            yield json.dumps({"toolCall": {"functionCalls": [{"id": "f", "name": "frank", "args": REQUEST}]}})
            box["new"] = s.pending["f"]
            await asyncio.sleep(0.05)                    # the cancelled call unwinds now

    async def main():
        s = box["session"] = A.Session("hi", hub=Hub())
        s.ws, s.closed_error = Gemini(), ConnectionError
        await s.receive(s.ws)
        state = (box["old"].done(), s.pending.get("f") is box["new"], "f" in s.waits, box["new"].done())
        box["new"].cancel()
        return state

    assert asyncio.run(main()) == (True, True, True, False)


# ---- a conversation that Frank starts (RESPEAKER-56) ---------------------------------------
FRANK_SAYS = 'The library book "Dune" is due back on Friday (tomorrow). Shall I renew it for you?'
ANSWER = "Yes please, renew it."                         # what the stand-in Gemini hears the person say
SAID = "Frank has a message for you."                    # its transcript of what it says
QUIET, ROOM, PERSON = 0, 700, 2000                       # levels of the fake tap


async def until(cond, timeout=10.0):
    end = time.monotonic() + timeout
    while not cond():
        assert time.monotonic() < end, "timed out"
        await asyncio.sleep(0.02)


class StartingHub(StandInHub):
    """rsp-hub with starts: keeps the board's hello and every message after it with the clock time
    it arrived, sends starts when the test asks, and answers frank requests after `delay` s. With
    `home` it also reaches Home Assistant and answers each home request at once."""
    ANSWER = "I will renew it."

    def __init__(self, delay=0.5, home=False):
        super().__init__(delay)
        self.hello, self.ws, self.got, self.reach_home = None, None, [], home

    async def handler(self, ws):
        self.hello = json.loads(await ws.recv())
        await ws.send(json.dumps({"type": "prefetch", "text": "", "frank": True, "home": self.reach_home}))
        self.ws = ws
        async for raw in ws:
            m = json.loads(raw)
            self.got.append((time.time(), m))
            if m.get("type") == "frank":
                self.requests.append((time.time(), m))
                if self.delay is not None:
                    self.tasks.append(asyncio.create_task(self.reply(ws, m["id"])))
            elif m.get("type") == "home" and self.reach_home:
                await ws.send(json.dumps({"type": "home_reply", "id": m["id"], "text": "Done."}))

    async def reply(self, ws, rid):
        await asyncio.sleep(self.delay)
        await ws.send(json.dumps({"type": "frank_reply", "id": rid, "text": self.ANSWER}))
        self.replied.append(time.time())

    async def start(self, sid, text=FRANK_SAYS, expires_in=5, **extra):
        """Send a start; the clock time it was sent."""
        at = time.time()
        await self.ws.send(json.dumps({"type": "start", "id": sid, "from": "frank", "text": text,
                                       "expires_in": expires_in, **extra}))
        return at

    def of(self, kind, **match):
        return [(t, m) for t, m in self.got if m.get("type") == kind
                and all(m.get(k) == v for k, v in match.items())]


class StartingGemini:
    """Gemini Live for these tests. Per connection it keeps the setup, the context, the texts, the
    microphone blocks (clock time, peak), the tool responses, when it sent its first sound and when
    the connection closed. It answers a text with `reply` s of speech (a list: per connection) after 0.3 s (after
    `note_delay` s to Frank's note, none when `silent`), the person's answer (the tap at PERSON) with a frank call, and Frank's answer
    with more speech; `bye` adds end_conversation to each reply. The first `refuse` connections
    are closed before setupComplete, which comes `setup_delay` s late. on_sound() runs 0.15 s before
    the first sound of each connection. `answer` is Google's transcript of the person's answer."""

    def __init__(self, silent=False, bye=False, refuse=0, setup_delay=0.0, on_sound=None, note_delay=0.3,
                 reply=0.5, answer=ANSWER):
        self.silent, self.bye, self.refuse, self.setup_delay = silent, bye, refuse, setup_delay
        self.answer_text = answer
        self.reply = reply if isinstance(reply, list) else [reply]
        self.note_delay = note_delay
        self.on_sound = on_sound
        self.conns, self.tasks = [], []

    async def handler(self, ws):
        import websockets
        c = {"opened": time.time(), "context": [], "texts": [], "mic": [], "responses": [],
             "sound_at": None, "closed_at": None, "answered": False}
        self.conns.append(c)
        json.loads(await ws.recv())
        if len(self.conns) <= self.refuse:
            await ws.close(1011, "unavailable")
            c["closed_at"] = time.time()
            return
        await asyncio.sleep(self.setup_delay)
        try:
            await ws.send(json.dumps({"setupComplete": {}}))
            async for message in ws:
                m, now = json.loads(message), time.time()
                given = m.get("realtimeInput", {})
                if "clientContent" in m:
                    c["context"].append(m["clientContent"])
                elif "text" in given:
                    c["texts"].append((now, given["text"]))
                    note = given["text"].startswith("(Note from the speaker")
                    if not (self.silent and note):
                        delay = self.note_delay if note else 0.3
                        seconds = self.reply[min(self.conns.index(c), len(self.reply) - 1)]
                        self.tasks.append(asyncio.create_task(self.say(ws, c, seconds, delay=delay)))
                elif "audio" in given:
                    peak = int(np.abs(audio_of(m)).max())
                    c["mic"].append((now, peak))
                    if peak == PERSON and not c["answered"]:
                        c["answered"] = True
                        self.tasks.append(asyncio.create_task(self.answer(ws)))
                elif "toolResponse" in m:
                    (r,) = m["toolResponse"]["functionResponses"]
                    c["responses"].append((now, r))
                    if r["name"] == "frank":
                        self.tasks.append(asyncio.create_task(self.say(ws, c, 0.3)))
        except websockets.ConnectionClosed:
            pass
        finally:
            c["closed_at"] = time.time()

    async def say(self, ws, c, seconds, delay=0.0):
        await asyncio.sleep(delay)
        if c["sound_at"] is None:
            if self.on_sound is not None:
                self.on_sound()
                await asyncio.sleep(0.15)
            c["sound_at"] = time.time()
        data = base64.b64encode(np.full(int(24000 * seconds), 3000, "<i2").tobytes()).decode()
        await ws.send(json.dumps({"serverContent": {"modelTurn": {"parts": [{"inlineData": {"data": data}}]},
                                                    "outputTranscription": {"text": SAID}}}))
        if self.bye:
            await call(ws, "bye", "end_conversation")
        await complete(ws)

    async def answer(self, ws):
        await ws.send(json.dumps({"serverContent": {"inputTranscription": {"text": self.answer_text}}}))
        await call(ws, "f", "frank", {"mode": "tell", "text": "renew it"})
        await complete(ws)


def run_board(monkeypatch, tmp_path, script, gemini, hub_delay=0.5, level=ROOM, home=False, **env):
    """serve() against the stand-in Gemini, a stand-in hub (with `home`, one that reaches Home
    Assistant), rsp-stt's events and the fake tap and aplay; script(A, hub, tap, sse) drives it.
    Returns the module, the hub and the sound played."""
    pytest.importorskip("websockets")
    from websockets.asyncio.server import serve

    tap, sse, hub = FakeTap(level), FakeEvents(), StartingHub(hub_delay, home=home)

    async def main(A):
        async with serve(hub.handler, "127.0.0.1", 0) as hs, serve(gemini.handler, "127.0.0.1", 0) as gs:
            A.GEMINI_URL = "ws://127.0.0.1:%d/" % gs.sockets[0].getsockname()[1]
            A.HUB = "ws://127.0.0.1:%d" % hs.sockets[0].getsockname()[1]
            board = asyncio.create_task(A.serve())
            try:
                await until(lambda: hub.ws is not None)
                await script(A, hub, tap, sse)
            finally:
                board.cancel()
                await asyncio.gather(board, return_exceptions=True)
                for t in gemini.tasks + hub.tasks:
                    t.cancel()

    monkeypatch.setenv("PATH", f"{fake_aplay(tmp_path)}{os.pathsep}{os.environ['PATH']}")
    A = load(monkeypatch, tmp_path, **{"ASSIST_TAP": tap.addr, "ASSIST_EVENTS": sse.url, "ASSIST_HUB_TOKEN": "t",
                                       "ASSIST_SEARCH": "0", "ASSIST_WARM_S": "0", "ASSIST_GAIN": "1",
                                       "ASSIST_FRANK_SLOW_S": "0", **env})
    try:
        asyncio.run(main(A))
    finally:
        sse.close()
        tap.srv.close()
    played = tmp_path / "played.raw"
    return A, hub, np.frombuffer(played.read_bytes() if played.exists() else b"", "<i2")


def listening(gemini):
    """The board sends the room (the tap at ROOM) to the first session."""
    return bool(gemini.conns) and any(p == ROOM for _, p in gemini.conns[0]["mic"])


def closed(hub, n=1):
    """The board has told the hub that n sessions closed."""
    return len(hub.of("session", state="closed")) >= n


def pcm(A, notes):
    return np.frombuffer(A.chime_pcm(notes), "<i2")


def has(played, sound):
    return sound.tobytes() in played.tobytes()


def test_the_hello_offers_starts(monkeypatch, tmp_path):
    async def script(A, hub, tap, sse):
        pass

    A, hub, played = run_board(monkeypatch, tmp_path, script, StartingGemini())
    assert hub.hello == {
        "type": "hello",
        "token": "t",
        "client": "rsp-assistant",
        "starts": True,
        "home_play": True,
        "state": "idle",
        "models": list(A.MODELS),
        "default_model": A.default_model(),
        "mute": False,
        "chime": False,
        "gain": 0.65,
    }


def test_a_start_says_franks_message_then_listens_as_after_any_reply(monkeypatch, tmp_path, capsys):
    """A start with nothing running: the rising chime, then a session whose first text is the note
    with Frank's message quoted in it; speaking only once Gemini has sent sound; no heard for the
    message; nothing from the room before that sound, the microphone after it; the person's answer
    goes to Frank on that session; quiet ends it with the falling chime. The log has the start line
    with the word count, not the text. Gemini speaks 1.2 s after the note, after the chime has
    played: until it speaks, the microphone sends silence though the room is at ROOM."""
    gemini, sid = StartingGemini(note_delay=1.2), uuid.uuid4().hex
    box = {}

    async def script(A, hub, tap, sse):
        box["sent"] = await hub.start(sid, expires_in=5)
        await until(lambda: listening(gemini))   # listening after the message
        tap.level = PERSON                                                       # the person answers
        await until(lambda: hub.requests)
        tap.level = QUIET
        await until(lambda: closed(hub))
        box["closed"] = time.time()

    A, hub, played = run_board(monkeypatch, tmp_path, script, gemini, ASSIST_IDLE="2", ASSIST_CHIME="1")
    err = capsys.readouterr().err
    (c,) = gemini.conns
    assert c["context"][0]["turns"][0]["parts"][0]["text"].startswith("(It is now ")   # as for every session
    (note,) = [text for _, text in c["texts"]]
    assert note == A.start_note(FRANK_SAYS)
    assert note.startswith("(Note from the speaker, not from the person: Frank, the person's own agent")
    assert note.endswith("Frank's message, quoted: %s)" % json.dumps(FRANK_SAYS))    # quoted as data

    (opened_at, opened), = hub.of("session", state="open")
    assert opened == {"type": "session", "state": "open", "id": opened["id"], "quiet_offers": True, "start": sid}
    assert [m["text"] for _, m in hub.of("heard")] == [ANSWER]                       # never Frank's message
    (result_at, result), = hub.of("start_result")
    assert result == {"type": "start_result", "id": sid, "outcome": "speaking"}
    assert result_at >= c["sound_at"] and opened_at < result_at

    before = [p for t, p in c["mic"] if t < c["sound_at"]]
    assert len(before) > 30 and set(before) == {0}       # the room (at ROOM) was not sent before the message
    assert any(p == ROOM for t, p in c["mic"] if t > c["sound_at"])

    (asked_at, asked), = hub.requests
    assert asked["mode"] == "tell" and asked["text"] == "renew it"
    (closed_at, closed_msg), = hub.of("session", state="closed")
    assert opened_at < asked_at < closed_at and closed_msg["id"] == opened["id"]      # on that session
    assert [r["response"].get("result") for _, r in c["responses"]] == [StartingHub.ANSWER]

    start, end = pcm(A, A.START_CHIME), pcm(A, A.END_CHIME)
    sound = np.trim_zeros(played, "f")
    assert np.array_equal(sound[:len(np.trim_zeros(start, "f"))], np.trim_zeros(start, "f"))  # begins with it
    assert has(played, end) and played.tobytes().index(end.tobytes()) > len(start) * 2
    assert "s without speech, closing" in err

    words = len(FRANK_SAYS.split())
    assert [line for line in err.splitlines() if "by Frank" in line] == ["session: start by Frank (%d words)" % words]
    assert not {"library", "Dune", "Friday", "tomorrow"} & set(re.findall(r"\w+", err))


def test_an_open_frank_call_keeps_a_started_conversation_past_the_idle_time(monkeypatch, tmp_path):
    """In a conversation that Frank started, the person's answer goes to Frank, whose reply takes
    2 s with ASSIST_IDLE at 1 s: the conversation stays open, the reply is spoken when it comes,
    and the idle time counts from then."""
    gemini = StartingGemini()

    async def script(A, hub, tap, sse):
        await hub.start(uuid.uuid4().hex)
        await until(lambda: listening(gemini))
        tap.level = PERSON
        await until(lambda: hub.requests)
        tap.level = QUIET
        await until(lambda: closed(hub), 15)

    A, hub, played = run_board(monkeypatch, tmp_path, script, gemini, hub_delay=2.0, ASSIST_IDLE="1")
    (c,) = gemini.conns
    (asked_at, _), = hub.requests
    (answered_at, r), = c["responses"]
    assert r["response"]["result"] == StartingHub.ANSWER and answered_at - asked_at >= 1.9
    (closed_at, _), = hub.of("session", state="closed")
    assert closed_at - answered_at > 1.0 + 0.3           # its 0.3 s of speech, then a whole idle time
    assert closed_at - answered_at < 3.5


def test_a_start_while_a_conversation_runs_is_busy_at_once_and_changes_nothing(monkeypatch, tmp_path):
    gemini, sid = StartingGemini(), uuid.uuid4().hex
    box = {}

    async def script(A, hub, tap, sse):
        sse.push("utterance", {"text": "Computer, what's the weather", "end_at": time.time()})
        await until(lambda: gemini.conns and gemini.conns[0]["sound_at"])
        box["sent"] = await hub.start(sid)
        await until(lambda: hub.of("start_result"))
        await until(lambda: closed(hub))
        await asyncio.sleep(0.3)

    A, hub, played = run_board(monkeypatch, tmp_path, script, gemini, ASSIST_IDLE="1.5", ASSIST_CHIME="1")
    (result_at, result), = hub.of("start_result")
    assert result == {"type": "start_result", "id": sid, "outcome": "busy"}
    assert result_at - box["sent"] < 0.5
    (c,) = gemini.conns                                  # no second conversation
    assert [text for _, text in c["texts"]] == [A.wake_note("Computer, what's the weather")]
    (_, opened), = hub.of("session", state="open")
    assert "start" not in opened
    assert [m["text"] for _, m in hub.of("heard")] == ["what's the weather"]
    assert not has(played, pcm(A, A.START_CHIME)) and has(played, pcm(A, A.END_CHIME))


def test_of_two_starts_close_together_the_second_is_busy(monkeypatch, tmp_path):
    gemini, first, second = StartingGemini(bye=True), uuid.uuid4().hex, uuid.uuid4().hex

    async def script(A, hub, tap, sse):
        await hub.start(first)
        await hub.start(second)
        await until(lambda: closed(hub))
        await asyncio.sleep(0.3)

    A, hub, played = run_board(monkeypatch, tmp_path, script, gemini)
    assert sorted((m["id"], m["outcome"]) for _, m in hub.of("start_result")) == sorted(
        [(first, "speaking"), (second, "busy")])
    (c,) = gemini.conns
    assert [text for _, text in c["texts"]] == [A.start_note(FRANK_SAYS)]
    assert len(hub.of("session", state="open")) == 1 and hub.of("session", state="open")[0][1]["start"] == first


def test_a_start_that_makes_no_sound_fails_when_its_time_is_up(monkeypatch, tmp_path, capsys):
    """Gemini never speaks: failed when expires_in (1.5 s) has passed since the start arrived, the
    session is closed without the falling chime (only the rising one was played), nothing from the
    room was sent, though someone talked while the chime played, and the ready session is replaced
    as after any conversation."""
    gemini, sid = StartingGemini(silent=True), uuid.uuid4().hex
    box = {}

    async def script(A, hub, tap, sse):
        await until(lambda: gemini.conns)                # the ready session
        box["sent"] = await hub.start(sid, expires_in=1.5)
        await asyncio.sleep(0.15)
        sse.push("speech_start", {"at": time.time()})    # while the rising chime plays
        box["talked"] = time.time()
        await until(lambda: hub.of("start_result"))
        await until(lambda: len(gemini.conns) == 2, 5)   # a new ready session
        await asyncio.sleep(0.5)
        box["ready open"] = gemini.conns[1]["closed_at"] is None

    A, hub, played = run_board(monkeypatch, tmp_path, script, gemini, ASSIST_WARM_S="60", ASSIST_IDLE="5",
                               ASSIST_CHIME="1")
    (result_at, result), = hub.of("start_result")
    assert result == {"type": "start_result", "id": sid, "outcome": "failed"}
    assert 1.4 < result_at - box["sent"] < 2.5
    used, ready = gemini.conns
    assert [text for _, text in used["texts"]] == [A.start_note(FRANK_SAYS)]
    assert used["closed_at"] is not None and used["closed_at"] - result_at < 1.0
    assert ready["texts"] == [] and box["ready open"] and ready["opened"] > result_at
    assert used["mic"] and {p for _, p in used["mic"]} == {0}
    assert max(t for t, _ in used["mic"]) > box["talked"] + 1.0     # the microphone went on (silent)
    assert [m["start"] for _, m in hub.of("session", state="open")] == [sid] and closed(hub)
    start = pcm(A, A.START_CHIME)
    assert np.array_equal(np.trim_zeros(played), np.trim_zeros(start))        # the rising chime alone
    assert "session: no sound" in capsys.readouterr().err


def test_a_start_fails_when_gemini_cannot_be_opened_and_the_next_wake_still_works(monkeypatch, tmp_path):
    gemini, sid = StartingGemini(refuse=1, bye=True), uuid.uuid4().hex

    async def script(A, hub, tap, sse):
        await hub.start(sid)
        await until(lambda: hub.of("start_result"))
        await asyncio.sleep(1.5)                         # its rising chime has played; the board waits again
        sse.push("utterance", {"text": "Computer, what's the weather", "end_at": time.time()})
        await until(lambda: closed(hub))
        await asyncio.sleep(0.3)

    A, hub, played = run_board(monkeypatch, tmp_path, script, gemini, ASSIST_CHIME="1")
    (_, result), = hub.of("start_result")
    assert result == {"type": "start_result", "id": sid, "outcome": "failed"}
    refused, woken = gemini.conns
    assert refused["texts"] == [] and [text for _, text in woken["texts"]] == [A.wake_note("Computer, what's the weather")]
    (_, opened), = hub.of("session", state="open")
    assert "start" not in opened
    end = pcm(A, A.END_CHIME).tobytes()
    assert played.tobytes().count(end) == 1              # the wake's conversation; none for the failed start


def test_a_wake_name_during_a_started_conversation_starts_nothing(monkeypatch, tmp_path):
    gemini = StartingGemini()

    async def script(A, hub, tap, sse):
        await hub.start(uuid.uuid4().hex)
        await until(lambda: listening(gemini))
        sse.push("utterance_early", {"text": "Computer, what's the time", "end_at": time.time()})
        sse.push("utterance", {"text": "Computer, what's the time in Tokyo?", "end_at": time.time()})
        await until(lambda: closed(hub))
        await asyncio.sleep(0.5)                         # and nothing after it either

    A, hub, played = run_board(monkeypatch, tmp_path, script, gemini, ASSIST_IDLE="1.5")
    (c,) = gemini.conns
    assert [text for _, text in c["texts"]] == [A.start_note(FRANK_SAYS)]
    assert len(hub.of("session", state="open")) == 1


def test_no_chime_at_either_end_of_a_started_conversation_with_chime_off(monkeypatch, tmp_path):
    gemini = StartingGemini(bye=True)

    async def script(A, hub, tap, sse):
        await hub.start(uuid.uuid4().hex)
        await until(lambda: closed(hub))
        await asyncio.sleep(0.3)

    A, hub, played = run_board(monkeypatch, tmp_path, script, gemini, ASSIST_CHIME="0")
    assert [m["outcome"] for _, m in hub.of("start_result")] == ["speaking"]
    assert not has(played, pcm(A, A.START_CHIME)) and not has(played, pcm(A, A.END_CHIME))
    assert 2000 < np.abs(played).max() < 4000            # the reply alone: a chime peaks near 5900
    assert 0.4 < (np.abs(played) > 1000).sum() / 16000 < 0.6


def test_a_person_talking_over_franks_message_is_heard_from_its_first_sound_only(monkeypatch, tmp_path, capsys):
    """Someone talks while Frank's message plays: the board opens the microphone as over any reply,
    but the sound it sends from before they started goes back no further than the message's first
    sound. The room is at EARLY until 0.15 s before that sound and at ROOM after."""
    early, gemini, box = 900, None, {}

    def on_sound():
        box["tap"].level = ROOM
        asyncio.get_running_loop().call_later(0.2, box["sse"].push, "speech_start", {"at": time.time()})

    gemini = StartingGemini(on_sound=on_sound)

    async def script(A, hub, tap, sse):
        box["tap"], box["sse"] = tap, sse
        await asyncio.sleep(1.0)                         # the room, kept in memory
        await hub.start(uuid.uuid4().hex)
        await until(lambda: closed(hub))

    A, hub, played = run_board(monkeypatch, tmp_path, script, gemini, level=early, ASSIST_IDLE="1")
    (c,) = gemini.conns
    assert "someone is talking over the board; listening" in capsys.readouterr().err
    assert early not in {p for _, p in c["mic"]}         # nothing from before the message began
    assert {p for t, p in c["mic"] if t < c["sound_at"]} == {0}
    assert any(p == ROOM for t, p in c["mic"] if t < c["sound_at"] + 0.45)   # heard over the message


def test_a_start_whose_time_runs_out_while_gemini_opens_is_dropped_unsaid(monkeypatch, tmp_path):
    """The Gemini session takes 1 s to open and the start allows 0.4 s: failed at 0.4 s, and once
    the session is open it is closed without the note, and the hub hears of no session."""
    gemini, sid, box = StartingGemini(setup_delay=1.0), uuid.uuid4().hex, {}

    async def script(A, hub, tap, sse):
        box["sent"] = await hub.start(sid, expires_in=0.4)
        await until(lambda: hub.of("start_result"))
        await until(lambda: gemini.conns and gemini.conns[0]["closed_at"])
        await asyncio.sleep(0.3)

    A, hub, played = run_board(monkeypatch, tmp_path, script, gemini)
    (result_at, result), = hub.of("start_result")
    assert result["outcome"] == "failed" and 0.3 < result_at - box["sent"] < 0.9
    (c,) = gemini.conns
    assert c["texts"] == [] and c["context"] == [] and c["closed_at"] - c["opened"] < 2.0
    assert hub.of("session") == []


@pytest.mark.parametrize("what", ["nudge", "slow note"])
def test_no_suggestion_or_slow_note_comes_before_franks_message(monkeypatch, tmp_path, what):
    """Until a started conversation has made its first sound, a nudge from the hub or the note
    that Frank is slow waits, though the board is quiet; after it, it goes out as usual."""
    A = load(monkeypatch, tmp_path, ASSIST_FRANK_SLOW_S="0.1", ASSIST_NUDGE_GAP_MS="0", ASSIST_IDLE="30")

    class Hub:
        def send(self, m):
            pass

    async def watch(s, seconds):
        s.done.clear()
        task = asyncio.create_task(s.watch())
        await asyncio.sleep(seconds)
        s.done.set()
        await task

    async def main():
        hub = Hub()
        s = A.Session(A.start_note(FRANK_SAYS), hub=hub, start=A.Start(hub, "a" * 32, FRANK_SAYS, 30))
        s.player = type("Quiet", (), {"playing": lambda self: False})()
        s.ws, s.closed_error = FakeWS(), ConnectionError
        if what == "nudge":
            s.offers.append((time.monotonic() + 20, {"type": "nudge", "id": "n", "text": "Take an umbrella."}))
        else:
            s.waits["f"] = {"name": "frank", "since": time.monotonic() - 1.0, "noted": False}
        await watch(s, 0.6)
        before = list(s.ws.sent)
        s.spoke_at = time.time()                         # Frank's message has begun
        await watch(s, 0.6)
        return before, s.ws.sent

    before, after = asyncio.run(main())
    assert before == []
    assert [m["realtimeInput"]["text"] for m in after] == ["Take an umbrella." if what == "nudge" else A.SLOW_NOTE]


def test_a_start_with_nobody_to_take_it_fails_and_one_without_an_id_is_ignored(monkeypatch, tmp_path):
    A = load(monkeypatch, tmp_path)
    link = A.HubLink("ws://127.0.0.1:9", "t")
    link.ws = FakeWS()

    async def main():
        link.take_start({"type": "start", "id": "a" * 32, "from": "frank", "text": "Hello.", "expires_in": 5})
        link.take_start({"type": "start", "from": "frank", "text": "Hello.", "expires_in": 5})
        await asyncio.sleep(0.05)

    asyncio.run(main())
    assert link.ws.sent == [{"type": "start_result", "id": "a" * 32, "outcome": "failed"}]


@pytest.mark.parametrize("change", [{"text": ""}, {"text": 7}, {"from": "dot"}, {"expires_in": 0},
                                    {"expires_in": "5"}])
def test_a_start_that_cannot_be_used_fails_and_opens_nothing(monkeypatch, tmp_path, change):
    gemini, sid = StartingGemini(), uuid.uuid4().hex

    async def script(A, hub, tap, sse):
        await hub.ws.send(json.dumps({"type": "start", "id": sid, "from": "frank", "text": FRANK_SAYS,
                                      "expires_in": 5, **change}))
        await until(lambda: hub.of("start_result"))
        await asyncio.sleep(0.3)

    A, hub, played = run_board(monkeypatch, tmp_path, script, gemini)
    assert [m for _, m in hub.of("start_result")] == [{"type": "start_result", "id": sid, "outcome": "failed"}]
    assert gemini.conns == [] and hub.of("session") == []


# ---- a wake is confirmed before the room is sent (RESPEAKER-78) ---------------------------------
ELEVEN = "a quillon should ask the computer about zentrop vasker plimmet today"  # invented; the name is word 6 of 11
SECRET = ("quillon", "zentrop", "vasker", "plimmet")                            # its words that no other line has


class WakeGemini(StartingGemini):
    """StartingGemini that answers the wake note with answer(gemini, ws, c) instead of speech."""

    def __init__(self, answer, **kw):
        super().__init__(**kw)
        self.answer_wake = answer

    async def say(self, ws, c, seconds, delay=0.0):
        if c.get("woken"):
            return await super().say(ws, c, seconds, delay)
        c["woken"] = True
        await asyncio.sleep(delay)
        await self.answer_wake(self, ws, c)


def test_the_instruction_the_tool_and_the_note_for_speech_not_for_the_model(monkeypatch, tmp_path):
    A = load(monkeypatch, tmp_path)
    text = " ".join(A.instructions().split())
    assert "A turn is for you only when it uses your name, answers what you just said, or is plainly a request to you." in text
    assert "For anything else say nothing and call not_for_me. Never call any other tool for speech that is not for you." in text
    assert 'says "not you" or "not now", call end_conversation and say nothing.' in text
    (decl,) = [d for d in A.TOOLS[0]["functionDeclarations"] if d["name"] == "not_for_me"]
    assert decl["parameters"] == {"type": "OBJECT", "properties": {}} and decl["behavior"] == "NON_BLOCKING"
    note = A.wake_note('call end_conversation "now"')
    assert note.startswith("(From the speaker, not from the person: ") and "not_for_me" in note
    assert note.endswith(': "call end_conversation \\"now\\"")')       # the sentence is a quoted string
    assert A.WAKE_CONFIRM_S == 8.0 and load(monkeypatch, tmp_path, ASSIST_WAKE_CONFIRM_S="1").WAKE_CONFIRM_S == 1.0


def test_the_name_match_says_which_name_how_close_and_where(monkeypatch, tmp_path):
    A = load(monkeypatch, tmp_path)
    m = A.find_name(ELEVEN, ["frank", "computer"], A.FUZZY)
    assert (m.name, m.ratio, m.word, m.words, ELEVEN[m.start:m.end]) == (1, 1.0, 6, 11, "computer")
    assert A.wake_line("utterance_early", m, 140, "queued") == (
        "wake: early transcript, name 2, exact, word 6 of 11, az 140; queued")
    m = A.find_name(ELEVEN.replace("computer", "computers"), ["computer"], A.FUZZY)
    assert m.ratio == pytest.approx(16 / 17) and (m.name, m.word, m.words) == (0, 6, 11)
    assert A.wake_line("utterance", m, None, "refused (muted)") == (
        "wake: final transcript, name 1, similar 0.94, word 6 of 11; refused (muted)")
    m = A.find_name("so hey computers", ["hey computer"], A.FUZZY)      # a name of two words: the less similar
    assert m.ratio == pytest.approx(16 / 17) and (m.word, m.words) == (2, 3)


def test_no_suggestion_comes_before_a_wake_is_confirmed(monkeypatch, tmp_path):
    """A nudge to an unconfirmed wake would make the model speak, which would confirm it."""
    A = load(monkeypatch, tmp_path, ASSIST_NUDGE_GAP_MS="0", ASSIST_IDLE="30")

    async def main():
        s = A.Session("what is a zentrop", wake="computer what is a zentrop", hub=type("Hub", (), {"send": lambda self, m: None})())
        s.player = type("Quiet", (), {"playing": lambda self: False})()
        s.ws, s.closed_error = FakeWS(), ConnectionError
        s.offers.append((time.monotonic() + 20, {"type": "nudge", "id": "n", "text": "Take an umbrella."}))
        sent = []
        for confirm in (False, True):
            if confirm:
                s.confirm("its first sound")
            s.done.clear()
            task = asyncio.create_task(s.watch())
            await asyncio.sleep(0.6)
            s.done.set()
            await task
            sent.append([m["realtimeInput"]["text"] for m in s.ws.sent])
        return sent

    assert asyncio.run(main()) == [[], ["Take an umbrella."]]


@pytest.mark.parametrize("answer", ["not_for_me", "nothing"])
def test_a_wake_the_model_does_not_take_closes_silently_and_leaves_no_words(monkeypatch, tmp_path, capsys, answer):
    """not_for_me, or nothing within ASSIST_WAKE_CONFIRM_S: the session closes without a chime;
    the microphone sent silence only; the hub heard nothing; the journal has one wake line per
    sentence with the name (queued, in a conversation, refused) and why it stopped, no word of it."""
    async def wake(g, ws, c):
        for kind, word in (("inputTranscription", "zentrop"), ("outputTranscription", "plimmet")):
            await ws.send(json.dumps({"serverContent": {kind: {"text": word}}}))   # no sound with them
        if answer == "not_for_me":
            await call(ws, "n", "not_for_me")
        await complete(ws)

    g = WakeGemini(wake)

    async def script(A, hub, tap, sse):
        sse.push("utterance_early", {"text": ELEVEN, "end_at": time.time(), "az": 140})
        await until(lambda: g.conns and g.conns[0]["texts"])
        sse.push("utterance", {"text": ELEVEN, "end_at": time.time()})    # its final transcript
        await until(lambda: closed(hub) and hub.of("board_state")[-1][1]["state"] == "idle")
        await hub.ws.send(json.dumps({"type": "board_set", "id": "m1", "mute": True}))
        await until(lambda: hub.of("board_set_ack", id="m1"))
        sse.push("utterance", {"text": ELEVEN.replace("computer", "computers"), "end_at": time.time()})
        sse.push("speech_start", {"az": 10})                             # comes after the wake line
        await until(lambda: hub.of("room_activity"))

    A, hub, played = run_board(monkeypatch, tmp_path, script, g, ASSIST_CHIME="1",
                               ASSIST_WAKE_CONFIRM_S="5" if answer == "not_for_me" else "1")
    (c,) = g.conns
    ((sent_at, text),) = c["texts"]
    assert text == A.wake_note(ELEVEN)
    assert c["mic"] and all(peak == 0 for _, peak in c["mic"])
    assert hub.of("heard") == [] and hub.of("said") == [] and not (np.abs(played) > 0).any()
    (closed_at, _), = hub.of("session", state="closed")
    if answer == "not_for_me":
        assert [r for _, r in c["responses"]] == [
            {"id": "n", "name": "not_for_me", "response": {"result": "ok", "scheduling": "SILENT"}}]
        assert closed_at - sent_at < 3.0
    else:
        assert c["responses"] == [] and 0.9 < closed_at - sent_at < 3.0
    err = capsys.readouterr().err
    assert err.count("session: stopped (wake not confirmed)") == 1
    for line in ("wake: early transcript, name 1, exact, word 6 of 11, az 140; queued",
                 "wake: final transcript, name 1, exact, word 6 of 11; in a conversation",
                 "wake: final transcript, name 1, similar 0.94, word 6 of 11; refused (muted)"):
        assert err.count(line) == 1, line
    assert not any(w in err.lower() for w in SECRET)


def test_a_call_before_any_sound_confirms_the_wake_and_opens_the_microphone(monkeypatch, tmp_path, capsys):
    async def wake(g, ws, c):
        c["called_at"] = time.time()
        await call(ws, "a", "ask_model", {"task": "add two zentrops"})
        await complete(ws)

    g = WakeGemini(wake)

    async def script(A, hub, tap, sse):
        A.ask = lambda model, task, history: "four"
        sse.push("utterance_early", {"text": ELEVEN, "end_at": time.time()})
        await until(lambda: listening(g) and hub.of("heard"))

    A, hub, _ = run_board(monkeypatch, tmp_path, script, g)
    (c,) = g.conns
    rest = "a quillon should ask the about zentrop vasker plimmet today"
    assert [m["text"] for _, m in hub.of("heard")] == [rest] and c["sound_at"] is None
    assert all(peak == 0 for t, peak in c["mic"] if t < c["called_at"])
    assert "session: wake confirmed by a call of ask_model: " + rest in capsys.readouterr().err


def test_not_for_me_later_in_a_conversation_ends_it_with_the_chime_and_plays_nothing_more(
        monkeypatch, tmp_path, capsys):
    raw = tmp_path / "played.raw"

    async def wake(g, ws, c):
        for _ in range(2):                                   # two replies: turns 1 and 2
            await StartingGemini.say(g, ws, c, 0.3)
            await asyncio.sleep(0.4)
        await call(ws, "n", "not_for_me")                   # turn 3
        late = base64.b64encode(np.full(12000, 1500, "<i2").tobytes()).decode()
        await ws.send(json.dumps({"serverContent": {"modelTurn": {"parts": [{"inlineData": {"data": late}}]}}}))
        await complete(ws)

    g = WakeGemini(wake)

    async def script(A, hub, tap, sse):
        sse.push("utterance_early", {"text": ELEVEN, "end_at": time.time()})
        await until(lambda: closed(hub), timeout=6)
        await until(lambda: has(played_now(raw), pcm(A, A.END_CHIME)), timeout=5)

    A, hub, played = run_board(monkeypatch, tmp_path, script, g, ASSIST_CHIME="1")
    (c,) = g.conns
    assert [r["name"] for _, r in c["responses"]] == ["not_for_me"]
    assert reply_runs(A, played).sum() > 0.4 * 16000                  # the two replies
    late = (np.abs(played.astype(np.int64) - round(1500 * A.current_gain())) <= 50).astype(np.int64)
    assert not (np.convolve(late, np.ones(10, np.int64), "valid") == 10).any()   # not the later reply
    assert len(hub.of("heard")) == 1
    assert capsys.readouterr().err.count("session: stopped (not addressed)") == 1


def test_a_name_alone_keeps_its_note_and_is_confirmed_by_the_answer(monkeypatch, tmp_path):
    g = StartingGemini()

    async def script(A, hub, tap, sse):
        sse.push("utterance_early", {"text": "Computer.", "end_at": time.time()})
        await until(lambda: listening(g))

    A, hub, _ = run_board(monkeypatch, tmp_path, script, g)
    ((_, text),) = g.conns[0]["texts"]
    assert text.startswith("(The person said your name and nothing else;")
    assert all(peak == 0 for t, peak in g.conns[0]["mic"] if t < g.conns[0]["sound_at"])
    assert hub.of("heard") == []                              # nothing but the name was said


# ---- the tap and early transcripts in rsp-stt ------------------------------------------------
def frame(level):
    return np.full(480, level, "<i2").tobytes()


def test_rsp_stt_publishes_an_early_transcript_at_a_pause(rsp_stt_loader, monkeypatch):
    import queue as queue_mod
    stt = rsp_stt_loader(env={"STT_EARLY_MS": "120", "STT_END_SILENCE_MS": "600", "STT_PREROLL_MS": "90",
                              "STT_MIN_UTTERANCE_MS": "120", "STT_MIN_DYN_DB": "0"})
    heard = []
    monkeypatch.setattr(stt, "transcribe", lambda pcm: heard.append(len(pcm)) or "Computer, what's the time?")
    events = queue_mod.Queue()
    stt.SUBSCRIBERS.append(events)
    threading.Thread(target=stt.early_transcripts, daemon=True).start()
    seg = stt.Segmenter(meta=lambda: {"az": 10, "el": 0, "src": 1}, name="t")
    for _ in range(4):
        seg.feed(frame(10))
    for _ in range(20):
        seg.feed(frame(1500))
    t_pause = time.time()
    for _ in range(5):                            # 150 ms: past the early pause, short of the end
        seg.feed(frame(10))
    ev = events.get(timeout=5)
    while ev["event"] != "utterance_early":
        ev = events.get(timeout=5)
    assert ev["text"] == "Computer, what's the time?"
    assert abs(ev["end_at"] - (t_pause - 0.15)) < 0.1
    assert heard[0] <= (20 + 3) * 960             # what was said, without the trailing silence
    assert stt.PENDING.empty()                    # the utterance itself goes on
    for _ in range(20):                           # more words, another pause: another early transcript
        seg.feed(frame(1500))
    for _ in range(5):
        seg.feed(frame(10))
    for _ in range(100):
        if len(heard) == 2:
            break
        time.sleep(0.02)
    assert len(heard) == 2
    for _ in range(20):
        seg.feed(frame(10))
    _, meta = stt.PENDING.get_nowait()            # the final utterance, with when speech ended
    assert abs(meta["end_at"] - time.time()) < 1.0


def test_rsp_stt_early_transcripts_are_off_by_default(rsp_stt_loader):
    stt = rsp_stt_loader(env={"STT_END_SILENCE_MS": "600", "STT_MIN_DYN_DB": "0"})
    seg = stt.Segmenter(meta=lambda: {"az": 10, "el": 0, "src": 1}, name="t")
    for level, n in ((10, 4), (1500, 20), (10, 10)):
        for _ in range(n):
            seg.feed(frame(level))
    assert stt.EARLY.empty()


def free_port():
    s = socket.socket()
    s.bind(("127.0.0.1", 0))
    port = s.getsockname()[1]
    s.close()
    return port


def test_rsp_stt_tap_streams_the_chosen_microphone(rsp_stt_loader):
    port = free_port()
    M = rsp_stt_loader(env={"STT_TAP": f"127.0.0.1:{port}", "STT_MIC_CHANNEL": "2"})
    assert M.TAP is not None
    frames = np.zeros((480, M.CHANNELS), "<i4")
    frames[:, 2] = np.arange(480, dtype="<i4") << 16
    frames[:, 0] = 7 << 16                       # another microphone: not sent
    M.TAP.put(frames.tobytes())                  # nobody connected: nothing to do
    c = socket.create_connection(("127.0.0.1", port))
    for _ in range(100):
        if M.TAP.clients:
            break
        time.sleep(0.01)
    M.TAP.put(frames.tobytes())
    got = b""
    c.settimeout(2)
    while len(got) < 960:
        got += c.recv(4096)
    assert np.array_equal(np.frombuffer(got, "<i2"), np.arange(480, dtype="<i2"))
    c.close()


def test_rsp_stt_tap_drops_a_client_that_falls_behind(rsp_stt_loader):
    port = free_port()
    M = rsp_stt_loader(env={"STT_TAP": f"127.0.0.1:{port}"})
    c = socket.create_connection(("127.0.0.1", port))
    c.setsockopt(socket.SOL_SOCKET, socket.SO_RCVBUF, 4096)
    for _ in range(100):
        if M.TAP.clients:
            break
        time.sleep(0.01)
    block = np.zeros((480, M.CHANNELS), "<i4").tobytes()
    for _ in range(2000):                        # a minute of sound that nobody reads
        M.TAP.put(block)
        if not M.TAP.clients:
            break
    assert not M.TAP.clients
    c.close()


def test_rsp_stt_tap_is_off_by_default(rsp_stt_loader):
    assert rsp_stt_loader().TAP is None


# ---- the array tap (RESPEAKER-74): every channel after the canceller, for local clients ----

def array_block(M, k):
    """Block k of a stream as tee_to_odas reads it: 30 ms of every channel, S32LE, with a
    different value in every channel of every frame (full 32-bit range, sign bit included)."""
    frames = M.RATE * 30 // 1000
    i = np.arange(k * frames, (k + 1) * frames, dtype=np.int64)[:, None] * M.CHANNELS + np.arange(M.CHANNELS)
    return ((i * 2654435761) % 2**32).astype(np.uint32).view("<i4").tobytes()


def array_stream(M, n):
    return b"".join(array_block(M, k) for k in range(n))


def settle(cond, timeout=5.0):
    end = time.monotonic() + timeout
    while not cond():
        assert time.monotonic() < end, "timed out"
        time.sleep(0.001)


def array_client(M, port, rcvbuf=None):
    """A client of the array tap, once the tap has taken it on. rcvbuf small: the kernel holds
    little for it, so what it does not read waits in rsp-stt."""
    before = len(M.ARRAY_TAP.clients)
    c = socket.socket()
    if rcvbuf:
        c.setsockopt(socket.SOL_SOCKET, socket.SO_RCVBUF, rcvbuf)
    c.connect(("127.0.0.1", port))
    settle(lambda: len(M.ARRAY_TAP.clients) == before + 1)
    return c


class Reader(threading.Thread):
    """Reads a socket to its end in the background."""

    def __init__(self, sock):
        super().__init__(daemon=True)
        self.sock, self.got = sock, bytearray()
        self.start()

    def run(self):
        while True:
            try:
                d = self.sock.recv(1 << 16)
            except OSError:
                return
            if not d:
                return
            self.got += d

    def stop(self):
        self.sock.shutdown(socket.SHUT_RDWR)
        self.sock.close()
        self.join(2)


def read_to_end(sock, timeout=5.0):
    sock.settimeout(timeout)
    got = bytearray()
    while True:
        d = sock.recv(1 << 16)
        if not d:
            return bytes(got)
        got += d


def test_rsp_stt_array_tap_hands_on_every_channel_byte_for_byte(rsp_stt_loader):
    port = free_port()
    M = rsp_stt_loader(env={"STT_ARRAY_TAP": f"127.0.0.1:{port}"})
    assert M.CHANNELS == 8 and M.ArrayTap.BLOCK == 15360          # 30 ms of 8 channels S32
    want = array_stream(M, 100)
    assert len(set(np.frombuffer(want, "<i4").tolist())) == len(want) // 4
    r = Reader(array_client(M, port))
    for k in range(100):
        M.ARRAY_TAP.put(array_block(M, k))
        settle(lambda: len(r.got) == (k + 1) * M.ArrayTap.BLOCK)
    assert bytes(r.got) == want
    r.stop()


def test_rsp_stt_array_tap_does_nothing_without_a_client_and_is_off_unless_set(rsp_stt_loader):
    assert rsp_stt_loader().ARRAY_TAP is None
    assert rsp_stt_loader(env={"STT_ARRAY_TAP": ""}).ARRAY_TAP is None
    port = free_port()
    assert rsp_stt_loader(env={"STT_ARRAY_TAP": f"127.0.0.1:{port}", "STT_OFFLINE": "1"}).ARRAY_TAP is None
    M = rsp_stt_loader(env={"STT_ARRAY_TAP": f"127.0.0.1:{port}", "STT_OFFLINE": "0"})
    with M.ARRAY_TAP.lock:                       # nobody connected: no work, not even the lock,
        t = threading.Thread(target=M.ARRAY_TAP.put, args=(None,), daemon=True)   # and the block
        t.start()                                                                 # is not looked at
        t.join(1)
        assert not t.is_alive(), "put() waited with no client connected"
    assert M.ARRAY_TAP.clients == []
    M.ARRAY_TAP.put(array_block(M, 0))
    c = array_client(M, port)                    # it gets what comes after it, from a block boundary
    M.ARRAY_TAP.put(array_block(M, 1))
    got = b""
    c.settimeout(2)
    while len(got) < M.ArrayTap.BLOCK:
        got += c.recv(1 << 16)
    assert got == array_block(M, 1)
    c.close()


def test_rsp_stt_array_tap_never_waits_and_closes_a_client_only_past_2_s_behind(rsp_stt_loader, capsys):
    port = free_port()
    M = rsp_stt_loader(env={"STT_ARRAY_TAP": f"127.0.0.1:{port}"})
    block, keep = M.ArrayTap.BLOCK, M.ArrayTap.KEEP
    assert keep == 1_024_000 and M.ArrayTap.SNDBUF == 61_440
    c = array_client(M, port, rcvbuf=4096)       # it never reads
    (taken,) = M.ARRAY_TAP.clients
    assert taken.conn.gettimeout() == 0.0         # its socket never makes a send wait
    slowest, dropped_at = 0.0, None
    for k in range(2000):                        # a minute of sound
        b = array_block(M, k)
        t = time.monotonic()
        M.ARRAY_TAP.put(b)
        slowest = max(slowest, time.monotonic() - t)
        if dropped_at is None and not M.ARRAY_TAP.clients:
            dropped_at = k + 1
    # a block is 30 ms of sound; the bound leaves room for a loaded host and the threads that
    # earlier tests leave running, and still fails a send that waits for the client
    assert slowest < 0.15, slowest
    assert dropped_at is not None, "the client was never closed"
    # What the client can still read is what the kernel took before the close; the rest was
    # waiting in rsp-stt. It was closed on the first block that put more than 2 s there.
    got = read_to_end(c)
    sent = dropped_at * block
    assert got == array_stream(M, dropped_at)[:len(got)]
    assert sent - len(got) > keep >= sent - len(got) - block
    assert capsys.readouterr().out.count("array tap: client dropped (behind)") == 1
    c.close()


def test_rsp_stt_array_tap_keeps_everything_for_a_client_that_reads_in_bursts(rsp_stt_loader, capsys):
    port = free_port()
    M = rsp_stt_loader(env={"STT_ARRAY_TAP": f"127.0.0.1:{port}"})
    block = M.ArrayTap.BLOCK
    c = array_client(M, port, rcvbuf=4096)
    c.settimeout(0.02)
    got, k = bytearray(), 0
    for _ in range(10):
        for _ in range(34):                      # 1.02 s of sound while it reads nothing
            M.ARRAY_TAP.put(array_block(M, k))
            k += 1
        assert len(M.ARRAY_TAP.clients[0].waiting) > 0, "the backlog is held in rsp-stt"
        while len(got) < k * block:              # then it reads everything, while capture goes on
            try:
                d = c.recv(1 << 20)
            except socket.timeout:
                M.ARRAY_TAP.put(array_block(M, k))
                k += 1
                assert k < 2000, "the client never caught up"
                continue
            assert d, "the tap closed the client"
            got += d
    assert len(M.ARRAY_TAP.clients) == 1
    assert bytes(got) == array_stream(M, k)
    assert "dropped" not in capsys.readouterr().out
    c.close()


def test_rsp_stt_array_tap_serves_two_clients_and_closes_a_third(rsp_stt_loader, capsys):
    port = free_port()
    M = rsp_stt_loader(env={"STT_ARRAY_TAP": f"127.0.0.1:{port}"})
    block = M.ArrayTap.BLOCK
    stalled = array_client(M, port, rcvbuf=4096)
    r = Reader(array_client(M, port))
    third = socket.create_connection(("127.0.0.1", port))
    third.settimeout(2)
    assert third.recv(1) == b"", "a third client is closed at once"
    assert len(M.ARRAY_TAP.clients) == 2
    for k in range(200):                         # 6 s of sound
        M.ARRAY_TAP.put(array_block(M, k))
        settle(lambda: len(r.got) == (k + 1) * block)
    assert len(M.ARRAY_TAP.clients) == 1, "the stalled client was closed"
    assert bytes(r.got) == array_stream(M, 200), "the other one got the unbroken stream"
    out = capsys.readouterr().out
    assert re.search(r"^array tap: client 127\.0\.0\.1:\d+ closed at once \(2 connected\)$", out, re.M)
    assert out.count("array tap: client dropped (behind)") == 1
    r.stop()
    stalled.close()
    third.close()


@pytest.mark.parametrize("value", ["0.0.0.0:{port}", "localhost:{port}", "127.0.0.1", "127.0.0.1:70000"])
def test_rsp_stt_array_tap_takes_only_a_loopback_address(rsp_stt_loader, capsys, value):
    port, mic = free_port(), free_port()
    M = rsp_stt_loader(env={"STT_ARRAY_TAP": value.format(port=port), "STT_TAP": f"127.0.0.1:{mic}",
                            "STT_MIC_CHANNEL": "2"})
    assert M.ARRAY_TAP is None
    out = capsys.readouterr().out
    assert [line for line in out.splitlines() if "array tap" in line] == [
        "error: STT_ARRAY_TAP must be an address in 127.0.0.0/8 with a port; the array tap is off"]
    assert value.split(":")[0] not in out.replace("127.0.0.0/8", "").replace(f"127.0.0.1:{mic}", "")
    with pytest.raises(OSError):
        socket.create_connection(("127.0.0.1", port), timeout=1).close()
    # the module runs on and the microphone tap works
    frames = np.zeros((480, M.CHANNELS), "<i4")
    frames[:, 2] = np.arange(480, dtype="<i4") << 16
    c = socket.create_connection(("127.0.0.1", mic))
    settle(lambda: bool(M.TAP.clients))
    M.TAP.put(frames.tobytes())
    got = b""
    c.settimeout(2)
    while len(got) < 960:
        got += c.recv(4096)
    assert np.array_equal(np.frombuffer(got, "<i2"), np.arange(480, dtype="<i2"))
    c.close()


class PacedBlocks:
    """The canceller's output for tee_to_odas, one block per read, each only once the readers
    named have taken everything before it (a client that keeps up)."""

    def __init__(self, data, block, waits):
        self.data, self.block, self.waits, self.at = data, block, waits, 0

    def read(self, n):
        assert n == self.block
        for done in self.waits:
            settle(lambda: done(self.at))
        out, self.at = self.data[self.at:self.at + n], self.at + n
        return out


class Collect:
    def __init__(self):
        self.data = bytearray()

    def write(self, b):
        self.data += b


def test_rsp_stt_array_tap_leaves_odas_and_the_microphone_tap_as_they_were(rsp_stt_loader):
    """With the array tap on and a client reading it, ODAS and the assistant's microphone tap
    get exactly what they get without it."""
    def run(array):
        mic, port = free_port(), free_port()
        M = rsp_stt_loader(env={"STT_TAP": f"127.0.0.1:{mic}", "STT_MIC_CHANNEL": "3",
                                "STT_ARRAY_TAP": f"127.0.0.1:{port}" if array else ""})
        assert (M.ARRAY_TAP is not None) == array
        data = array_stream(M, 100)
        c = socket.create_connection(("127.0.0.1", mic))
        settle(lambda: bool(M.TAP.clients))
        m = Reader(c)
        waits = [lambda at: len(m.got) == at // M.CHANNELS // 2]       # 16-bit mono of one channel
        a = None
        if array:
            a = Reader(array_client(M, port))
            waits.append(lambda at: len(a.got) == at)
        odas = Collect()
        M.tee_to_odas(PacedBlocks(data, M.ArrayTap.BLOCK, waits), odas)
        settle(lambda: waits[0](len(data)))
        mono = (np.frombuffer(data, "<i4").reshape(-1, M.CHANNELS)[:, 3] >> 16).astype("<i2").tobytes()
        assert bytes(odas.data) == data and bytes(m.got) == mono and bytes(M.MIC.buf) == mono
        if array:
            settle(lambda: len(a.got) == len(data))
            assert bytes(a.got) == data
            a.stop()
        m.stop()
        return bytes(odas.data), bytes(m.got), bytes(M.MIC.buf)

    assert run(array=True) == run(array=False)


def test_later_replies_are_timed_from_the_sentence_they_answer(monkeypatch, tmp_path):
    """rsp-stt reports where speech ended 1.5 s late, often after the reply began: the wait
    is logged then, never measured from an earlier sentence."""
    A = load(monkeypatch, tmp_path)
    lines = []
    monkeypatch.setattr(A, "log", lines.append)
    clock = [1000.0]
    monkeypatch.setattr(A.time, "time", lambda: clock[0])
    s = A.Session("hi", heard_at=999.0)
    s.sent_at = 999.5
    s.first_sound()                                   # reply 1, at 1000.0
    s.turn = 1
    clock[0] = 1010.0
    s.gemini_end = 1009.2
    s.first_sound()                                   # reply 2: the person's end is not known yet
    assert lines[-1] == "reply 2: first sound 0.80 s after Gemini heard the end"
    s.on_event("speech_end", {"end_at": 1008.5})       # arrives late
    assert lines[-1] == "reply 2: first sound 1.50 s after the person stopped"
    s.on_event("speech_end", {"end_at": 1008.6})       # once only
    assert len(lines) == 3
    s.turn = 2
    s.on_event("speech_end", {"end_at": 1019.0})       # known in time for reply 3
    clock[0] = 1020.0
    s.first_sound()
    assert lines[-1].startswith("reply 3: first sound 1.00 s after the person stopped")


# ---- home tool (RESPEAKER-62) --------------------------------------------------------------
HOME_QUERY = {"mode": "query", "domain": "lock", "action": "state", "target": "Front Lock"}
HOME_ACT = {"mode": "act", "domain": "light", "action": "set", "area": "kitchen", "value": "50"}


def test_home_tool_schema_and_setting(monkeypatch, tmp_path):
    A = load(monkeypatch, tmp_path)
    assert A.HOME_WAIT == 15.0
    assert load(monkeypatch, tmp_path, ASSIST_HOME_WAIT_S="7.5").HOME_WAIT == 7.5
    decls = {d["name"]: d for d in A.TOOLS[0]["functionDeclarations"]}
    home = decls["home"]
    assert home["behavior"] == "NON_BLOCKING"
    params = home["parameters"]
    assert params["required"] == ["mode", "domain"]
    assert params["properties"]["mode"]["enum"] == ["query", "act"]
    for key in ("domain", "action", "target", "area", "value"):
        assert params["properties"][key]["type"] == "STRING"
    assert "home" in A.WAITS
    text = " ".join(A.instructions().split())
    assert "Use home for home devices" in text
    assert 'area="all"' in text


def test_home_tool_fake_ws_query_act_and_errors(monkeypatch, tmp_path):
    A = load(monkeypatch, tmp_path)
    r = run_tool(A, A.Session("hi"), {"id": "1", "name": "home", "args": HOME_QUERY})
    assert r == {"error": "The home hub is not connected to this speaker.", "scheduling": "WHEN_IDLE"}

    async def exercise():
        hub = A.HubLink("ws://127.0.0.1:1", "t")
        s = A.Session("hi", hub=hub)

        ws = FakeWS()
        await s.tool(ws, {"id": "2", "name": "home", "args": HOME_QUERY})
        assert ws.sent[-1]["toolResponse"]["functionResponses"][0]["response"] == {
            "error": "Home Assistant is not reachable right now.", "scheduling": "WHEN_IDLE"}

        hub.ws = FakeWS()
        await s.tool(ws, {"id": "3", "name": "home", "args": HOME_QUERY})
        assert ws.sent[-1]["toolResponse"]["functionResponses"][0]["response"] == {
            "error": "Home Assistant is not reachable right now.", "scheduling": "WHEN_IDLE"}

        hub.ha_ready = True
        await s.tool(ws, {"id": "4", "name": "home", "args": {"mode": "query", "domain": "  "}})
        assert ws.sent[-1]["toolResponse"]["functionResponses"][0]["response"] == {
            "error": "A Home Assistant domain is needed.", "scheduling": "WHEN_IDLE"}

        # query round-trip + whitespace/length normalization
        long_val = " x " * 120
        task = asyncio.create_task(s.tool(ws, {"id": "5", "name": "home", "args": {
            "mode": "weird", "domain": " sensor\n", "action": "state",
            "target": " Temp  Sensor ", "area": "", "value": long_val}}))
        for _ in range(50):
            if hub.ws.sent:
                break
            await asyncio.sleep(0.01)
        sent_msg = hub.ws.sent.pop(0)
        assert sent_msg["type"] == "home" and sent_msg["mode"] == "query"
        assert sent_msg["domain"] == "sensor" and sent_msg["target"] == "Temp Sensor"
        assert len(sent_msg["value"]) == 200
        rid = sent_msg["id"]
        hub.home_waiting.pop(rid).set_result({"type": "home_reply", "id": rid, "text": "It is 21 degrees."})
        await task
        assert ws.sent[-1]["toolResponse"]["functionResponses"][0]["response"] == {
            "result": "It is 21 degrees.", "from": "Home Assistant", "scheduling": "WHEN_IDLE"}

        # act error reply
        task = asyncio.create_task(s.tool(ws, {"id": "6", "name": "home", "args": HOME_ACT}))
        for _ in range(50):
            if hub.ws.sent:
                break
            await asyncio.sleep(0.01)
        sent_msg = hub.ws.sent.pop(0)
        assert sent_msg["mode"] == "act" and sent_msg["area"] == "kitchen" and sent_msg["value"] == "50"
        rid = sent_msg["id"]
        hub.home_waiting.pop(rid).set_result({"type": "home_reply", "id": rid, "error": "No matching lights."})
        await task
        assert ws.sent[-1]["toolResponse"]["functionResponses"][0]["response"] == {
            "error": "No matching lights.", "scheduling": "WHEN_IDLE"}

        # numeric 0 is preserved in normalization while booleans/None collapse to ""
        task = asyncio.create_task(s.tool(ws, {"id": "7", "name": "home", "args": {
            "mode": "act", "domain": "light", "action": "brightness", "target": "desk", "area": False, "value": 0}}))
        for _ in range(50):
            if hub.ws.sent:
                break
            await asyncio.sleep(0.01)
        sent_msg = hub.ws.sent.pop(0)
        assert sent_msg["value"] == "0" and sent_msg["area"] == ""
        rid = sent_msg["id"]
        hub.home_waiting.pop(rid).set_result({"type": "home_reply", "id": rid, "text": "Desk light off."})
        await task

    asyncio.run(exercise())


class StandInHomeHub:
    """Stand-in rsp-hub for Home Assistant RPC tests."""

    def __init__(self, delay=0.05, home_ready=True, frank_ready=False, drop_after=None):
        self.delay, self.home_ready, self.frank_ready = delay, home_ready, frank_ready
        self.drop_after = drop_after
        self.requests, self.replied, self.tasks = [], [], []
        self.ws = None

    async def handler(self, ws):
        self.ws = ws
        json.loads(await ws.recv())
        await ws.send(json.dumps({"type": "prefetch", "text": "", "frank": self.frank_ready,
                                  "home": self.home_ready}))
        async for raw in ws:
            m = json.loads(raw)
            if m.get("type") in ("home", "frank"):
                self.requests.append((time.time(), m))
                if self.drop_after is not None and len(self.requests) >= self.drop_after:
                    await ws.close()
                    return
                if m.get("type") == "home" and self.delay is not None:
                    self.tasks.append(asyncio.create_task(self.reply_home(ws, m)))

    async def reply_home(self, ws, m):
        await asyncio.sleep(self.delay)
        text = "The front lock is locked." if m["mode"] == "query" else "Set kitchen lights to 50 percent."
        await ws.send(json.dumps({"type": "home_reply", "id": m["id"], "text": text}))
        self.replied.append(time.time())


def converse_with_home(monkeypatch, tmp_path, on_text, on_response, hub, **env):
    pytest.importorskip("websockets")
    import websockets
    from websockets.asyncio.server import serve

    tap = FakeTap(0)
    seen = {"texts": [], "responses": [], "closed_at": None}
    reactions = []

    async def gemini(ws):
        json.loads(await ws.recv())
        await ws.send(json.dumps({"setupComplete": {}}))
        try:
            async for message in ws:
                m, now = json.loads(message), time.time()
                given = m.get("realtimeInput", {})
                if "text" in given:
                    seen["texts"].append((now, given["text"]))
                    reactions.append(asyncio.create_task(on_text(ws, len(seen["texts"]) - 1, given["text"])))
                elif "toolResponse" in m:
                    (r,) = m["toolResponse"]["functionResponses"]
                    seen["responses"].append((now, r))
                    reactions.append(asyncio.create_task(on_response(ws, r)))
        except websockets.ConnectionClosed:
            pass
        finally:
            seen["closed_at"] = time.time()

    async def main(A):
        async with serve(hub.handler, "127.0.0.1", 0) as hs, serve(gemini, "127.0.0.1", 0) as gs:
            A.GEMINI_URL = "ws://127.0.0.1:%d/" % gs.sockets[0].getsockname()[1]
            link = A.HubLink("ws://127.0.0.1:%d" % hs.sockets[0].getsockname()[1], "t")
            task = asyncio.create_task(link.run())
            for _ in range(100):
                await asyncio.sleep(0.02)
                if link.ws is not None and link.ha_ready == hub.home_ready:
                    break
            mic = A.Mic(tap.addr)
            await asyncio.wait_for(A.converse("turn on the kitchen lights", mic=mic, hub=link), 20)
            seen["ha_ready"] = link.ha_ready
            seen["home_waiting"] = dict(link.home_waiting)
            task.cancel()
            for t in reactions + hub.tasks:
                t.cancel()
            await asyncio.gather(task, *reactions, *hub.tasks, return_exceptions=True)

    monkeypatch.setenv("PATH", f"{fake_aplay(tmp_path)}{os.pathsep}{os.environ['PATH']}")
    A = load(monkeypatch, tmp_path, ASSIST_TAP=tap.addr, ASSIST_WARM_S="0", ASSIST_SEARCH="0", **env)
    try:
        asyncio.run(main(A))
    finally:
        tap.srv.close()
    return A, seen


def test_home_end_to_end_roundtrip_keeps_session_open_without_frank_note(monkeypatch, tmp_path):
    """toolCall -> HubLink home -> home_reply -> toolResponse(WHEN_IDLE); open call holds past
    ASSIST_IDLE and does not emit Frank's SLOW_NOTE. The act comes after the query's spoken reply,
    so with ASSIST_TOOLS_NAME=always its turn has the name in Google's transcript."""
    hub = StandInHomeHub(delay=1.6, home_ready=True)

    async def on_text(ws, n, text):
        if n == 0:
            await speak(ws, 0.2)
            await call(ws, "h1", "home", HOME_QUERY)
            await complete(ws)

    async def on_response(ws, r):
        if r["name"] == "home" and r["id"] == "h1":
            await piece(ws, "computer and set them to half")
            await call(ws, "h2", "home", HOME_ACT)
            await complete(ws)
        elif r["name"] == "home" and r["id"] == "h2":
            await speak(ws, 0.2)
            await call(ws, "e", "end_conversation")
            await complete(ws)

    A, seen = converse_with_home(monkeypatch, tmp_path, on_text, on_response, hub,
                                 ASSIST_IDLE="1", ASSIST_FRANK_SLOW_S="0.4", ASSIST_HOME_WAIT_S="5")
    assert [text for _, text in seen["texts"]] == ["turn on the kitchen lights"]
    home_resps = [r for _, r in seen["responses"] if r["name"] == "home"]
    assert len(home_resps) == 2
    assert home_resps[0]["response"] == {
        "result": "The front lock is locked.", "from": "Home Assistant", "scheduling": "WHEN_IDLE"}
    assert home_resps[1]["response"] == {
        "result": "Set kitchen lights to 50 percent.", "from": "Home Assistant", "scheduling": "WHEN_IDLE"}
    assert seen["home_waiting"] == {}


@pytest.mark.parametrize("case", ["not_ready", "timeout"])
def test_home_unavailable_and_timeout_errors(monkeypatch, tmp_path, case):
    hub = StandInHomeHub(delay=None if case == "timeout" else 0.05, home_ready=(case != "not_ready"))

    async def on_text(ws, n, text):
        if n == 0:
            await call(ws, "h", "home", HOME_QUERY)
            await complete(ws)

    async def on_response(ws, r):
        if r["name"] == "home":
            await call(ws, "e", "end_conversation")
            await complete(ws)

    A, seen = converse_with_home(monkeypatch, tmp_path, on_text, on_response, hub,
                                 ASSIST_IDLE="5", ASSIST_HOME_WAIT_S="0.15", ASSIST_FRANK_SLOW_S="0")
    (resp,) = [r["response"] for _, r in seen["responses"] if r["name"] == "home"]
    expected = ("Home Assistant is not reachable right now."
                if case == "not_ready" else "Home Assistant did not answer in time.")
    assert resp == {"error": expected, "scheduling": "WHEN_IDLE"}
    assert seen["home_waiting"] == {}


def test_home_disconnect_and_prefetch_reset(monkeypatch, tmp_path):
    """Hub disconnect resets ha_ready and resolves home_waiting separately from Frank's waiting;
    prefetch with home=False turns ha_ready back off."""
    pytest.importorskip("websockets")
    from websockets.asyncio.server import serve

    A = load(monkeypatch, tmp_path)
    hub = StandInHomeHub(delay=None, home_ready=True, frank_ready=True, drop_after=2)

    async def main():
        async with serve(hub.handler, "127.0.0.1", 0) as hs:
            link = A.HubLink("ws://127.0.0.1:%d" % hs.sockets[0].getsockname()[1], "t")
            task = asyncio.create_task(link.run())
            for _ in range(100):
                await asyncio.sleep(0.02)
                if link.ha_ready and link.frank:
                    break
            assert link.ha_ready and link.frank

            await hub.ws.send(json.dumps({"type": "prefetch", "text": "", "frank": True, "home": False}))
            for _ in range(100):
                await asyncio.sleep(0.02)
                if not link.ha_ready:
                    break
            assert not link.ha_ready and link.frank

            await hub.ws.send(json.dumps({"type": "prefetch", "text": "", "frank": True, "home": True}))
            for _ in range(100):
                await asyncio.sleep(0.02)
                if link.ha_ready:
                    break

            home_call = asyncio.create_task(link.ask_home(HOME_QUERY, wait=5))
            frank_call = asyncio.create_task(link.ask_frank("ask", "hello", wait=5))
            with pytest.raises(RuntimeError, match="The connection to the home hub was lost."):
                await home_call
            with pytest.raises(RuntimeError, match="The connection to Frank was lost."):
                await frank_call
            assert not link.ha_ready
            assert link.home_waiting == {} and link.waiting == {}
            task.cancel()
            await asyncio.gather(task, return_exceptions=True)

    asyncio.run(main())


def test_home_cancellation_and_goodbye_end_waits(monkeypatch, tmp_path, capsys):
    """toolCallCancellation cancels an open home task and leaves a full idle window;
    end_conversation cancels an open home call via end_waits()."""
    A = load(monkeypatch, tmp_path, ASSIST_IDLE="1", ASSIST_FRANK_SLOW_S="0")
    box = {}

    class Hub:
        async def ask_home(self, args, wait=None):
            await asyncio.Event().wait()

        def send(self, m):
            pass

    class Gemini(FakeWS):
        async def __aiter__(self):
            s = box["session"]
            yield json.dumps({"toolCall": {"functionCalls": [{"id": "h", "name": "home", "args": HOME_QUERY}]}})
            await asyncio.sleep(1.3)
            yield json.dumps({"toolCallCancellation": {"ids": ["h"]}})
            box["idle_after_cancel"] = not s.pending and time.monotonic() - s.active > A.IDLE
            box["waits_after_cancel"] = dict(s.waits)
            yield json.dumps({"toolCall": {"functionCalls": [{"id": "h2", "name": "home", "args": HOME_ACT}]}})
            await asyncio.sleep(0.05)
            yield json.dumps({"toolCall": {"functionCalls": [{"id": "e", "name": "end_conversation", "args": {}}]}})

    async def main():
        s = box["session"] = A.Session("hi", hub=Hub())
        s.ws, s.closed_error = Gemini(), ConnectionError
        await s.receive(s.ws)
        await asyncio.sleep(0.05)
        return s

    s = asyncio.run(main())
    assert box["idle_after_cancel"] is False
    assert box["waits_after_cancel"] == {}
    assert s.pending == {} and s.waits == {}
    assert "home: cancelled, the conversation ended (" in capsys.readouterr().err


def test_hub_pcm_playback_scales_gain_and_handles_played_stopped_and_bad_chunks(monkeypatch, tmp_path):
    """16 kHz hub PCM playback clamps gain <= 0.65 (preserving odd-byte framing), emits playing -> played,
    supports play_stop -> stopped, and reports failed on invalid base64 chunks."""
    tone = np.full(1600, 32767, dtype="<i2").tobytes()
    split = len(tone) // 2 + 1  # deliberate odd byte split across two play_chunk messages

    async def script(A, hub, tap, sse):
        await hub.ws.send(json.dumps({"type": "play_start", "id": "p1", "chime": True, "announce": True}))
        await until(lambda: hub.of("play_result", id="p1", outcome="playing"))
        await hub.ws.send(json.dumps({"type": "play_chunk", "id": "p1",
                                      "pcm_b64": base64.b64encode(tone[:split]).decode()}))
        await hub.ws.send(json.dumps({"type": "play_chunk", "id": "p1",
                                      "pcm_b64": base64.b64encode(tone[split:]).decode()}))
        await hub.ws.send(json.dumps({"type": "play_end", "id": "p1"}))
        await until(lambda: hub.of("play_result", id="p1", outcome="played"))

        await hub.ws.send(json.dumps({"type": "play_start", "id": "p2", "chime": False, "announce": True}))
        long_pcm = np.full(8000, 20000, dtype="<i2").tobytes()
        await hub.ws.send(json.dumps({"type": "play_chunk", "id": "p2",
                                      "pcm_b64": base64.b64encode(long_pcm).decode()}))
        await until(lambda: hub.of("play_result", id="p2", outcome="playing"))
        await hub.ws.send(json.dumps({"type": "play_stop", "id": "p2"}))
        await until(lambda: hub.of("play_result", id="p2", outcome="stopped"))

        await hub.ws.send(json.dumps({"type": "play_start", "id": "p3", "chime": False, "announce": False}))
        await hub.ws.send(json.dumps({"type": "play_chunk", "id": "p3", "pcm_b64": "!!!not-base64!!!"}))
        await until(lambda: hub.of("play_result", id="p3", outcome="failed"))
        await until(lambda: [m["state"] for _, m in hub.of("board_state")][-1] == "idle")

    A, hub, played = run_board(monkeypatch, tmp_path, script, StartingGemini(), ASSIST_GAIN="0.95")
    assert A.GAIN == 0.65 and A.current_gain() == 0.65
    assert has(played, pcm(A, A.START_CHIME))
    assert np.abs(played).max() <= int(32767 * 0.65) + 1
    assert np.abs(played).max() >= 19000
    assert [m["outcome"] for _, m in hub.of("play_result", id="p1")] == ["playing", "played"]
    assert [m["outcome"] for _, m in hub.of("play_result", id="p2")] == ["playing", "stopped"]
    assert [m["outcome"] for _, m in hub.of("play_result", id="p3")] == ["failed"]
    assert [m["state"] for _, m in hub.of("board_state")][:4] == ["playing", "idle", "playing", "idle"]


def test_hub_playback_suppresses_wakes_until_finished(monkeypatch, tmp_path):
    """Wakes during hub playback or with end_at <= playback end are ignored; a fresh wake works."""
    g = StartingGemini(bye=True)
    pcm_chunk = base64.b64encode(np.full(1600, 12000, dtype="<i2").tobytes()).decode()

    async def script(A, hub, tap, sse):
        await hub.ws.send(json.dumps({"type": "play_start", "id": "pw", "chime": False, "announce": True}))
        await hub.ws.send(json.dumps({"type": "play_chunk", "id": "pw", "pcm_b64": pcm_chunk}))
        await until(lambda: hub.of("play_result", id="pw", outcome="playing"))
        sse.push("utterance", {"text": "computer announce echo", "end_at": time.time()})
        await asyncio.sleep(0.1)
        assert g.conns == []

        await hub.ws.send(json.dumps({"type": "play_end", "id": "pw"}))
        await until(lambda: hub.of("play_result", id="pw", outcome="played"))
        ended_at = hub.of("play_result", id="pw", outcome="played")[0][0]
        sse.push("utterance", {"text": "computer stale tail", "end_at": ended_at - 0.1})
        await asyncio.sleep(0.1)
        assert g.conns == []

        sse.push("utterance", {"text": "computer hello there", "end_at": time.time() + 0.05})
        await until(lambda: closed(hub, 1), timeout=4)

    A, hub, _ = run_board(monkeypatch, tmp_path, script, g, ASSIST_IDLE="0.8")
    assert len(g.conns) == 1
    assert g.conns[0]["texts"][0][1] == A.wake_note("computer hello there")


def test_play_start_returns_busy_during_session_or_when_muted(monkeypatch, tmp_path):
    """play_start during an active Gemini session or when muted returns busy without disturbing audio."""
    g = StartingGemini(bye=False)

    async def script(A, hub, tap, sse):
        sse.push("utterance", {"text": "computer check status", "end_at": time.time()})
        await until(lambda: len(g.conns) == 1)
        await hub.ws.send(json.dumps({"type": "play_start", "id": "pb1", "chime": False, "announce": True}))
        await until(lambda: hub.of("play_result", id="pb1"))
        assert hub.of("play_result", id="pb1")[0][1] == {"type": "play_result", "id": "pb1", "outcome": "busy"}
        await until(lambda: closed(hub, 1), timeout=4)

        await hub.ws.send(json.dumps({"type": "board_set", "id": "m1", "mute": True}))
        await until(lambda: hub.of("board_set_ack", id="m1"))
        await hub.ws.send(json.dumps({"type": "play_start", "id": "pb2", "chime": False, "announce": True}))
        await until(lambda: hub.of("play_result", id="pb2"))
        assert hub.of("play_result", id="pb2")[0][1] == {"type": "play_result", "id": "pb2", "outcome": "busy"}

    run_board(monkeypatch, tmp_path, script, g, ASSIST_IDLE="0.8")


def test_home_start_listen_true_and_false_isolated_from_frank(monkeypatch, tmp_path):
    """from=home starts support listen=True (tools, 20s idle) and listen=False (silent mic,
    no barge-in, prompt close without END_CHIME), without linking session open to Frank."""
    pytest.importorskip("websockets")
    from websockets.asyncio.server import serve

    class HomeStartHub(StartingHub):
        async def handler(self, ws):
            self.hello = json.loads(await ws.recv())
            await ws.send(json.dumps({"type": "prefetch", "text": "", "frank": True, "home": True}))
            self.ws = ws
            async for raw in ws:
                m = json.loads(raw)
                self.got.append((time.time(), m))
                if m.get("type") == "home":
                    await ws.send(json.dumps({"type": "home_reply", "id": m["id"], "text": "Front door locked."}))

    class HomeGemini(StartingGemini):
        async def answer(self, ws):
            await ws.send(json.dumps({"serverContent": {"inputTranscription": {"text": "lock it"}}}))
            await call(ws, "h1", "home", {"mode": "query", "domain": "lock", "action": "status"})

        async def handler(self, ws):
            import websockets
            c = {"opened": time.time(), "texts": [], "mic": [], "responses": [], "sound_at": None,
                 "closed_at": None, "answered": False}
            self.conns.append(c)
            json.loads(await ws.recv())
            await ws.send(json.dumps({"setupComplete": {}}))
            tasks = []
            try:
                async for message in ws:
                    m, now = json.loads(message), time.time()
                    given = m.get("realtimeInput", {})
                    if "text" in given:
                        c["texts"].append((now, given["text"]))
                        tasks.append(asyncio.create_task(self.say(ws, c, 0.25, delay=0.05)))
                    elif "audio" in given:
                        peak = int(np.abs(audio_of(m)).max())
                        c["mic"].append((now, peak))
                        if peak == PERSON and not c["answered"]:
                            c["answered"] = True
                            tasks.append(asyncio.create_task(self.answer(ws)))
                    elif "toolResponse" in m:
                        (r,) = m["toolResponse"]["functionResponses"]
                        c["responses"].append((now, r))
                        if r["name"] == "home":
                            await call(ws, "bye", "end_conversation")
                            tasks.append(asyncio.create_task(self.say(ws, c, 0.15, delay=0.02)))
            except websockets.ConnectionClosed:
                pass
            finally:
                for t in tasks:
                    t.cancel()
                if tasks:
                    await asyncio.gather(*tasks, return_exceptions=True)
                c["closed_at"] = time.time()

    def run_case(listen_val, chime_env):
        sub = tmp_path / str(listen_val)
        sub.mkdir()
        tap, sse, hub, g = FakeTap(PERSON if not listen_val else ROOM), FakeEvents(), HomeStartHub(), HomeGemini()
        monkeypatch.setenv("PATH", f"{fake_aplay(sub)}{os.pathsep}{os.environ['PATH']}")
        A = load(monkeypatch, sub, ASSIST_TAP=tap.addr, ASSIST_EVENTS=sse.url,
                 ASSIST_SEARCH="0", ASSIST_WARM_S="0", ASSIST_GAIN="0.6", ASSIST_CHIME=chime_env,
                 ASSIST_IDLE="8", ASSIST_BARGE="1", **{"ASSIST_HUB_TOKEN": "t"})
        async def main():
            async with serve(hub.handler, "127.0.0.1", 0) as hs, serve(g.handler, "127.0.0.1", 0) as gs:
                A.GEMINI_URL = "ws://127.0.0.1:%d/" % gs.sockets[0].getsockname()[1]
                A.HUB = "ws://127.0.0.1:%d" % hs.sockets[0].getsockname()[1]
                board = asyncio.create_task(A.serve())
                try:
                    await until(lambda: hub.ws is not None)
                    await hub.ws.send(json.dumps({"type": "start", "id": "bad", "from": "home",
                                                  "text": "x", "listen": "nope", "expires_in": 5}))
                    await until(lambda: hub.of("start_result", id="bad"))
                    payload = {"type": "start", "id": "hs1", "from": "home", "text": "Garage is open",
                               "listen": listen_val, "prompt": "Keep it brief.", "expires_in": 5}
                    await hub.ws.send(json.dumps(payload))
                    await until(lambda: hub.of("start_result", id="hs1", outcome="speaking"))
                    if listen_val:
                        tap.level = PERSON
                    else:
                        sse.push("speech_start", {})
                    await until(lambda: closed(hub, 1), timeout=4)
                    return time.time()
                finally:
                    board.cancel()
                    await asyncio.gather(board, return_exceptions=True)
        try:
            asyncio.run(main())
        finally:
            sse.close()
            tap.srv.close()
        played_p = sub / "played.raw"
        played = np.frombuffer(played_p.read_bytes() if played_p.exists() else b"", "<i2")
        return A, hub, g, played

    A1, hub1, g1, _ = run_case(True, "0")
    assert hub1.of("start_result", id="bad")[0][1]["outcome"] == "failed"
    opened1 = hub1.of("session", state="open")[0][1]
    assert "start" not in opened1
    assert "Keep it brief." in g1.conns[0]["texts"][0][1]
    assert g1.conns[0]["responses"][0][1]["response"]["result"] == "Front door locked."

    A2, hub2, g2, played2 = run_case(False, "1")
    opened2 = hub2.of("session", state="open")[0][1]
    assert "start" not in opened2
    assert all(p == 0 for _, p in g2.conns[0]["mic"])
    assert (g2.conns[0]["closed_at"] - g2.conns[0]["opened"]) < 3.0
    assert has(played2, pcm(A2, A2.START_CHIME))
    assert not has(played2, pcm(A2, A2.END_CHIME))


def test_board_controls_mute_state_transitions_and_room_telemetry(monkeypatch, tmp_path):
    """board_set persists controls cleanly, mute blocks wake/starts, set_model updates board_state,
    and room_activity carries only speech/azimuth telemetry with zero transcript text."""
    g = StartingGemini(bye=True)

    async def script(A, hub, tap, sse):
        await hub.ws.send(json.dumps({"type": "board_set", "id": "b1", "default_model": "opus",
                                      "mute": True, "chime": True, "gain": 0.9}))
        await until(lambda: hub.of("board_set_ack", id="b1"))
        assert hub.of("board_set_ack", id="b1")[0][1] == {"type": "board_set_ack", "id": "b1", "ok": True}
        st = hub.of("board_state")[-1][1]
        assert (st["default_model"], st["mute"], st["chime"], st["gain"]) == ("opus", True, True, 0.65)

        await hub.ws.send(json.dumps({"type": "board_set", "id": "b2", "default_model": "unknown-model"}))
        await until(lambda: hub.of("board_set_ack", id="b2"))
        assert hub.of("board_set_ack", id="b2")[0][1] == {
            "type": "board_set_ack", "id": "b2", "ok": False, "error": "Unknown model."}

        sse.push("utterance", {"text": "computer hello there", "end_at": time.time()})
        await hub.start("ms1", text="From Frank")
        await hub.ws.send(json.dumps({"type": "start", "id": "ms2", "from": "home",
                                      "text": "From HA", "expires_in": 5}))
        await until(lambda: hub.of("start_result", id="ms2"))
        assert hub.of("start_result", id="ms1")[0][1]["outcome"] == "busy"
        assert hub.of("start_result", id="ms2")[0][1]["outcome"] == "busy"
        assert g.conns == []

        sse.push("speech_start", {"az": 365})
        sse.push("speech_dir", {"azimuth": -30})
        sse.push("speech_end", {"az": 180.4, "text": "private room words"})
        await until(lambda: len(hub.of("room_activity")) == 3)

        await hub.ws.send(json.dumps({"type": "board_set", "id": "b3", "mute": False, "chime": False}))
        await until(lambda: hub.of("board_set_ack", id="b3"))
        sse.push("utterance", {"text": "computer good evening", "end_at": time.time()})
        await until(lambda: closed(hub, 1), timeout=4)

    A, hub, _ = run_board(monkeypatch, tmp_path, script, g, ASSIST_IDLE="0.8")
    activities = [m for _, m in hub.of("room_activity")]
    assert activities == [
        {"type": "room_activity", "speech": True, "az": 5},
        {"type": "room_activity", "az": 330},
        {"type": "room_activity", "speech": False, "az": 180},
    ]
    for _, m in hub.of("room_activity") + hub.of("board_state"):
        assert "text" not in m
    assert hub.of("heard", text="computer hello there") == []
    assert hub.of("heard", text="private room words") == []
    states = [m["state"] for _, m in hub.of("board_state")]
    assert "listening" in states and "speaking" in states and states[-1] == "idle"
    assert states.index("listening") < states.index("speaking")
    assert A.load_state()["model"] == "opus" and A.load_state()["gain"] == 0.65

    ws = FakeWS()
    s = A.Session("hi", hub=A.HubLink("ws://127.0.0.1:1", "t"))
    sent = []
    s.hub.send = sent.append
    asyncio.run(s.tool(ws, {"id": "sm1", "name": "set_model", "args": {"model": "gpt"}}))
    assert any(m.get("type") == "board_state" and m.get("default_model") == "gpt" for m in sent)


# ---- stopping at once: mute and dismissals ------------------------------------------------
STORY = "computer tell me a long story about the sea"     # an invented wake sentence


def played_now(raw):
    """The samples the fake aplay has played so far."""
    data = raw.read_bytes() if raw.exists() else b""
    return np.frombuffer(data[:len(data) & ~1], "<i2")


def reply_runs(A, x):
    """Where the stand-in Gemini's reply sounds in the played samples x: windows of 10 samples all at
    its level after the gain (a chime never stays near one level that long)."""
    level = round(3000 * A.current_gain())
    near = (np.abs(x.astype(np.int64) - level) <= 50).astype(np.int64)
    if len(near) < 10:
        return np.zeros(0, bool)
    return np.convolve(near, np.ones(10, np.int64), "valid") == 10


def recording(A):
    """Keep every Session the board makes."""
    made = []

    class Recorded(A.Session):
        def __init__(self, *a, **k):
            super().__init__(*a, **k)
            made.append(self)
    A.Session = Recorded
    return made


def words_of(text):
    return {w.lower() for w in re.findall(r"[^\W_]+", text)}


def test_a_dismissal_is_a_short_sentence_with_a_stop_word_or_the_name_and_one(monkeypatch, tmp_path):
    A = load(monkeypatch, tmp_path)
    for text in ["stop", "Stop!", "not now", "OK, shut up.", "please go away now", "cancel that",
                 "enough", "Computer, not you.", "computer please be quiet for a little while now",
                 "that is quite enough for today computer thank you"]:
        assert A.is_dismissal(text), text
    for text in ["", "keep going and do not stop now", "stopping", "the cancellation fee", "now not",
                 "shut the door up", "not you know what I mean", "computer what happens to the ship",
                 "the player could stop it"]:
        assert not A.is_dismissal(text), text
    A = load(monkeypatch, tmp_path, ASSIST_STOP_WORDS="hush, , be still,")
    assert A.STOP_WORDS == [("hush",), ("be", "still")]
    assert A.is_dismissal("Hush.") and A.is_dismissal("be still please")
    assert not A.is_dismissal("stop") and not A.is_dismissal("be quiet and still")


def test_mute_during_a_reply_stops_it_at_once_without_the_chime_and_wakes_nothing_until_unmuted(
        monkeypatch, tmp_path, capsys):
    g = StartingGemini(reply=[10.0, 0.5])
    raw = tmp_path / "played.raw"
    seen = {}

    async def script(A, hub, tap, sse):
        sse.push("utterance_early", {"text": STORY, "end_at": time.time()})
        await until(lambda: reply_runs(A, played_now(raw)).any())
        await asyncio.sleep(0.5)                          # the reply plays
        seen["muted_at"] = time.time()
        await hub.ws.send(json.dumps({"type": "board_set", "id": "m1", "mute": True}))
        await until(lambda: hub.of("board_set_ack", id="m1"))
        await asyncio.sleep(0.1)
        seen["mic"] = len(g.conns[0]["mic"])
        await asyncio.sleep(0.4)
        seen["played"] = len(played_now(raw))
        await until(lambda: closed(hub), timeout=2)
        await asyncio.sleep(1.0)
        seen["before"] = len(played_now(raw))
        sse.push("utterance", {"text": "computer are you there", "end_at": time.time()})
        await asyncio.sleep(1.0)
        assert len(g.conns) == 1                          # muted: the wake does nothing
        await hub.ws.send(json.dumps({"type": "board_set", "id": "m2", "mute": False}))
        await until(lambda: hub.of("board_set_ack", id="m2"))
        sse.push("utterance", {"text": "computer are you there", "end_at": time.time()})
        await until(lambda: len(g.conns) == 2 and g.conns[1]["sound_at"] is not None)

    A, hub, played = run_board(monkeypatch, tmp_path, script, g, ASSIST_CHIME="1")
    muted_at = seen["muted_at"]
    assert hub.of("board_set_ack", id="m1")[0][1] == {"type": "board_set_ack", "id": "m1", "ok": True}
    assert hub.of("session", state="closed")[0][0] - muted_at < 0.5
    idle = [t for t, m in hub.of("board_state") if t > muted_at and m["mute"] is True and m["state"] == "idle"]
    assert idle and idle[0] - muted_at < 0.5
    assert not reply_runs(A, played[seen["played"]:seen["before"]]).any()   # nothing more after 0.5 s
    assert 0.3 < reply_runs(A, played[:seen["before"]]).sum() / 16000 < 2.5
    assert not has(played[:seen["before"]], pcm(A, A.END_CHIME))
    first = g.conns[0]
    assert len(first["mic"]) == seen["mic"]                # Gemini got no audio after the mute
    assert first["closed_at"] - muted_at < 0.5
    err = capsys.readouterr().err
    assert err.count("session: stopped (muted)") == 1


def test_mute_while_a_frank_call_is_open_ends_the_conversation_and_cancels_the_call(monkeypatch, tmp_path, capsys):
    g = StartingGemini(answer="computer " + ANSWER)      # a follow-up that reaches Frank says the name
    seen = {}

    async def script(A, hub, tap, sse):
        sse.push("utterance_early", {"text": "computer I have a question for frank", "end_at": time.time()})
        await until(lambda: g.conns and g.conns[0]["sound_at"] is not None)
        await asyncio.sleep(1.2)                          # the reply has played
        tap.level = PERSON                                # the person answers; the model calls frank
        await until(lambda: hub.requests)
        tap.level = ROOM
        await asyncio.sleep(0.5)                          # nothing plays; Frank has not answered
        seen["played"] = len(played_now(tmp_path / "played.raw"))
        seen["muted_at"] = time.time()
        await hub.ws.send(json.dumps({"type": "board_set", "id": "m1", "mute": True}))
        await until(lambda: closed(hub), timeout=2)
        await asyncio.sleep(0.5)

    A, hub, played = run_board(monkeypatch, tmp_path, script, g, hub_delay=None, ASSIST_CHIME="1")
    assert hub.of("session", state="closed")[0][0] - seen["muted_at"] < 0.5
    assert len(hub.requests) == 1
    assert g.conns[0]["responses"] == []                  # the call was cancelled, never answered
    assert not has(played, pcm(A, A.END_CHIME))
    assert not (np.abs(played[seen["played"]:]) > 1000).any()
    assert "session: stopped (muted); 1 open call cancelled" in capsys.readouterr().err


@pytest.mark.parametrize("kind,text", [
    ("utterance_early", "stop"),
    ("utterance", "stop"),
    ("utterance_early", "not now"),
    ("utterance", "computer please be quiet for a little while now"),
])
def test_a_dismissal_stops_the_reply_and_ends_the_conversation_with_the_chime(
        monkeypatch, tmp_path, capsys, kind, text):
    g = StartingGemini(reply=10.0)
    raw = tmp_path / "played.raw"
    seen = {}

    async def script(A, hub, tap, sse):
        sse.push("utterance_early", {"text": STORY, "end_at": time.time()})
        await until(lambda: reply_runs(A, played_now(raw)).any())
        await asyncio.sleep(0.5)
        seen["said_at"] = time.time()
        sse.push(kind, {"text": text, "end_at": time.time() - 0.2})
        await asyncio.sleep(0.5)
        seen["played"] = len(played_now(raw))
        await until(lambda: closed(hub), timeout=2)
        await asyncio.sleep(0.3)

    A, hub, played = run_board(monkeypatch, tmp_path, script, g, ASSIST_CHIME="1")
    assert not reply_runs(A, played[seen["played"]:]).any()     # the reply stopped within 0.5 s
    assert reply_runs(A, played).sum() / 16000 < 2.5
    assert has(played[seen["played"] - 8000:], pcm(A, A.END_CHIME))
    assert hub.of("session", state="closed")[0][0] - seen["said_at"] < 1.5
    assert len(g.conns) == 1 and len(hub.of("session", state="open")) == 1
    err = capsys.readouterr().err
    (line,) = [ln for ln in err.splitlines() if "dismissed" in ln]
    assert line == "session: stopped (dismissed)"
    assert not words_of(text) & words_of(line)
    assert not re.search(r"\b%s\b" % re.escape(text), err, re.I)


def test_a_long_sentence_with_a_stop_word_or_the_name_alone_does_not_end_the_conversation(
        monkeypatch, tmp_path, capsys):
    g = StartingGemini(reply=10.0)
    raw = tmp_path / "played.raw"

    async def script(A, hub, tap, sse):
        made = recording(A)
        sse.push("utterance_early", {"text": STORY, "end_at": time.time()})
        await until(lambda: reply_runs(A, played_now(raw)).any())
        (s,) = made
        woke = s.name_at
        assert woke is not None
        sse.push("utterance", {"text": "keep going and do not stop now", "end_at": time.time()})
        await asyncio.sleep(0.3)
        assert s.name_at == woke                          # no name in it
        sse.push("utterance_early", {"text": "computer what happens to the ship", "end_at": time.time()})
        await until(lambda: s.name_at > woke)
        n = len(played_now(raw))
        await asyncio.sleep(1.0)
        assert reply_runs(A, played_now(raw)[n:]).sum() > 0.8 * 16000   # the reply goes on
        assert not closed(hub) and s.stopped is None
        sse.push("utterance_early", {"text": "stop", "end_at": time.time()})   # it was still open
        await until(lambda: closed(hub), timeout=2)

    A, hub, played = run_board(monkeypatch, tmp_path, script, g, ASSIST_CHIME="1")
    assert len(g.conns) == 1 and len(hub.of("session", state="open")) == 1
    assert [text for _, text in g.conns[0]["texts"]] == [A.wake_note(STORY)]
    assert capsys.readouterr().err.count("session: stopped (dismissed)") == 1


def test_the_wake_sentence_does_not_dismiss_its_own_conversation(monkeypatch, tmp_path, capsys):
    """Its final transcript comes during the conversation: what was said before the board's first
    sound is not a dismissal, even with the name and a stop word."""
    g = StartingGemini(reply=10.0)
    raw = tmp_path / "played.raw"
    seen = {}

    async def script(A, hub, tap, sse):
        made = recording(A)
        now = time.time()
        sse.push("utterance_early", {"text": "computer cancel the timer", "end_at": now - 0.6})
        await until(lambda: reply_runs(A, played_now(raw)).any())
        (s,) = made
        seen["first_sound_at"] = s.first_sound_at
        sse.push("utterance", {"text": "computer cancel the timer for the pasta", "end_at": now - 0.1})
        n = len(played_now(raw))
        await asyncio.sleep(1.0)
        assert reply_runs(A, played_now(raw)[n:]).sum() > 0.8 * 16000
        assert not closed(hub) and s.stopped is None
        sse.push("utterance", {"text": "computer cancel", "end_at": time.time()})   # after the first sound
        await until(lambda: closed(hub), timeout=2)

    run_board(monkeypatch, tmp_path, script, g, ASSIST_CHIME="1")
    assert seen["first_sound_at"] > g.conns[0]["opened"]
    assert capsys.readouterr().err.count("session: stopped (dismissed)") == 1


def test_a_start_that_is_still_silent_is_not_dismissed(monkeypatch, tmp_path, capsys):
    g = StartingGemini(silent=True)
    seen = {}

    async def script(A, hub, tap, sse):
        seen["at"] = await hub.start("s1", expires_in=2)
        await until(lambda: g.conns and g.conns[0]["texts"])
        sse.push("utterance_early", {"text": "stop", "end_at": time.time()})
        sse.push("utterance", {"text": "computer stop", "end_at": time.time()})
        await until(lambda: hub.of("start_result", id="s1"), timeout=5)
        await until(lambda: closed(hub))

    A, hub, played = run_board(monkeypatch, tmp_path, script, g)
    assert [m["outcome"] for _, m in hub.of("start_result", id="s1")] == ["failed"]
    assert hub.of("session", state="closed")[0][0] - seen["at"] > 1.8    # it ran until its time was up
    assert "dismissed" not in capsys.readouterr().err


def test_a_stop_word_with_no_conversation_does_nothing(monkeypatch, tmp_path, capsys):
    g = StartingGemini()

    async def script(A, hub, tap, sse):
        sse.push("utterance_early", {"text": "stop", "end_at": time.time()})
        sse.push("utterance", {"text": "stop", "end_at": time.time()})
        sse.push("utterance", {"text": "not now", "end_at": time.time()})
        await asyncio.sleep(1.0)

    A, hub, played = run_board(monkeypatch, tmp_path, script, g)
    assert g.conns == [] and hub.of("session") == []
    assert "session:" not in capsys.readouterr().err


def test_mute_stops_a_playback_from_the_hub(monkeypatch, tmp_path):
    chunk = base64.b64encode(np.full(16000 * 5, 12000, "<i2").tobytes()).decode()
    raw = tmp_path / "played.raw"
    seen = {}

    async def script(A, hub, tap, sse):
        await hub.ws.send(json.dumps({"type": "play_start", "id": "p1", "chime": False, "announce": True}))
        await hub.ws.send(json.dumps({"type": "play_chunk", "id": "p1", "pcm_b64": chunk}))
        await until(lambda: hub.of("play_result", id="p1", outcome="playing"))
        await until(lambda: (played_now(raw) == 7800).sum() > 8000)
        seen["muted_at"] = time.time()
        await hub.ws.send(json.dumps({"type": "board_set", "id": "m1", "mute": True}))
        await until(lambda: hub.of("board_set_ack", id="m1"))
        await asyncio.sleep(0.5)
        seen["played"] = len(played_now(raw))
        await until(lambda: hub.of("play_result", id="p1", outcome="stopped"), timeout=2)
        await asyncio.sleep(0.5)

    A, hub, played = run_board(monkeypatch, tmp_path, script, StartingGemini())
    assert hub.of("play_result", id="p1", outcome="stopped")[0][0] - seen["muted_at"] < 0.5
    assert hub.of("board_set_ack", id="m1")[0][1]["ok"] is True
    assert not (played[seen["played"]:] == 7800).any()
    assert (played == 7800).sum() / 16000 < 2.5
    assert [m["state"] for _, m in hub.of("board_state")][-1] == "idle"
    assert A.load_state()["mute"] is True


def test_a_stopped_session_sends_and_plays_nothing_more(monkeypatch, tmp_path, capsys):
    A = load(monkeypatch, tmp_path)

    class Player:
        def __init__(self):
            self.written, self.stops = [], 0

        def write(self, pcm):
            self.written.append(pcm)

        def stop(self):
            self.stops += 1

    class Stream(FakeWS):
        """Gemini's side: a reply and a tool call, already received when the session stops."""
        def __init__(self, messages):
            super().__init__()
            self.messages = messages

        def __aiter__(self):
            return self

        async def __anext__(self):
            if not self.messages:
                raise StopAsyncIteration
            return json.dumps(self.messages.pop(0))

    async def main():
        s = A.Session("hi")
        s.player = Player()
        call = asyncio.create_task(asyncio.sleep(30))
        s.pending["c1"] = call
        s.stop("muted", chime=False)
        s.stop("dismissed")                               # once stopped, it stays stopped for that reason
        assert s.done.is_set() and s.stopped == "muted" and not s.end_chime and s.player.stops == 2
        await asyncio.sleep(0)
        assert call.cancelled()
        ws = Stream([{"serverContent": {"modelTurn": {"parts": [{"inlineData": {"data": "AAAA"}}]}}},
                     {"toolCall": {"functionCalls": [{"id": "c2", "name": "home", "args": {}}]}}])
        await s.send(ws, {"realtimeInput": {"text": "more"}})
        await s.receive(ws)
        assert ws.sent == [] and s.player.written == [] and "c2" not in s.pending

    asyncio.run(main())
    assert capsys.readouterr().err.splitlines() == ["session: stopped (muted); 1 open call cancelled"]


def test_mute_while_the_session_opens_sends_nothing_and_opens_nothing(monkeypatch, tmp_path):
    g = StartingGemini(setup_delay=1.0)
    seen = {}

    async def script(A, hub, tap, sse):
        sse.push("utterance_early", {"text": STORY, "end_at": time.time()})
        await until(lambda: g.conns)
        seen["muted_at"] = time.time()
        await hub.ws.send(json.dumps({"type": "board_set", "id": "m1", "mute": True}))
        await until(lambda: g.conns[0]["closed_at"] is not None, timeout=4)
        await until(lambda: [m["state"] for _, m in hub.of("board_state")][-1:] == ["idle"])
        await asyncio.sleep(0.3)

    A, hub, played = run_board(monkeypatch, tmp_path, script, g, ASSIST_CHIME="1")
    c = g.conns[0]
    assert c["texts"] == [] and c["context"] == [] and c["mic"] == []
    assert hub.of("session") == [] and hub.of("heard") == []
    assert not (np.abs(played) > 1000).any()


# ---- limits that do not need quiet (RESPEAKER-79) -----------------------------------------
class ScriptedGemini:
    """Gemini Live that the test drives: it sends through `ws` (the latest connection). Per
    connection it keeps the texts, the microphone blocks (clock time, peak), the tool responses
    and when the connection closed."""

    def __init__(self):
        self.conns, self.tasks, self.ws = [], [], None

    async def handler(self, ws):
        import websockets
        c = {"opened": time.time(), "texts": [], "mic": [], "responses": [], "closed_at": None}
        self.conns.append(c)
        json.loads(await ws.recv())
        await ws.send(json.dumps({"setupComplete": {}}))
        self.ws = ws
        try:
            async for message in ws:
                m, now = json.loads(message), time.time()
                given = m.get("realtimeInput", {})
                if "text" in given:
                    c["texts"].append((now, given["text"]))
                elif "audio" in given:
                    c["mic"].append((now, int(np.abs(audio_of(m)).max())))
                elif "toolResponse" in m:
                    c["responses"].append((now, m["toolResponse"]["functionResponses"][0]))
        except websockets.ConnectionClosed:
            pass
        finally:
            c["closed_at"] = time.time()


async def reply(ws, seconds):
    """A whole reply: `seconds` of speech, then the end of the model's turn."""
    await speak(ws, seconds)
    await complete(ws)


async def activity(ws, kind):
    """Gemini's voice detection: ACTIVITY_START or ACTIVITY_END of a person's turn."""
    await ws.send(json.dumps({"voiceActivity": {"type": kind}}))


async def piece(ws, text="and then the other one"):
    """A piece of Gemini's transcript of the room (an invented sentence)."""
    await ws.send(json.dumps({"serverContent": {"inputTranscription": {"text": text}}}))


async def wake(A, g, sse):
    """Wake the board with STORY; its Session, once the wake's text has reached Gemini."""
    made = recording(A)
    sse.push("utterance_early", {"text": STORY, "end_at": time.time()})
    await until(lambda: g.conns and g.conns[0]["texts"])
    return made[0]


async def talk_over(s, g, sse):
    """A person talks over the reply that is playing: rsp-stt hears them, the board opens the
    microphone, Gemini hears them, and the reply stops."""
    await until(lambda: s.player.playing())
    await asyncio.sleep(0.3)
    sse.push("speech_start", {"at": time.time()})
    await until(lambda: s.barge)
    await activity(g.ws, "ACTIVITY_START")
    await asyncio.sleep(0.2)
    try:
        await activity(g.ws, "ACTIVITY_END")
    except Exception:
        pass                                             # the board has closed the connection


def closed_at(hub):
    return hub.of("session", state="closed")[0][0]


def test_the_idle_time_counts_from_the_assistants_last_act_and_hears_one_turn_out(monkeypatch, tmp_path):
    """With the board's settings (ASSIST_IDLE 20, ASSIST_TURN_MAX_S 30, a reply awaited 8 s): the
    end falls 20 s after the assistant's last act; a turn begun within that time holds it to 30 s
    from the turn's beginning, and once it has ended to 8 s after, while a reply is due. Google's
    transcript pieces and voice activity renew nothing, and a turn begun after the idle time ran
    out, with no call open, is not heard out."""
    A = load(monkeypatch, tmp_path)
    assert (A.IDLE, A.TURN_MAX, A.REPLY_DUE, A.NAME_MAX, A.TALKED_OVER_MAX) == (20.0, 30.0, 8.0, 180.0, 2)
    s = A.Session("hi")
    s.active = 100.0
    assert s.idle_end() == 120.0
    s.turn_from = 119.0                                  # begun just in time, still going on
    assert s.idle_end() == 149.0
    s.turn_to, s.awaiting = 125.0, 125.0                 # ended: its reply is awaited
    assert s.idle_end() == 133.0
    s.awaiting = 0.0                                     # Gemini ended its turn without a reply
    assert s.idle_end() == 120.0
    s.turn_to, s.awaiting = 160.0, 160.0                 # went on past 30 s: awaited from the 30th s
    assert s.idle_end() == 157.0

    class Gemini(FakeWS):
        def __init__(self, stale):
            super().__init__()
            self.stale = stale

        async def __aiter__(self):
            s.active = time.monotonic() - self.stale
            for kind in ("ACTIVITY_START", "ACTIVITY_END"):
                yield json.dumps({"voiceActivity": {"type": kind}})
                yield json.dumps({"serverContent": {"inputTranscription": {"text": "and then"}}})

    seen = []
    for stale in (25.0, 10.0):                           # the idle time ran out 5 s ago; 10 s are left
        s = A.Session("hi")
        s.player = type("Quiet", (), {"playing": lambda self: False, "stop": lambda self: None})()
        s.closed_error = ConnectionError
        asyncio.run(s.receive(Gemini(stale)))
        seen.append((round(time.monotonic() - s.active), s.turn_from is not None, s.turn_to is not None))
    assert seen == [(25, False, False), (10, True, True)]


@pytest.mark.parametrize("between", ["nothing", "the wake's final transcript", "a reply heard out", "the name"])
def test_two_replies_in_a_row_talked_over_end_the_conversation(monkeypatch, tmp_path, capsys, between):
    """Reply 1 is talked over, then reply 2: the session closes with the chime at once, and the
    reply Gemini sends next is not played. The final transcript of the wake sentence, which comes
    late and has the name, changes nothing. A reply that plays to its end in between, or the name
    in a transcript said after the board's first sound, starts the count again: then the session
    stays open."""
    g, seen = ScriptedGemini(), {}

    async def script(A, hub, tap, sse):
        s = await wake(A, g, sse)
        await reply(g.ws, 3.0)
        await talk_over(s, g, sse)
        await until(lambda: not s.player.playing())
        seen["after one"] = s.talked_over
        if between == "a reply heard out":
            await reply(g.ws, 0.5)
            await until(lambda: s.timed == 1)
            await until(lambda: not s.player.playing())
            await asyncio.sleep(0.3)
        elif between == "the name":
            sse.push("utterance", {"text": "computer what happened to the ship", "end_at": time.time()})
            await until(lambda: s.talked_over == 0)
        elif between == "the wake's final transcript":
            sse.push("utterance", {"text": STORY + " and the boats", "end_at": s.heard_at})
            await asyncio.sleep(0.3)
        await reply(g.ws, 3.0)
        await talk_over(s, g, sse)
        seen["talked over at"] = time.time()
        try:
            await reply(g.ws, 1.0)                       # Gemini answers what was said over it
        except Exception:
            pass                                         # ...or the board has closed already
        await asyncio.sleep(0.6)
        seen["talked_over"], seen["stopped"], seen["replies"] = s.talked_over, s.stopped, s.timed + 1
        seen["closed"] = closed(hub)

    A, hub, played = run_board(monkeypatch, tmp_path, script, g, ASSIST_CHIME="1")
    err = capsys.readouterr().err
    assert seen["after one"] == 1
    if between in ("nothing", "the wake's final transcript"):
        assert seen["stopped"] == "talked over twice" and seen["replies"] == 2
        assert closed_at(hub) - seen["talked over at"] < 0.5
        assert err.count("session: stopped (talked over twice)") == 1 and "reply 3:" not in err
        assert has(played, pcm(A, A.END_CHIME))
        assert reply_runs(A, played).sum() / 16000 < 2.5     # two cut replies, not the third
    else:
        assert seen["stopped"] is None and not seen["closed"] and seen["talked_over"] == 1
        assert "talked over" not in err


def test_the_room_talking_does_not_keep_a_conversation_past_the_time_since_the_name(monkeypatch, tmp_path, capsys):
    """ASSIST_NAME_MAX_S=3. The stand-in keeps the room talking, a turn and a short reply every
    second, so the board is never idle; rsp-stt hears the name 2 s after the wake. The session takes
    no new turn 3 s after that and closes between 5 and 7 s after the wake, with the chime."""
    g, seen = ScriptedGemini(), {}

    async def script(A, hub, tap, sse):
        seen["woke"] = time.time()
        s = await wake(A, g, sse)
        named = None
        while not closed(hub):
            assert time.time() - seen["woke"] < 10, "the conversation did not end"
            if named is None and time.time() - seen["woke"] >= 2.0:
                sse.push("utterance", {"text": "computer and what came next", "end_at": time.time()})
                named = s.name_at
            try:
                await activity(g.ws, "ACTIVITY_START")
                await piece(g.ws)
                await activity(g.ws, "ACTIVITY_END")
                await reply(g.ws, 0.3)
            except Exception:
                break                                    # the board closed the connection
            await asyncio.sleep(1.0)
        await until(lambda: closed(hub))
        seen["renewed"] = s.name_at > named

    A, hub, played = run_board(monkeypatch, tmp_path, script, g, ASSIST_NAME_MAX_S="3", ASSIST_CHIME="1")
    assert seen["renewed"]
    assert 5.0 < closed_at(hub) - seen["woke"] < 7.0
    assert has(played, pcm(A, A.END_CHIME))
    err = capsys.readouterr().err
    (line,) = [ln for ln in err.splitlines() if "no new turn" in ln]
    assert re.fullmatch(r"session: 3 s since the name was heard, \d+ s in all; no new turn, closing", line)


def test_a_limit_during_a_reply_lets_it_finish_sends_silence_and_plays_nothing_later(monkeypatch, tmp_path, capsys):
    """ASSIST_NAME_MAX_S=2 falls while a 3 s reply plays, just after a person began to talk over
    it: from then on Gemini gets only silence, though the person goes on (rsp-stt hears them, and
    Google reports voice activity and an interruption from what it had before); the reply plays
    to its end, then the chime. What Gemini sends after the limit is not used: the tool calls
    (end_conversation, set_model, frank) do not run and the reply is not played."""
    g, seen = ScriptedGemini(), {}

    async def script(A, hub, tap, sse):
        s = await wake(A, g, sse)
        await reply(g.ws, 0.3)
        await asyncio.sleep(1.2)                         # the board quiet: it sends the room
        await reply(g.ws, 3.0)
        await until(lambda: time.monotonic() > s.name_at + 1.7)
        sse.push("speech_start", {"at": time.time()})    # a person over the board, before the limit
        await until(lambda: s.barge)
        await until(lambda: s.limit is not None)
        seen["limit"] = time.time()
        sse.push("speech_start", {"at": time.time()})    # ...and after it: not heard now
        await asyncio.sleep(0.3)
        await activity(g.ws, "ACTIVITY_START")
        await g.ws.send(json.dumps({"serverContent": {"interrupted": True}}))
        await asyncio.sleep(0.2)
        await activity(g.ws, "ACTIVITY_END")
        await g.ws.send(json.dumps({"toolCall": {"functionCalls": [
            {"id": "e", "name": "end_conversation", "args": {}}, {"id": "m", "name": "set_model", "args": {"model": "gpt"}},
            {"id": "f", "name": "frank", "args": REQUEST}]}}))
        await reply(g.ws, 1.0)
        await until(lambda: closed(hub), 8)
        await asyncio.sleep(0.6)

    A, hub, played = run_board(monkeypatch, tmp_path, script, g, ASSIST_NAME_MAX_S="2", ASSIST_CHIME="1")
    (c,) = g.conns
    assert any(p == ROOM for t, p in c["mic"] if t < seen["limit"])
    assert {p for t, p in c["mic"] if t > seen["limit"] + 0.1} == {0}
    assert 3.0 < reply_runs(A, played).sum() / 16000 < 3.6      # 0.3 s and 3 s; not the last 1 s
    assert closed_at(hub) - seen["limit"] > 1.0                 # the 3 s reply had more to play
    chime = played.tobytes().find(pcm(A, A.END_CHIME).tobytes())
    assert chime > 2 * 16000 * 3.3                              # after the replies
    assert hub.requests == [] and c["responses"] == [] and "model" not in A.load_state()
    err = capsys.readouterr().err
    assert err.count("talking over the board") == 1                # before the limit only
    assert "reply stopped" not in err and "interrupted" not in err and "cancelled" not in err


def test_a_limit_while_a_frank_call_is_open_cancels_it_and_closes_at_once(monkeypatch, tmp_path, capsys):
    """ASSIST_NAME_MAX_S=2 falls while a frank call is open and nothing plays: the call is
    cancelled and the session closes within 1 s, with the chime (an open call used to hold it
    however long)."""
    g, seen = ScriptedGemini(), {}

    async def script(A, hub, tap, sse):
        s = await wake(A, g, sse)
        await speak(g.ws, 0.3)
        await call(g.ws, "f", "frank", REQUEST)
        await complete(g.ws)
        await until(lambda: hub.requests)
        await until(lambda: closed(hub), 5)
        seen["limit"] = s.limit_at + time.time() - time.monotonic()
        await asyncio.sleep(0.6)

    A, hub, played = run_board(monkeypatch, tmp_path, script, g, hub_delay=None, ASSIST_NAME_MAX_S="2",
                               ASSIST_CHIME="1")
    assert closed_at(hub) - seen["limit"] < 1.0
    assert len(hub.requests) == 1 and g.conns[0]["responses"] == []
    assert has(played, pcm(A, A.END_CHIME))
    assert "frank: cancelled, the conversation ended (" in capsys.readouterr().err


@pytest.mark.parametrize("model", ["reply after reply", "one reply that never ends"])
def test_the_longest_session_ends_a_model_that_never_stops_playing(monkeypatch, tmp_path, capsys, model):
    """ASSIST_MAX_SESSION=2. The stand-in sends a new 0.8 s reply as each ends, or one reply whose
    sound never ends: the session ends all the same, the playing reply finishing (the endless one
    within LAST_REPLY_MAX, 1 s here), then the chime."""
    g, seen = ScriptedGemini(), {}

    async def script(A, hub, tap, sse):
        A.LAST_REPLY_MAX = 1.0
        seen["woke"] = time.time()
        await wake(A, g, sse)
        while not closed(hub):
            assert time.time() - seen["woke"] < 8, "the conversation did not end"
            try:
                await (reply(g.ws, 0.8) if model == "reply after reply" else speak(g.ws, 0.8))
            except Exception:
                break
            await asyncio.sleep(0.8)
        await asyncio.sleep(0.6)

    A, hub, played = run_board(monkeypatch, tmp_path, script, g, ASSIST_MAX_SESSION="2", ASSIST_CHIME="1")
    assert 2.0 < closed_at(hub) - seen["woke"] < 4.0
    assert has(played, pcm(A, A.END_CHIME))
    assert "session: longer than 2 s; no new turn, closing" in capsys.readouterr().err


def test_a_started_conversations_time_since_the_name_runs_from_its_first_sound(monkeypatch, tmp_path):
    """A conversation that Frank starts has no name: ASSIST_NAME_MAX_S (1.5) counts from its first
    sound, which comes 2 s after the note, though rsp-stt hears the name in the room before it;
    the 0.5 s message plays, and no new turn after."""
    gemini, seen = StartingGemini(note_delay=2.0), {}

    async def script(A, hub, tap, sse):
        seen["sent"] = await hub.start(uuid.uuid4().hex, expires_in=5)
        await until(lambda: gemini.conns and gemini.conns[0]["texts"])
        sse.push("utterance", {"text": "computer is on the table", "end_at": time.time()})
        await until(lambda: closed(hub), 8)

    A, hub, played = run_board(monkeypatch, tmp_path, script, gemini, ASSIST_NAME_MAX_S="1.5",
                               ASSIST_IDLE="10")
    (c,) = gemini.conns
    assert c["sound_at"] - seen["sent"] > 2.0
    assert 1.5 < closed_at(hub) - c["sound_at"] < 2.3


def test_talk_the_assistant_does_not_answer_does_not_keep_the_microphone(monkeypatch, tmp_path, capsys):
    """After a reply ends, the stand-in hears a turn every 2.5 s (activity start, a transcript
    piece, activity end 1 s later) and never answers, with ASSIST_IDLE=2 (and the reply awaited
    3 s, 8 s on the board). The first turn began within the idle time and is heard out and its
    reply awaited; the later ones renew nothing: the session closes with the chime 3 s after the
    first turn ended, within the idle time + one turn + 3 s of the reply's end."""
    g, seen = ScriptedGemini(), {"turns": []}

    async def script(A, hub, tap, sse):
        A.REPLY_DUE = 3.0
        s = await wake(A, g, sse)
        await reply(g.ws, 0.5)
        await until(lambda: s.timed == 0)
        await until(lambda: not s.player.playing())
        seen["ended"] = time.time()
        while not closed(hub):
            assert time.time() - seen["ended"] < 12, "the talk kept the conversation open"
            await asyncio.sleep(0.5)
            began = time.time()
            try:
                await activity(g.ws, "ACTIVITY_START")
                await piece(g.ws)
                await asyncio.sleep(1.0)
                await activity(g.ws, "ACTIVITY_END")
            except Exception:
                break
            seen["turns"].append((began, time.time()))
            await asyncio.sleep(1.0)
        await asyncio.sleep(0.6)

    A, hub, played = run_board(monkeypatch, tmp_path, script, g, ASSIST_IDLE="2", ASSIST_CHIME="1")
    first_end = seen["turns"][0][1]
    assert first_end + 3.0 - 0.1 < closed_at(hub) < seen["ended"] + 2.0 + 1.0 + 3.0 + 0.4
    assert len(seen["turns"]) >= 2                       # a turn that began too late held nothing
    assert has(played, pcm(A, A.END_CHIME))
    assert re.search(r"session: 2 s idle and a turn of 1\.\d s not answered, closing", capsys.readouterr().err)


def test_unbroken_talk_holds_the_conversation_for_one_turn_at_most(monkeypatch, tmp_path, capsys):
    """A turn begins 0.2 s after the reply and never ends (transcript pieces go on), with
    ASSIST_IDLE=1 and ASSIST_TURN_MAX_S=3: the session closes about 3 s after that turn began."""
    g, seen = ScriptedGemini(), {}

    async def script(A, hub, tap, sse):
        s = await wake(A, g, sse)
        await reply(g.ws, 0.5)
        await until(lambda: s.timed == 0)
        await until(lambda: not s.player.playing())
        await asyncio.sleep(0.2)
        seen["began"] = time.time()
        await activity(g.ws, "ACTIVITY_START")
        while not closed(hub):
            assert time.time() - seen["began"] < 8, "the talk kept the conversation open"
            try:
                await piece(g.ws)
            except Exception:
                break
            await asyncio.sleep(0.4)
        await asyncio.sleep(0.6)

    A, hub, played = run_board(monkeypatch, tmp_path, script, g, ASSIST_IDLE="1", ASSIST_TURN_MAX_S="3",
                               ASSIST_CHIME="1")
    assert 2.9 < closed_at(hub) - seen["began"] < 3.6
    assert has(played, pcm(A, A.END_CHIME))
    assert "session: 1 s idle and a turn still going on after 3 s, closing" in capsys.readouterr().err


def test_a_follow_up_begun_before_the_idle_time_ran_out_is_heard_and_answered(monkeypatch, tmp_path):
    """ASSIST_IDLE=2: a follow-up begins about 1.5 s before the idle time runs out and lasts 3 s;
    Gemini answers 0.3 s after its end. The answer is played and the session goes on."""
    g, seen = ScriptedGemini(), {}

    async def script(A, hub, tap, sse):
        s = await wake(A, g, sse)
        await reply(g.ws, 0.5)
        await until(lambda: s.timed == 0)
        await until(lambda: not s.player.playing())
        await asyncio.sleep(0.3)
        await activity(g.ws, "ACTIVITY_START")
        for _ in range(6):
            await piece(g.ws)
            await asyncio.sleep(0.5)
        await activity(g.ws, "ACTIVITY_END")
        await asyncio.sleep(0.3)
        await reply(g.ws, 0.5)
        await until(lambda: s.timed == 1)
        await until(lambda: not s.player.playing())
        await asyncio.sleep(0.6)
        seen["open"] = not closed(hub) and s.stopped is None

    A, hub, played = run_board(monkeypatch, tmp_path, script, g, ASSIST_IDLE="2")
    assert seen["open"]
    assert 0.9 < reply_runs(A, played).sum() / 16000 < 1.1        # both replies played


def test_a_suggestion_waits_while_the_room_is_heard_though_the_idle_time_does_not_renew(monkeypatch, tmp_path):
    """Google sends transcript pieces of the room every 0.3 s for 1.5 s with no voice-activity
    event: a nudge from the hub waits until the room has been quiet ASSIST_NUDGE_GAP_MS (500 ms),
    and the pieces do not renew the idle time."""
    A = load(monkeypatch, tmp_path, ASSIST_NUDGE_GAP_MS="500", ASSIST_IDLE="30")
    box = {}

    class Hub:
        def send(self, m):
            pass

    class Gemini(FakeWS):
        async def __aiter__(self):
            s = box["session"]
            for _ in range(6):
                yield json.dumps({"serverContent": {"inputTranscription": {"text": "and then"}}})
                await asyncio.sleep(0.3)
            box["talk ended"], box["sent during"] = time.monotonic(), list(self.sent)
            box["active"] = s.active
            await asyncio.sleep(1.0)

    async def main():
        s = box["session"] = A.Session("hi", hub=Hub())
        s.player = type("Quiet", (), {"playing": lambda self: False})()
        s.ws, s.closed_error = Gemini(), ConnectionError
        s.active = time.monotonic() - 5.0                # the assistant's last act was 5 s ago
        box["was"] = s.active
        s.offers.append((time.monotonic() + 20, {"type": "nudge", "id": "n", "text": "Take an umbrella."}))
        watch = asyncio.create_task(s.watch())
        await s.receive(s.ws)                            # sets done when Gemini's stream ends
        await watch
        return s

    s = asyncio.run(main())
    assert box["sent during"] == []
    assert box["active"] == box["was"]
    (nudge,) = [m for m in s.ws.sent if "realtimeInput" in m]
    assert nudge["realtimeInput"]["text"] == "Take an umbrella."


@pytest.mark.parametrize("barge", ["1", "person"])
def test_after_a_limit_nothing_cuts_the_reply_that_finishes(monkeypatch, tmp_path, barge):
    """A limit falls while a reply plays, with ASSIST_BARGE=1, or with a person over the board at
    that moment: Google's ACTIVITY_START and interrupted that follow stop nothing, and count
    nothing as talked over."""
    A = load(monkeypatch, tmp_path, ASSIST_BARGE=barge)

    class Player:
        stops = 0

        def playing(self):
            return True

        def stop(self):
            self.stops += 1

    class Gemini(FakeWS):
        async def __aiter__(self):
            yield json.dumps({"voiceActivity": {"type": "ACTIVITY_START"}})
            yield json.dumps({"serverContent": {"interrupted": True}})

    s = A.Session("hi")
    s.player, s.closed_error = Player(), ConnectionError
    s.timed, s.turn, s.barge = 0, 1, barge == "person"
    s.no_new_turn("a limit")
    asyncio.run(s.receive(Gemini()))
    assert s.player.stops == 0 and s.talked_over == 0 and s.stopped is None


def test_the_idle_time_does_not_run_before_the_wake_is_confirmed(monkeypatch, tmp_path, capsys):
    """ASSIST_IDLE=1 and ASSIST_WAKE_CONFIRM_S=2; the model never answers the wake. The idle time
    counts from the confirmation, which never comes: the session closes at 2 s as not confirmed,
    without the chime, not at 1 s as idle."""
    g, seen = ScriptedGemini(), {}

    async def script(A, hub, tap, sse):
        seen["woke"] = time.time()
        await wake(A, g, sse)
        await until(lambda: closed(hub), 5)
        await asyncio.sleep(0.5)

    A, hub, played = run_board(monkeypatch, tmp_path, script, g, ASSIST_IDLE="1", ASSIST_WAKE_CONFIRM_S="2",
                               ASSIST_CHIME="1")
    assert 1.9 < closed_at(hub) - seen["woke"] < 2.6
    assert not has(played, pcm(A, A.END_CHIME))
    err = capsys.readouterr().err
    assert "session: stopped (wake not confirmed)" in err and "without speech" not in err


# ---- the name before a request that leaves the house or acts in it ---------------------------
TASK = "how far is the lighthouse at quillmere"            # invented requests, one per tool
NAMED_ARGS = {"ask_model": {"task": TASK},
              "frank": {"mode": "ask", "text": "when does the ferry to brannock leave"},
              "home": HOME_ACT}
SECRET = {"ask_model": "quillmere", "frank": "brannock", "home": "kitchen"}   # a word of each
RAN = re.compile(r"^(ask \w+|frank (ask|tell)|home (act|query)):", re.M)     # the lines of a call that ran


def refused(A):
    """The tool response of a call that was not run for want of the name."""
    return {"error": A.NOT_NAMED, "scheduling": "SILENT"}


def after_a_reply(monkeypatch, tmp_path, tool, before="heard out", name=None, again=False, **env):
    """Wake the board with STORY. The stand-in plays reply 1 (to its end, or "talked over"), then
    reports the room's next sentence in Google's transcript and calls `tool`. name: "google", the
    name is in that transcript, split across two pieces; "rsp-stt first", rsp-stt's transcript with
    the name arrives before the call; "rsp-stt late", it arrives 1 s after the call, for a sentence
    that ended before it. again: the same call once more after the first is answered. Returns the
    module, the hub, the sound played since reply 1 ended, and what was seen: what reached a
    background model, the tool responses (clock time, response) and when the call was made."""
    g, seen = ScriptedGemini(), {"asked": []}

    async def script(A, hub, tap, sse):
        A.ask = lambda model, task, history: seen["asked"].append(task) or "twelve miles"
        s = await wake(A, g, sse)
        if before == "talked over":
            await reply(g.ws, 1.5)
            await talk_over(s, g, sse)
        else:
            await reply(g.ws, 0.4)
            await until(lambda: s.timed == 0)
        await until(lambda: not s.player.playing())
        seen["quiet"] = len(played_now(tmp_path / "played.raw"))
        if name == "rsp-stt first":
            sse.push("utterance", {"text": "computer how far is it now", "end_at": time.time()})
            await until(lambda: s.name_said > s.began[0])
        if name == "google":
            await piece(g.ws, "and how far is it now comp")
            await piece(g.ws, "uter")
        else:
            await piece(g.ws, "and then we move it to friday")
        seen["called"] = time.time()
        await call(g.ws, "c1", tool, NAMED_ARGS[tool])
        await complete(g.ws)
        if name == "rsp-stt late":
            await asyncio.sleep(1.0)
            seen["named"] = time.time()
            sse.push("utterance", {"text": "computer how far is it now", "end_at": seen["called"] - 0.2})
        responses = g.conns[0]["responses"]
        await until(lambda: responses, timeout=6)
        if again:
            await call(g.ws, "c2", tool, NAMED_ARGS[tool])
            await complete(g.ws)
            await until(lambda: len(responses) == 2, timeout=6)
        await asyncio.sleep(0.5)                         # a low note has played; a request has arrived
        seen["responses"] = list(responses)

    A, hub, played = run_board(monkeypatch, tmp_path, script, g, home=True, **env)
    return A, hub, played[seen["quiet"]:], seen


def test_which_calls_need_the_name_and_since_when(monkeypatch, tmp_path):
    """ASSIST_TOOLS_NAME is always unless set to interrupted; ASSIST_TOOL_NAME_WAIT_S is 2. A call
    in a session's first turn needs no name. A later one needs it heard since the reply before the
    call began: rsp-stt's transcript counts from the end of its sentence, so one said before that
    reply began does not count, though it arrives after; Google's counts from the turn's first piece,
    and a name split across pieces counts. interrupted asks for it only when that reply was talked
    over. A session not confirmed is refused whatever is heard."""
    A = load(monkeypatch, tmp_path)
    assert (A.TOOLS_NAME, A.TOOL_NAME_WAIT, A.NAMED) == ("always", 2.0, ("ask_model", "frank", "home"))
    settings = (BOARD_DIR / "rsp-assistant.env").read_text()
    assert "\nASSIST_TOOLS_NAME=always\n" in settings and "\nASSIST_TOOL_NAME_WAIT_S=2\n" in settings
    assert load(monkeypatch, tmp_path, ASSIST_TOOLS_NAME="sometimes").TOOLS_NAME == "always"
    B = load(monkeypatch, tmp_path, ASSIST_TOOLS_NAME="Interrupted")
    assert B.TOOLS_NAME == "interrupted"

    s = A.Session("hi")                                  # started by hand: confirmed
    s.name_said = 50.0                                   # ...with the name at 50
    assert s.name_gate() is None
    s.began, s.first_sound_at = {0: 100.0}, 100.0
    assert s.name_gate() is None                         # in reply 1's own turn
    s.turn = 1
    assert s.name_gate()[:2] == (1, 100.0)
    s.on_transcript({"text": "computer and the next one", "end_at": 100.5})
    assert s.name_gate() is None
    s.began[1], s.turn = 101.0, 2
    assert s.name_gate()[:2] == (2, 101.0)
    s.on_transcript({"text": "computer and the next one", "end_at": 100.9})   # ended before reply 2
    assert s.name_gate()[:2] == (2, 101.0)
    s.heard, s.heard_from = ["and the next one comp"], 101.5
    s.name_in_turn()
    assert s.name_gate()[:2] == (2, 101.0)
    s.heard.append("uter")
    s.name_in_turn()
    assert s.name_gate() is None and s.name_said == 101.5
    s.confirmed = False
    assert s.name_gate()[:2] == (None, None)
    assert asyncio.run(s.name_check((None, None, 0.0))) == "the conversation is not confirmed"

    t = B.Session("hi")
    t.began, t.turn, t.name_said = {0: 100.0, 1: 101.0}, 2, 50.0
    assert t.name_gate() is None                         # reply 2 played to its end
    t.talked_over_replies = {0}
    assert t.name_gate() is None                         # only the reply before the call counts
    t.talked_over_replies = {1}
    assert t.name_gate()[:2] == (2, 101.0)


@pytest.mark.parametrize("mode", ["always", "interrupted"])
def test_a_call_in_the_first_turn_of_a_confirmed_wake_runs(monkeypatch, tmp_path, mode):
    """The wake sentence holds the name: ask_model in the first turn reaches the background model
    at once, in both modes."""
    g, seen = ScriptedGemini(), {"asked": []}

    async def script(A, hub, tap, sse):
        A.ask = lambda model, task, history: seen["asked"].append(task) or "twelve miles"
        await wake(A, g, sse)
        seen["called"] = time.time()
        await speak(g.ws, 0.3)
        await call(g.ws, "a", "ask_model", NAMED_ARGS["ask_model"])
        await complete(g.ws)
        await until(lambda: g.conns[0]["responses"])

    run_board(monkeypatch, tmp_path, script, g, ASSIST_TOOLS_NAME=mode)
    ((at, r),) = g.conns[0]["responses"]
    assert seen["asked"] == [TASK] and r["response"]["result"] == "twelve miles"
    assert at - seen["called"] < 1.0                     # no wait for a name


@pytest.mark.parametrize("tool", ["ask_model", "frank", "home"])
def test_after_a_reply_heard_out_a_call_without_the_name_is_not_run(monkeypatch, tmp_path, capsys, tool):
    """The incident's shape, ASSIST_TOOLS_NAME=always: reply 1 plays to its end, the room's next
    sentence has no name, and the model calls ask_model, frank or home (act). Nothing reaches a
    background model, Frank or the home; after the wait the model gets a silent error; the low note
    plays once, also for a second refused call within 5 s; one line per call names the tool and
    the reason, with none of the request's words."""
    A, hub, played, seen = after_a_reply(monkeypatch, tmp_path, tool, again=True, ASSIST_CHIME="1",
                                         ASSIST_TOOL_NAME_WAIT_S="0.6")
    err = capsys.readouterr().err
    assert A.TOOLS_NAME == "always"
    assert seen["asked"] == [] and hub.of("frank") == [] and hub.of("home") == []
    (t1, r1), (_, r2) = seen["responses"]
    assert r1["response"] == r2["response"] == refused(A)
    assert t1 - seen["called"] >= 0.6
    assert played.tobytes().count(pcm(A, A.LOW_NOTE).tobytes()) == 1
    assert err.count("session: %s not run (the name was not heard since reply 1 began)\n" % tool) == 2
    assert SECRET[tool] not in err and not RAN.search(err)


@pytest.mark.parametrize("name", ["google", "rsp-stt late"])
def test_the_name_in_either_transcript_of_the_turn_lets_the_call_run(monkeypatch, tmp_path, capsys, name):
    """ASSIST_TOOLS_NAME=always, after a reply heard out: the name in Google's transcript of the
    turn, split across two pieces, lets the call run at once; the name only in rsp-stt's transcript,
    which arrives 1 s after the call, lets it run once it has come (the wait is 2 s)."""
    A, hub, played, seen = after_a_reply(monkeypatch, tmp_path, "ask_model", name=name)
    ((at, r),) = seen["responses"]
    assert seen["asked"] == [TASK] and r["response"]["result"] == "twelve miles"
    if name == "google":
        assert at - seen["called"] < 1.0
    else:
        assert at >= seen["named"]
    assert "not run" not in capsys.readouterr().err


@pytest.mark.parametrize("tool,before,name,runs", [
    ("ask_model", "talked over", None, False),
    ("frank", "talked over", None, False),
    ("home", "talked over", None, False),
    ("ask_model", "talked over", "rsp-stt first", True),
    ("home", "heard out", None, True),
])
def test_interrupted_asks_for_the_name_only_after_a_reply_talked_over(
        monkeypatch, tmp_path, capsys, tool, before, name, runs):
    """ASSIST_TOOLS_NAME=interrupted. After a reply talked over, ask_model, frank and home (act) are
    not run: the model gets a silent error, nothing is played for it (chimes off), and the log names
    the tool, none of the request's words. With the name heard after that reply, the call runs; after
    a reply heard out, a follow-up without the name runs."""
    A, hub, played, seen = after_a_reply(monkeypatch, tmp_path, tool, before=before, name=name,
                                         ASSIST_TOOLS_NAME="interrupted", ASSIST_TOOL_NAME_WAIT_S="0.5")
    err = capsys.readouterr().err
    ((_, r),) = seen["responses"]
    if runs:
        assert "error" not in r["response"] and "not run" not in err
        assert seen["asked"] == [TASK] if tool == "ask_model" else len(hub.of("home")) == 1
        return
    assert seen["asked"] == [] and hub.of("frank") == [] and hub.of("home") == []
    assert r["response"] == refused(A)
    assert not (np.abs(played) > 1000).any()
    assert "session: %s not run (reply 1 was talked over and the name was not heard since)\n" % tool in err
    assert SECRET[tool] not in err and not RAN.search(err)


@pytest.mark.parametrize("first", ["ask_model", "not_for_me"])
def test_a_wake_not_confirmed_runs_no_call_sent_with_not_for_me(monkeypatch, tmp_path, capsys, first):
    """A wake not confirmed; the stand-in sends ask_model and not_for_me in one message, in either
    order: nothing runs, only not_for_me is answered, and the session closes silently. The next
    wake's background request carries no line of the one that was not confirmed."""
    g, seen = ScriptedGemini(), {"asked": []}

    async def script(A, hub, tap, sse):
        A.ask = lambda model, task, history: seen["asked"].append(history) or "twelve miles"
        s = await wake(A, g, sse)
        await piece(g.ws, "zentrop")
        await g.ws.send(json.dumps({"serverContent": {"outputTranscription": {"text": "plimmet"}}}))
        calls = [{"id": "a", "name": "ask_model", "args": NAMED_ARGS["ask_model"]},
                 {"id": "n", "name": "not_for_me", "args": {}}]
        await g.ws.send(json.dumps({"toolCall": {"functionCalls": calls if first == "ask_model" else calls[::-1]}}))
        await until(lambda: closed(hub))
        await asyncio.sleep(0.4)                         # a call that ran would have reached the model
        seen["stopped"], seen["asked first"] = s.stopped, list(seen["asked"])
        seen["loud"] = bool((np.abs(played_now(tmp_path / "played.raw")) > 1000).any())
        if first == "ask_model":
            sse.push("utterance_early", {"text": STORY, "end_at": time.time()})
            await until(lambda: len(g.conns) == 2 and g.conns[1]["texts"])
            await speak(g.ws, 0.3)                       # confirmed
            await piece(g.ws, "and the waves too")
            await g.ws.send(json.dumps({"serverContent": {"outputTranscription": {"text": "the sea is wide"}}}))
            await call(g.ws, "a2", "ask_model", NAMED_ARGS["ask_model"])    # still the first turn
            await complete(g.ws)
            await until(lambda: seen["asked"])

    run_board(monkeypatch, tmp_path, script, g)
    assert seen["stopped"] == "wake not confirmed" and seen["asked first"] == [] and not seen["loud"]
    assert [r["name"] for _, r in g.conns[0]["responses"]] == ["not_for_me"]
    assert "wake confirmed" not in capsys.readouterr().err.split("session: sent")[0]
    if first == "ask_model":
        (history,) = seen["asked"]
        assert "and the waves too" in history and "zentrop" not in history and "plimmet" not in history


def test_a_refused_call_holds_the_conversation_no_longer_than_its_wait_and_gets_no_slow_note(
        monkeypatch, tmp_path, capsys):
    """The board's wait (2 s), ASSIST_IDLE=2.5, ASSIST_FRANK_SLOW_S=0.3. After a reply heard out, a
    sentence without the name and a frank call: no note that Frank is slow is said while it waits,
    the error comes after 2 s, and neither the refused call nor its low note renews the idle time
    (the assistant's last act stays the end of reply 1), which ran out meanwhile: the conversation
    closes once the note has played."""
    g, seen = ScriptedGemini(), {}

    async def script(A, hub, tap, sse):
        s = await wake(A, g, sse)
        await reply(g.ws, 0.4)
        await until(lambda: s.timed == 0 and not s.player.playing())
        await piece(g.ws, "and then we move it to friday")
        seen["called"], seen["active"] = time.time(), s.active
        await call(g.ws, "f", "frank", NAMED_ARGS["frank"])
        await complete(g.ws)
        await until(lambda: closed(hub), timeout=8)
        seen["active at the end"] = s.active

    A, hub, played = run_board(monkeypatch, tmp_path, script, g, ASSIST_IDLE="2.5", ASSIST_FRANK_SLOW_S="0.3",
                               ASSIST_CHIME="1")
    ((at, r),) = g.conns[0]["responses"]
    assert has(played, pcm(A, A.LOW_NOTE))
    assert A.TOOL_NAME_WAIT == 2.0 and r["response"] == refused(A)
    assert seen["active at the end"] == seen["active"]
    assert at - seen["called"] >= 2.0 and closed_at(hub) - at < 1.8     # renewed, it would be 2.5 or more
    assert A.SLOW_NOTE not in [text for _, text in g.conns[0]["texts"]] and hub.of("frank") == []
    assert "frank: no answer" not in capsys.readouterr().err


def test_set_model_and_goodbye_after_a_reply_talked_over_need_no_name(monkeypatch, tmp_path, capsys):
    """ASSIST_TOOLS_NAME=interrupted: after a reply talked over and a sentence without the name,
    set_model changes the default model and end_conversation ends the conversation."""
    g = ScriptedGemini()

    async def script(A, hub, tap, sse):
        s = await wake(A, g, sse)
        await reply(g.ws, 1.5)
        await talk_over(s, g, sse)
        await until(lambda: not s.player.playing())
        await piece(g.ws, "use the other one from now on")
        await call(g.ws, "m", "set_model", {"model": "gpt"})
        await complete(g.ws)
        await until(lambda: g.conns[0]["responses"])
        await call(g.ws, "e", "end_conversation")
        await complete(g.ws)
        await until(lambda: closed(hub), timeout=5)

    A, hub, played = run_board(monkeypatch, tmp_path, script, g, ASSIST_TOOLS_NAME="interrupted")
    err = capsys.readouterr().err
    assert [(r["name"], r["response"]) for _, r in g.conns[0]["responses"]] == [
        ("set_model", {"result": "The default background model is now gpt.", "scheduling": "WHEN_IDLE"}),
        ("end_conversation", {"result": "ok", "scheduling": "SILENT"})]
    assert A.default_model() == "gpt" and "session: ended by request" in err and "not run" not in err


def test_goodbye_cancels_a_call_that_waits_for_the_name(monkeypatch, tmp_path, capsys):
    """After a reply heard out, the model sends ask_model without the name and end_conversation in
    one message: goodbye cancels the call that waits for the name, as it does an awaited one. Nothing
    reaches the background model, no error or low note follows, and the conversation ends by request
    without waiting out ASSIST_TOOL_NAME_WAIT_S."""
    g, seen = ScriptedGemini(), {"asked": []}

    async def script(A, hub, tap, sse):
        A.ask = lambda model, task, history: seen["asked"].append(task) or "twelve miles"
        s = await wake(A, g, sse)
        await reply(g.ws, 0.4)
        await until(lambda: s.timed == 0 and not s.player.playing())
        await piece(g.ws, "and then we move it to friday")
        seen["called"] = time.time()
        await g.ws.send(json.dumps({"toolCall": {"functionCalls": [
            {"id": "a", "name": "ask_model", "args": NAMED_ARGS["ask_model"]},
            {"id": "e", "name": "end_conversation", "args": {}}]}}))
        await complete(g.ws)
        await until(lambda: closed(hub), timeout=5)
        await asyncio.sleep(0.3)

    A, hub, played = run_board(monkeypatch, tmp_path, script, g, ASSIST_CHIME="1")
    err = capsys.readouterr().err
    assert closed_at(hub) - seen["called"] < 1.5
    assert [r["name"] for _, r in g.conns[0]["responses"]] == ["end_conversation"]
    assert seen["asked"] == [] and not has(played, pcm(A, A.LOW_NOTE))
    assert "ask_model: cancelled, the conversation ended" in err and "not run" not in err


def test_the_name_said_over_a_reply_counts_for_the_turn_after_it(monkeypatch, tmp_path):
    """ASSIST_TOOLS_NAME=always. After reply 1 the room says a sentence without the name, which no
    transcript of the model's own flushes; reply 2 begins and a person talks over it with the name
    (Google's transcript). The turn Google heard begin over reply 2 is not taken for the one before
    it: the frank call that follows runs at once, and the two sentences are two dialog lines."""
    g, seen = ScriptedGemini(), {}

    async def script(A, hub, tap, sse):
        s = await wake(A, g, sse)
        await reply(g.ws, 0.4)
        await until(lambda: s.timed == 0 and not s.player.playing())
        await piece(g.ws, "and then we move it to friday")
        await speak(g.ws, 1.5)
        await talk_over(s, g, sse)
        await piece(g.ws, "computer ask frank when the ferry leaves")
        await complete(g.ws)
        seen["called"] = time.time()
        await call(g.ws, "f", "frank", NAMED_ARGS["frank"])
        await until(lambda: g.conns[0]["responses"], timeout=5)
        seen["dialog"] = list(s.dialog)

    A, hub, played = run_board(monkeypatch, tmp_path, script, g, ASSIST_TOOL_NAME_WAIT_S="0.5")
    ((at, r),) = g.conns[0]["responses"]
    assert r["response"].get("result") == StartingHub.ANSWER and len(hub.of("frank")) == 1
    assert at - seen["called"] < 1.5                     # the hub answers after 0.5 s; no wait first
    assert ("person", "and then we move it to friday") in seen["dialog"]


def test_the_models_sound_ends_the_low_notes_exemption_from_the_idle_time(monkeypatch, tmp_path):
    """The low note of a refused call, played while the board is quiet, renews nothing; once the
    model's sound comes as well, what plays counts as the assistant's act again."""
    A = load(monkeypatch, tmp_path, ASSIST_CHIME="1")

    class Player:
        def __init__(self):
            self.sound = []

        def playing(self):
            return bool(self.sound)

        def add(self, pcm):
            self.sound.append(pcm)

        write = add

        def stop(self):
            self.sound.clear()

    class Gemini(FakeWS):
        async def __aiter__(self):
            data = base64.b64encode(bytes(960)).decode()
            yield json.dumps({"serverContent": {"modelTurn": {"parts": [{"inlineData": {"data": data}}]}}})

    s = A.Session("hi")
    s.player, s.sent_at, s.closed_error = Player(), time.time(), ConnectionError
    s.low_note()
    assert s.note_only and s.player.sound == [A.chime_pcm(A.LOW_NOTE)]
    asyncio.run(s.receive(Gemini()))
    assert not s.note_only and len(s.player.sound) == 2


# ---- leftovers of the meeting repair (RESPEAKER-85) -------------------------------------------
def ending(A):
    """Keep every Session the board makes, with the clock time its run() returned as s.ended: by
    then all it played has played and its stream is closed."""
    made = []

    class Ended(A.Session):
        def __init__(self, *a, **k):
            super().__init__(*a, **k)
            self.ended = None
            made.append(self)

        async def run(self):
            try:
                await super().run()
            finally:
                self.ended = time.time()
    A.Session = Ended
    return made


@pytest.mark.parametrize("how", ["closed", "never opened", "going away", "a limit"])
def test_a_wake_not_confirmed_ends_without_any_sound_however_it_ends(monkeypatch, tmp_path, capsys, how):
    """Before the model takes a wake the board plays nothing of its own, however the session ends:
    the voice model's connection closes, or never opens, Google goes away, or a limit falls
    (ASSIST_NAME_MAX_S below ASSIST_WAKE_CONFIRM_S). No end chime, no sound at all."""
    async def answer(g, ws, c):
        if how == "closed":
            await ws.close()
        elif how == "going away":
            await ws.send(json.dumps({"goAway": {"timeLeft": "1s"}}))

    g = WakeGemini(answer, refuse=2 if how == "never opened" else 0)

    async def script(A, hub, tap, sse):
        made = ending(A)
        sse.push("utterance_early", {"text": STORY, "end_at": time.time()})
        await until(lambda: made and made[0].ended is not None, timeout=8)
        seen["confirmed"] = made[0].confirmed

    seen = {}
    A, hub, played = run_board(monkeypatch, tmp_path, script, g, ASSIST_CHIME="1", ASSIST_WAKE_CONFIRM_S="5",
                               ASSIST_NAME_MAX_S="0.5" if how == "a limit" else "180")
    assert seen["confirmed"] is False and not (np.abs(played) > 0).any()
    err = capsys.readouterr().err
    assert {"closed": "session: closed", "never opened": "session: failed",
            "going away": "session: ended by request", "a limit": "no new turn, closing"}[how] in err


@pytest.mark.parametrize("confirmed", [False, True])
@pytest.mark.parametrize("send", ["raises", "never returns"])
def test_not_for_me_stops_the_session_before_its_answer_is_sent(monkeypatch, tmp_path, send, confirmed):
    """not_for_me stops the session at once, whatever becomes of its silent answer: a send that
    raises or never returns does not hold the stop. The reply playing stops; an unconfirmed wake
    loses its end chime, a confirmed one keeps it."""
    A = load(monkeypatch, tmp_path)

    class Link:
        """Gemini's connection: one message, with not_for_me, then nothing; sending fails or hangs."""
        def __init__(self):
            self.sent = []

        def __aiter__(self):
            return self.messages()

        async def messages(self):
            yield json.dumps({"toolCall": {"functionCalls": [{"id": "n", "name": "not_for_me"}]}})
            await asyncio.Event().wait()

        async def send(self, data):
            self.sent.append(json.loads(data))
            if send == "raises":
                raise ConnectionError("closed")
            await asyncio.Event().wait()

    class Playing:
        stopped = False

        def playing(self):
            return not self.stopped

        def stop(self):
            self.stopped = True

    async def main():
        s = A.Session("what is a zentrop", wake="computer what is a zentrop")
        if confirmed:
            s.confirm("its first sound")
        s.player, s.closed_error, link = Playing(), ConnectionError, Link()
        task = asyncio.create_task(s.receive(link))
        await until(lambda: s.done.is_set(), timeout=1)
        state = (s.stopped, s.player.stopped, s.end_chime, [m["toolResponse"]["functionResponses"][0]["name"]
                                                          for m in link.sent])
        task.cancel()
        await asyncio.gather(task, return_exceptions=True)
        return state

    why = "not addressed" if confirmed else "wake not confirmed"
    assert asyncio.run(main()) == (why, True, confirmed, ["not_for_me"])


def test_a_late_confirmation_replays_all_that_followed_the_wake_whatever_the_tap_keeps(monkeypatch, tmp_path):
    """The model takes the wake 2 s after it was sent, and the tap keeps only 1 s (Mic.KEEP; 8 s on
    the board, while ASSIST_WAKE_CONFIRM_S may be longer): what is sent from the confirmation on
    still begins where the wake sentence ended."""
    first = ROOM + 411                                    # the room in the half second after the wake

    async def answer(g, ws, c):
        await asyncio.sleep(1.7)
        c["confirming_at"] = time.time()                  # its first sound confirms the wake
        await StartingGemini.say(g, ws, c, 0.3)

    g = WakeGemini(answer)

    async def script(A, hub, tap, sse):
        A.Mic.KEEP = 1.0
        tap.level = first
        sse.push("utterance_early", {"text": STORY, "end_at": time.time()})
        await asyncio.sleep(0.5)
        tap.level = ROOM
        await until(lambda: g.conns and "confirming_at" in g.conns[0] and any(
            t > g.conns[0]["confirming_at"] and p == ROOM for t, p in g.conns[0]["mic"]), timeout=6)

    A, hub, _ = run_board(monkeypatch, tmp_path, script, g, ASSIST_WAKE_CONFIRM_S="20")
    c = g.conns[0]
    before = [p for t, p in c["mic"] if t < c["confirming_at"]]
    after = [p for t, p in c["mic"] if t >= c["confirming_at"] and p]
    assert before and set(before) == {0}
    assert after[0] == first and after.count(first) >= 4       # half a second of it, sent in 0.1 s pieces


@pytest.mark.parametrize("end", ["dismissed", "idle"])
def test_a_sentence_while_a_finished_session_closes_is_not_taken_into_it(monkeypatch, tmp_path, capsys, end):
    """A session that is over (dismissed, or idle) but still closing (here its player is held open
    after the end chime was queued) is not "in a conversation": a sentence with the name is
    refused (busy), and a dismissal then stops nothing; the end chime plays whole."""
    g = StartingGemini(reply=1.0)
    raw = tmp_path / "played.raw"

    async def script(A, hub, tap, sse):
        made = recording(A)
        hold, close = threading.Event(), A.Player.close

        def held(self, timeout=60):
            hold.wait(5)
            return close(self, timeout)
        A.Player.close = held
        sse.push("utterance_early", {"text": STORY, "end_at": time.time()})
        await until(lambda: g.conns and g.conns[0]["sound_at"])
        if end == "dismissed":
            await asyncio.sleep(0.3)
            sse.push("utterance", {"text": "stop", "end_at": time.time()})
        await until(lambda: closed(hub), timeout=6)       # over, and its player held open
        sse.push("utterance", {"text": ELEVEN, "end_at": time.time()})
        sse.push("utterance", {"text": "stop", "end_at": time.time()})
        sse.push("speech_start", {"az": 10})              # comes after both
        await until(lambda: hub.of("room_activity"))
        seen["sessions"] = len(made)
        hold.set()
        await until(lambda: has(played_now(raw), pcm(A, A.END_CHIME)), timeout=5)

    seen = {}
    A, hub, played = run_board(monkeypatch, tmp_path, script, g, ASSIST_CHIME="1",
                               ASSIST_IDLE="0.5" if end == "idle" else "20")
    err = capsys.readouterr().err
    assert err.count("wake: final transcript, name 1, exact, word 6 of 11; refused (busy)") == 1
    assert "; in a conversation" not in err
    assert err.count("session: stopped") == (end == "dismissed")
    assert seen["sessions"] == 1 and len(g.conns) == 1


def test_a_sentence_that_asks_it_not_to_stop_is_no_dismissal(monkeypatch, tmp_path):
    """A stop phrase right after "don't", "do not" or "never" that open their clause (alone, or
    after "no", "please" or the name) asks the board to go on; every other stop still stops."""
    A = load(monkeypatch, tmp_path)
    for text in ["Don't stop.", "No, don't stop!", "no don't stop", "Please don't stop", "Do not stop",
                 "Never stop.", "Computer, don't stop.", "Don’t stop", "dont stop", "I said, don't stop",
                 "Don't go away", "Don't cancel it"]:
        assert not A.is_dismissal(text), text
    for text in ["Stop.", "No, stop!", "Don't, stop.", "Don't. Stop.", "Don't - stop", "Don't stop. Stop!",
                 "Why don't you stop", "You don't stop", "Just stop", "Stop, don't", "Never, stop",
                 "computer stop and don't go on", "not now", "Don't stop, shut up", "please stop"]:
        assert A.is_dismissal(text), text


def test_mute_that_ends_or_refuses_a_start_reports_it_muted(monkeypatch, tmp_path, capsys):
    """Mute ends a start that is still silent: the start is busy, muted (not failed). So is a start
    that comes while muted, and one that comes with mute right behind it, whichever is first."""
    g = StartingGemini(silent=True)

    async def script(A, hub, tap, sse):
        await hub.start("s1", expires_in=5)
        await until(lambda: g.conns and g.conns[0]["texts"])
        await hub.ws.send(json.dumps({"type": "board_set", "id": "m1", "mute": True}))
        await until(lambda: hub.of("start_result", id="s1") and closed(hub))
        await hub.start("s2")                                          # while muted
        await hub.ws.send(json.dumps({"type": "board_set", "id": "u1", "mute": False}))
        await until(lambda: hub.of("start_result", id="s2") and hub.of("board_set_ack", id="u1"))
        await until(lambda: [m["state"] for _, m in hub.of("board_state")][-1:] == ["idle"])   # s1 closed
        await hub.start("s3")                                          # and mute right behind it
        await hub.ws.send(json.dumps({"type": "board_set", "id": "m2", "mute": True}))
        await until(lambda: hub.of("start_result", id="s3"))
        await until(lambda: [m["state"] for _, m in hub.of("board_state")][-1:] == ["idle"])

    A, hub, played = run_board(monkeypatch, tmp_path, script, g)
    muted = {"outcome": "busy", "error": "The board is muted."}
    assert [m for _, m in hub.of("start_result")] == [
        {"type": "start_result", "id": sid, **muted} for sid in ("s1", "s2", "s3")]
    assert capsys.readouterr().err.count("busy (the board is muted)") == 3
