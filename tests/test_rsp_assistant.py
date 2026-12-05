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
    assert [f["name"] for f in s["tools"][0]["functionDeclarations"]] == ["ask_model", "set_model", "frank", "end_conversation"]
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
    beforehand; the microphone goes from where the wake utterance ended, including what was
    said before the session started; the final transcript of the same words wakes nothing."""
    pytest.importorskip("websockets")
    from websockets.asyncio.server import serve

    tap, sse = FakeTap(500), FakeEvents()
    conns = []                                  # per connection: when set up, what came after
    mark = {}
    listener = {}                               # serve()'s thread reading the events, and how it ended

    async def gemini(ws):
        c = {"opened": time.time(), "texts": [], "audio": []}
        conns.append(c)
        json.loads(await ws.recv())
        await ws.send(json.dumps({"setupComplete": {}}))
        async for message in ws:
            m = json.loads(message)
            if "realtimeInput" in m and "text" in m["realtimeInput"]:
                c["texts"].append((time.time(), m["realtimeInput"]["text"]))
                reply = base64.b64encode(np.full(24000 // 4, 3000, "<i2").tobytes()).decode()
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
    assert [t for _, t in texts] == ["what's the time"]           # one wake, from the early transcript
    first = conns[0]
    assert first["texts"], "the session opened before the wake was not the one used"
    assert first["opened"] < mark["end_at"]
    assert len(conns) == 2                                         # a new ready session afterwards
    audio = first["audio"]
    assert audio and all(peak != 500 for _, _, peak in audio)      # nothing from before the wake words ended
    t0 = audio[0][0]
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
    pytest.importorskip("websockets")
    from websockets.asyncio.server import serve

    tap = FakeTap(700)
    current = [None]
    during = []

    async def gemini(ws):
        json.loads(await ws.recv())
        await ws.send(json.dumps({"setupComplete": {}}))
        async for message in ws:
            m = json.loads(message)
            if "realtimeInput" in m and "text" in m["realtimeInput"]:
                reply = base64.b64encode(np.full(24000, 3000, "<i2").tobytes()).decode()    # 1 s
                await ws.send(json.dumps({"serverContent": {"modelTurn": {"parts": [{"inlineData": {"data": reply}}]},
                                                            "turnComplete": True}}))
                await ws.send(json.dumps({"toolCall": {"functionCalls": [{"id": "e", "name": "end_conversation"}]}}))
                await asyncio.sleep(0.3)
                current[0].on_event("speech_start", {})
                await asyncio.sleep(0.3)
                during.append(True)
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
    assert len(during) > 3 and set(during[1:]) == {0}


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
