"""board/rsp-assistant: wake name, model list, resampling, tools, and one whole session against a
stand-in Gemini Live server; and the microphone tap it reads in board/rsp-stt.py."""
import asyncio
import base64
import importlib.machinery
import importlib.util
import json
import os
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
