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
    assert [f["name"] for f in s["tools"][0]["functionDeclarations"]] == ["ask_model", "set_model", "end_conversation"]
    assert all(f["behavior"] == "NON_BLOCKING" for f in s["tools"][0]["functionDeclarations"])
    assert "gpt" in s["systemInstruction"]["parts"][0]["text"]
    assert log["text"] == "ask gpt what 17 times 23 is"
    assert log["tool"]["response"] == {"result": "gpt: three hundred ninety-one", "model": "gpt",
                                       "scheduling": "WHEN_IDLE"}
    played = np.frombuffer((tmp_path / "played.raw").read_bytes(), "<i2")
    loud = (np.abs(played) > 1000).sum() / 16000
    assert 0.9 < loud < 1.1                    # two half-second replies at 16 kHz; the third was dropped
    assert log["audio"] > 20
    assert 0 in mic_sent and 1000 in mic_sent  # silence while it spoke, the microphone otherwise


# ---- the tap in rsp-stt ----------------------------------------------------------------------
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
