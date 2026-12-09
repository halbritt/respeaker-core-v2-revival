"""A conversation that Frank starts, through the whole chain: the real bridge process
(hub/rsp-frank-bridge, driven by StandInDot as ChatGPT and Frank), the hub (hub/rsp-hub) in this
process with starts on, and the board's own serve() (board/rsp-assistant). Only the two ends and
the board's surroundings are stand-ins: ChatGPT and Frank, Gemini Live, rsp-stt's events and
microphone tap, the player (a fake aplay) and the clock the hub's limits read. Everything talks
over the loopback interface or a Unix socket; nothing reaches a real service.

Each test asserts on what the two ends received: the speak tool's results and the
voice.requested events at StandInDot (with re), the texts and tool results at the stand-in
Gemini. The idle and slow-answer times are shortened, so the whole file takes some seconds."""
import asyncio
import base64
import datetime
import json
import os
import re
import time

import numpy as np
import pytest

from frank_standin import StandInDot
from test_rsp_assistant import FakeEvents, FakeTap, fake_aplay, load as load_board
from test_rsp_hub import load_hub

FRANK_TEXT = "Canary-frank 61c2: the parcel came. Shall I ask them to leave it at the back?"
REPLY = "canary-reply 7d40 yes please leave it at the back"      # the person's answer, for Frank
ASK = "canary-ask 2b9f what is on tomorrow"                      # a later "ask Frank", for Frank
ANSWER = "Canary-answer 93ea: done, it goes to the back door."     # Frank's answers
CANARIES = ("anary-frank", "anary-reply", "anary-ask", "anary-answer", "parcel")
QUIET_LEVEL, PERSON = 0, 2000                                      # levels of the fake tap
DAY, NIGHT = (2026, 12, 4, 14, 0), (2026, 12, 4, 23, 0)            # the clock the hub's limits read
SPEAKING = re.compile(r"speaking; id ([0-9a-f]{32})\. If the person replies, the reply arrives as a "
                      r"voice\.requested event whose data has re\.id equal to this id\.")


def local(*args):
    return datetime.datetime(*args).astimezone()


async def until(cond, timeout=10.0):
    end = time.monotonic() + timeout
    while not cond():
        assert time.monotonic() < end, "timed out"
        await asyncio.sleep(0.02)


class Gemini:
    """Gemini Live for the chain. Per connection it keeps what it received with the clock time:
    the texts, the tool results and when the connection closed. It says Frank's message (with
    that as its transcript) when it gets the start note, says a short sentence for the slow-answer
    note, calls frank with the person's words when the person answers (the tap at PERSON; at most
    `replies` times a conversation, each after the last call's result), calls frank with ASK when
    a wake's words reach it, and says each frank result. The person's first answer to Frank's
    message needs no name; from the second on its transcript says the name, as the board asks of a
    later turn that reaches Frank (ASSIST_TOOLS_NAME=always)."""

    def __init__(self, replies=1):
        self.replies, self.conns, self.tasks, self.calls = replies, [], [], 0
        self.slow_note = None                   # board/rsp-assistant's SLOW_NOTE, set by the test

    def spawn(self, coro):
        self.tasks.append(asyncio.get_running_loop().create_task(coro))

    async def handler(self, ws):
        import websockets
        c = {"texts": [], "responses": [], "closed_at": None, "armed": True, "replied": 0}
        self.conns.append(c)
        json.loads(await ws.recv())                                    # the setup
        await ws.send(json.dumps({"setupComplete": {}}))
        try:
            async for message in ws:
                m, now = json.loads(message), time.time()
                given = m.get("realtimeInput", {})
                if "text" in given:
                    c["texts"].append((now, given["text"]))
                    self.spawn(self.on_text(ws, given["text"]))
                elif "audio" in given:
                    level = int(np.abs(np.frombuffer(base64.b64decode(given["audio"]["data"]), "<i2")).max())
                    if level == PERSON and c["armed"] and c["replied"] < self.replies:
                        c["armed"], c["replied"] = False, c["replied"] + 1
                        heard = REPLY if c["replied"] == 1 else "computer " + REPLY
                        self.spawn(self.call_frank(ws, "tell", REPLY, heard=heard))
                elif "toolResponse" in m:
                    (r,) = m["toolResponse"]["functionResponses"]
                    c["responses"].append((now, r))
                    if r["name"] == "frank":
                        c["armed"] = True
                        self.spawn(self.say(ws, "Frank says: %s" % r["response"].get("result"), 0.3))
        except websockets.ConnectionClosed:
            pass
        finally:
            c["closed_at"] = time.time()

    async def on_text(self, ws, text):
        if text.startswith("(Note from the speaker, not from the person: Frank, the person's own agent"):
            await asyncio.sleep(0.2)
            await self.say(ws, "A message from Frank: " + FRANK_TEXT, 0.5)
        elif text == self.slow_note:
            await self.say(ws, "Frank needs a little longer.", 0.3)
        else:                                                          # a wake's words
            await self.call_frank(ws, "ask", ASK)

    async def say(self, ws, transcript, seconds):
        data = base64.b64encode(np.full(int(24000 * seconds), 3000, "<i2").tobytes()).decode()
        await ws.send(json.dumps({"serverContent": {"modelTurn": {"parts": [{"inlineData": {"data": data}}]},
                                                    "outputTranscription": {"text": transcript}}}))
        await ws.send(json.dumps({"serverContent": {"turnComplete": True}}))

    async def call_frank(self, ws, mode, text, heard=None):
        self.calls += 1
        if heard:
            await ws.send(json.dumps({"serverContent": {"inputTranscription": {"text": heard}}}))
        await ws.send(json.dumps({"toolCall": {"functionCalls": [
            {"id": "f%d" % self.calls, "name": "frank", "args": {"mode": mode, "text": text}}]}}))
        await ws.send(json.dumps({"serverContent": {"turnComplete": True}}))


class Chain:
    """What one run gives the test: the stand-ins, the loaded board module and each part's log."""

    def __init__(self, dot, gemini, tap, sse, board, hub_module, hub):
        self.dot, self.gemini, self.tap, self.sse, self.A, self.H, self.hub = dot, gemini, tap, sse, board, hub_module, hub
        self.hub_log, self.board_log, self.bridge_log = [], [], ""
        self.played = b""

    def speaking_id(self, result):
        """The id in speak's result, which must be the success sentence."""
        assert result["isError"] is False, result
        (part,) = result["content"]
        m = SPEAKING.fullmatch(part["text"])
        assert m, part["text"]
        return m.group(1)


def run_chain(mp, tmp_path, script, clock=DAY, board=True, gemini=None, **env):
    """Run the whole chain with script(chain) driving it; returns the Chain when it is over.
    env goes to the hub and the board (HUB_* and ASSIST_* settings). mp is a MonkeyPatch."""
    websockets = pytest.importorskip("websockets")
    from websockets.asyncio.server import serve

    dot = StandInDot(tmp_path / "dot", reply=lambda mode, text: ANSWER)
    (tmp_path / "dot").mkdir()
    hub_env = {k: v for k, v in env.items() if k.startswith("HUB_")}
    board_env = {k: v for k, v in env.items() if k.startswith("ASSIST_")}
    H = load_hub(mp, tmp_path, HUB_FRANK_BRIDGE=str(dot.socket), HUB_FRANK_START="1", **hub_env)
    limits, unread = H.configured_starts()
    assert unread is None
    hub = H.Hub(ha=None, agents=[], tips=lambda f: [], bridge=H.configured_bridge(), starts=limits)
    hub.starts.clock = lambda: local(*clock)
    tap, sse = FakeTap(QUIET_LEVEL), FakeEvents()
    mp.setenv("PATH", f"{fake_aplay(tmp_path)}{os.pathsep}{os.environ['PATH']}")
    A = load_board(mp, tmp_path, **{"ASSIST_TAP": tap.addr, "ASSIST_EVENTS": sse.url, "ASSIST_HUB_TOKEN": "sesame",
                                    "ASSIST_SEARCH": "0", "ASSIST_WARM_S": "0", "ASSIST_GAIN": "1",
                                    "ASSIST_IDLE": "1", "ASSIST_FRANK_SLOW_S": "0", **board_env})
    gemini = gemini or Gemini()
    gemini.slow_note = A.SLOW_NOTE
    chain = Chain(dot, gemini, tap, sse, A, H, hub)
    mp.setattr(H, "log", chain.hub_log.append)                     # each part's log on its own
    mp.setattr(A, "log", chain.board_log.append)

    async def main():
        tasks = []
        try:
            assert await dot.start(), dot.log
            assert "result" in await dot.subscribe()
            async with serve(hub.serve_client, "127.0.0.1", 0) as hs, serve(gemini.handler, "127.0.0.1", 0) as gs:
                tasks.append(asyncio.create_task(hub.starts.attend()))
                assert await dot.wait_log("the hub began attending")
                if board:
                    A.GEMINI_URL = "ws://127.0.0.1:%d/" % gs.sockets[0].getsockname()[1]
                    A.HUB = "ws://127.0.0.1:%d" % hs.sockets[0].getsockname()[1]
                    tasks.append(asyncio.create_task(A.serve()))
                    await until(lambda: any("takes starts" in line for line in chain.hub_log))
                await script(chain)
            dot.check()
        finally:
            for t in tasks + gemini.tasks:
                t.cancel()
            await asyncio.gather(*tasks, *gemini.tasks, return_exceptions=True)
            chain.bridge_log = await dot.stop()
            await dot.close()

    try:
        asyncio.run(main())
    finally:
        sse.close()
        tap.srv.close()
    played = tmp_path / "played.raw"
    chain.played = played.read_bytes() if played.exists() else b""
    return chain


def closed(chain, n):
    """The board has ended its n-th conversation: it closed that Gemini connection and is back to
    waiting for the name (its log line "session: closed")."""
    conns = chain.gemini.conns
    return (len(conns) >= n and conns[n - 1]["closed_at"] is not None
            and chain.board_log.count("session: closed") >= n)


# ---- 1 and 5: a start, the person's reply, a later "ask Frank"; what is kept afterwards --------
async def start_and_reply(chain):
    dot, gemini = chain.dot, chain.gemini
    chain.result = await dot.speak(FRANK_TEXT)
    chain.tap.level = PERSON                                     # the person answers after the message
    await dot.until(lambda: dot.events, timeout=10)
    chain.tap.level = QUIET_LEVEL
    await until(lambda: closed(chain, 1))
    chain.sse.push("utterance", {"text": "Computer, ask Frank what is on tomorrow", "end_at": time.time()})
    await until(lambda: closed(chain, 2))


@pytest.fixture(scope="module")
def first_case(tmp_path_factory):
    with pytest.MonkeyPatch.context() as mp:
        return run_chain(mp, tmp_path_factory.mktemp("first"), start_and_reply)


def test_a_start_and_the_reply_carry_re_through_the_whole_chain(first_case):
    """speak returns speaking with an id; Gemini got Frank's text in the start note; the person's
    reply reaches Frank as an event whose re holds that id and Frank's text, and Frank's answer
    reaches Gemini as the frank call's result. After the conversation closed, a further "ask
    Frank" (woken by name) reaches Frank as an event without re."""
    chain = first_case
    sid = chain.speaking_id(chain.result)
    first, later = chain.gemini.conns
    assert first["texts"][0][1] == chain.A.start_note(FRANK_TEXT)          # the note, Frank's text quoted in it
    assert json.dumps(FRANK_TEXT) in first["texts"][0][1]
    reply, ask = chain.dot.events
    assert reply["data"].get("re") == {"id": sid, "text": FRANK_TEXT}
    assert (reply["data"]["mode"], reply["data"]["text"]) == ("tell", REPLY)
    assert [r["response"].get("result") for _, r in first["responses"]] == [ANSWER]
    assert "re" not in ask["data"] and (ask["data"]["mode"], ask["data"]["text"]) == ("ask", ASK)
    assert later["texts"][0][1] == chain.A.wake_note("Computer, ask Frank what is on tomorrow")
    assert "speak" in chain.dot.instructions and "re holds the id speak returned" in chain.dot.instructions
    assert [r["response"].get("result") for _, r in later["responses"]] == [ANSWER]
    assert [(rid, text) for rid, text, _ in chain.dot.calls] == [(reply["data"]["id"], ANSWER), (ask["data"]["id"], ANSWER)]


def test_what_is_kept_after_a_start_and_a_reply(first_case):
    """The bridge's state directory holds the subscription only; neither the bridge's log nor the
    hub's holds Frank's text, the person's words or Frank's answer. The board's journal records
    what was said in the conversation, as for every conversation (README says so)."""
    chain = first_case
    assert sorted(p.name for p in chain.dot.state.iterdir()) == ["subscriptions.json"]
    saved = (chain.dot.state / "subscriptions.json").read_text()
    assert list(json.loads(saved)) and not any(c in saved for c in CANARIES)
    hub_log = "\n".join(chain.hub_log)
    for log in (chain.bridge_log, hub_log):
        assert not any(c in log for c in CANARIES), log
    sid = chain.speaking_id(chain.result)
    assert re.search(r"^Frank start %s: \d+ words; speaking after \d+\.\d s$" % sid[:8], hub_log, re.M)
    assert re.search(r"^Frank \w+ tell: \d+ words, re %s$" % sid[:8], hub_log, re.M)
    assert "start %s, %d words: speaking after" % (sid[:8], len(FRANK_TEXT.split())) in chain.bridge_log
    assert re.search(r"request [0-9a-f]{8} tell, \d+ words, reply to %s: accepted" % sid[:8], chain.bridge_log)
    assert "session: start by Frank (%d words)" % len(FRANK_TEXT.split()) in chain.board_log
    assert any(line == "assistant: A message from Frank: " + FRANK_TEXT for line in chain.board_log)
    assert any(line == "person: " + REPLY for line in chain.board_log)


# ---- 2: Frank answers the reply slowly ------------------------------------------------------
def test_a_slow_answer_keeps_the_conversation_and_the_next_turn_keeps_re(monkeypatch, tmp_path):
    """Frank answers the reply after 1.8 s, longer than the board's idle time (1 s) and its
    slow-answer time (0.8 s): the conversation stays open, Gemini gets the slow-answer note once
    and then the answer, and the person's next turn reaches Frank with the same re."""
    async def script(chain):
        dot = chain.dot
        chain.result = await dot.speak(FRANK_TEXT)
        dot.answer_delay = 1.8
        chain.tap.level = PERSON
        await dot.until(lambda: dot.events, timeout=10)
        dot.answer_delay = 0.0                                   # the next turn is answered at once
        await dot.until(lambda: len(dot.events) == 2, timeout=10)
        chain.tap.level = QUIET_LEVEL
        await until(lambda: closed(chain, 1))

    chain = run_chain(monkeypatch, tmp_path, script, gemini=Gemini(replies=2), ASSIST_FRANK_SLOW_S="0.8")
    sid = chain.speaking_id(chain.result)
    (c,) = chain.gemini.conns
    notes = [t for t, text in c["texts"] if text == chain.A.SLOW_NOTE]
    assert len(notes) == 1
    (first_at, first), (second_at, second) = c["responses"]
    assert first["response"].get("result") == ANSWER and second["response"].get("result") == ANSWER
    assert notes[0] < first_at < c["closed_at"]                  # still open when the answer came
    one, two = chain.dot.events
    assert one["data"].get("re") == two["data"].get("re") == {"id": sid, "text": FRANK_TEXT}
    assert one["data"]["id"] != two["data"]["id"]


# ---- 3 and 4: a refusal, and no board ------------------------------------------------------
def test_quiet_hours_refuse_through_the_whole_chain_and_the_board_hears_nothing(monkeypatch, tmp_path):
    async def script(chain):
        chain.result = await chain.dot.speak(FRANK_TEXT)
        await asyncio.sleep(0.5)                                 # time for anything the board would do

    chain = run_chain(monkeypatch, tmp_path, script, clock=NIGHT, HUB_FRANK_START_QUIET="22:00-07:00",
                      ASSIST_CHIME="1")
    end = local(2026, 12, 5, 7, 0).isoformat(timespec="seconds").replace("+00:00", "Z")
    assert chain.result == {"content": [{"type": "text", "text": "not now, not before %s" % end}], "isError": True}
    assert chain.gemini.conns == [] and chain.played == b""      # no session, not even the chime
    assert chain.dot.events == []


def test_with_no_board_connected_speak_cannot_reach_the_speaker(monkeypatch, tmp_path):
    async def script(chain):
        chain.result = await chain.dot.speak(FRANK_TEXT)

    chain = run_chain(monkeypatch, tmp_path, script, board=False)
    assert chain.result == {"content": [{"type": "text", "text": "the speaker cannot be reached right now"}],
                            "isError": True}
    assert chain.gemini.conns == []
