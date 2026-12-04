"""hub/rsp-hub: the agents' facts from a stand-in Home Assistant, the arbiter's topic matching,
the token check; and the hub, rsp-assistant and a stand-in Gemini together: the background
reaches the session as it starts, and a tip the person's words call for is spoken only after
the reply, once the board is quiet."""
import asyncio
import base64
import datetime
import importlib.machinery
import importlib.util
import json
import os
import time
import uuid
from pathlib import Path

import numpy as np
import pytest

from conftest import BOARD_DIR
from test_rsp_assistant import FakeTap, fake_aplay, load as load_assistant

HUB = Path(__file__).resolve().parents[1] / "hub" / "rsp-hub"


def load_hub(monkeypatch, tmp_path, **env):
    token = tmp_path / "hub-token"
    token.write_text("sesame\n")
    for k, v in {"HUB_TOKEN_FILE": str(token), **env}.items():
        monkeypatch.setenv(k, v)
    name = f"rsp_hub_test_{uuid.uuid4().hex}"
    loader = importlib.machinery.SourceFileLoader(name, str(HUB))
    spec = importlib.util.spec_from_file_location(name, str(HUB), loader=loader)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


class FakeHA:
    """Answers the ha-mcp tool calls the agents make."""

    def __init__(self, person_state="home"):
        self.person_state = person_state
        now = datetime.datetime.now().astimezone()
        tomorrow = (now + datetime.timedelta(days=1)).replace(hour=7, minute=0, second=0, microsecond=0)
        self.events = [
            {"start": {"dateTime": (now - datetime.timedelta(hours=1)).isoformat()},
             "end": {"dateTime": (now + datetime.timedelta(hours=1)).isoformat()}, "summary": "Ongoing  thing "},
            {"start": {"dateTime": (now - datetime.timedelta(hours=3)).isoformat()},
             "end": {"dateTime": (now - datetime.timedelta(hours=2)).isoformat()}, "summary": "Over already"},
            {"start": {"dateTime": tomorrow.isoformat()}, "end": {"dateTime": tomorrow.isoformat()},
             "summary": "Bike ride", "location": "12 Some Street"},
            {"start": {"date": tomorrow.date().isoformat()}, "end": {"date": tomorrow.date().isoformat()},
             "summary": "Payday"},
        ]
        self.calls = []

    def call(self, name, args):
        self.calls.append(name)
        if name == "ha_search":
            return {"entities": [{"entity_id": "person.someone"}]}
        if name == "ha_get_state" and args.get("attribute_keys"):
            return {"attributes": {"temperature_unit": "°F"}}
        if name == "ha_get_state":
            return {"state": self.person_state}
        if name == "ha_call_service":
            today = datetime.datetime.now().astimezone()
            return {"service_response": {"weather.forecast_home": {"forecast": [
                {"datetime": (today + datetime.timedelta(days=i)).isoformat(), "condition": c,
                 "temperature": hi, "templow": lo, "precipitation": 0, "wind_speed": 5}
                for i, (c, hi, lo) in enumerate([("sunny", 57, 43), ("partlycloudy", 61, 42), ("rainy", 55, 48)])]}}}
        if name == "ha_config_get_calendar_events":
            return {"events": self.events}
        raise AssertionError(name)


def test_agents_turn_home_assistant_into_short_facts(monkeypatch, tmp_path):
    H = load_hub(monkeypatch, tmp_path, HUB_CALENDARS="calendar.a", HUB_PLACES="home=Springfield")
    ha = FakeHA()
    assert H.Personal().gather(ha) == ["The person is at home in Springfield."]
    assert H.Personal().gather(FakeHA("not_home")) == ["The person is away from home; where exactly is not known."]
    assert H.Personal().gather(FakeHA("work")) == ["The person is at work."]
    (w,) = H.Weather().gather(ha)
    assert w == ("Forecast at home: today sunny, high 57°F, low 43°F; tomorrow partlycloudy, high 61°F, "
                 "low 42°F; " + (datetime.date.today() + datetime.timedelta(days=2)).strftime("%A")
                 + " rainy, high 55°F, low 48°F.")
    (a,) = H.Agenda().gather(ha)
    assert "now until" in a and "Ongoing thing" in a                # under way, spaces tidied
    assert "Over already" not in a
    assert "tomorrow, all day: Payday" in a and "tomorrow at 7 am: Bike ride" in a
    assert "Some Street" not in a                                  # no addresses unless asked


def test_topics_match_whole_words_and_need_two(monkeypatch, tmp_path):
    H = load_hub(monkeypatch, tmp_path)
    topics = ["weather", "ride", "cold", "tomorrow"]
    assert H.matches(topics, "How's the weather tomorrow?") == ["weather", "tomorrow"]
    assert H.matches(topics, "riding tomorrow") == ["ride", "tomorrow"]
    assert H.matches(["bike ride"], "a ride on the bike") == ["bike ride"]
    assert H.matches(topics, "the colder weathervane") == []      # whole words after a light stem


class FakeClient:
    def __init__(self):
        self.sent = []

    async def send(self, text):
        self.sent.append(json.loads(text))


def test_arbiter_nudges_once_per_tip_and_turn(monkeypatch, tmp_path):
    H = load_hub(monkeypatch, tmp_path, HUB_MAX_NUDGES="2")
    hub = H.Hub(ha=None, agents=[], tips=lambda facts: [])
    hub.tips = [{"tip": "Wear the long bibs.", "topics": ["weather", "ride", "cold", "tomorrow"]},
                {"tip": "Leave by 8:40.", "topics": ["leave", "tomorrow", "office"]}]
    ws = FakeClient()

    async def go(*msgs):
        for m in msgs:
            await hub.on_message(ws, m)

    asyncio.run(go({"type": "session", "state": "open"}, {"type": "heard", "text": "what about tomorrow"}))
    assert ws.sent == []                                           # one topic is not enough
    asyncio.run(go({"type": "heard", "text": "and the weather?"}))
    assert len(ws.sent) == 1 and "long bibs" in ws.sent[0]["text"] and ws.sent[0]["type"] == "nudge"
    asyncio.run(go({"type": "heard", "text": "when should I leave for the office"}))
    assert len(ws.sent) == 1                                       # one per turn
    asyncio.run(go({"type": "said", "text": "Sunny."}, {"type": "heard", "text": "weather tomorrow again?"}))
    assert len(ws.sent) == 1                                       # each tip once
    asyncio.run(go({"type": "heard", "text": "when do I leave for the office tomorrow"}))
    assert len(ws.sent) == 2 and "8:40" in ws.sent[1]["text"]


def test_gather_builds_the_prefetch_and_asks_for_tips_only_on_change(monkeypatch, tmp_path):
    H = load_hub(monkeypatch, tmp_path, HUB_CALENDARS="calendar.a")
    asked = []
    hub = H.Hub(ha=FakeHA(), tips=lambda facts: asked.append(facts) or [{"tip": "x", "topics": ["a", "b"]}])
    assert asyncio.run(hub.gather()) is True
    text = hub.prefetch_text()
    assert text.startswith("(Background from the person's own agents") and "Bike ride" in text and "at home" in text
    assert len(asked) == 1 and "Forecast at home" in asked[0]
    assert asyncio.run(hub.gather()) is False and len(asked) == 1


def test_hub_refuses_a_client_without_the_token(monkeypatch, tmp_path):
    websockets = pytest.importorskip("websockets")
    from websockets.asyncio.server import serve
    H = load_hub(monkeypatch, tmp_path)
    hub = H.Hub(ha=None, agents=[], tips=lambda f: [])

    async def main():
        async with serve(hub.serve_client, "127.0.0.1", 0) as server:
            url = "ws://127.0.0.1:%d" % server.sockets[0].getsockname()[1]
            async with websockets.connect(url) as ws:
                await ws.send(json.dumps({"type": "hello", "token": "wrong"}))
                with pytest.raises(websockets.ConnectionClosed):
                    await asyncio.wait_for(ws.recv(), 5)
            async with websockets.connect(url) as ws:
                await ws.send(json.dumps({"type": "hello", "token": "sesame"}))
                assert json.loads(await asyncio.wait_for(ws.recv(), 5))["type"] == "prefetch"

    asyncio.run(main())


@pytest.mark.parametrize("source", ["agenda", "dot"])
def test_hub_assistant_and_gemini_together(monkeypatch, tmp_path, source):
    """"How's the weather tomorrow?": the session starts with the background; the hub hears the
    words, the bib tip is offered, and the board says it after the forecast, not over it."""
    pytest.importorskip("websockets")
    from websockets.asyncio.server import serve
    H = load_hub(monkeypatch, tmp_path, HUB_CALENDARS="calendar.a")
    tip = "Wear the long bibs for the ride."
    cues = []

    class StandInDot:
        async def contribute(self, topics, expires_at):
            cues.append(topics)
            return {"kind": "nudge", "text": tip, "topics": ["weather", "tomorrow"]}

    hub = H.Hub(ha=FakeHA(), dot=StandInDot() if source == "dot" else None, tips=lambda facts:
                [{"tip": tip, "topics": ["weather", "ride", "tomorrow"]}] if source == "agenda" else [])
    log = {"context": None, "texts": [], "reply_sent_at": None}

    async def gemini(ws):
        json.loads(await ws.recv())
        await ws.send(json.dumps({"setupComplete": {}}))
        async for message in ws:
            m = json.loads(message)
            if "clientContent" in m:
                log["context"] = m["clientContent"]["turns"][0]["parts"][0]["text"]
            elif "realtimeInput" in m and "text" in m["realtimeInput"]:
                log["texts"].append((time.time(), m["realtimeInput"]["text"]))
                reply = base64.b64encode(np.full(24000, 3000, "<i2").tobytes()).decode()     # 1 s
                if len(log["texts"]) == 1:
                    log["reply_sent_at"] = time.time()
                    await ws.send(json.dumps({"serverContent": {"modelTurn": {"parts": [{"inlineData": {"data": reply}}]},
                                                                "outputTranscription": {"text": "Sunny, 61."}}}))
                    await ws.send(json.dumps({"serverContent": {"turnComplete": True}}))
                else:
                    await ws.send(json.dumps({"toolCall": {"functionCalls": [{"id": "e", "name": "end_conversation"}]}}))
                    await ws.send(json.dumps({"serverContent": {"modelTurn": {"parts": [{"inlineData": {"data": reply}}]},
                                                                "turnComplete": True}}))

    async def main(A):
        await hub.gather()
        async with serve(hub.serve_client, "127.0.0.1", 0) as hs, serve(gemini, "127.0.0.1", 0) as gs:
            A.GEMINI_URL = "ws://127.0.0.1:%d/" % gs.sockets[0].getsockname()[1]
            link = A.HubLink("ws://127.0.0.1:%d" % hs.sockets[0].getsockname()[1], "sesame")
            task = asyncio.create_task(link.run())
            for _ in range(100):
                await asyncio.sleep(0.05)
                if link.prefetch:
                    break
            await asyncio.wait_for(A.converse("how's the weather tomorrow?", mic=A.Mic(tap.addr), hub=link), 20)
            task.cancel()

    tap = FakeTap(0)
    monkeypatch.setenv("PATH", f"{fake_aplay(tmp_path)}{os.pathsep}{os.environ['PATH']}")
    A = load_assistant(monkeypatch, tmp_path, ASSIST_TAP=tap.addr, ASSIST_WARM_S="0", ASSIST_IDLE="4",
                       ASSIST_SEARCH="0", ASSIST_NUDGE_GAP_MS="300")
    asyncio.run(main(A))
    tap.srv.close()

    assert log["context"].startswith("(It is now ") and "Bike ride" in log["context"]
    assert [t for _, t in log["texts"]][0] == "how's the weather tomorrow?"
    assert len(log["texts"]) == 2 and "long bibs" in log["texts"][1][1] and source + " agent" in log["texts"][1][1]
    assert cues == ([["weather", "tomorrow"]] if source == "dot" else [])
    # the 1 s forecast had played (plus the tail) before the tip was sent
    assert log["texts"][1][0] - log["reply_sent_at"] >= 1.2


def test_dot_fact_waits_for_quiet_and_uses_shared_allowance(monkeypatch, tmp_path):
    H = load_hub(monkeypatch, tmp_path, HUB_MAX_NUDGES="1")
    A = load_assistant(monkeypatch, tmp_path)
    board = A.Session("weather")
    sent = []
    board.hub = type("Link", (), {"send": sent.append})()
    board.ws = FakeClient()
    cue = []

    class Dot:
        async def contribute(self, topics, expires_at):
            cue.append(topics)
            return {"kind": "fact", "text": "There is a ride planned."}

    hub = H.Hub(agents=[], dot=Dot())
    peer = FakeClient()

    async def main():
        await hub.on_message(peer, {"type": "heard", "text": "weather before a session"})
        assert hub.sessions[peer]["task"] is None
        await hub.on_message(peer, {"type": "session", "state": "open", "id": board.hub_id, "quiet_offers": True})
        await hub.on_message(peer, {"type": "heard", "text": "secret phrase; weather tomorrow"})
        await hub.on_message(peer, {"type": "said", "text": "unrelated private answer"})
        await hub.sessions[peer]["task"]
        assert cue == [["weather", "tomorrow"]]
        offer, = peer.sent
        assert offer["type"] == "whisper" and offer["quiet"] and offer["session"] == board.hub_id
        board.offer(dict(offer, session="old"))
        assert not board.offers
        board.offer(offer)
        board.quiet = lambda: False
        await board.nudge()
        assert not board.ws.sent and not sent
        board.quiet = lambda: True
        await board.nudge()
        fact, = board.ws.sent
        context = fact["clientContent"]
        assert context["turnComplete"] is False and "ride planned" in context["turns"][0]["parts"][0]["text"]
        assert sent == [{"type": "delivered", "id": offer["id"], "channel": "whisper"}]
        hub.tips = [{"tip": "Other weather tip.", "topics": ["weather"]}]
        await hub.on_message(peer, {"type": "heard", "text": "weather now"})
        assert len(peer.sent) == 1
        assert hub.sessions[peer]["task"] is None

    asyncio.run(main())


@pytest.mark.parametrize("boundary", ["close", "replace", "next turn", "expire", "local tip"])
def test_late_dot_cannot_bypass_turn_or_session(monkeypatch, tmp_path, boundary):
    ttl = "0.15" if boundary == "expire" else "5"
    H = load_hub(monkeypatch, tmp_path, HUB_NUDGE_TTL_S=ttl, HUB_DOT_TTL_S=ttl)
    peer = FakeClient()

    async def main():
        started = asyncio.Event()
        release = asyncio.Event()

        class LateDot:
            async def contribute(self, topics, expires_at):
                started.set()
                try:
                    await release.wait()
                except asyncio.CancelledError:
                    pass    # Even a transport that finishes during cancellation cannot leak a late result.
                return {"kind": "nudge", "topics": ["weather"], "text": "Late tip."}

        hub = H.Hub(agents=[], dot=LateDot())
        opening = {"type": "session", "state": "open", "id": "first", "quiet_offers": True}
        await hub.on_message(peer, opening)
        await hub.on_message(peer, {"type": "heard", "text": "weather"})
        old = hub.sessions[peer]["task"]
        await asyncio.wait_for(started.wait(), 2)
        if boundary == "close":
            await hub.on_message(peer, {"type": "session", "state": "closed"})
        elif boundary == "replace":
            await hub.on_message(peer, dict(opening, id="second"))
        elif boundary == "next turn":
            await hub.on_message(peer, {"type": "said"})
            await hub.on_message(peer, {"type": "heard", "text": "weather again"})
        elif boundary == "local tip":
            hub.tips = [{"tip": "Local tip.", "topics": ["weather"]}]
            await hub.on_message(peer, {"type": "heard", "text": "weather"})
        if boundary != "expire":
            release.set()
        await asyncio.gather(old, return_exceptions=True)
        assert [m["from"] for m in peer.sent] == (["agenda"] if boundary == "local tip" else [])
        hub.end_session(peer)

    asyncio.run(main())


def test_dot_response_validation(monkeypatch, tmp_path):
    H = load_hub(monkeypatch, tmp_path)
    for bad in (None, [], {"kind": "none"}, {"kind": "fact", "text": "a\nb"},
                {"kind": "fact", "text": "x" * 241}, {"kind": "nudge", "text": "x", "topics": ["!"]},
                {"kind": "nudge", "text": "x", "topics": ["ride", "riding"]}):
        assert H.dot_note(bad) is None
    assert H.configured_dot() is None


@pytest.mark.parametrize("wrong_writer", [False, True])
def test_cairn_dot_reads_only_the_target_deliverys_exact_result(monkeypatch, tmp_path, wrong_writer):
    H = load_hub(monkeypatch, tmp_path)
    dot = H.CairnDot(str(uuid.uuid4()), str(tmp_path / "profile"), str(tmp_path / "collection"))
    ref = {"record_id": str(uuid.uuid4()), "version": 2}
    note = {"kind": "fact", "text": "A ride is planned."}
    event = {"event_id": str(uuid.uuid4())}
    expires = (datetime.datetime.now(datetime.timezone.utc) + datetime.timedelta(seconds=25)).isoformat()
    calls = []

    async def call(*args, body=""):
        calls.append(args[0])
        if args[0] == "agent" and "remember" in args:
            assert "General topics: ride" in body and "reply=false" in body and "--shareable" in args
            return {"record_id": "source", "version": 1}
        if args[0] == "publish":
            assert args[args.index("--to") + 1] == dot.target
            assert args[args.index("--admission-expires-at") + 1] == expires
            assert args[args.index("--response-deadline") + 1] == expires
            assert args[-3:] == ("--version", "1", "source")
            return event
        if args[0] == "event-status":
            assert args == ("event-status", *dot.profile, event["event_id"])
            return {"event": event, "deliveries": [
                {"event": event, "consumer": dot.target, "state": "handled", "result": ref}]}
        assert args == ("agent", *dot.profile, "history") and json.loads(body) == ref
        return {"record_id": ref["record_id"], "versions": [
            {"version": 2, "observed_writer": "unrelated" if wrong_writer else dot.target,
             "payload_available": True, "body": json.dumps(note)}]}

    monkeypatch.setattr(dot, "call", call)
    if wrong_writer:
        with pytest.raises(ValueError, match="unrelated result"):
            asyncio.run(dot.contribute(["ride"], expires))
    else:
        assert asyncio.run(dot.contribute(["ride"], expires)) == note
    assert calls == ["agent", "publish", "event-status", "agent"]


def test_frank_prompt_carries_the_words_and_answers_are_checked(monkeypatch, tmp_path):
    H = load_hub(monkeypatch, tmp_path)
    p = H.frank_prompt("ask", "what's on my agenda today")
    assert p.startswith("Voice enrichment.") and '"what\'s on my agenda today"' in p and '"kind":"answer"' in p
    assert "acknowledge" in H.frank_prompt("tell", "I moved the ride to Sunday")
    assert H.frank_answer({"kind": "answer", "text": " Two  meetings,\nthen a ride. "}) == "Two meetings, then a ride."
    assert H.frank_answer({"kind": "none"}) is None
    assert H.frank_answer({"kind": "answer", "text": "x" * 601}) is None
    assert H.frank_answer("not json") is None


class FrankDot:
    """Stands in for the Dot: answers a direct request, records what it was sent."""

    def __init__(self, answer):
        self.answer, self.prompts, self.contributions = answer, [], 0

    async def request(self, prompt, expires_at):
        self.prompts.append(prompt)
        await asyncio.sleep(0.2)
        return self.answer

    async def contribute(self, topics, expires_at):
        self.contributions += 1
        return {"kind": "none"}


def test_ask_frank_from_gemini_through_board_and_hub(monkeypatch, tmp_path):
    """Gemini calls the frank tool; the board passes the words to the hub, the hub to the Dot,
    and the Dot's answer comes back to Gemini as the tool's result."""
    pytest.importorskip("websockets")
    from websockets.asyncio.server import serve
    H = load_hub(monkeypatch, tmp_path, HUB_CALENDARS="calendar.a")
    dot = FrankDot({"kind": "answer", "text": "A dentist visit at ten, then nothing."})
    hub = H.Hub(ha=FakeHA(), tips=lambda facts: [], dot=dot)
    log = {"response": None}

    async def gemini(ws):
        json.loads(await ws.recv())
        await ws.send(json.dumps({"setupComplete": {}}))
        async for message in ws:
            m = json.loads(message)
            if "realtimeInput" in m and "text" in m["realtimeInput"]:
                await ws.send(json.dumps({"toolCall": {"functionCalls": [
                    {"id": "f1", "name": "frank", "args": {"mode": "ask", "text": "what's on my agenda for the day"}}]}}))
            elif "toolResponse" in m and m["toolResponse"]["functionResponses"][0]["name"] == "frank":
                log["response"] = m["toolResponse"]["functionResponses"][0]
                await ws.send(json.dumps({"toolCall": {"functionCalls": [{"id": "e", "name": "end_conversation"}]}}))
                reply = base64.b64encode(np.full(2400, 3000, "<i2").tobytes()).decode()
                await ws.send(json.dumps({"serverContent": {"modelTurn": {"parts": [{"inlineData": {"data": reply}}]},
                                                            "turnComplete": True}}))

    async def main(A):
        await hub.gather()
        async with serve(hub.serve_client, "127.0.0.1", 0) as hs, serve(gemini, "127.0.0.1", 0) as gs:
            A.GEMINI_URL = "ws://127.0.0.1:%d/" % gs.sockets[0].getsockname()[1]
            link = A.HubLink("ws://127.0.0.1:%d" % hs.sockets[0].getsockname()[1], "sesame")
            task = asyncio.create_task(link.run())
            for _ in range(100):
                await asyncio.sleep(0.05)
                if link.frank:
                    break
            assert link.frank
            await asyncio.wait_for(A.converse("ask frank what's on my agenda for the day", mic=A.Mic(tap.addr), hub=link), 20)
            task.cancel()

    tap = FakeTap(0)
    monkeypatch.setenv("PATH", f"{fake_aplay(tmp_path)}{os.pathsep}{os.environ['PATH']}")
    A = load_assistant(monkeypatch, tmp_path, ASSIST_TAP=tap.addr, ASSIST_WARM_S="0", ASSIST_IDLE="4", ASSIST_SEARCH="0")
    asyncio.run(main(A))
    tap.srv.close()

    assert log["response"]["name"] == "frank"
    assert log["response"]["response"]["result"] == "A dentist visit at ten, then nothing."
    assert len(dot.prompts) == 1 and "what's on my agenda for the day" in dot.prompts[0]


def test_ask_frank_without_a_dot_says_so(monkeypatch, tmp_path):
    H = load_hub(monkeypatch, tmp_path)
    hub = H.Hub(ha=None, agents=[], tips=lambda f: [])
    peer = FakeClient()
    asyncio.run(hub.ask_frank(peer, {"type": "frank", "id": "r1", "mode": "ask", "text": "anything"}))
    assert peer.sent == [{"type": "frank_reply", "id": "r1", "error": "Frank is not connected to the hub"}]
