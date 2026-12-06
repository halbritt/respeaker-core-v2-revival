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
import re
import shutil
import socket
import sys
import tempfile
import threading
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
            assert args[args.index("--summary") + 1] == H.DOT_SUMMARY == "Voice enrichment"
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


# ---- the Dot's wake subscription ------------------------------------------------------------
WAKE = "Voice enrichment"
NOW = datetime.datetime(2026, 12, 4, 19, 0, tzinfo=datetime.timezone.utc)
HOUR = datetime.timedelta(hours=1)
# Made-up stand-ins for the fields the hub must never keep, log or send.
PRIVATE = {"URL": "https://callback.invalid/hook-7f3a91", "Secret": "signing-secret-9d2c55",
           "Previous": "signing-previous-41be07", "Cursor": "cursor-5e10aa"}


def go_time(t):
    """Expires the way Cairn (Go) writes it: RFC 3339 in UTC with nanoseconds."""
    return t.astimezone(datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%S.%f") + "789Z"


def subscriptions(*entries):
    """The connector's state file: an object keyed by subscription id."""
    return json.dumps({"sub_%d" % i: {
        "ID": "sub_%d" % i, "Owner": "agent-uuid", "Repo": "/collection", "Summary": summary, **PRIVATE,
        "Started": go_time(NOW - HOUR),
        "Expires": go_time(expires) if isinstance(expires, datetime.datetime) else expires,
        "Verified": go_time(NOW - HOUR), "RotateUntil": "0001-01-01T00:00:00Z", "DeliveredThrough": 4}
        for i, (summary, expires) in enumerate(entries)})


def test_wake_state_reads_the_subscription_file(monkeypatch, tmp_path):
    H = load_hub(monkeypatch, tmp_path)
    f = tmp_path / "subscriptions.json"

    def state(*entries, raw=None):
        f.write_text(subscriptions(*entries) if raw is None else raw)
        return H.wake_state(str(f), WAKE, NOW)

    # active: the latest Expires still ahead among entries with the summary; others do not count
    assert state((WAKE, NOW + 3 * HOUR), (WAKE, NOW + 20 * HOUR), ("Other", NOW + 30 * HOUR)) == ("active", NOW + 20 * HOUR)
    assert state((WAKE, NOW + HOUR), ("Other", 7)) == ("active", NOW + HOUR)   # others' fields are not read
    # none: readable, but no entry with the summary is still ahead
    assert state((WAKE, NOW - datetime.timedelta(minutes=1))) == ("none", None)  # expired, still in the file
    assert state((WAKE, NOW)) == ("none", None)
    assert state(("Other", NOW + 20 * HOUR)) == ("none", None)
    assert state() == ("none", None)
    # unknown: missing, unreadable or another shape
    for raw in ("{not json", "[]", "null", '"text"', '{"sub_0": "text"}', '{"sub_0": {"Expires": "x"}}',
                '{"sub_0": {"Summary": 3}}', '{"sub_0": {"Summary": "%s"}}' % WAKE,
                '{"sub_0": {"Summary": "%s", "Expires": 1764960000}}' % WAKE,
                '{"sub_0": {"Summary": "%s", "Expires": "tomorrow"}}' % WAKE,
                '{"sub_0": {"Summary": "%s", "Expires": "2026-12-05T16:33:43"}}' % WAKE,   # no offset
                subscriptions((WAKE, "9999-12-31T23:59:59-12:00")),      # past year 9999 in UTC
                subscriptions((WAKE, "9999-12-31T23:59:59-01:00")),
                subscriptions((WAKE, "0001-01-01T00:00:00+01:00")),      # before year 1 in UTC
                subscriptions((WAKE, NOW + HOUR))[:-2],                  # cut short, with the private fields
                "[" * 100000):
        assert state(raw=raw) == ("unknown", None), raw[:60]
    f.write_bytes(b'{"sub_0": {"Summary": "\xff"}}')
    assert H.wake_state(str(f), WAKE, NOW) == ("unknown", None)
    f.write_text(subscriptions((WAKE, NOW + HOUR)) + " " * H.WAKE_FILE_MAX)
    assert H.wake_state(str(f), WAKE, NOW) == ("unknown", None)
    assert H.wake_state(str(tmp_path / "missing.json"), WAKE, NOW) == ("unknown", None)
    assert H.wake_state(str(tmp_path), WAKE, NOW) == ("unknown", None)                # a directory


def test_wake_state_does_not_block_on_a_fifo_or_device(monkeypatch, tmp_path):
    H = load_hub(monkeypatch, tmp_path)
    fifo = tmp_path / "subscriptions.json"
    os.mkfifo(fifo)                                                # nobody will ever write to it
    for path in (str(fifo), os.devnull):
        result = []
        reader = threading.Thread(target=lambda: result.append(H.wake_state(path, WAKE, NOW)), daemon=True)
        reader.start()
        reader.join(5)
        assert result == [("unknown", None)], path


def test_wake_watch_logs_each_change_once_and_nothing_private(monkeypatch, tmp_path, capsys):
    H = load_hub(monkeypatch, tmp_path)
    f = tmp_path / "subscriptions.json"
    watch = H.WakeWatch(str(f), WAKE)
    said = []

    def at(t, *entries, raw=None):
        if entries or raw is not None:
            f.write_text(subscriptions(*entries) if raw is None else raw)
        state = watch.check(t)
        err = capsys.readouterr().err
        said.append(err)
        return state, err.splitlines()

    first = NOW + 23 * HOUR
    assert at(NOW, (WAKE, first)) == ("active", ["Dot wake: subscription active until %s (23.0 h left)" % H.local_time(first)])
    assert at(NOW + datetime.timedelta(minutes=1)) == ("active", [])
    renewed = NOW + 26 * HOUR                                     # ChatGPT re-subscribed: Expires moves later
    assert at(NOW + 2 * HOUR, (WAKE, renewed)) == ("active", ["Dot wake: subscription renewed; active until %s" % H.local_time(renewed)])
    assert at(renewed - datetime.timedelta(minutes=119)) == ("active", ["Dot wake: subscription expires in under 2 h"])
    assert at(renewed - datetime.timedelta(minutes=100)) == ("active", [])
    assert at(renewed - datetime.timedelta(minutes=14)) == ("active", ["Dot wake: subscription expires in under 15 min"])
    assert at(renewed - datetime.timedelta(minutes=1)) == ("active", [])
    # it expired between two checks; Cairn has not dropped it yet, then does
    assert at(renewed + datetime.timedelta(seconds=30)) == ("none", ["Dot wake: no active subscription; the Dot will not wake by itself"])
    assert at(renewed + datetime.timedelta(seconds=90), raw="{}") == ("none", [])
    later = renewed + HOUR
    cut_short = subscriptions((WAKE, later + HOUR))[:-2]          # malformed, with the private fields in it
    assert at(later, raw=cut_short) == ("unknown", ["Dot wake: cannot read the subscription state"])
    assert at(later + datetime.timedelta(minutes=1)) == ("unknown", [])
    (f).unlink()
    assert at(later + datetime.timedelta(minutes=2)) == ("unknown", [])
    # a new subscription already close to expiry: the closest warning only
    short = later + datetime.timedelta(minutes=13)
    assert at(later + datetime.timedelta(minutes=3), (WAKE, short)) == ("active", [
        "Dot wake: subscription active until %s (0.2 h left)" % H.local_time(short),
        "Dot wake: subscription expires in under 15 min"])
    assert at(later + datetime.timedelta(minutes=4)) == ("active", [])
    kept = repr(vars(watch)) + "".join(said)
    for value in PRIVATE.values():
        assert value not in kept


def test_wake_watch_survives_a_failing_check(monkeypatch, tmp_path, capsys):
    H = load_hub(monkeypatch, tmp_path)
    watch = H.WakeWatch(str(tmp_path / "subscriptions.json"), WAKE)
    calls = []

    def check(now=None):
        calls.append(now)
        if len(calls) <= 3:
            raise OverflowError("date value out of range")
        watch.state = "none"
        return "none"

    monkeypatch.setattr(watch, "check", check)

    async def main():
        task = asyncio.create_task(watch.run(0.01))
        for _ in range(500):
            await asyncio.sleep(0.01)
            if len(calls) >= 5:
                break
        assert not task.done()
        task.cancel()
        await asyncio.gather(task, return_exceptions=True)

    asyncio.run(main())
    assert len(calls) >= 5 and watch.state == "none" and not watch.failing
    assert capsys.readouterr().err.splitlines() == ["Dot wake: check failed (OverflowError)"]


@pytest.mark.parametrize("before", ["active", "none"])
def test_a_failed_check_forgets_the_old_state(monkeypatch, tmp_path, capsys, before):
    """After a failed check nothing known before still holds: an old "none" must not make Ask
    Frank say Frank is not woken, an old "active" must not outlive its expiry, and the next good
    check logs what it finds even when that is the old state again."""
    H = load_hub(monkeypatch, tmp_path, HUB_FRANK_TTL_S="0.1")
    f = tmp_path / "subscriptions.json"
    expires = datetime.datetime.now(datetime.timezone.utc) + 20 * HOUR
    f.write_text(subscriptions((WAKE, expires)) if before == "active" else "{}")
    watch = H.WakeWatch(str(f), WAKE)
    dot = FrankDot({"kind": "answer", "text": "Too late."})
    hub = H.Hub(ha=None, agents=[], tips=lambda f: [], dot=dot, wake=watch)
    assert watch.safe_check() == before
    first = capsys.readouterr().err.splitlines()
    assert len(first) == 1 and first[0].startswith("Dot wake: ")

    real = H.wake_state

    def broken(*args):
        raise RuntimeError("unexpected")

    monkeypatch.setattr(H, "wake_state", broken)
    assert watch.safe_check() == "unknown" and hub.wake_status() == "unknown" and watch.expires is None
    peer = FakeClient()
    asyncio.run(hub.ask_frank(peer, {"type": "frank", "id": "r1", "mode": "ask", "text": "anything"}))
    assert peer.sent == [{"type": "frank_reply", "id": "r1", "error": "Frank did not answer in time."}]
    monkeypatch.setattr(H, "wake_state", real)
    assert watch.safe_check() == before
    lines = capsys.readouterr().err.splitlines()
    assert lines[0] == "Dot wake: check failed (RuntimeError)" and lines[-1] == first[0]


@pytest.mark.parametrize("value,every", [("", 60.0), ("30", 30.0), ("0", 60.0), ("-5", 60.0), ("nan", 60.0),
                                         ("inf", 60.0), ("0.01", 60.0), ("soon", 60.0)])
def test_a_bad_check_interval_is_harmless(monkeypatch, tmp_path, capsys, value, every):
    H = load_hub(monkeypatch, tmp_path, HUB_DOT_WAKE_CHECK_S=value)
    f = tmp_path / "subscriptions.json"
    f.write_text("{}")
    used = []

    def run(self, interval):
        used.append(interval)                                      # recorded when watch_wake starts it
        return asyncio.sleep(3600)

    monkeypatch.setattr(H.WakeWatch, "run", run)
    hub = H.Hub(ha=None, agents=[], tips=lambda f: [], wake=H.WakeWatch(str(f), WAKE))

    async def main():
        assert await hub.watch_wake() == "none"
        await hub.stop_wake()

    asyncio.run(main())
    assert used == [every]
    bad = [l for l in capsys.readouterr().err.splitlines() if "HUB_DOT_WAKE_CHECK_S" in l]
    assert bad == ([] if value in ("", "30") else
                   ["Dot wake: HUB_DOT_WAKE_CHECK_S=%r is not a usable interval; checking every 60 s" % value])


@pytest.mark.parametrize("wake", ["none", "unknown", "active", "unwatched"])
def test_requests_still_go_out_and_a_timeout_says_when_frank_is_not_woken(monkeypatch, tmp_path, capsys, wake):
    H = load_hub(monkeypatch, tmp_path, HUB_FRANK_TTL_S="0.1")
    dot = FrankDot({"kind": "answer", "text": "Too late."})          # answers in 0.2 s
    watch = None
    if wake != "unwatched":
        watch = H.WakeWatch(str(tmp_path / "subscriptions.json"), WAKE)
        watch.state = wake
    hub = H.Hub(ha=None, agents=[], tips=lambda f: [], dot=dot, wake=watch)
    peer = FakeClient()

    async def main():
        await hub.on_message(peer, {"type": "session", "state": "open", "id": "s1", "quiet_offers": True})
        await hub.on_message(peer, {"type": "heard", "text": "weather tomorrow"})
        await hub.sessions[peer]["task"]
        await hub.ask_frank(peer, {"type": "frank", "id": "r1", "mode": "ask", "text": "anything new"})

    asyncio.run(main())
    assert dot.contributions == 1 and len(dot.prompts) == 1          # both still sent through Cairn
    error = ("Frank did not answer in time; Frank is not being woken right now." if wake == "none"
             else "Frank did not answer in time.")
    assert peer.sent == [{"type": "frank_reply", "id": "r1", "error": error}]
    assert ("no active wake subscription" in capsys.readouterr().err) == (wake == "none")


@pytest.mark.parametrize("dot,wake_file,expect", [("1", "file", "active"), ("1", "", "unwatched"),
                                                   ("0", "file", "unwatched"), ("1", "fifo", "unknown")])
def test_serve_watches_the_wake_subscription_only_when_configured(monkeypatch, tmp_path, capsys, dot, wake_file, expect):
    pytest.importorskip("websockets")
    f = tmp_path / "subscriptions.json"
    expires = datetime.datetime.now(datetime.timezone.utc) + 20 * HOUR
    if wake_file == "fifo":
        os.mkfifo(f)                                               # must not hold up the start
    else:
        f.write_text(subscriptions((WAKE, expires)))
    H = load_hub(monkeypatch, tmp_path, HUB_LISTEN="127.0.0.1:0", HUB_DOT=dot, HUB_DOT_AGENT_ID=str(uuid.uuid4()),
                 HUB_DOT_TOKEN_FILE=str(tmp_path / "profile"), HUB_DOT_COLLECTION=str(tmp_path / "collection"),
                 HUB_DOT_WAKE_FILE=str(f) if wake_file else "")
    monkeypatch.setattr(H, "HomeAssistant", lambda url_file: None)
    watching = []

    async def gather_once(hub):
        watching.append(hub.wake_task)

    monkeypatch.setattr(H.Hub, "keep_gathering", gather_once)

    async def main():
        await asyncio.wait_for(H.serve(), 10)
        # serve() itself ends the watch, before the loop's own shutdown would
        assert all(t is None or t.cancelled() for t in watching)

    asyncio.run(main())
    lines = capsys.readouterr().err.splitlines()
    start, = [l for l in lines if l.startswith("rsp-hub: listening on")]
    assert start.endswith("; Dot %s; wake %s; Frank bridge off; Frank starts off" % ("on" if dot == "1" else "off", expect))
    wake_lines = [l for l in lines if l.startswith("Dot wake:")]
    if expect == "active":
        assert wake_lines == ["Dot wake: subscription active until %s (20.0 h left)" % H.local_time(expires)]
    elif expect == "unknown":
        assert wake_lines == ["Dot wake: cannot read the subscription state"]
    else:
        assert wake_lines == [] and watching == [None]
    assert (watching[0] is not None) == (expect in ("active", "unknown"))
    assert not any(v in "\n".join(lines) for v in PRIVATE.values())


def test_wake_summary_is_the_one_the_hub_publishes_and_the_runbook_names(monkeypatch, tmp_path):
    H = load_hub(monkeypatch, tmp_path)
    assert H.DOT_WAKE_SUMMARY == H.DOT_SUMMARY == WAKE and H.DOT_WAKE_FILE == ""
    settings = (HUB.parent / "rsp-hub.env").read_text().splitlines()
    for line in ("HUB_DOT_WAKE_FILE=", "HUB_DOT_WAKE_SUMMARY=" + H.DOT_SUMMARY, "HUB_DOT_WAKE_CHECK_S=60"):
        assert line in settings
    readme = (HUB.parents[1] / "README.md").read_text()
    bullet = readme.split("- **Waking the Dot.**", 1)[1].split("\n- **", 1)[0]
    assert "Renew the wake subscription" in bullet
    bullet = " ".join(bullet.split())                              # line wrapping is free
    assert bullet.count("`cairn.inbox.requested` with the exact summary filter `%s`" % H.DOT_SUMMARY) == 1
    assert "subscription active until" in bullet and "HUB_DOT_WAKE_CHECK_S" in bullet


# ---- the evidence of an ask/tell Frank round trip in the hub log ---------------------------
# A stand-in for the cairn CLI, so the real CairnDot runs: it answers each step from a plan.
FAKE_CAIRN = r'''
import json, os, sys, time
plan_file = os.environ["FAKE_CAIRN_PLAN"]
plan = json.load(open(plan_file))
args = sys.argv[1:]
sys.stdin.read()
step = args[3] if args[0] == "agent" else args[0]          # agent --token-file F remember|history

def answer(data=None, status=None):
    print(json.dumps({"ok": False, "status": status} if status else {"ok": True, "data": data}))
    sys.exit(1 if status else 0)

time.sleep(plan.get("slow", {}).get(step, 0))
if step in plan.get("raw", {}):                            # exactly these bytes, whatever they are
    sys.stdout.buffer.write(plan["raw"][step].replace("@TARGET@", plan["target"]).encode("latin-1"))
    sys.exit(0)
if step in plan.get("fail", {}):
    answer(status=plan["fail"][step])
event = {"event_id": plan["event"]}
if step == "remember":
    answer({"record_id": "source-record", "version": 1})
if step == "publish":
    answer(event)
if step == "event-status":
    polls = plan_file + ".polls"
    n = int(open(polls).read()) if os.path.exists(polls) else 0
    open(polls, "w").write(str(n + 1))
    state = plan["states"][min(n, len(plan["states"]) - 1)]
    delivery = {"event": event, "consumer": plan["target"], "state": state}
    if state == "handled" and plan.get("result", True):
        delivery["result"] = {"record_id": "result-record", "version": 1}
    answer({"event": event, "deliveries": [delivery]})
if step == "history":
    answer({"record_id": "result-record", "versions": [{"version": 1, "payload_available": True,
            "observed_writer": plan.get("writer", plan["target"]), "body": plan["body"]}]})
answer(status="UNKNOWN_STEP")
'''
EVENT = "0f1e2d3c-4b5a-4968-8776-655443322110"
WORDS = "words canary 5c1d"                    # what the person said; never in the log
REPLY = "Reply canary 7e2a"                    # what Frank answered; never in the log
NOTHING = {"error": "Frank had nothing to say about that."}     # Frank chose not to answer
UNUSED = {"error": "Frank's answer could not be used."}          # Frank answered; the hub refused it


def real_dot(monkeypatch, tmp_path, plan, **env):
    """A hub whose Dot is the real CairnDot over the stand-in cairn CLI."""
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir(parents=True)
    (bin_dir / "cairn").write_text("#!%s\n%s" % (sys.executable, FAKE_CAIRN))
    (bin_dir / "cairn").chmod(0o755)
    monkeypatch.setenv("PATH", f"{bin_dir}{os.pathsep}{os.environ['PATH']}")
    H = load_hub(monkeypatch, tmp_path, **env)
    monkeypatch.setattr(H, "DOT_POLL", 0.02)
    dot = H.CairnDot(str(uuid.uuid4()), str(tmp_path / "profile"), str(tmp_path / "collection"))
    plan_file = tmp_path / "plan.json"
    plan_file.write_text(json.dumps({"event": EVENT, "target": dot.target, "states": ["pending", "handled"],
                                     "body": json.dumps({"kind": "answer", "text": REPLY}), **plan}))
    monkeypatch.setenv("FAKE_CAIRN_PLAN", str(plan_file))
    return H, H.Hub(ha=None, agents=[], tips=lambda f: [], dot=dot)


async def ask_async(hub, capsys, peer=None, mode="ask"):
    """One request through the hub; return (its log id, its log lines, what the board was sent)."""
    peer = peer or FakeClient()
    rid = uuid.uuid4().hex
    await hub.ask_frank(peer, {"type": "frank", "id": rid, "mode": mode, "text": WORDS})
    err = capsys.readouterr().err
    assert WORDS not in err and REPLY not in err and "canary" not in err
    return rid[:8], err.splitlines(), peer.sent


def ask(hub, capsys, peer=None, mode="ask"):
    return asyncio.run(ask_async(hub, capsys, peer, mode))


TOTAL = r"(?P<total>[\d.]+)"
STAGES = r"\(published \+(?P<pub>[\d.]+) s, (?P<state>\w+) \+(?P<end>[\d.]+) s, event %s\)" % EVENT


def times_add_up(m):
    """One monotonic clock: published, then the delivery's end, then the result line."""
    published, ended = float(m["pub"]), float(m["end"])
    assert 0 <= published <= ended <= (float(m["total"]) if "total" in m.groupdict() else ended)


@pytest.mark.parametrize("body,verdict,sent", [
    (json.dumps({"kind": "answer", "text": REPLY}), "reply kind answer, accepted", {"text": REPLY}),
    (json.dumps({"kind": "fact", "text": REPLY}), "reply kind fact, accepted (not the answer format)", {"text": REPLY}),
    (json.dumps({"kind": "nudge", "text": REPLY, "topics": ["ride"]}),
     "reply kind nudge, accepted (not the answer format)", {"text": REPLY}),
    (json.dumps({"kind": "none", "text": REPLY}), "reply kind none", NOTHING),
    ("Not JSON: " + REPLY, "reply refused: not JSON", UNUSED),         # not the parser's message
    (json.dumps([REPLY]), "reply refused: not an object", UNUSED),
    ("null", "reply refused: not an object", UNUSED),
    (json.dumps({"kind": "canary kind", "text": REPLY}), "reply refused: unknown kind", UNUSED),
    (json.dumps({"kind": "answer"}), "reply refused: no text", UNUSED),
    (json.dumps({"kind": "answer", "text": [REPLY]}), "reply refused: no text", UNUSED),
    (json.dumps({"kind": "answer", "text": " \n\t "}), "reply refused: empty", UNUSED),
    (json.dumps({"kind": "answer", "text": REPLY + " x" * 300}), "reply refused: too long", UNUSED),
    (json.dumps({"kind": "answer", "text": REPLY + "\x07"}), "reply refused: not printable", UNUSED),
])
def test_frank_result_line_tells_each_reply_apart(monkeypatch, tmp_path, capsys, body, verdict, sent):
    H, hub = real_dot(monkeypatch, tmp_path, {"body": body})
    lid, lines, board = ask(hub, capsys)
    assert board == [{"type": "frank_reply", "id": board[0]["id"], **sent}]      # what is spoken is unchanged
    assert lines[:2] == ["Frank %s ask: 3 words" % lid, "Frank %s ask: published as event %s (+%s s)" % (
        lid, EVENT, lines[1].rsplit("+", 1)[1].split(" ")[0])]
    m = re.fullmatch(r"Frank %s ask: answered in %s s %s; (?P<verdict>.*)" % (lid, TOTAL, STAGES), lines[2])
    assert m and m["state"] == "handled" and m["verdict"] == verdict, lines
    times_add_up(m)
    assert len(lines) == 3 and all(l.startswith("Frank %s " % lid) for l in lines)


@pytest.mark.parametrize("plan,line,sent", [
    ({"states": ["pending", "expired"]}, r"finished in %s s %s; delivery expired without a result" % (TOTAL, STAGES),
     {"error": "Frank did not answer in time."}),                     # Frank never handled it
    ({"states": ["handled"], "result": False},
     r"finished in %s s %s; delivery handled without a result" % (TOTAL, STAGES), NOTHING),
    ({"states": ["pending", "ignored"]}, r"finished in %s s %s; delivery ignored without a result" % (TOTAL, STAGES),
     NOTHING),                                                         # Frank set it aside
    *[({"states": ["pending", state]}, r"finished in %s s %s; delivery %s without a result" % (TOTAL, STAGES, logged),
       {"error": "Frank could not be reached."})                       # Frank did not deal with it
      for state, logged in (("failed", "failed"), ("cancelled", "cancelled"), ("mystery", "mystery"),
                            ("Not-A-State", "other"))],
    ({"writer": "agent/someone-else"},
     r"request failed \(ValueError\), handled but the result could not be read %s" % STAGES,
     {"error": "Frank could not be reached."}),
])
def test_frank_delivery_without_a_usable_result(monkeypatch, tmp_path, capsys, plan, line, sent):
    H, hub = real_dot(monkeypatch, tmp_path, plan)
    lid, lines, board = ask(hub, capsys, mode="tell")
    assert board == [{"type": "frank_reply", "id": board[0]["id"], **sent}]
    m = re.fullmatch(r"Frank %s tell: %s" % (lid, line), lines[-1])
    assert m, lines
    times_add_up(m)


@pytest.mark.parametrize("wake", ["none", "active", "unknown"])
def test_an_expired_delivery_did_not_answer_in_time(monkeypatch, tmp_path, capsys, wake):
    """Frank never handled the request: the board hears that Frank did not answer in time, and
    that Frank is not being woken when the wake watch says so, as for the hub's own deadline."""
    H, hub = real_dot(monkeypatch, tmp_path, {"states": ["pending", "expired"]})
    hub.wake = H.WakeWatch(str(tmp_path / "subscriptions.json"), WAKE)
    hub.wake.state = wake
    lid, lines, board = ask(hub, capsys)
    asleep = wake == "none"
    assert board == [{"type": "frank_reply", "id": board[0]["id"], "error": H.FRANK_LATE_ASLEEP if asleep else H.FRANK_LATE}]
    m = re.fullmatch(r"Frank %s ask: finished in %s s %s; delivery expired without a result%s" % (
        lid, TOTAL, STAGES, "; no active wake subscription" if asleep else ""), lines[-1])
    assert m and m["state"] == "expired", lines


@pytest.mark.parametrize("plan,env,line,sent", [
    ({"fail": {"publish": "RECIPIENT_STOPPED"}}, {},
     "request failed (RuntimeError), not published (Cairn publish: RECIPIENT_STOPPED)", "Frank could not be reached."),
    ({"fail": {"remember": "UNAUTHORIZED"}}, {},
     "request failed (RuntimeError), not published (Cairn agent: UNAUTHORIZED)", "Frank could not be reached."),
    ({"fail": {"event-status": "NOT_FOUND"}}, {}, "request failed (RuntimeError), published but not handled "
     "(published +X s, event %s); Cairn event-status: NOT_FOUND" % EVENT, "Frank could not be reached."),
    ({"states": ["pending"]}, {"HUB_FRANK_TTL_S": "1"},
     "did not answer within 1 s, published but not handled in time (published +X s, event %s)" % EVENT,
     "Frank did not answer in time."),
])
def test_frank_failures_say_how_far_the_request_got(monkeypatch, tmp_path, capsys, plan, env, line, sent):
    H, hub = real_dot(monkeypatch, tmp_path, plan, **env)
    lid, lines, board = ask(hub, capsys)
    assert board == [{"type": "frank_reply", "id": board[0]["id"], "error": sent}]
    assert re.sub(r"\+[\d.]+ s", "+X s", lines[-1]) == "Frank %s ask: %s" % (lid, line)
    assert not [l for l in lines if not l.startswith("Frank %s " % lid)]      # no bare "Dot Cairn" line


def test_frank_not_sent_and_board_gone(monkeypatch, tmp_path, capsys):
    H = load_hub(monkeypatch, tmp_path)

    class GoneBoard(FakeClient):
        async def send(self, text):
            raise ConnectionError("closed")

    hub = H.Hub(ha=None, agents=[], tips=lambda f: [], dot=FrankDot({"kind": "answer", "text": REPLY}))
    lid, lines, board = ask(hub, capsys, peer=GoneBoard())        # Frank answered; the board had disconnected
    assert lines[0] == "Frank %s ask: 3 words" % lid
    assert re.fullmatch(r"Frank %s ask: answered in [\d.]+ s; reply kind answer, accepted" % lid, lines[1])
    assert lines[2:] == ["Frank %s: the board had gone; reply not delivered" % lid] and hub.spoken == {}
    hub.dot = None
    lid, lines, board = ask(hub, capsys)
    assert lines == ["Frank %s ask: not sent (no Dot configured)" % lid]
    assert board == [{"type": "frank_reply", "id": board[0]["id"], "error": "Frank is not connected to the hub"}]
    hub.dot = FrankDot({"kind": "answer", "text": REPLY})
    peer = FakeClient()
    asyncio.run(hub.ask_frank(peer, {"type": "frank", "id": "ab12cd34ef", "mode": "ask", "text": " "}))
    assert capsys.readouterr().err.splitlines() == ["Frank ab12cd34 ask: not sent (nothing to pass on)"]
    assert peer.sent == [{"type": "frank_reply", "id": "ab12cd34ef", "error": "There was nothing to pass on to Frank."}]


# ---- whatever goes wrong, the board gets a fixed sentence and the log the reason -------------
def envelope(data):
    return json.dumps({"ok": True, "data": data})


RESULT = {"record_id": "result-record", "versions": [{"version": 1, "payload_available": True, "observed_writer": "@TARGET@"}]}
BROKEN_CAIRN = [
    ("not JSON", "remember", "Traceback (most recent call last): canary", "JSONDecodeError", "not published"),
    ("not UTF-8", "remember", "\x80canary", "UnicodeDecodeError", "not published"),
    ("a list", "remember", "[]", "TypeError", "not published"),
    ("no ok", "remember", '{"status": "canary"}', "KeyError", "not published"),
    ("no data", "remember", '{"ok": true}', "KeyError", "not published"),
    ("no event id", "publish", envelope({"canary": 1}), "KeyError", "not published"),
    ("no delivery", "event-status", envelope({"event": {"event_id": EVENT}, "deliveries": []}), "ValueError",
     "published but not handled"),
    ("unrelated delivery", "event-status", envelope({"event": {"event_id": EVENT}, "deliveries": [
        {"event": {"event_id": EVENT}, "consumer": "agent/canary", "state": "handled"}]}), "ValueError",
     "published but not handled"),
    ("no version", "history", envelope({"record_id": "result-record", "versions": []}), "ValueError",
     "handled but the result could not be read"),
    ("no body", "history", envelope(RESULT), "KeyError", "handled but the result could not be read"),
    ("body not text", "history", envelope({**RESULT, "versions": [{**RESULT["versions"][0], "body": 7}]}), "TypeError",
     "handled but the result could not be read"),
]


@pytest.mark.parametrize("case,step,raw,error,reached", BROKEN_CAIRN, ids=[c[0] for c in BROKEN_CAIRN])
def test_a_broken_cairn_answer_is_a_fixed_sentence(monkeypatch, tmp_path, capsys, case, step, raw, error, reached):
    """The real CairnDot over a cairn CLI that prints something unusable at one step: the board
    gets "Frank could not be reached.", never the exception's text; the log gets its type and how
    far the request got, and nothing of what cairn printed."""
    H, hub = real_dot(monkeypatch, tmp_path, {"raw": {step: raw}})
    lid, lines, board = ask(hub, capsys)                  # (ask() also checks that "canary" is not logged)
    assert board == [{"type": "frank_reply", "id": board[0]["id"], "error": H.FRANK_UNREACHABLE}]
    assert lines[-1].startswith("Frank %s ask: request failed (%s), %s" % (lid, error, reached)), lines


ODD = [ValueError("canary"), LookupError("canary"), KeyError("canary"), IndexError("canary"),
       json.JSONDecodeError("canary", "canary", 0), UnicodeDecodeError("utf-8", b"\x80", 0, 1, "canary"),
       OSError("canary"), FileNotFoundError(2, "canary", "cairn"), RuntimeError("canary"), TypeError("canary"),
       AttributeError("canary"), RecursionError("canary"), ZeroDivisionError("canary"), Exception("canary")]


@pytest.mark.parametrize("path", ["cairn", "bridge", "cairn after bridge"])
@pytest.mark.parametrize("error", ODD, ids=[type(e).__name__ for e in ODD])
def test_any_exception_on_either_path_is_a_fixed_sentence(monkeypatch, tmp_path, capsys, bridge_path, path, error):
    """Whatever the Dot or the bridge raises, the board gets "Frank could not be reached." and the
    log the exception's type, never its text."""
    class RaisingDot:
        async def request(self, prompt, expires_at):
            raise error

    async def raising_request(*args):
        raise error

    if path == "cairn":
        H = load_hub(monkeypatch, tmp_path)
        hub = H.Hub(ha=None, agents=[], tips=lambda f: [], dot=RaisingDot())
    else:
        H, hub = bridge_hub(monkeypatch, tmp_path, bridge_path, dot=RaisingDot() if path != "bridge" else None)
        if path == "bridge":
            monkeypatch.setattr(hub.bridge, "request", raising_request)

    async def main():
        fb = await FakeBridge(bridge_path, [refused("busy"), "close"]).start() if path == "cairn after bridge" else None
        sent = await bridge_ask(hub)
        if fb:
            await fb.stop()
        return sent

    sent = asyncio.run(main())
    assert sent == [{"type": "frank_reply", "id": "r1", "error": H.FRANK_UNREACHABLE}]
    err = capsys.readouterr().err
    assert re.fullmatch(r"Frank r1 ask: request failed \(%s\), .*" % type(error).__name__, frank_lines(err)[-1])
    assert "canary" not in err
    assert_private(err)


def test_a_failure_before_sending_is_a_fixed_sentence(monkeypatch, tmp_path, capsys):
    H = load_hub(monkeypatch, tmp_path)
    hub = H.Hub(ha=None, agents=[], tips=lambda f: [], dot=FrankDot(CAIRN_ANSWER))

    def broken():
        raise RuntimeError("canary")

    monkeypatch.setattr(hub, "frank_on", broken)
    assert asyncio.run(bridge_ask(hub)) == [{"type": "frank_reply", "id": "r1", "error": H.FRANK_UNREACHABLE}]
    assert capsys.readouterr().err.splitlines() == ["Frank r1 ask: not sent (RuntimeError)"]


def test_the_boards_sentences_are_a_fixed_set(monkeypatch, tmp_path):
    """Each is a plain sentence the assistant can say; the trial tool knows the "not connected" one."""
    H = load_hub(monkeypatch, tmp_path)
    assert len(set(H.FRANK_ERRORS)) == 7 and H.FRANK_UNUSABLE == "Frank's answer could not be used."
    for sentence in H.FRANK_ERRORS:
        assert sentence.startswith(("Frank", "There ")) and sentence.isprintable() and len(sentence) < 80, sentence
    trial = (HUB.parents[1] / "tools" / "bin" / "rsp-frank-trial").read_text()
    assert 'NO_FRANK = "%s"' % H.FRANK_NOT_CONNECTED in trial


def test_the_board_spoke_line_belongs_to_one_reply_and_one_board(monkeypatch, tmp_path, capsys):
    H = load_hub(monkeypatch, tmp_path)
    hub = H.Hub(ha=None, agents=[], tips=lambda f: [], dot=FrankDot({"kind": "answer", "text": REPLY}))
    board, other = FakeClient(), FakeClient()
    said = {"type": "said", "text": "Frank says: " + REPLY}       # 5 words
    seen = []

    def drain():
        err = capsys.readouterr().err
        seen.append(err)
        return err

    async def main():
        lid, lines, _ = await ask_async(hub, capsys, peer=board)
        assert re.fullmatch(r"Frank %s ask: answered in [\d.]+ s; reply kind answer, accepted" % lid, lines[-1])
        await hub.on_message(other, said)                          # another board connection
        await hub.on_message(board, said)
        await hub.on_message(board, said)                          # once
        spoke = drain().splitlines()
        assert len(spoke) == 1 and re.fullmatch(r"Frank %s: the board spoke 5 words, [\d.]+ s after the reply" % lid,
                                                spoke[0]), spoke
        # words said while a newer request waits are not the earlier reply's
        await ask_async(hub, capsys, peer=board)
        await hub.on_message(board, {"type": "frank", "id": "c0ffee11next", "mode": "ask", "text": WORDS})
        await hub.on_message(board, said)                          # Frank takes 0.2 s: no reply yet
        assert "the board spoke" not in drain()
        await asyncio.sleep(0.5)
        assert hub.spoken[board][0] == "c0ffee11"                   # the newer reply is now the one
        drain()
        # nor are the words of the next conversation
        await hub.on_message(board, {"type": "session", "state": "open", "id": "s2"})
        await hub.on_message(board, said)
        assert "the board spoke" not in drain() and board not in hub.spoken
        hub.end_session(board)

    asyncio.run(main())
    drain()
    assert len(seen) == 5 and all(REPLY not in err and WORDS not in err for err in seen)


class GatedDot:
    """Answers each direct request only when the test opens its gate."""

    def __init__(self):
        self.gates = []

    async def request(self, prompt, expires_at):
        gate = asyncio.Event()
        self.gates.append(gate)
        await gate.wait()
        return {"kind": "answer", "text": REPLY}

    async def contribute(self, topics, expires_at):
        return {"kind": "none"}


async def replies_sent(board, n):
    for _ in range(200):
        if len(board.sent) >= n:
            return
        await asyncio.sleep(0.01)
    raise AssertionError("no reply")


def test_a_late_reply_does_not_take_the_next_conversations_words(monkeypatch, tmp_path, capsys):
    """The board keeps one connection across conversations: a reply that arrives after its
    conversation ended is sent, but the next conversation's words are not counted as its."""
    H = load_hub(monkeypatch, tmp_path)
    dot = GatedDot()
    hub = H.Hub(ha=None, agents=[], tips=lambda f: [], dot=dot)
    board = FakeClient()

    async def main():
        await hub.on_message(board, {"type": "session", "state": "open", "id": "s1", "quiet_offers": True})
        await hub.on_message(board, {"type": "frank", "id": "aaaa1111first", "mode": "ask", "text": WORDS})
        await asyncio.sleep(0.05)
        await hub.on_message(board, {"type": "session", "state": "closed", "id": "s1"})
        await hub.on_message(board, {"type": "session", "state": "open", "id": "s2", "quiet_offers": True})
        dot.gates[0].set()                                         # the reply comes 25 s later, say
        await replies_sent(board, 1)
        assert board.sent[0]["id"] == "aaaa1111first" and board not in hub.spoken
        await hub.on_message(board, {"type": "said", "text": "Something else entirely"})
        hub.end_session(board)

    asyncio.run(main())
    err = capsys.readouterr().err
    assert "the board spoke" not in err and "Frank aaaa1111 ask: answered in" in err


def test_an_older_reply_does_not_take_a_newer_requests_words(monkeypatch, tmp_path, capsys):
    H = load_hub(monkeypatch, tmp_path)
    dot = GatedDot()
    hub = H.Hub(ha=None, agents=[], tips=lambda f: [], dot=dot)
    board = FakeClient()

    async def main():
        await hub.on_message(board, {"type": "frank", "id": "aaaa1111first", "mode": "ask", "text": WORDS})
        await hub.on_message(board, {"type": "frank", "id": "bbbb2222second", "mode": "ask", "text": WORDS})
        await asyncio.sleep(0.05)
        dot.gates[1].set()                                         # the newer one answers first
        await replies_sent(board, 1)
        assert hub.spoken[board][0] == "bbbb2222"
        dot.gates[0].set()                                         # then the older one
        await replies_sent(board, 2)
        assert [m["id"] for m in board.sent] == ["bbbb2222second", "aaaa1111first"]
        assert hub.spoken[board][0] == "bbbb2222"                   # still the newer one's
        await hub.on_message(board, {"type": "said", "text": "Frank says this"})

    asyncio.run(main())
    spoke = [l for l in capsys.readouterr().err.splitlines() if "the board spoke" in l]
    assert len(spoke) == 1 and spoke[0].startswith("Frank bbbb2222: the board spoke 3 words, ")


def test_a_finished_request_leaves_no_trace_behind(monkeypatch, tmp_path, capsys):
    """Awaiting ask_frank directly, not as its own task: a passive request made afterwards in
    the same task logs as a passive one, not under the finished Frank id."""
    H, hub = real_dot(monkeypatch, tmp_path, {"body": json.dumps({"kind": "fact", "text": REPLY})})
    expires = (datetime.datetime.now(datetime.timezone.utc) + datetime.timedelta(seconds=20)).isoformat()

    async def main():
        await hub.ask_frank(FakeClient(), {"type": "frank", "id": "dddd4444", "mode": "ask", "text": WORDS})
        assert H.FRANK_TRACE.get() is None
        capsys.readouterr()
        assert await hub.dot.contribute(["ride"], expires) == {"kind": "fact", "text": REPLY}

    asyncio.run(main())
    assert capsys.readouterr().err.splitlines() == ["Dot request %s published" % EVENT]


def test_frank_timeout_while_the_result_is_read(monkeypatch, tmp_path, capsys):
    H, hub = real_dot(monkeypatch, tmp_path, {"slow": {"history": 5}}, HUB_FRANK_TTL_S="1")
    lid, lines, board = ask(hub, capsys)
    assert board == [{"type": "frank_reply", "id": board[0]["id"], "error": "Frank did not answer in time."}]
    m = re.fullmatch(r"Frank %s ask: did not answer within 1 s, handled but the result was not read in time %s"
                     % (lid, STAGES), lines[-1])
    assert m and m["state"] == "handled", lines
    times_add_up(m)


def test_hostile_cairn_fields_do_not_reach_the_log(monkeypatch, tmp_path, capsys):
    H, hub = real_dot(monkeypatch, tmp_path, {"event": "event canary " + REPLY, "states": ["Expired canary!"]})
    lid, lines, board = ask(hub, capsys)
    assert lines[1] == "Frank %s ask: published as event ? (+%s s)" % (lid, lines[1].rsplit("+", 1)[1].split(" ")[0])
    assert re.fullmatch(r"Frank %s ask: finished in [\d.]+ s \(published \+[\d.]+ s, other \+[\d.]+ s, event \?\); "
                        r"delivery other without a result" % lid, lines[-1]), lines
    H, hub = real_dot(monkeypatch, tmp_path / "second", {"fail": {"publish": "status canary " + REPLY}})
    lid, lines, board = ask(hub, capsys)
    assert lines[-1] == "Frank %s ask: request failed (RuntimeError), not published (Cairn publish: FAILED)" % lid


def test_passive_dot_requests_log_as_before(monkeypatch, tmp_path, capsys):
    H, hub = real_dot(monkeypatch, tmp_path, {"body": json.dumps({"kind": "fact", "text": REPLY})})
    expires = (datetime.datetime.now(datetime.timezone.utc) + datetime.timedelta(seconds=20)).isoformat()
    assert asyncio.run(hub.dot.contribute(["ride"], expires)) == {"kind": "fact", "text": REPLY}
    assert capsys.readouterr().err.splitlines() == ["Dot request %s published" % EVENT]
    H2, hub2 = real_dot(monkeypatch, tmp_path / "second", {"fail": {"publish": "RECIPIENT_STOPPED"}})
    with pytest.raises(RuntimeError):
        asyncio.run(hub2.dot.contribute(["ride"], expires))
    assert capsys.readouterr().err.splitlines() == ["Dot Cairn publish: RECIPIENT_STOPPED"]


def original_frank_answer(result):
    """frank_answer as it was before the reply was judged for the log (a152345)."""
    if not isinstance(result, dict) or result.get("kind") not in ("answer", "fact", "nudge"):
        return None
    text = result.get("text")
    if not isinstance(text, str):
        return None
    text = " ".join(text.split())
    if not text or len(text) > 600 or not text.isprintable():
        return None
    return text


def test_judging_the_reply_does_not_change_what_is_spoken(monkeypatch, tmp_path):
    H = load_hub(monkeypatch, tmp_path)
    replies = [None, [], "text", 3, {}, {"text": "x"}, {"kind": "none", "text": "x"}, {"kind": "Answer", "text": "x"},
               {"kind": ["answer"], "text": "x"}, {"kind": {"a": 1}, "text": "x"}, {"kind": "answer", "text": 5},
               {"kind": "answer", "text": ""}, {"kind": "answer", "text": " Two  meetings,\nthen a ride. "},
               {"kind": "fact", "text": "x" * 600}, {"kind": "nudge", "text": "x" * 601},
               {"kind": "answer", "text": "a\x07b"}, {"kind": "answer", "text": "a b"},
               {"kind": "answer", "text": "a b"}, {"kind": "answer", "text": "x " * 300}]
    verdicts = {"reply kind answer, accepted", "reply kind fact, accepted (not the answer format)",
                "reply kind nudge, accepted (not the answer format)", "reply kind none", "reply refused: not an object",
                "reply refused: unknown kind", "reply refused: no text", "reply refused: empty",
                "reply refused: too long", "reply refused: not printable"}
    for r in replies:
        answer, verdict = H.judge_reply(r)
        assert answer == H.frank_answer(r) == original_frank_answer(r), r
        assert verdict in verdicts and (answer is not None) == verdict.endswith(("accepted", "format)")), r


# ---- the Frank bridge, against a fake bridge socket ------------------------------------------
BRIDGE_WORDS = "canary-words-5f1e what is planned for the weekend"       # the person's words
BRIDGE_ANSWER = "Canary answer 8c2d, a quiet weekend."                   # Frank's answer
CAIRN_ANSWER = {"kind": "answer", "text": "Canary cairn 3e7b."}
ID = object()                                                   # replaced by the request's id
ACCEPTED = {"type": "accepted", "id": ID}


def refused(reason):
    return {"type": "refused", "id": ID, "reason": reason}


@pytest.fixture
def bridge_path():
    """A socket path short enough for AF_UNIX, whatever the test is called."""
    d = tempfile.mkdtemp(prefix="rsp-bridge-")
    yield os.path.join(d, "hub.sock")
    shutil.rmtree(d, ignore_errors=True)


class FakeBridge:
    """Plays hub/rsp-frank-bridge on its socket: records each request, replies with the scripted
    steps (an object is a line with the request's id filled in, bytes are sent as they are, a
    number is a pause, "close" closes), answers status questions, and notes the id of every
    connection the hub closed (which cancels the request at the bridge). An attending connection
    is kept (or refused, as an older bridge does): the test sends start lines on it and reads the
    hub's result lines. Like the bridge, it reads lines of at most 8 KiB and refuses a longer one."""

    def __init__(self, path, script=(), status=None, refuse_attend=False):
        self.path, self.script = path, list(script)
        self.status = status
        self.requests, self.closed, self.server = [], [], None
        self.refuse_attend, self.attends, self.attend_ends, self.results = refuse_attend, [], 0, asyncio.Queue()
        self.sizes = []                                         # the bytes of each first line, newline included

    async def start(self):
        # the bridge's own limit (MAX_HUB_LINE in hub/rsp-frank-bridge), set the same way
        self.server = await asyncio.start_unix_server(self.handle, self.path, limit=8192)
        return self

    async def stop(self):
        self.server.close()
        getattr(self.server, "close_clients", lambda: None)()
        await self.server.wait_closed()

    async def handle(self, reader, writer):
        m = {}
        try:
            try:
                line = await reader.readline()
            except ValueError:                                  # over the limit: the bridge's answer
                self.sizes.append(None)
                writer.write(b'{"type":"refused","id":null,"reason":"bad_request"}\n')
                await writer.drain()
                return
            self.sizes.append(len(line))
            if not line:                                        # the hub closed before a request
                self.closed.append(None)
                return
            m = json.loads(line)
            if m.get("type") == "attend":
                return await self.attend(reader, writer)
            if m.get("type") == "status":
                writer.write(self.status if isinstance(self.status, bytes) else json.dumps(self.status).encode() + b"\n")
                await writer.drain()
                return
            self.requests.append(m)
            for step in self.script:
                if step == "close":
                    return
                if isinstance(step, (int, float)):                  # a pause, unless the hub closes
                    try:
                        await asyncio.wait_for(reader.read(), step)
                    except asyncio.TimeoutError:
                        continue
                    self.closed.append(m["id"])
                    return
                writer.write(step if isinstance(step, bytes) else json.dumps(
                    {k: m["id"] if v is ID else v for k, v in step.items()}).encode() + b"\n")
                await writer.drain()
            await reader.read()                                 # until the hub closes
            self.closed.append(m["id"])
        except ConnectionError:                                 # the hub closed it mid-write
            if m.get("type") == "request":
                self.closed.append(m["id"])
        except asyncio.CancelledError:
            pass
        finally:
            writer.close()

    async def attend(self, reader, writer):
        self.attends.append(writer)
        if self.refuse_attend:                      # what a bridge without starts answers
            writer.write(b'{"type":"refused","id":null,"reason":"bad_request"}\n')
            await writer.drain()
            return
        while line := await reader.readline():
            self.results.put_nowait(json.loads(line))
        self.attend_ends += 1

    async def send_attending(self, msg):
        """One line on the newest attending connection: an object, or bytes as they are."""
        self.attends[-1].write(msg if isinstance(msg, bytes) else json.dumps(msg).encode() + b"\n")
        await self.attends[-1].drain()

    async def start_line(self, sid, text=None, ttl_s=30):
        await self.send_attending({"type": "start", "id": sid, "text": START_TEXT if text is None else text, "ttl_s": ttl_s})

    async def result(self, timeout=5.0):
        return await asyncio.wait_for(self.results.get(), timeout)


async def until(cond, timeout=3.0):
    end = time.monotonic() + timeout
    while not cond() and time.monotonic() < end:
        await asyncio.sleep(0.01)
    return cond()


def bridge_hub(monkeypatch, tmp_path, path, dot=None, wake=None, **env):
    H = load_hub(monkeypatch, tmp_path, HUB_FRANK_BRIDGE=path, **env)
    return H, H.Hub(ha=None, agents=[], tips=lambda f: [], dot=dot, wake=wake, bridge=H.configured_bridge())


async def bridge_ask(hub, peer=None, mode="ask"):
    """One "ask Frank" from a board with an open session; returns what the board was sent,
    after checking that the session's frank flag was cleared."""
    peer = peer or FakeClient()
    s = hub.sessions[peer] = hub.session_state("s1")
    s["frank"] = True
    await hub.ask_frank(peer, {"type": "frank", "id": "r1", "mode": mode, "text": BRIDGE_WORDS})
    assert s["frank"] is False
    return peer.sent


def assert_private(err):
    for canary in ("canary-words-5f1e", "Canary answer 8c2d", "Canary cairn 3e7b"):
        assert canary not in err


def frank_lines(err):
    return [l for l in err.splitlines() if l.startswith("Frank")]


@pytest.mark.parametrize("mode", ["ask", "tell"])
def test_bridge_answers_with_no_cairn_call(monkeypatch, tmp_path, capsys, bridge_path, mode):
    dot = FrankDot(CAIRN_ANSWER)
    H, hub = bridge_hub(monkeypatch, tmp_path, bridge_path, dot=dot)

    async def main():
        fb = await FakeBridge(bridge_path, [ACCEPTED, 0.1, {"type": "answer", "id": ID, "text": " %s\n" % BRIDGE_ANSWER}]).start()
        sent = await bridge_ask(hub, mode=mode)
        assert await until(lambda: fb.closed)
        await fb.stop()
        return fb, sent

    fb, sent = asyncio.run(main())
    assert sent == [{"type": "frank_reply", "id": "r1", "text": BRIDGE_ANSWER}]
    req, = fb.requests
    assert set(req) == {"type", "id", "mode", "text", "ttl_s"} and req["type"] == "request"
    assert re.fullmatch("[0-9a-f]{32}", req["id"]) and req["mode"] == mode and req["text"] == BRIDGE_WORDS
    assert type(req["ttl_s"]) is int and req["ttl_s"] in (89, 90)  # what is left of HUB_FRANK_TTL_S
    assert fb.closed == [req["id"]]                                # the connection was closed
    assert dot.prompts == [] and dot.contributions == 0            # nothing went through Cairn
    err = capsys.readouterr().err
    assert frank_lines(err)[0] == "Frank r1 %s: %d words" % (mode, len(BRIDGE_WORDS.split()))
    assert re.fullmatch(r"Frank r1 %s: answered in 0\.\d s \(bridge %s, accepted \+0\.0 s\); reply kind answer, accepted"
                        % (mode, req["id"][:8]), frank_lines(err)[-1])
    assert_private(err)


def test_bridge_none_is_nothing_to_say(monkeypatch, tmp_path, capsys, bridge_path):
    H, hub = bridge_hub(monkeypatch, tmp_path, bridge_path, dot=FrankDot(CAIRN_ANSWER))

    async def main():
        fb = await FakeBridge(bridge_path, [ACCEPTED, {"type": "none", "id": ID}]).start()
        sent = await bridge_ask(hub)
        assert await until(lambda: fb.closed)
        await fb.stop()
        return sent

    assert asyncio.run(main()) == [{"type": "frank_reply", "id": "r1", "error": "Frank had nothing to say about that."}]
    assert frank_lines(capsys.readouterr().err)[-1].endswith(", accepted +0.0 s); reply kind none")


def test_bridge_answers_pass_the_same_text_check(monkeypatch, tmp_path, capsys, bridge_path):
    H, hub = bridge_hub(monkeypatch, tmp_path, bridge_path)
    for text in ("x" * 601, "a\x07b", "   "):
        async def main():
            fb = await FakeBridge(bridge_path, [ACCEPTED, {"type": "answer", "id": ID, "text": text}]).start()
            sent = await bridge_ask(hub)
            await fb.stop()
            return sent

        # Frank answered and the hub refused it: not the "nothing to say" of a none
        assert asyncio.run(main()) == [{"type": "frank_reply", "id": "r1", "error": "Frank's answer could not be used."}]


FALLBACKS = [
    ("missing socket", None, "not reachable"),
    ("stale socket", "stale", "not reachable"),
    *[("refused " + r, [refused(r), "close"], "refused " + r) for r in ("no_subscription", "callback_failed", "busy", "bad_request")],
    ("not JSON", [b"accepted\n"], "protocol error"),
    ("another id", [{"type": "accepted", "id": "0" * 32}], "protocol error"),
    ("unknown type", [{"type": "maybe", "id": ID}], "protocol error"),
    ("unknown reason", [refused("canary-words-5f1e"), "close"], "protocol error"),
    ("answer first", [{"type": "answer", "id": ID, "text": BRIDGE_ANSWER}], "protocol error"),
    ("endless line", [b"x" * (1 << 20)], "protocol error"),
    ("closed", ["close"], "closed"),
]


@pytest.mark.parametrize("case,script,why", FALLBACKS, ids=[c for c, _, _ in FALLBACKS])
def test_bridge_falls_back_to_cairn_before_accepted(monkeypatch, tmp_path, capsys, bridge_path, case, script, why):
    dot = FrankDot(CAIRN_ANSWER)
    H, hub = bridge_hub(monkeypatch, tmp_path, bridge_path, dot=dot, HUB_FRANK_TTL_S="10")

    async def main():
        fb = None
        if script == "stale":                                       # a bridge that died: no listener
            s = socket.socket(socket.AF_UNIX)
            s.bind(bridge_path)
            s.close()
        elif script is not None:
            fb = await FakeBridge(bridge_path, script).start()
        started = time.monotonic()
        sent = await bridge_ask(hub)
        took = time.monotonic() - started
        if fb:
            assert await until(lambda: len(fb.requests) == 1 and (script[-1] == "close" or fb.closed))
            await fb.stop()
        return sent, took, fb

    sent, took, fb = asyncio.run(main())
    # The bridge's short id is on the line whenever the bridge saw the request.
    seen = "bridge %s %s" % (fb.requests[0]["id"][:8], why) if fb else "bridge " + why
    assert sent == [{"type": "frank_reply", "id": "r1", "text": CAIRN_ANSWER["text"]}]
    assert len(dot.prompts) == 1 and json.dumps(BRIDGE_WORDS) in dot.prompts[0]   # the Cairn path keeps frank_prompt
    assert took < 2                                              # at once, not after the deadline
    err = capsys.readouterr().err
    lines = frank_lines(err)
    assert re.fullmatch(r"Frank r1 ask: %s; asking through Cairn instead, which keeps the words \((9\.\d|10\.0) s left\)" % seen, lines[1])
    assert re.fullmatch(r"Frank r1 ask: answered in \d\.\d s \(cairn after bridge %s\); reply kind answer, accepted" % why, lines[-1])
    assert_private(err)


AFTER_ACCEPTED = [
    ("expired", [ACCEPTED, {"type": "expired", "id": ID}, "close"], "Frank did not answer in time.",
     r"Frank r1 ask: did not answer within 10 s, expired at the bridge \(bridge {id}, accepted \+0\.0 s\)"),
    ("lost connection", [ACCEPTED, "close"], "Frank could not be reached.",
     r"Frank r1 ask: request failed \(BridgeLost\), lost connection after accepted \(bridge {id}, accepted \+0\.0 s\)"),
    ("protocol error", [ACCEPTED, b"{}\n"], "Frank could not be reached.",
     r"Frank r1 ask: request failed \(BridgeLost\), protocol error after accepted \(bridge {id}, accepted \+0\.0 s\)"),
]


@pytest.mark.parametrize("case,script,error,line", AFTER_ACCEPTED, ids=[c[0] for c in AFTER_ACCEPTED])
def test_no_fallback_after_accepted(monkeypatch, tmp_path, capsys, bridge_path, case, script, error, line):
    dot = FrankDot(CAIRN_ANSWER)
    watch = load_hub(monkeypatch, tmp_path).WakeWatch(str(tmp_path / "subscriptions.json"), WAKE)
    watch.state = "none"                     # the Cairn wake subscription has nothing to do with the bridge
    H, hub = bridge_hub(monkeypatch, tmp_path, bridge_path, dot=dot, wake=watch, HUB_FRANK_TTL_S="10")

    async def main():
        fb = await FakeBridge(bridge_path, script).start()
        sent = await bridge_ask(hub)
        await fb.stop()
        return fb, sent

    fb, sent = asyncio.run(main())
    assert sent == [{"type": "frank_reply", "id": "r1", "error": error}]
    assert dot.prompts == []
    err = capsys.readouterr().err
    assert re.fullmatch(line.format(id=fb.requests[0]["id"][:8]), frank_lines(err)[-1])
    assert "Cairn" not in err
    assert_private(err)


def test_hub_deadline_after_accepted_closes_the_connection(monkeypatch, tmp_path, capsys, bridge_path):
    dot = FrankDot(CAIRN_ANSWER)
    H, hub = bridge_hub(monkeypatch, tmp_path, bridge_path, dot=dot, HUB_FRANK_TTL_S="0.6")

    async def main():
        fb = await FakeBridge(bridge_path, [ACCEPTED]).start()      # accepted, then nothing
        started = time.monotonic()
        sent = await bridge_ask(hub)
        took = time.monotonic() - started
        assert await until(lambda: fb.closed)
        await fb.stop()
        return fb, sent, took

    fb, sent, took = asyncio.run(main())
    assert sent == [{"type": "frank_reply", "id": "r1", "error": "Frank did not answer in time."}]
    assert 0.55 < took < 1.0 and dot.prompts == []
    assert fb.requests[0]["ttl_s"] == 5                             # the bridge's least
    assert frank_lines(capsys.readouterr().err)[-1] == (
        "Frank r1 ask: did not answer within 1 s, accepted but not answered in time (bridge %s, accepted +0.0 s)" % fb.requests[0]["id"][:8])


@pytest.mark.parametrize("script", [None, [refused("busy"), "close"]], ids=["missing socket", "refused"])
def test_fallback_off_never_reaches_cairn(monkeypatch, tmp_path, capsys, bridge_path, script):
    dot = FrankDot(CAIRN_ANSWER)
    H, hub = bridge_hub(monkeypatch, tmp_path, bridge_path, dot=dot, HUB_FRANK_FALLBACK="0")
    assert H.FRANK_FALLBACK is False

    async def main():
        fb = script and await FakeBridge(bridge_path, script).start()
        sent = await bridge_ask(hub)
        if fb:
            await fb.stop()
        return sent

    assert asyncio.run(main()) == [{"type": "frank_reply", "id": "r1", "error": "Frank could not be reached."}]
    assert dot.prompts == [] and dot.contributions == 0
    err = capsys.readouterr().err
    why = "not reachable" if script is None else "refused busy"
    assert frank_lines(err)[-1] == "Frank r1 ask: request failed (BridgeDown), not taken (bridge %s, no fallback)" % why
    assert "Cairn" not in err


def test_bridge_only_without_a_dot(monkeypatch, tmp_path, capsys, bridge_path):
    """HUB_DOT=0 with the bridge: Frank is on for the board, answers come through the bridge,
    and nothing ever runs cairn, even when the bridge refuses."""
    websockets = pytest.importorskip("websockets")
    from websockets.asyncio.server import serve
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()
    marker = tmp_path / "cairn-ran"
    (bin_dir / "cairn").write_text("#!/bin/sh\ntouch %s\nexit 1\n" % marker)
    (bin_dir / "cairn").chmod(0o755)
    monkeypatch.setenv("PATH", "%s%s%s" % (bin_dir, os.pathsep, os.environ["PATH"]))
    H = load_hub(monkeypatch, tmp_path, HUB_DOT="0", HUB_FRANK_BRIDGE=bridge_path)
    hub = H.Hub(ha=None, agents=[], tips=lambda f: [], dot=H.configured_dot(), bridge=H.configured_bridge())
    assert hub.dot is None and hub.frank_on()

    async def main():
        async with serve(hub.serve_client, "127.0.0.1", 0) as server:
            async with websockets.connect("ws://127.0.0.1:%d" % server.sockets[0].getsockname()[1]) as ws:
                await ws.send(json.dumps({"type": "hello", "token": "sesame"}))
                assert json.loads(await asyncio.wait_for(ws.recv(), 5))["frank"] is True
        fb = await FakeBridge(bridge_path, [ACCEPTED, {"type": "answer", "id": ID, "text": BRIDGE_ANSWER}]).start()
        first = await bridge_ask(hub)
        fb.script = [refused("no_subscription"), "close"]
        second = await bridge_ask(hub)
        await fb.stop()
        return first, second

    first, second = asyncio.run(main())
    assert first == [{"type": "frank_reply", "id": "r1", "text": BRIDGE_ANSWER}]
    assert second == [{"type": "frank_reply", "id": "r1", "error": "Frank could not be reached."}]
    assert not marker.exists()
    assert frank_lines(capsys.readouterr().err)[-1] == (
        "Frank r1 ask: request failed (BridgeDown), not taken (bridge refused no_subscription, no Cairn Dot)")


def test_one_deadline_covers_the_bridge_and_the_fallback(monkeypatch, tmp_path, capsys, bridge_path):
    """The bridge refuses after 0.8 s of a 1.5 s deadline: Cairn gets what is left, not a fresh
    HUB_FRANK_TTL_S, and the person hears back at 1.5 s."""
    asked = []

    class SlowDot(FrankDot):
        async def request(self, prompt, expires_at):
            asked.append((time.monotonic(), datetime.datetime.fromisoformat(expires_at)))
            await asyncio.sleep(10)

    H, hub = bridge_hub(monkeypatch, tmp_path, bridge_path, dot=SlowDot(None), HUB_FRANK_TTL_S="1.5")

    async def main():
        fb = await FakeBridge(bridge_path, [0.8, refused("callback_failed"), "close"]).start()
        started = time.monotonic()
        sent = await bridge_ask(hub)
        took = time.monotonic() - started
        await fb.stop()
        return sent, took, started, fb.requests[0]["id"][:8]

    sent, took, started, seen = asyncio.run(main())
    assert sent == [{"type": "frank_reply", "id": "r1", "error": "Frank did not answer in time."}]
    assert 1.45 < took < 1.8
    (at, expires), = asked
    assert 0.75 < at - started < 1.0                               # after the refusal
    left = (expires - datetime.datetime.now(datetime.timezone.utc)).total_seconds() + (time.monotonic() - at)
    assert 0.5 < left < 0.8                                         # Cairn's deadline is what was left
    lines = frank_lines(capsys.readouterr().err)
    assert lines[1] == "Frank r1 ask: bridge %s refused callback_failed; asking through Cairn instead, which keeps the words (0.7 s left)" % seen
    # a stand-in Dot publishes nothing; a real one would show its Cairn stages after the path
    assert lines[-1] == "Frank r1 ask: did not answer within 2 s, not published (cairn after bridge refused callback_failed)"


def test_a_silent_bridge_cannot_hold_the_request_past_the_deadline(monkeypatch, tmp_path, capsys, bridge_path):
    """Connected, but never a first line, and the deadline is shorter than BRIDGE_FIRST_LINE:
    the deadline applies, the connection is closed, and with no time left there is nothing to
    fall back to. The loop keeps running meanwhile."""
    dot = FrankDot(CAIRN_ANSWER)
    H, hub = bridge_hub(monkeypatch, tmp_path, bridge_path, dot=dot, HUB_FRANK_TTL_S="0.5")
    ticks = []

    async def ticker():
        while True:
            ticks.append(time.monotonic())
            await asyncio.sleep(0.05)

    async def main():
        fb = await FakeBridge(bridge_path, [30]).start()
        tick = asyncio.create_task(ticker())
        sent = await bridge_ask(hub)
        tick.cancel()
        assert await until(lambda: fb.closed)
        await fb.stop()
        return fb, sent

    fb, sent = asyncio.run(main())
    assert sent == [{"type": "frank_reply", "id": "r1", "error": "Frank did not answer in time."}]
    assert dot.prompts == [] and len(ticks) >= 5
    assert frank_lines(capsys.readouterr().err)[-1] == (
        "Frank r1 ask: did not answer within 0 s, not accepted in time (bridge %s)" % fb.requests[0]["id"][:8])


@pytest.mark.parametrize("fallback", ["1", "0"])
def test_a_bridge_silent_past_the_first_line_limit_counts_as_down(monkeypatch, tmp_path, capsys, bridge_path, fallback):
    """No first line within BRIDGE_FIRST_LINE of the request line: the hub closes the connection
    and treats it like the other failures before accepted."""
    dot = FrankDot(CAIRN_ANSWER)
    H, hub = bridge_hub(monkeypatch, tmp_path, bridge_path, dot=dot, HUB_FRANK_TTL_S="10", HUB_FRANK_FALLBACK=fallback)
    assert H.BRIDGE_FIRST_LINE == 15.0                             # a constant, not a setting
    monkeypatch.setattr(H, "BRIDGE_FIRST_LINE", 0.3)

    async def main():
        fb = await FakeBridge(bridge_path, [30]).start()
        started = time.monotonic()
        sent = await bridge_ask(hub)
        took = time.monotonic() - started
        assert await until(lambda: fb.closed)
        await fb.stop()
        return fb, sent, took

    fb, sent, took = asyncio.run(main())
    assert fb.closed == [fb.requests[0]["id"]]                     # closed, so the bridge forgets it
    err = capsys.readouterr().err
    lines = frank_lines(err)
    if fallback == "1":
        assert sent == [{"type": "frank_reply", "id": "r1", "text": CAIRN_ANSWER["text"]}]
        assert len(dot.prompts) == 1 and 0.3 <= took < 1.5
        assert re.fullmatch(r"Frank r1 ask: bridge %s silent; asking through Cairn instead, which keeps the words \(9\.\d s left\)"
                            % fb.requests[0]["id"][:8], lines[1])
        assert re.fullmatch(r"Frank r1 ask: answered in 0\.\d s \(cairn after bridge silent\); reply kind answer, accepted", lines[-1])
    else:
        assert sent == [{"type": "frank_reply", "id": "r1", "error": "Frank could not be reached."}]
        assert dot.prompts == [] and "Cairn" not in err
        assert lines[-1] == "Frank r1 ask: request failed (BridgeDown), not taken (bridge silent, no fallback)"
    assert_private(err)


def test_a_first_line_just_inside_the_limit_keeps_the_bridge(monkeypatch, tmp_path, capsys, bridge_path):
    """The limit is on the first line only: accepted at 0.35 s of 0.5 s, the answer later."""
    dot = FrankDot(CAIRN_ANSWER)
    H, hub = bridge_hub(monkeypatch, tmp_path, bridge_path, dot=dot, HUB_FRANK_TTL_S="10")
    monkeypatch.setattr(H, "BRIDGE_FIRST_LINE", 0.5)

    async def main():
        fb = await FakeBridge(bridge_path, [0.35, ACCEPTED, 0.4, {"type": "answer", "id": ID, "text": BRIDGE_ANSWER}]).start()
        sent = await bridge_ask(hub)
        assert await until(lambda: fb.closed)
        await fb.stop()
        return fb, sent

    fb, sent = asyncio.run(main())
    assert sent == [{"type": "frank_reply", "id": "r1", "text": BRIDGE_ANSWER}] and dot.prompts == []
    assert re.fullmatch(r"Frank r1 ask: answered in 0\.\d s \(bridge %s, accepted \+0\.[34] s\); reply kind answer, accepted" % fb.requests[0]["id"][:8],
                        frank_lines(capsys.readouterr().err)[-1])


@pytest.mark.parametrize("stuck", ["connect", "send"])
def test_the_first_line_limit_counts_from_before_connecting(monkeypatch, tmp_path, capsys, bridge_path, stuck):
    """A frozen bridge can hold the connect or the request line itself; the limit covers both."""
    dot = FrankDot(CAIRN_ANSWER)
    H, hub = bridge_hub(monkeypatch, tmp_path, bridge_path, dot=dot, HUB_FRANK_TTL_S="10")
    monkeypatch.setattr(H, "BRIDGE_FIRST_LINE", 0.3)

    async def frozen(*args):
        await asyncio.sleep(30)

    monkeypatch.setattr(hub.bridge, stuck, frozen)                 # the send case connects for real

    async def main():
        fb = await FakeBridge(bridge_path, [ACCEPTED]).start()
        started = time.monotonic()
        sent = await bridge_ask(hub)
        took = time.monotonic() - started
        if stuck == "send":
            assert await until(lambda: fb.closed == [None])         # connected, nothing sent, closed
        await fb.stop()
        return fb, sent, took

    fb, sent, took = asyncio.run(main())
    assert sent == [{"type": "frank_reply", "id": "r1", "text": CAIRN_ANSWER["text"]}]
    assert fb.requests == [] and len(dot.prompts) == 1 and took < 1.5
    assert frank_lines(capsys.readouterr().err)[1].startswith("Frank r1 ask: bridge silent; asking through Cairn instead")


def test_the_hub_talks_only_to_a_bridge_of_its_own_user(monkeypatch, tmp_path, capsys, bridge_path):
    """SO_PEERCRED on a real socket pair gives this user; a bridge socket held by another user
    (a patched peer uid) is "not reachable": no request goes to it, and the status says so."""
    dot = FrankDot(CAIRN_ANSWER)
    H, hub = bridge_hub(monkeypatch, tmp_path, bridge_path, dot=dot, HUB_FRANK_TTL_S="10")
    a, b = socket.socketpair(socket.AF_UNIX)
    with a, b:
        assert H.peer_uid(a) == os.getuid()
    monkeypatch.setattr(H, "peer_uid", lambda sock: os.getuid() + 1)

    async def main():
        fb = await FakeBridge(bridge_path, [ACCEPTED, {"type": "answer", "id": ID, "text": BRIDGE_ANSWER}],
                              status={"type": "status", "subscribed": False, "expires": None, "in_flight": 0}).start()
        sent = await bridge_ask(hub)
        status = await H.BridgeWatch(hub.bridge).check()
        assert await until(lambda: len(fb.closed) == 2)
        await fb.stop()
        return fb, sent, status

    fb, sent, status = asyncio.run(main())
    assert sent == [{"type": "frank_reply", "id": "r1", "text": CAIRN_ANSWER["text"]}]
    assert fb.requests == [] and fb.closed == [None, None]          # closed before a word was sent
    assert status == "Frank bridge: not reachable"
    assert frank_lines(capsys.readouterr().err)[1].startswith("Frank r1 ask: bridge not reachable; asking through Cairn")


def test_no_fallback_is_claimed_when_no_time_is_left(monkeypatch, tmp_path, capsys, bridge_path):
    """The bridge gives up just after the deadline: nothing goes to Cairn and the log says so."""
    dot = FrankDot(CAIRN_ANSWER)
    H, hub = bridge_hub(monkeypatch, tmp_path, bridge_path, dot=dot, HUB_FRANK_TTL_S="0.2")

    async def refused_late(ws, mode, text, trace, deadline):
        await asyncio.sleep(max(0.0, deadline - time.monotonic()) + 0.05)
        raise H.BridgeDown("refused busy")

    monkeypatch.setattr(hub, "by_bridge", refused_late)
    sent = asyncio.run(bridge_ask(hub))
    assert sent == [{"type": "frank_reply", "id": "r1", "error": "Frank did not answer in time."}]
    assert dot.prompts == []
    err = capsys.readouterr().err
    assert "asking through Cairn" not in err
    assert frank_lines(err)[-1] == "Frank r1 ask: did not answer within 0 s, not taken (bridge refused busy, no time left)"


def padded_accept(size):
    """An accepted line of exactly `size` bytes, its newline included."""
    base = len(json.dumps({"type": "accepted", "id": "0" * 32, "pad": ""})) + 1
    return {"type": "accepted", "id": ID, "pad": "x" * (size - base)}


@pytest.mark.parametrize("size,through", [(8192, "bridge"), (8193, "cairn")])
def test_a_line_may_be_8192_bytes_with_its_newline(monkeypatch, tmp_path, capsys, bridge_path, size, through):
    dot = FrankDot(CAIRN_ANSWER)
    H, hub = bridge_hub(monkeypatch, tmp_path, bridge_path, dot=dot, HUB_FRANK_TTL_S="10")

    async def main():
        fb = await FakeBridge(bridge_path, [padded_accept(size), {"type": "answer", "id": ID, "text": BRIDGE_ANSWER}]).start()
        sent = await bridge_ask(hub)
        assert await until(lambda: fb.closed)
        await fb.stop()
        return sent

    sent = asyncio.run(main())
    if through == "bridge":
        assert sent == [{"type": "frank_reply", "id": "r1", "text": BRIDGE_ANSWER}] and dot.prompts == []
    else:
        assert sent == [{"type": "frank_reply", "id": "r1", "text": CAIRN_ANSWER["text"]}]
        assert re.search(r"bridge [0-9a-f]{8} protocol error; asking through Cairn", capsys.readouterr().err)


class GoneClient(FakeClient):
    """A board connection that can go away while the hub waits."""

    def __init__(self):
        super().__init__()
        self.gone = asyncio.Event()

    async def wait_closed(self):
        await self.gone.wait()

    async def send(self, text):
        if self.gone.is_set():
            raise ConnectionError("gone")
        await super().send(text)


@pytest.mark.parametrize("how", ["board gone", "cancelled"])
def test_the_bridge_connection_closes_when_the_board_goes_or_the_hub_cancels(monkeypatch, tmp_path, capsys, bridge_path, how):
    H, hub = bridge_hub(monkeypatch, tmp_path, bridge_path, dot=FrankDot(CAIRN_ANSWER))

    async def main():
        fb = await FakeBridge(bridge_path, [ACCEPTED]).start()
        peer = GoneClient()
        task = asyncio.create_task(bridge_ask(hub, peer))
        assert await until(lambda: fb.requests)
        await asyncio.sleep(0.1)
        if how == "board gone":
            peer.gone.set()
        else:
            task.cancel()
        await asyncio.gather(task, return_exceptions=True)
        assert await until(lambda: fb.closed, timeout=1)
        await fb.stop()
        return fb, peer

    fb, peer = asyncio.run(main())
    assert fb.closed == [fb.requests[0]["id"]] and peer.sent == []
    if how == "board gone":
        assert frank_lines(capsys.readouterr().err)[-2:] == [
            "Frank r1 ask: request failed (BoardGone), the board had gone (bridge %s, accepted +0.0 s)" % fb.requests[0]["id"][:8],
            "Frank r1: the board had gone; reply not delivered"]


def test_bridge_status_is_logged_at_start_and_on_change_only(monkeypatch, tmp_path, capsys, bridge_path):
    H = load_hub(monkeypatch, tmp_path, HUB_FRANK_BRIDGE=bridge_path)
    monkeypatch.setattr(H, "BRIDGE_STATUS_WAIT", 0.3)
    watch = H.BridgeWatch(H.configured_bridge())
    first = datetime.datetime.now(datetime.timezone.utc) + 20 * HOUR
    later = first + 3 * HOUR

    def status(subscribed=True, expires=first, in_flight=0):
        return {"type": "status", "subscribed": subscribed, "expires": expires and go_time(expires), "in_flight": in_flight}

    async def main():
        said = []

        async def check():
            await watch.check()
            said.append(capsys.readouterr().err.splitlines())

        fb = await FakeBridge(bridge_path, status=status()).start()
        await check()
        await check()
        fb.status = status(in_flight=3)
        await check()
        fb.status = status(expires=later)                          # a refresh moves the expiry
        await check()
        fb.status = status(subscribed=False, expires=None)
        await check()
        await fb.stop()
        await check()
        await check()
        fb = await FakeBridge(bridge_path, status={"type": "status", "subscribed": "yes"}).start()
        await check()
        fb.status = b"\n"
        await check()
        fb.status = status(expires=later)
        await check()
        await fb.stop()
        silent = await asyncio.start_unix_server(lambda r, w: asyncio.sleep(5), bridge_path)
        started = time.monotonic()
        await check()
        assert time.monotonic() - started < 1
        silent.close()
        getattr(silent, "close_clients", lambda: None)()
        return said

    said = asyncio.run(main())
    assert said == [
        ["Frank bridge: subscription active until %s" % H.local_time(first)], [], [],
        ["Frank bridge: subscription active until %s" % H.local_time(later)],
        ["Frank bridge: no active subscription"],
        ["Frank bridge: not reachable"], [],
        ["Frank bridge: status not understood"], [],
        ["Frank bridge: subscription active until %s" % H.local_time(later)],
        ["Frank bridge: not reachable"]]


def test_bridge_watch_keeps_asking_and_survives_a_failing_check(monkeypatch, tmp_path, capsys, bridge_path):
    H = load_hub(monkeypatch, tmp_path, HUB_FRANK_BRIDGE=bridge_path)
    watch = H.BridgeWatch(H.configured_bridge())
    calls = []
    real = watch.check

    async def check():
        calls.append(time.monotonic())
        if len(calls) in (2, 3):                                    # twice in a row: logged once
            raise OverflowError("date value out of range")
        return await real()

    monkeypatch.setattr(watch, "check", check)

    async def main():
        task = asyncio.create_task(watch.run(0.02))
        assert await until(lambda: len(calls) >= 6)
        task.cancel()
        await asyncio.gather(task, return_exceptions=True)

    asyncio.run(main())
    assert capsys.readouterr().err.splitlines() == [
        "Frank bridge: not reachable", "Frank bridge: status check failed (OverflowError)", "Frank bridge: not reachable"]


@pytest.mark.parametrize("dot,fallback,expect", [("1", "1", "on, Cairn fallback on"), ("1", "0", "on, Cairn fallback off"),
                                                 ("0", "1", "on, Cairn fallback off")])
def test_serve_names_the_bridge_and_watches_it(monkeypatch, tmp_path, capsys, bridge_path, dot, fallback, expect):
    pytest.importorskip("websockets")
    H = load_hub(monkeypatch, tmp_path, HUB_LISTEN="127.0.0.1:0", HUB_DOT=dot, HUB_DOT_AGENT_ID=str(uuid.uuid4()),
                 HUB_DOT_TOKEN_FILE=str(tmp_path / "profile"), HUB_DOT_COLLECTION=str(tmp_path / "collection"),
                 HUB_FRANK_BRIDGE=bridge_path, HUB_FRANK_FALLBACK=fallback)
    monkeypatch.setattr(H, "HomeAssistant", lambda url_file: None)
    seen = []

    async def gather_a_while(hub):
        seen.append((hub.frank_on(), hub.bridge is not None))
        await asyncio.sleep(0.3)

    monkeypatch.setattr(H.Hub, "keep_gathering", gather_a_while)

    async def main():
        fb = await FakeBridge(bridge_path, status={"type": "status", "subscribed": False, "expires": None, "in_flight": 0}).start()
        await asyncio.wait_for(H.serve(), 10)
        await fb.stop()

    asyncio.run(main())
    lines = capsys.readouterr().err.splitlines()
    start = next(i for i, l in enumerate(lines) if l.startswith("rsp-hub: listening on"))
    assert lines[start].endswith("; Frank bridge %s; Frank starts off" % expect)
    assert lines[start + 1:] == ["Frank bridge: no active subscription"]
    assert seen == [(True, True)]


def test_bridge_settings_default_to_today_and_are_documented(monkeypatch, tmp_path):
    H = load_hub(monkeypatch, tmp_path)
    assert H.FRANK_BRIDGE == "" and H.FRANK_FALLBACK is True and H.configured_bridge() is None
    assert H.Hub(ha=None, agents=[], tips=lambda f: []).frank_on() is False
    for value, on in (("1", True), ("0", False), ("yes", False)):
        assert load_hub(monkeypatch, tmp_path, HUB_FRANK_FALLBACK=value).FRANK_FALLBACK is on
    monkeypatch.setenv("XDG_RUNTIME_DIR", "/run/user/test")
    H = load_hub(monkeypatch, tmp_path, HUB_FRANK_BRIDGE="$XDG_RUNTIME_DIR/rsp-frank-bridge/hub.sock")
    assert H.configured_bridge().path == "/run/user/test/rsp-frank-bridge/hub.sock"
    settings = (HUB.parent / "rsp-hub.env").read_text().splitlines()
    assert "HUB_FRANK_BRIDGE=" in settings and "HUB_FRANK_FALLBACK=1" in settings
    readme = (HUB.parents[1] / "README.md").read_text()
    bullet = " ".join(readme.split("- **Ask Frank.**", 1)[1].split("\n- **", 1)[0].split())
    for words in ("`HUB_FRANK_BRIDGE`", "`HUB_FRANK_FALLBACK=1`", "`HUB_FRANK_FALLBACK=0`", "hub/rsp-frank-bridge.md",
                  "Cairn keeps them as a shared note", "`cairn after bridge <reason>`"):
        assert words in bullet, words


def test_without_a_bridge_the_fallback_setting_changes_nothing(monkeypatch, tmp_path, capsys):
    """HUB_FRANK_BRIDGE empty: every request goes through Cairn as before, HUB_FRANK_FALLBACK=0 too."""
    H = load_hub(monkeypatch, tmp_path, HUB_FRANK_FALLBACK="0")
    dot = FrankDot(CAIRN_ANSWER)
    hub = H.Hub(ha=None, agents=[], tips=lambda f: [], dot=dot, bridge=H.configured_bridge())
    assert hub.bridge is None and H.FRANK_FALLBACK is False
    assert asyncio.run(bridge_ask(hub)) == [{"type": "frank_reply", "id": "r1", "text": CAIRN_ANSWER["text"]}]
    assert len(dot.prompts) == 1
    assert "bridge" not in frank_lines(capsys.readouterr().err)[-1]


# ---- end to end: the real bridge process and its stand-in Dot, the hub, a board stand-in ----
def test_end_to_end_through_the_real_bridge_then_cairn(monkeypatch, tmp_path, capsys):
    """hub/rsp-frank-bridge runs as a process with its stand-in Dot (tests/frank_standin.py); the
    hub serves a board stand-in on its websocket. An ask is answered through the bridge with one
    answer call and no Cairn call; a tell that Frank answers with empty text is "nothing to say";
    after the Dot unsubscribes the bridge refuses no_subscription and the hub asks through Cairn;
    with the bridge stopped the next request also goes through Cairn. The hub log names each
    fallback, and neither log holds the words or an answer."""
    websockets = pytest.importorskip("websockets")
    from websockets.asyncio.server import serve
    from frank_standin import StandInDot

    standin = StandInDot(tmp_path, reply=lambda mode, text: BRIDGE_ANSWER if mode == "ask" else "")
    cairn = FrankDot(CAIRN_ANSWER)
    H, hub = bridge_hub(monkeypatch, tmp_path, str(standin.socket), dot=cairn, HUB_FRANK_TTL_S="20")
    watch = H.BridgeWatch(hub.bridge)
    got, statuses, counts = {}, [], {}

    async def main():
        try:
            assert await standin.start(), standin.log
            assert "result" in await standin.subscribe()
            statuses.append(await watch.check())
            async with serve(hub.serve_client, "127.0.0.1", 0) as server:
                async with websockets.connect("ws://127.0.0.1:%d" % server.sockets[0].getsockname()[1]) as board:
                    await board.send(json.dumps({"type": "hello", "token": "sesame", "client": "board stand-in"}))
                    assert json.loads(await asyncio.wait_for(board.recv(), 5))["frank"] is True

                    async def frank(rid, mode="ask"):
                        await board.send(json.dumps({"type": "frank", "id": rid, "mode": mode, "text": BRIDGE_WORDS}))
                        got[rid] = json.loads(await asyncio.wait_for(board.recv(), 30))

                    await frank("b1")
                    assert await standin.until(lambda: len(standin.calls) == 1)
                    counts["b1"] = (len(standin.events), len(standin.calls), len(cairn.prompts))
                    await frank("b2", "tell")
                    assert await standin.until(lambda: len(standin.calls) == 2)
                    assert (await standin.unsubscribe())["result"] == {}
                    statuses.append(await watch.check())
                    await frank("b3")
                    got["bridge log"] = await standin.stop()
                    statuses.append(await watch.check())
                    await frank("b4")
            standin.check()
        finally:
            await standin.close()

    asyncio.run(main())

    assert got["b1"] == {"type": "frank_reply", "id": "b1", "text": BRIDGE_ANSWER}
    assert counts["b1"] == (1, 1, 0)                     # one event, one answer call, no Cairn call
    assert got["b2"] == {"type": "frank_reply", "id": "b2", "error": "Frank had nothing to say about that."}
    assert got["b3"] == got["b4"] | {"id": "b3"} == {"type": "frank_reply", "id": "b3", "text": CAIRN_ANSWER["text"]}
    assert [e["data"]["mode"] for e in standin.events] == ["ask", "tell"]
    assert all(e["data"]["text"] == BRIDGE_WORDS for e in standin.events)
    assert [(c[1], c[2]["isError"]) for c in standin.calls] == [(BRIDGE_ANSWER, False), ("", False)]
    assert len(cairn.prompts) == 2 and all(BRIDGE_WORDS in p for p in cairn.prompts)
    assert statuses[0].startswith("Frank bridge: subscription active until ")
    assert statuses[1:] == ["Frank bridge: no active subscription", "Frank bridge: not reachable"]

    err = capsys.readouterr().err
    lines = {rid: [l for l in frank_lines(err) if l.startswith("Frank %s " % rid)] for rid in ("b1", "b2", "b3", "b4")}
    ids = []
    for rid, mode, ending in (("b1", "ask", "reply kind answer, accepted"), ("b2", "tell", "reply kind none")):
        m = re.fullmatch(r"Frank %s %s: answered in \d+\.\d s \(bridge ([0-9a-f]{8}), accepted \+\d+\.\d s\); %s"
                         % (rid, mode, ending), lines[rid][-1])
        assert m, lines[rid]
        ids.append(m.group(1))
    for rid, why in (("b3", "refused no_subscription"), ("b4", "not reachable")):
        m = re.fullmatch(r"Frank %s ask: bridge (?:([0-9a-f]{8}) )?%s; asking through Cairn instead, which keeps the words "
                         r"\(\d+\.\d s left\)" % (rid, why), lines[rid][1])
        assert m, lines[rid]
        assert "(cairn after bridge %s" % why in lines[rid][-1], lines[rid]
        if rid == "b3":                                   # the bridge refused it under the same id
            assert m.group(1) and "request %s refused: no_subscription" % m.group(1) in got["bridge log"]
        else:                                             # it never reached the bridge: no id
            assert m.group(1) is None
    assert all(i in got["bridge log"] for i in ids)      # the bridge logs the same short ids
    assert_private(err)
    assert_private(got["bridge log"])


# ---- a conversation that Frank starts (RESPEAKER-55): a stand-in bridge's attending connection,
# ---- stand-in boards, the limits on an injected clock ------------------------------------------
START_TEXT = "Canary start 4b9e, the parcel is at the door."      # Frank's message; never in the log
START_WORDS = 9


def sid(n):
    return ("%02x" % n) * 16


def local(*args):
    """A local time on this machine's clock, with its offset."""
    return datetime.datetime(*args).astimezone()


class StartBoard(FakeClient):
    """A board connection whose hello had "starts": true. It answers each start with `answer`
    (speaking, busy, failed, or None for silence); before speaking it opens the session for it."""

    def __init__(self, hub, answer="speaking"):
        super().__init__()
        self.hub, self.answer, self.tasks = hub, answer, []

    async def wait_closed(self):
        await asyncio.Event().wait()

    async def send(self, text):
        await super().send(text)
        m = self.sent[-1]
        if m["type"] == "start" and self.answer:
            self.tasks.append(asyncio.get_running_loop().create_task(self.respond(m["id"], self.answer)))

    async def respond(self, start, answer):
        if answer == "speaking":
            await self.hub.on_message(self, {"type": "session", "state": "open", "id": "c-" + start[:4],
                                             "quiet_offers": True, "start": start})
        await self.hub.on_message(self, {"type": "start_result", "id": start, "outcome": answer})

    async def close_session(self):
        await self.hub.on_message(self, {"type": "session", "state": "closed", "id": "c"})

    def starts(self):
        return [m for m in self.sent if m["type"] == "start"]


def start_hub(monkeypatch, tmp_path, path, ha=None, agents=(), **env):
    """A hub with starts on (the decided limits unless env says otherwise) and its clock at 14:00."""
    H = load_hub(monkeypatch, tmp_path, HUB_FRANK_BRIDGE=path, HUB_FRANK_START="1", **env)
    monkeypatch.setattr(H, "ATTEND_SETTLE", 0.05)
    limits, unread = H.configured_starts()
    assert unread is None
    hub = H.Hub(ha=ha, agents=list(agents), tips=lambda f: [], bridge=H.configured_bridge(), starts=limits)
    clock = [local(2026, 12, 4, 14, 0)]
    hub.starts.clock = lambda: clock[0]
    return H, hub, clock


def join(hub, board, starts=True):
    hub.connected(board, {"type": "hello", "client": "board", **({"starts": True} if starts else {})})
    return board


async def attending(hub, fb):
    task = asyncio.create_task(hub.starts.attend())
    assert await until(lambda: hub.starts.said == "attending the bridge")
    return task


async def stop(fb, *tasks):
    for t in tasks:
        t.cancel()
    await asyncio.gather(*tasks, return_exceptions=True)
    await fb.stop()


def start_lines(err):
    return [l for l in err.splitlines() if l.startswith("Frank start ")]


def assert_start_private(err):
    assert_private(err)
    assert "Canary start" not in err and "parcel" not in err


def run_starts(monkeypatch, tmp_path, bridge_path, steps, ha=None, agents=(), answer="speaking", **env):
    """Starts sent one by one on a stand-in bridge's attending connection to a hub with one
    stand-in board. `steps` is (clock time, start id, what to do first) per start; returns the
    results, the board and the hub."""
    H, hub, clock = start_hub(monkeypatch, tmp_path, bridge_path, ha=ha, agents=agents, **env)
    board = StartBoard(hub, answer)

    async def main():
        if ha is not None:
            await hub.gather()
        join(hub, board)
        fb = await FakeBridge(bridge_path).start()
        task = await attending(hub, fb)
        results = []
        for when, start, before in steps:
            clock[0] = when
            if before:
                await before(board)
            await fb.start_line(start)
            results.append(await fb.result())
            await asyncio.gather(*board.tasks)
            if hub.sessions.get(board):
                await board.close_session()
        await stop(fb, task)
        return results

    return asyncio.run(main()), board, hub, H


def test_frank_starts_are_off_unless_set_and_the_settings_are_documented(monkeypatch, tmp_path, bridge_path):
    H = load_hub(monkeypatch, tmp_path, HUB_FRANK_BRIDGE=bridge_path)
    assert H.configured_starts() == (None, None)
    assert H.Hub(ha=None, agents=[], tips=lambda f: [], bridge=H.configured_bridge()).starts is None
    assert H.configured_starts({"HUB_FRANK_START": "0", "HUB_FRANK_START_GAP_S": "soon"}) == (None, None)
    settings = (HUB.parent / "rsp-hub.env").read_text().splitlines()
    decided = {"HUB_FRANK_START": "0", "HUB_FRANK_START_QUIET": "22:00-07:00", "HUB_FRANK_START_AT_HOME": "1",
               "HUB_FRANK_START_GAP_S": "600", "HUB_FRANK_START_PER_DAY": "6"}
    for name, value in decided.items():
        i = settings.index("%s=%s" % (name, value))
        assert settings[i - 1].startswith("# "), name                # each with a comment
    assert {l.split("=")[0] for l in settings if l.startswith("HUB_FRANK_START")} == set(decided)
    limits, unread = H.configured_starts({**decided, "HUB_FRANK_START": "1"})
    assert unread is None and (limits.quiet, limits.at_home, limits.gap, limits.per_day) == ((22 * 60, 7 * 60), True, 600.0, 6)
    unset, _ = H.configured_starts({"HUB_FRANK_START": "1"})        # the same when nothing else is set
    assert (unset.quiet, unset.at_home, unset.gap, unset.per_day) == ((22 * 60, 7 * 60), True, 600.0, 6)
    assert H.configured_starts({"HUB_FRANK_START": "1", "HUB_FRANK_START_QUIET": ""})[0].quiet is None


UNREAD = [("HUB_FRANK_START", "yes"), ("HUB_FRANK_START_QUIET", "22-07"), ("HUB_FRANK_START_QUIET", "24:00-07:00"),
          ("HUB_FRANK_START_QUIET", "07:00-07:00"), ("HUB_FRANK_START_AT_HOME", "2"), ("HUB_FRANK_START_GAP_S", "-1"),
          ("HUB_FRANK_START_GAP_S", "nan"), ("HUB_FRANK_START_PER_DAY", "0"), ("HUB_FRANK_START_PER_DAY", "six")]


@pytest.mark.parametrize("name,value", UNREAD)
def test_a_start_setting_that_cannot_be_read_turns_starts_off(monkeypatch, tmp_path, name, value):
    H = load_hub(monkeypatch, tmp_path)
    assert H.configured_starts({"HUB_FRANK_START": "1", name: value}) == (None, name)


SERVE_STARTS = [({}, "off", []),
                ({"HUB_FRANK_START": "1"}, "on", ["Frank starts: attending the bridge"]),
                ({"HUB_FRANK_START": "1", "HUB_FRANK_START_GAP_S": "ten minutes"}, "off",
                 ["Frank starts: HUB_FRANK_START_GAP_S cannot be read; starts off"]),
                ({"HUB_FRANK_START": "on"}, "off", ["Frank starts: HUB_FRANK_START cannot be read; starts off"]),
                ({"HUB_FRANK_START": "1", "HUB_FRANK_BRIDGE": ""}, "off",
                 ["Frank starts: HUB_FRANK_START=1 without HUB_FRANK_BRIDGE; starts off"])]


@pytest.mark.parametrize("env,expect,lines", SERVE_STARTS)
def test_serve_attends_the_bridge_only_with_starts_on(monkeypatch, tmp_path, capsys, bridge_path, env, expect, lines):
    """Off (the default), or a setting that cannot be read: no attending connection, one log line
    for the setting. On: the hub attends the bridge."""
    pytest.importorskip("websockets")
    H = load_hub(monkeypatch, tmp_path, **{"HUB_LISTEN": "127.0.0.1:0", "HUB_FRANK_BRIDGE": bridge_path, **env})
    monkeypatch.setattr(H, "HomeAssistant", lambda url_file: None)
    monkeypatch.setattr(H, "ATTEND_SETTLE", 0.05)

    async def gather_a_while(hub):
        await asyncio.sleep(0.5)

    monkeypatch.setattr(H.Hub, "keep_gathering", gather_a_while)

    async def main():
        fb = await FakeBridge(bridge_path, status={"type": "status", "subscribed": False, "expires": None}).start()
        await asyncio.wait_for(H.serve(), 10)
        await fb.stop()
        return fb

    fb = asyncio.run(main())
    err = capsys.readouterr().err.splitlines()
    start, = [l for l in err if l.startswith("rsp-hub: listening on")]
    assert start.endswith("; Frank starts %s" % expect)
    assert [l for l in err if l.startswith("Frank starts")] == lines
    assert len(fb.attends) == (1 if expect == "on" else 0)


def test_a_start_reaches_the_board_and_the_replies_carry_re(monkeypatch, tmp_path, capsys, bridge_path):
    """Through the hub's websocket: the start reaches the board that takes starts, its speaking
    comes back as the result, and the frank requests from the conversation it opened go to the
    bridge with re. Not from another board connection, and not after that conversation closed."""
    websockets = pytest.importorskip("websockets")
    from websockets.asyncio.server import serve
    H, hub, clock = start_hub(monkeypatch, tmp_path, bridge_path)
    got = {}

    async def main():
        fb = await FakeBridge(bridge_path, [ACCEPTED, {"type": "answer", "id": ID, "text": BRIDGE_ANSWER}]).start()
        task = await attending(hub, fb)
        async with serve(hub.serve_client, "127.0.0.1", 0) as server:
            url = "ws://127.0.0.1:%d" % server.sockets[0].getsockname()[1]
            async with websockets.connect(url) as board, websockets.connect(url) as other:
                await board.send(json.dumps({"type": "hello", "token": "sesame", "client": "board", "starts": True}))
                await other.send(json.dumps({"type": "hello", "token": "sesame", "client": "other board"}))
                for ws in (board, other):
                    assert json.loads(await asyncio.wait_for(ws.recv(), 5))["type"] == "prefetch"
                await fb.start_line(sid(1))
                got["start"] = json.loads(await asyncio.wait_for(board.recv(), 5))
                await board.send(json.dumps({"type": "session", "state": "open", "id": "c1", "quiet_offers": True,
                                             "start": sid(1)}))
                await board.send(json.dumps({"type": "start_result", "id": sid(1), "outcome": "speaking"}))
                got["result"] = await fb.result()

                async def frank(ws, rid):
                    await ws.send(json.dumps({"type": "frank", "id": rid, "mode": "ask", "text": BRIDGE_WORDS}))
                    got[rid] = json.loads(await asyncio.wait_for(ws.recv(), 10))

                await frank(board, "f1")                      # from the conversation the start opened
                await frank(other, "f2")                      # from another board connection
                await board.send(json.dumps({"type": "session", "state": "closed", "id": "c1"}))
                await frank(board, "f3")                      # after that conversation closed
        await stop(fb, task)
        return fb

    fb = asyncio.run(main())
    assert got["start"] == {"type": "start", "id": sid(1), "from": "frank", "text": START_TEXT,
                            "expires_in": got["start"]["expires_in"]}
    assert 27 < got["start"]["expires_in"] <= 30 - H.START_RESULT_EARLY - H.START_BOARD_EARLY
    assert got["result"] == {"type": "result", "id": sid(1), "outcome": "speaking"}
    assert all(got[r] == {"type": "frank_reply", "id": r, "text": BRIDGE_ANSWER} for r in ("f1", "f2", "f3"))
    assert [r.get("re") for r in fb.requests] == [{"id": sid(1), "text": START_TEXT}, None, None]
    assert all(set(r) == {"type", "id", "mode", "text", "ttl_s"} for r in fb.requests[1:])
    err = capsys.readouterr().err
    assert re.fullmatch(r"Frank start 01010101: 9 words; speaking after \d+\.\d s", start_lines(err)[0]), start_lines(err)
    assert [l for l in frank_lines(err) if re.match(r"Frank f\d ask: \d+ words", l)] == [
        "Frank f1 ask: 7 words, re 01010101", "Frank f2 ask: 7 words", "Frank f3 ask: 7 words"]
    assert hub.starts.spoken == {}
    assert_start_private(err)


QUIET = [("22:00-07:00", (2026, 12, 4, 23, 30), (2026, 12, 5, 7, 0)), ("22:00-07:00", (2026, 12, 5, 6, 59, 59), (2026, 12, 5, 7, 0)),
         ("22:00-07:00", (2026, 12, 4, 22, 0), (2026, 12, 5, 7, 0)), ("22:00-07:00", (2026, 12, 4, 21, 59, 59), None),
         ("22:00-07:00", (2026, 12, 5, 7, 0), None), ("13:00-14:00", (2026, 12, 4, 13, 30), (2026, 12, 4, 14, 0)),
         ("13:00-14:00", (2026, 12, 4, 14, 0), None), ("", (2026, 12, 5, 3, 0), None)]


@pytest.mark.parametrize("quiet,now,until_", QUIET)
def test_quiet_hours_say_not_now_until_their_end(monkeypatch, tmp_path, capsys, bridge_path, quiet, now, until_):
    results, board, hub, H = run_starts(monkeypatch, tmp_path, bridge_path, [(local(*now), sid(1), None)],
                                        HUB_FRANK_START_QUIET=quiet)
    err = capsys.readouterr().err
    if until_ is None:
        assert results == [{"type": "result", "id": sid(1), "outcome": "speaking"}] and len(board.starts()) == 1
    else:
        end = local(*until_)
        assert results == [{"type": "result", "id": sid(1), "outcome": "not_now", "retry_at": end.isoformat()}]
        assert board.starts() == []
        assert start_lines(err) == ["Frank start 01010101: 9 words; not sent (quiet hours until %s)" % end.strftime("%H:%M")]
    assert_start_private(err)


class UnreachableHA(FakeHA):
    def call(self, name, args):
        raise RuntimeError("Home Assistant MCP HTTP 502")


@pytest.mark.parametrize("person,at_home,through", [("not_home", "1", False), ("work", "1", False), ("unknown", "1", True),
                                                     ("unreachable", "1", True), ("home", "1", True), ("not_home", "0", True)])
def test_a_person_not_at_home_is_not_now_and_not_known_goes_through(monkeypatch, tmp_path, capsys, bridge_path, person,
                                                                       at_home, through):
    ha = UnreachableHA() if person == "unreachable" else FakeHA(person_state=person)
    load_hub(monkeypatch, tmp_path)                       # Personal comes from the hub under test below
    H0 = load_hub(monkeypatch, tmp_path, HUB_FRANK_BRIDGE=bridge_path)
    results, board, hub, H = run_starts(monkeypatch, tmp_path, bridge_path, [(local(2026, 12, 4, 14, 0), sid(1), None)],
                                        ha=ha, agents=[H0.Personal()], HUB_FRANK_START_AT_HOME=at_home)
    err = capsys.readouterr().err
    assert hub.at_home() == {"not_home": False, "work": False, "home": True}.get(person)
    if through:
        assert results == [{"type": "result", "id": sid(1), "outcome": "speaking"}]
    else:
        assert results == [{"type": "result", "id": sid(1), "outcome": "not_now"}] and board.starts() == []
        assert start_lines(err) == ["Frank start 01010101: 9 words; not sent (not at home)"]
    assert "work" not in "\n".join(start_lines(err))
    assert_start_private(err)


def answer_with(outcome):
    async def before(board):
        board.answer = outcome
    return before


@pytest.mark.parametrize("quiet,next_day", [("22:00-07:00", (2026, 12, 5, 7, 0)), ("", (2026, 12, 5, 0, 0))])
def test_the_gap_and_the_days_count_say_too_soon(monkeypatch, tmp_path, capsys, bridge_path, quiet, next_day):
    """Only a start the board began to say counts: a busy or failed one does not."""
    at = lambda h, m, s=0, us=0: local(2026, 12, 4, h, m, s, us)
    steps = [(at(14, 0, 0, 250000), sid(1), None),               # counts
             (at(14, 5), sid(2), None),                           # too soon: 600 s after 14:00:00.25
             (at(14, 10, 1), sid(3), answer_with("busy")),        # the board's busy: does not count
             (at(14, 10, 2), sid(4), answer_with("failed")),      # the board's failed: does not count
             (at(14, 10, 3), sid(5), answer_with("speaking")),    # counts: the day's second
             (at(20, 0), sid(6), None),                           # the day's count is used up
             (local(*next_day), sid(7), None)]                    # a new day
    results, board, hub, H = run_starts(monkeypatch, tmp_path, bridge_path, steps, HUB_FRANK_START_QUIET=quiet,
                                        HUB_FRANK_START_PER_DAY="2")
    assert [r["outcome"] for r in results] == ["speaking", "too_soon", "busy", "failed", "speaking", "too_soon", "speaking"]
    assert results[1]["retry_at"] == at(14, 10, 1).isoformat()   # never earlier than allowed
    assert results[5]["retry_at"] == local(*next_day).isoformat()
    assert [m["id"] for m in board.starts()] == [sid(n) for n in (1, 3, 4, 5, 7)]
    assert all(isinstance(t, datetime.datetime) for t in hub.starts.counted)    # times only, no text
    err = capsys.readouterr().err
    assert start_lines(err)[1] == "Frank start 02020202: 9 words; not sent (too soon, next 14:10)"
    assert start_lines(err)[2:4] == ["Frank start 03030303: 9 words; board busy",
                                     "Frank start 04040404: 9 words; the board did not say it"]
    assert_start_private(err)


class ClosedBoard(StartBoard):
    async def send(self, text):
        raise ConnectionError("closed")


@pytest.mark.parametrize("boards,line", [("none", "no board"), ("without starts", "no board"), ("gone", "no board"),
                                         ("send fails", "no board (the start could not be sent)")])
def test_no_board_that_takes_starts_is_no_speaker(monkeypatch, tmp_path, capsys, bridge_path, boards, line):
    H, hub, clock = start_hub(monkeypatch, tmp_path, bridge_path)
    board = (ClosedBoard if boards == "send fails" else StartBoard)(hub)

    async def main():
        if boards != "none":
            join(hub, board, starts=boards != "without starts")
        if boards == "gone":
            hub.disconnected(board)
        fb = await FakeBridge(bridge_path).start()
        task = await attending(hub, fb)
        await fb.start_line(sid(1))
        result = await fb.result()
        await stop(fb, task)
        return result

    assert asyncio.run(main()) == {"type": "result", "id": sid(1), "outcome": "no_speaker"}
    assert board.sent == [] and hub.starts.pending is None
    err = capsys.readouterr().err
    assert start_lines(err) == ["Frank start 01010101: 9 words; " + line]
    assert_start_private(err)


async def open_conversation(board):
    await board.hub.on_message(board, {"type": "session", "state": "open", "id": "c0", "quiet_offers": True})


@pytest.mark.parametrize("case,outcome,line", [
    ("conversation open", "busy", "board busy (a conversation is open; not asked)"),
    ("board busy", "busy", "board busy"), ("board failed", "failed", "the board did not say it")])
def test_busy_and_the_boards_own_answers(monkeypatch, tmp_path, capsys, bridge_path, case, outcome, line):
    before = open_conversation if case == "conversation open" else answer_with(case.split()[1])
    results, board, hub, H = run_starts(monkeypatch, tmp_path, bridge_path, [(local(2026, 12, 4, 14, 0), sid(1), before)])
    assert results == [{"type": "result", "id": sid(1), "outcome": outcome}]
    assert len(board.starts()) == (0 if case == "conversation open" else 1)
    assert hub.starts.counted == [] and hub.starts.spoken == {}
    err = capsys.readouterr().err
    assert start_lines(err) == ["Frank start 01010101: 9 words; " + line]
    assert_start_private(err)


def test_a_silent_board_fails_within_ttl_and_its_late_result_is_ignored(monkeypatch, tmp_path, capsys, bridge_path):
    H, hub, clock = start_hub(monkeypatch, tmp_path, bridge_path)
    board = join(hub, StartBoard(hub, answer=None))

    async def main():
        fb = await FakeBridge(bridge_path).start()
        task = await attending(hub, fb)
        t0 = time.monotonic()
        await fb.start_line(sid(1), ttl_s=3)
        result = await fb.result()
        took = time.monotonic() - t0
        await board.respond(sid(1), "speaking")          # too late
        await board.close_session()
        clock[0] += datetime.timedelta(seconds=1)
        board.answer = "speaking"
        await fb.start_line(sid(2))                       # the late one did not count
        second = await fb.result()
        await stop(fb, task)
        return result, took, second

    result, took, second = asyncio.run(main())
    assert result == {"type": "result", "id": sid(1), "outcome": "failed"}
    assert 3 - H.START_RESULT_EARLY - 0.2 < took < 3
    assert board.starts()[0]["expires_in"] == 3 - H.START_RESULT_EARLY - H.START_BOARD_EARLY
    assert second == {"type": "result", "id": sid(2), "outcome": "speaking"}
    err = capsys.readouterr().err
    lines = start_lines(err)
    assert re.fullmatch(r"Frank start 01010101: 9 words; the board did not say it \(no answer within 2\.\d s\)", lines[0]), lines
    assert lines[1] == "Frank start 01010101: a late or unknown start_result, ignored"
    assert len(hub.starts.counted) == 1
    assert_start_private(err)


def test_the_attending_connection_drops_while_a_start_waits(monkeypatch, tmp_path, capsys, bridge_path):
    """Nothing more is sent: no result, nothing to the board; the late result is ignored, does
    not count, and the conversation it opens carries no re."""
    H, hub, clock = start_hub(monkeypatch, tmp_path, bridge_path)
    monkeypatch.setattr(H, "ATTEND_RETRY", 0.05)
    board = join(hub, StartBoard(hub, answer=None))

    async def main():
        fb = await FakeBridge(bridge_path).start()
        task = await attending(hub, fb)
        await fb.start_line(sid(1))
        assert await until(lambda: board.starts())
        fb.attends[-1].close()                           # the bridge drops the attending connection
        assert await until(lambda: len(fb.attends) == 2)  # and the hub attends again
        assert await until(lambda: hub.starts.pending is None)
        await board.respond(sid(1), "speaking")          # the board's late answer
        reply_to = hub.starts.reply_to(board)
        await asyncio.sleep(0.1)
        await stop(fb, task)
        return fb, reply_to

    fb, reply_to = asyncio.run(main())
    assert fb.results.empty() and len(board.sent) == 1
    assert reply_to is None and hub.starts.counted == [] and hub.starts.spoken == {}
    err = capsys.readouterr().err
    assert start_lines(err) == ["Frank start 01010101: 9 words; abandoned: the attending connection dropped",
                                "Frank start 01010101: a late or unknown start_result, ignored"]
    assert [l for l in err.splitlines() if l.startswith("Frank starts")] == [
        "Frank starts: attending the bridge", "Frank starts: attending connection lost (closed)",
        "Frank starts: attending the bridge"]
    assert_start_private(err)


def test_a_bridge_that_refuses_attend_is_tried_again_after_60_s_and_ask_frank_still_works(monkeypatch, tmp_path, capsys,
                                                                                          bridge_path):
    H, hub, clock = start_hub(monkeypatch, tmp_path, bridge_path)
    waits, more = [], asyncio.Event()

    async def sleep(delay):
        waits.append(delay)
        if len(waits) > 1:
            await more.wait()

    hub.starts.sleep = sleep

    async def main():
        fb = await FakeBridge(bridge_path, [ACCEPTED, {"type": "answer", "id": ID, "text": BRIDGE_ANSWER}],
                              refuse_attend=True).start()
        task = asyncio.create_task(hub.starts.attend())
        assert await until(lambda: len(waits) == 2)        # refused twice, 60 s apart each time
        sent = await bridge_ask(hub)
        await stop(fb, task)
        return fb, sent

    fb, sent = asyncio.run(main())
    assert waits == [60.0, 60.0] and len(fb.attends) == 2
    assert sent == [{"type": "frank_reply", "id": "r1", "text": BRIDGE_ANSWER}]
    err = capsys.readouterr().err
    assert [l for l in err.splitlines() if l.startswith("Frank starts")] == ["Frank starts: the bridge does not take starts"]
    assert_start_private(err)


MALFORMED = [({"id": "not-an-id"}, None), ({"text": ""}, sid(1)), ({"text": "x" * 601}, sid(1)),
             ({"text": "a\x00b"}, sid(1)), ({"text": 7}, sid(1)), ({"ttl_s": "30"}, sid(1)), ({"ttl_s": True}, sid(1)),
             ({"ttl_s": 1}, sid(1)), ({"ttl_s": 121}, sid(1))]


@pytest.mark.parametrize("change,answered_id", MALFORMED)
def test_a_malformed_start_gets_failed(monkeypatch, tmp_path, capsys, bridge_path, change, answered_id):
    H, hub, clock = start_hub(monkeypatch, tmp_path, bridge_path)
    board = join(hub, StartBoard(hub))

    async def main():
        fb = await FakeBridge(bridge_path).start()
        task = await attending(hub, fb)
        await fb.send_attending({"type": "start", "id": sid(1), "text": START_TEXT, "ttl_s": 30, **change})
        result = await fb.result()
        await stop(fb, task)
        return result

    assert asyncio.run(main()) == {"type": "result", "id": answered_id, "outcome": "failed"}
    assert board.sent == []
    err = capsys.readouterr().err
    assert start_lines(err) == ["Frank start %s: malformed; failed" % (answered_id[:8] if answered_id else "-")]
    assert_start_private(err)


@pytest.mark.parametrize("how", ["closed", "another conversation", "board gone", "15 minutes"])
def test_a_spoken_starts_text_is_forgotten(monkeypatch, tmp_path, capsys, bridge_path, how):
    H, hub, clock = start_hub(monkeypatch, tmp_path, bridge_path)
    if how == "15 minutes":
        monkeypatch.setattr(H, "START_KEEP", 0.3)
    board = join(hub, StartBoard(hub))

    async def main():
        fb = await FakeBridge(bridge_path).start()
        task = await attending(hub, fb)
        await fb.start_line(sid(1))
        assert (await fb.result())["outcome"] == "speaking"
        kept = hub.starts.spoken[board]
        before = hub.starts.reply_to(board)
        if how == "closed":
            await board.close_session()
        elif how == "another conversation":
            await open_conversation(board)
        elif how == "board gone":
            hub.disconnected(board)
        else:
            await asyncio.sleep(0.5)
        await stop(fb, task)
        return kept, before

    kept, before = asyncio.run(main())
    assert before == {"id": sid(1), "text": START_TEXT}
    assert hub.starts.spoken == {} and hub.starts.reply_to(board) is None and kept.text is None
    assert_start_private(capsys.readouterr().err)


def test_with_starts_off_nothing_reaches_the_board(monkeypatch, tmp_path, capsys, bridge_path):
    """HUB_FRANK_START=0: a board that takes starts gets none, a start_result is ignored, and a
    frank request carries no re."""
    H, hub = bridge_hub(monkeypatch, tmp_path, bridge_path, HUB_FRANK_START="0")
    assert hub.starts is None
    board = join(hub, StartBoard(hub))

    async def main():
        fb = await FakeBridge(bridge_path, [ACCEPTED, {"type": "answer", "id": ID, "text": BRIDGE_ANSWER}]).start()
        await hub.on_message(board, {"type": "session", "state": "open", "id": "c1", "quiet_offers": True, "start": sid(1)})
        await hub.on_message(board, {"type": "start_result", "id": sid(1), "outcome": "speaking"})
        await hub.on_message(board, {"type": "frank", "id": "f1", "mode": "ask", "text": BRIDGE_WORDS})
        assert await until(lambda: len(board.sent) == 1)
        await fb.stop()
        return fb

    fb = asyncio.run(main())
    assert board.sent == [{"type": "frank_reply", "id": "f1", "text": BRIDGE_ANSWER}]
    assert "re" not in fb.requests[0] and fb.attends == []
    assert_start_private(capsys.readouterr().err)


def test_a_board_that_goes_away_while_asked_did_not_say_it(monkeypatch, tmp_path, capsys, bridge_path):
    H, hub, clock = start_hub(monkeypatch, tmp_path, bridge_path)
    board = join(hub, StartBoard(hub, answer=None))

    async def main():
        fb = await FakeBridge(bridge_path).start()
        task = await attending(hub, fb)
        await fb.start_line(sid(1))
        assert await until(lambda: board.starts())
        hub.disconnected(board)
        result = await fb.result(timeout=1)
        await stop(fb, task)
        return result

    assert asyncio.run(main()) == {"type": "result", "id": sid(1), "outcome": "failed"}
    assert hub.starts.counted == [] and hub.starts.spoken == {}
    err = capsys.readouterr().err
    assert start_lines(err) == ["Frank start 01010101: 9 words; the board did not say it (the board disconnected)"]
    assert_start_private(err)


def test_the_conversation_may_open_after_the_board_began_to_speak(monkeypatch, tmp_path, capsys, bridge_path):
    """The session open message that names the start links it whichever comes first."""
    H, hub, clock = start_hub(monkeypatch, tmp_path, bridge_path)
    board = join(hub, StartBoard(hub, answer=None))

    async def main():
        fb = await FakeBridge(bridge_path).start()
        task = await attending(hub, fb)
        await fb.start_line(sid(1))
        assert await until(lambda: board.starts())
        await hub.on_message(board, {"type": "start_result", "id": sid(1), "outcome": "speaking"})
        result = await fb.result()
        before = hub.starts.reply_to(board)
        await hub.on_message(board, {"type": "session", "state": "open", "id": "c1", "quiet_offers": True, "start": sid(1)})
        after = hub.starts.reply_to(board)
        await stop(fb, task)
        return result, before, after

    result, before, after = asyncio.run(main())
    assert result == {"type": "result", "id": sid(1), "outcome": "speaking"}
    assert before is None and after == {"id": sid(1), "text": START_TEXT}
    assert_start_private(capsys.readouterr().err)


def test_a_line_the_hub_cannot_read_drops_the_attending_connection(monkeypatch, tmp_path, capsys, bridge_path):
    H, hub, clock = start_hub(monkeypatch, tmp_path, bridge_path)
    waits = []

    async def sleep(delay):
        waits.append(delay)
        await asyncio.Event().wait()

    hub.starts.sleep = sleep

    async def main():
        fb = await FakeBridge(bridge_path).start()
        task = await attending(hub, fb)
        await fb.send_attending(b"Canary start 4b9e, not JSON\n")
        assert await until(lambda: waits)
        await stop(fb, task)
        return fb

    fb = asyncio.run(main())
    assert waits == [60.0] and fb.attend_ends == 1 and fb.results.empty()
    err = capsys.readouterr().err
    assert [l for l in err.splitlines() if l.startswith("Frank starts")] == [
        "Frank starts: attending the bridge", "Frank starts: attending connection lost (protocol error)"]
    assert_start_private(err)


def test_the_longest_request_with_re_fits_the_bridges_line_limit(monkeypatch, tmp_path, capsys, bridge_path):
    """600 characters of words and 600 of re.text, all outside the BMP: the line goes as compact
    UTF-8 (hub/rsp-frank-bridge.md) and stays within the bridge's 8 KiB, so the stand-in bridge,
    which refuses a longer line as the bridge does, takes it. Escaped, it would be 14.6 KiB."""
    H, hub = bridge_hub(monkeypatch, tmp_path, bridge_path)
    words, reply_to = "\U0001f600" * 600, {"id": sid(1), "text": "\U0001f601" * 600}

    async def main():
        fb = await FakeBridge(bridge_path, [ACCEPTED, {"type": "answer", "id": ID, "text": BRIDGE_ANSWER}]).start()
        got = await hub.bridge.request(uuid.uuid4().hex, "ask", words, 30, H.FrankTrace("r1", "ask"), reply_to)
        await fb.stop()
        return fb, got

    fb, got = asyncio.run(main())
    assert got == {"kind": "answer", "text": BRIDGE_ANSWER}
    assert fb.requests[0]["text"] == words and fb.requests[0]["re"] == reply_to
    assert fb.sizes[0] <= H.BRIDGE_LINE_MAX
    assert_private(capsys.readouterr().err)


def test_every_line_to_the_bridge_is_compact_utf8(monkeypatch, tmp_path):
    """request, status, attend and result all go through FrankBridge.send. A string without a
    UTF-8 form (a lone surrogate in the words) goes escaped, as before, for the bridge to refuse."""
    H = load_hub(monkeypatch, tmp_path)

    class Writer:
        def __init__(self):
            self.data = b""

        def write(self, data):
            self.data += data

        async def drain(self):
            pass

    def line(msg):
        w = Writer()
        asyncio.run(H.FrankBridge.send(w, msg))
        return w.data

    assert line({"type": "attend"}) == b'{"type":"attend"}\n'
    assert line({"type": "result", "id": sid(1), "outcome": "too_soon", "retry_at": "2026-12-05T07:00:00-08:00"}) == (
        b'{"type":"result","id":"%s","outcome":"too_soon","retry_at":"2026-12-05T07:00:00-08:00"}\n' % sid(1).encode())
    assert line({"text": "caf\u00e9 \U0001f600"}) == '{"text":"caf\u00e9 \U0001f600"}\n'.encode()
    assert line({"text": "a\ud800b"}) == b'{"text":"a\\ud800b"}\n'


def test_a_start_with_no_time_left_for_the_board_is_failed_without_asking(monkeypatch, tmp_path, capsys, bridge_path):
    """After a stall the board's time (expires_in) could be over before it is asked: the start is
    failed at once and the board gets nothing, never an expires_in of zero or less."""
    H, hub, clock = start_hub(monkeypatch, tmp_path, bridge_path)
    monkeypatch.setattr(H, "START_BOARD_EARLY", 3.0)               # as if the loop had stalled for 3 s
    board = join(hub, StartBoard(hub))

    async def main():
        fb = await FakeBridge(bridge_path).start()
        task = await attending(hub, fb)
        await fb.start_line(sid(1), ttl_s=3)
        result = await fb.result()
        await stop(fb, task)
        return result

    assert asyncio.run(main()) == {"type": "result", "id": sid(1), "outcome": "failed"}
    assert board.sent == [] and hub.starts.pending is None and hub.starts.counted == []
    err = capsys.readouterr().err
    assert start_lines(err) == ["Frank start 01010101: 9 words; the board did not say it (no time left to ask it)"]
    assert_start_private(err)


# ---- Home Assistant keep-alive MCP & voice control (RESPEAKER-61) -------------------------
def mcp_standin_server(handler_fn):
    import http.server
    import socketserver

    state = {"conns": 0, "requests": []}

    class Handler(http.server.BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def log_message(self, *args):
            pass

        def setup(self):
            state["conns"] += 1
            super().setup()

        def do_POST(self):
            length = int(self.headers.get("Content-Length", "0"))
            msg = json.loads(self.rfile.read(length))
            state["requests"].append((msg.get("method"), self.headers.get("Mcp-Session-Id"), msg.get("params")))
            status, headers, body, drop = handler_fn(msg, self.headers, len(state["requests"]))
            if drop:
                self.close_connection = True
                return
            self.send_response(status)
            for k, v in headers.items():
                self.send_header(k, v)
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

    class Server(socketserver.ThreadingMixIn, http.server.HTTPServer):
        daemon_threads = True
        allow_reuse_address = True

    srv = Server(("127.0.0.1", 0), Handler)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    return srv, state


def test_home_assistant_keepalive_reuses_socket_and_session(monkeypatch, tmp_path):
    H = load_hub(monkeypatch, tmp_path)
    seen = []

    def handle(msg, headers, seq):
        m = msg.get("method")
        if m == "initialize":
            out = json.dumps({"jsonrpc": "2.0", "id": msg["id"], "result": {"protocolVersion": "2025-03-26"}}).encode()
            return 200, {"Content-Type": "application/json", "Mcp-Session-Id": "sess-1"}, out, False
        if m == "notifications/initialized":
            return 202, {"Content-Type": "application/json"}, b"", False
        seen.append(headers.get("Mcp-Session-Id"))
        res = {"structuredContent": {"success": True, "data": {"state": "on", "seq": seq}}}
        if len(seen) == 2:
            raw = ("data: " + json.dumps({"jsonrpc": "2.0", "id": msg["id"], "result": res}) + "\n\n").encode()
            return 200, {"Content-Type": "text/event-stream"}, raw, False
        return 200, {"Content-Type": "application/json"}, json.dumps({"jsonrpc": "2.0", "id": msg["id"], "result": res}).encode(), False

    srv, state = mcp_standin_server(handle)
    try:
        url_file = tmp_path / "ha-url"
        url_file.write_text(f"http://127.0.0.1:{srv.server_port}/private_test\n")
        ha = H.HomeAssistant(url_file)
        try:
            assert ha.call("ha_get_state", {"entity_id": "light.study"})["state"] == "on"
            assert ha.call("ha_get_state", {"entity_id": "light.study"})["seq"] == 4
            assert ha.call("ha_get_state", {"entity_id": "light.study"})["seq"] == 5
        finally:
            ha.close()
    finally:
        srv.shutdown()
        srv.server_close()

    assert state["conns"] == 1
    assert seen == ["sess-1", "sess-1", "sess-1"]
    assert [m for m, _, _ in state["requests"]] == ["initialize", "notifications/initialized", "tools/call", "tools/call", "tools/call"]


@pytest.mark.parametrize("failure", ["eof", "http404"])
def test_home_assistant_reconnects_on_drop_or_expired_session(monkeypatch, tmp_path, failure):
    H = load_hub(monkeypatch, tmp_path)
    sessions = []
    failed_once = [False]

    def handle(msg, headers, seq):
        m = msg.get("method")
        if m == "initialize":
            sid_val = "sess-%d" % (len(sessions) + 1)
            sessions.append(sid_val)
            out = json.dumps({"jsonrpc": "2.0", "id": msg["id"], "result": {}}).encode()
            return 200, {"Content-Type": "application/json", "Mcp-Session-Id": sid_val}, out, False
        if m == "notifications/initialized":
            return 202, {"Content-Type": "application/json"}, b"", False
        if not failed_once[0]:
            failed_once[0] = True
            if failure == "eof":
                return 200, {}, b"", True
            return 404, {"Content-Type": "application/json"}, b"expired", False
        out = json.dumps({"jsonrpc": "2.0", "id": msg["id"], "result": {"structuredContent": {"data": {"ok": True}}}}).encode()
        return 200, {"Content-Type": "application/json"}, out, False

    srv, state = mcp_standin_server(handle)
    try:
        url_file = tmp_path / "ha-url"
        url_file.write_text(f"http://127.0.0.1:{srv.server_port}/private_test\n")
        ha = H.HomeAssistant(url_file)
        try:
            assert ha.call("ha_get_state", {"entity_id": "light.study"}) == {"ok": True}
        finally:
            ha.close()
    finally:
        srv.shutdown()
        srv.server_close()

    assert sessions == ["sess-1", "sess-2"]
    assert state["conns"] == 2


def test_home_assistant_caps_oversized_body_and_serializes_threads(monkeypatch, tmp_path):
    import concurrent.futures
    H = load_hub(monkeypatch, tmp_path)
    monkeypatch.setattr(H, "HA_MAX_BYTES", 256)

    def handle(msg, headers, seq):
        m = msg.get("method")
        if m == "initialize":
            out = json.dumps({"jsonrpc": "2.0", "id": msg["id"], "result": {}}).encode()
            return 200, {"Content-Type": "application/json", "Mcp-Session-Id": "s1"}, out, False
        if m == "notifications/initialized":
            return 202, {"Content-Type": "application/json"}, b"", False
        name = msg["params"]["name"]
        if name == "huge":
            out = json.dumps({"jsonrpc": "2.0", "id": msg["id"], "result": {"structuredContent": {"data": {"x": "a" * 300}}}}).encode()
            return 200, {"Content-Type": "application/json"}, out, False
        time.sleep(0.02)
        out = json.dumps({"jsonrpc": "2.0", "id": msg["id"], "result": {"structuredContent": {"data": {"ok": name}}}}).encode()
        return 200, {"Content-Type": "application/json"}, out, False

    srv, state = mcp_standin_server(handle)
    try:
        url_file = tmp_path / "ha-url"
        url_file.write_text(f"http://127.0.0.1:{srv.server_port}/private_test\n")
        ha = H.HomeAssistant(url_file)
        try:
            with concurrent.futures.ThreadPoolExecutor(max_workers=4) as pool:
                futs = [pool.submit(ha.call, "item-%d" % i, {}) for i in range(4)]
                assert sorted(f.result()["ok"] for f in futs) == ["item-0", "item-1", "item-2", "item-3"]
            with pytest.raises(RuntimeError, match="too large"):
                ha.call("huge", {})
        finally:
            ha.close()
    finally:
        srv.shutdown()
        srv.server_close()


def test_home_assistant_stateless_close_idle_drop_open_retry_and_double_fail(monkeypatch, tmp_path):
    import http.client
    import http.server
    import socketserver
    H = load_hub(monkeypatch, tmp_path)

    # 1) Stateless server sending Connection: close on every reply (no Mcp-Session-Id) -> initialize once
    def handle_close(msg, headers, seq):
        m = msg.get("method")
        if m == "initialize":
            out = json.dumps({"jsonrpc": "2.0", "id": msg["id"], "result": {"protocolVersion": "2025-03-26"}}).encode()
            return 200, {"Content-Type": "application/json", "Connection": "close"}, out, False
        if m == "notifications/initialized":
            return 202, {"Content-Type": "application/json", "Connection": "close"}, b"", False
        out = json.dumps({"jsonrpc": "2.0", "id": msg["id"], "result": {"structuredContent": {"data": {"seq": seq}}}}).encode()
        return 200, {"Content-Type": "application/json", "Connection": "close"}, out, False

    srv1, st1 = mcp_standin_server(handle_close)
    try:
        u1 = tmp_path / "ha-url-1"
        u1.write_text(f"http://127.0.0.1:{srv1.server_port}/mcp\n")
        ha1 = H.HomeAssistant(u1)
        try:
            assert [ha1.call("ha_get_state", {})["seq"] for _ in range(3)] == [3, 4, 5]
            assert ha1.session is None and ha1._opened is True
        finally:
            ha1.close()
    finally:
        srv1.shutdown()
        srv1.server_close()
    assert [m for m, _, _ in st1["requests"]] == ["initialize", "notifications/initialized", "tools/call", "tools/call", "tools/call"]

    # 2) Stateless HTTP/1.1 keep-alive server that silently drops socket while idle & once during open(), plus double-failure raise
    reqs = []
    mode = {"drop_after_id": None, "fail_init_left": 0, "fail_all": False}

    class IdleDropHandler(http.server.BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def log_message(self, *args):
            pass

        def do_POST(self):
            msg = json.loads(self.rfile.read(int(self.headers.get("Content-Length", "0"))))
            m = msg.get("method")
            reqs.append(m)
            if mode["fail_all"] or (m == "initialize" and mode["fail_init_left"] > 0):
                if m == "initialize" and mode["fail_init_left"] > 0:
                    mode["fail_init_left"] -= 1
                self.close_connection = True
                return
            if m == "initialize":
                body = json.dumps({"jsonrpc": "2.0", "id": msg["id"], "result": {}}).encode()
                code = 200
            elif m == "notifications/initialized":
                body, code = b"", 202
            else:
                body = json.dumps({"jsonrpc": "2.0", "id": msg["id"], "result": {"structuredContent": {"data": {"n": len(reqs)}}}}).encode()
                code = 200
            self.send_response(code)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            if mode["drop_after_id"] == len(reqs):
                # Silently close socket after sending response without advertising Connection: close
                self.close_connection = True
            self.end_headers()
            if body:
                self.wfile.write(body)

    class Server(socketserver.ThreadingMixIn, http.server.HTTPServer):
        daemon_threads = True
        allow_reuse_address = True

    srv2 = Server(("127.0.0.1", 0), IdleDropHandler)
    threading.Thread(target=srv2.serve_forever, daemon=True).start()
    try:
        u2 = tmp_path / "ha-url-2"
        u2.write_text(f"http://127.0.0.1:{srv2.server_port}/mcp\n")
        ha2 = H.HomeAssistant(u2)
        try:
            mode["fail_init_left"] = 1  # dead socket during initial open() retries cleanly
            assert ha2.call("t1", {})["n"] == 4
            assert reqs.count("initialize") == 2
            # Warm call reuses same socket (initialize count unchanged), then server silently drops after response 5
            mode["drop_after_id"] = 6
            assert ha2.call("t2", {})["n"] == 5
            assert ha2.call("t3", {})["n"] == 6
            assert reqs.count("initialize") == 2
            time.sleep(0.05)  # allow FIN on idle socket -> hits dead socket -> retries open() + t4
            assert ha2.call("t4", {})["n"] == 9
            assert reqs.count("initialize") == 3
            assert ha2.call("t5", {})["n"] == 10  # warm again after recovery
            assert reqs.count("initialize") == 3
            # Dead socket encountered inside open() itself (when _opened=False) also retries cleanly
            mode["drop_after_id"] = 11
            assert ha2.call("t5b", {})["n"] == 11
            ha2._opened = False
            time.sleep(0.05)
            assert ha2.call("t5c", {})["n"] == 14
            # Double failure must raise
            mode["fail_all"] = True
            with pytest.raises((OSError, http.client.HTTPException, RuntimeError)):
                ha2.call("t6", {})
        finally:
            ha2.close()
    finally:
        srv2.shutdown()
        srv2.server_close()


BAD_HOME = [
    ("HUB_HOME", "yes"), ("HUB_HOME_AREA", "a\nb"), ("HUB_HOME_ACT_DOMAINS", "lock"),
    ("HUB_HOME_ACT_DOMAINS", "hassio"), ("HUB_HOME_ACT_DOMAINS", "bad.domain"),
    ("HUB_HOME_READ_DOMAINS", "automation"), ("HUB_HOME_SWITCHES", "light.foo"),
    ("HUB_HOME_SCRIPTS", "light.bar"), ("HUB_HOME_EXCLUDE", "bad glob"),
    ("HUB_HOME_TIMEOUT_S", "0"), ("HUB_HOME_TIMEOUT_S", "nan"), ("HUB_HOME_TIMEOUT_S", "soon"),
]


def test_home_settings_fail_closed_and_are_documented(monkeypatch, tmp_path):
    H = load_hub(monkeypatch, tmp_path)
    assert H.configured_home() == (None, None)
    assert H.Hub(ha=None, agents=[], tips=lambda f: []).home_on() is False
    assert H.configured_home({"HUB_HOME": "0", "HUB_HOME_TIMEOUT_S": "soon"}) == (None, None)
    settings = (HUB.parent / "rsp-hub.env").read_text().splitlines()
    decided = {
        "HUB_HOME": "0", "HUB_HOME_AREA": "", "HUB_HOME_ACT_DOMAINS": ",".join(H.HOME_ACT_DOMAINS),
        "HUB_HOME_READ_DOMAINS": ",".join(H.HOME_READ_DOMAINS), "HUB_HOME_SWITCHES": "",
        "HUB_HOME_SCRIPTS": "", "HUB_HOME_EXCLUDE": "", "HUB_HOME_TIMEOUT_S": "10",
    }
    for name, value in decided.items():
        i = settings.index("%s=%s" % (name, value))
        assert settings[i - 1].startswith("# "), name
    assert {l.split("=")[0] for l in settings if l.startswith("HUB_HOME")} == set(decided)
    policy, unread = H.configured_home({**decided, "HUB_HOME": "1", "HUB_HOME_SCRIPTS": "goodnight"})
    assert unread is None and policy.scripts == frozenset({"script.goodnight"}) and policy.timeout_s == 10.0


@pytest.mark.parametrize("name,value", BAD_HOME)
def test_bad_home_setting_fails_closed(monkeypatch, tmp_path, name, value):
    H = load_hub(monkeypatch, tmp_path)
    assert H.configured_home({"HUB_HOME": "1", name: value}) == (None, name)


@pytest.mark.parametrize("env,expect,warn", [
    ({}, "off", []),
    ({"HUB_HOME": "1"}, "on", []),
    ({"HUB_HOME": "1", "HUB_HOME_TIMEOUT_S": "soon"}, "off", ["Home: HUB_HOME_TIMEOUT_S cannot be read; home off"]),
])
def test_serve_logs_home_state_and_rejects_malformed_setting(monkeypatch, tmp_path, capsys, env, expect, warn):
    pytest.importorskip("websockets")
    H = load_hub(monkeypatch, tmp_path, HUB_LISTEN="127.0.0.1:0", **env)
    monkeypatch.setattr(H, "HomeAssistant", lambda url_file: object())

    async def gather_once(hub):
        return False

    monkeypatch.setattr(H.Hub, "keep_gathering", gather_once)
    asyncio.run(asyncio.wait_for(H.serve(), 10))
    err = capsys.readouterr().err.splitlines()
    start, = [l for l in err if l.startswith("rsp-hub: listening on")]
    assert ("; home %s;" % expect) in start
    assert [l for l in err if l.startswith("Home:")] == warn


class HomeFakeHA:
    """Stand-in ha-mcp answering floor/area, exposure, search, state, service, and todo calls."""

    def __init__(self, delay=0.0):
        self.delay = delay
        self.calls = []
        self.floors = [
            {"floor_id": "main", "name": "Main", "areas": [
                {"area_id": "suite_2", "name": "Guest Suite", "aliases": ["guest room"], "floor_id": "main"},
            ]},
        ]
        self.unassigned_areas = [
            {"area_id": "sunroom", "name": "Sunroom", "aliases": [], "floor_id": None},
        ]
        self.orphaned_areas = []
        self.exposed = {
            "light.ceiling_a": {"conversation": True},
            "light.ceiling_b": {"conversation": True},
            "light.plant_grow_light": {"conversation": True},
            "light.night_accent": {"conversation": True},
            "light.desk_lamp": {"conversation": True},
            "light.floor_lamp": {"conversation": True},
            "light.suite_group": {"conversation": True},
            "light.sunroom_spot": {"conversation": True},
            "light.unexposed_closet": {"conversation": False},
            "climate.window_ac": {"conversation": True},
            "todo.shopping_list": {"conversation": True},
        }
        self.expose_new = False
        self.entities = [
            {"entity_id": "light.ceiling_a", "friendly_name": "Ceiling A", "state": "on", "area": "Guest Suite", "aliases": []},
            {"entity_id": "light.ceiling_b", "friendly_name": "Ceiling B", "state": "on", "area": "Guest Suite", "aliases": []},
            {"entity_id": "light.plant_grow_light", "friendly_name": "Plant Grow Light", "state": "on", "area": "Guest Suite", "aliases": ["grow light"]},
            {"entity_id": "light.night_accent", "friendly_name": "Night Accent", "state": "on", "area": "Guest Suite", "aliases": []},
            {"entity_id": "light.desk_lamp", "friendly_name": "Desk Lamp", "state": "off", "area": "Guest Suite", "aliases": []},
            {"entity_id": "light.floor_lamp", "friendly_name": "Floor Lamp", "state": "off", "area": "Guest Suite", "aliases": []},
            {"entity_id": "light.suite_group", "friendly_name": "Suite Lamps", "state": "off", "area": "Guest Suite", "aliases": [], "is_group": True},
            {"entity_id": "light.sunroom_spot", "friendly_name": "Sunroom Spot", "state": "on", "area": "Sunroom", "aliases": []},
            {"entity_id": "light.unexposed_closet", "friendly_name": "Closet Light", "state": "off", "area": "Guest Suite", "aliases": []},
            {"entity_id": "climate.window_ac", "friendly_name": "Window AC", "state": "cool", "area": None, "aliases": ["thermostat"]},
            {"entity_id": "lock.patio_bolt", "friendly_name": "Patio Bolt", "state": "locked", "area": None, "aliases": ["patio lock"]},
            {"entity_id": "switch.coffee_pot", "friendly_name": "Coffee Pot", "state": "off", "area": "Sunroom", "aliases": []},
            {"entity_id": "switch.router", "friendly_name": "Core Router", "state": "on", "area": "Sunroom", "aliases": []},
            {"entity_id": "script.bedtime_scene", "friendly_name": "Bedtime Scene", "state": "off", "area": None, "aliases": []},
            {"entity_id": "script.dangerous_reset", "friendly_name": "Dangerous Reset", "state": "off", "area": None, "aliases": []},
            {"entity_id": "todo.shopping_list", "friendly_name": "Shopping List", "state": "1", "area": None, "aliases": ["groceries"]},
        ]
        self.states = {
            "lock.patio_bolt": {"state": "locked", "attributes": {}},
            "climate.window_ac": {"state": "cool", "attributes": {"current_temperature": 73, "temperature": 68}},
            "light.ceiling_a": {"state": "on", "attributes": {"brightness": 128}},
        }
        self.todo_items = [{"summary": "milk", "status": "needs_action"}, {"summary": "bread", "status": "completed"}]

    def call(self, name, args):
        if self.delay:
            time.sleep(self.delay)
        self.calls.append((name, args))
        if name == "ha_list_floors_areas":
            af = args.get("area_fields")
            if isinstance(af, str):
                af = [af]
            proj = (lambda a: {k: a[k] for k in af if k in a}) if af is not None else dict
            return {
                "success": True,
                "floors": [{**fl, "areas": [proj(a) for a in fl.get("areas", [])]} for fl in self.floors],
                "unassigned_areas": [proj(a) for a in self.unassigned_areas],
                "orphaned_areas": [proj(a) for a in self.orphaned_areas],
            }
        if name == "ha_get_entity":
            return {"exposed_entities": self.exposed, "expose_new_entities": self.expose_new}
        if name == "ha_search":
            dom = args.get("domain_filter")
            rf = args.get("result_fields")
            if isinstance(rf, str):
                rf = [rf]
            rows = []
            for e in self.entities:
                if not e["entity_id"].startswith(dom + "."):
                    continue
                if rf is not None:
                    row = {}
                    for k in rf:
                        if k == "is_group":
                            row[k] = bool(e.get("is_group", False))
                        elif k in e:
                            row[k] = e[k]
                    rows.append(row)
                else:
                    rows.append(dict(e))
            return {"entities": rows}
        if name == "ha_get_state":
            return self.states.get(args["entity_id"], {"state": "unknown", "attributes": {}})
        if name == "ha_call_service":
            return {"success": True}
        if name == "ha_get_todo":
            return {"items": list(self.todo_items)}
        if name == "ha_set_todo_item":
            return {"success": True}
        raise AssertionError(name)


def test_home_area_slug_sweep_excludes_grow_light_and_exclude_glob(monkeypatch, tmp_path):
    H = load_hub(monkeypatch, tmp_path)
    policy, unread = H.configured_home({
        "HUB_HOME": "1", "HUB_HOME_AREA": "suite_2", "HUB_HOME_EXCLUDE": "*night_accent*",
    })
    assert unread is None
    ha = HomeFakeHA()
    ctrl = H.HomeControl(policy)
    ctrl.refresh(ha)
    ha.calls.clear()

    res, verdict, count = ctrl.execute(ha, {"mode": "act", "domain": "light", "action": "turn_off"})
    assert verdict == "ok" and count == 4 and "Turned off 4 lights" in res["text"]
    _, svc_args = ha.calls[-1]
    eids = svc_args["entity_id"].split(",")
    assert set(eids) == {"light.ceiling_a", "light.ceiling_b", "light.desk_lamp", "light.floor_lamp"}
    assert "light.suite_group" not in eids
    assert "light.plant_grow_light" not in eids
    assert "light.night_accent" not in eids
    assert "light.unexposed_closet" not in eids
    assert svc_args["wait"] is False

    ha.calls.clear()
    res, verdict, count = ctrl.execute(ha, {
        "mode": "act", "domain": "light", "action": "turn_on", "target": "grow light",
        "value": {"brightness_pct": 60, "color_temp_kelvin": 2700},
    })
    assert verdict == "ok" and count == 1
    _, svc_args = ha.calls[-1]
    assert svc_args["entity_id"] == "light.plant_grow_light" and svc_args["wait"] is True
    assert svc_args["data"] == {"brightness_pct": 60, "color_temp_kelvin": 2700}
    assert "color_temp" not in svc_args["data"]


def test_home_unaread_climate_clarifications_exposure_and_allowlists(monkeypatch, tmp_path):
    H = load_hub(monkeypatch, tmp_path)
    ha = HomeFakeHA()
    policy, _ = H.configured_home({
        "HUB_HOME": "1", "HUB_HOME_AREA": "suite_2",
        "HUB_HOME_SWITCHES": "switch.coffee_pot", "HUB_HOME_SCRIPTS": "bedtime_scene",
    })
    ctrl = H.HomeControl(policy)
    ctrl.refresh(ha)
    ha.calls.clear()

    res, verdict, _ = ctrl.execute(ha, {
        "mode": "act", "domain": "climate", "action": "set_temperature", "target": "window ac", "value": 68,
    })
    assert verdict == "ok" and ha.calls[-1][1]["entity_id"] == "climate.window_ac"
    assert ha.calls[-1][1]["data"] == {"temperature": 68.0} and ha.calls[-1][1]["wait"] is True

    ha.calls.clear()
    res, verdict, _ = ctrl.execute(ha, {"mode": "act", "domain": "light", "action": "turn_off", "target": "lamp"})
    assert verdict == "clarify_target" and res["text"] == "Which one: Desk Lamp or Floor Lamp?"
    assert ha.calls == []

    res, verdict, _ = ctrl.execute(ha, {"mode": "act", "domain": "light", "action": "turn_on", "target": "closet light"})
    assert verdict == "not_found" and "error" in res and ha.calls == []

    res, verdict, _ = ctrl.execute(ha, {"mode": "act", "domain": "switch", "action": "turn_on", "target": "coffee pot"})
    assert verdict == "ok" and ha.calls[-1][1]["entity_id"] == "switch.coffee_pot"
    ha.calls.clear()
    res, verdict, _ = ctrl.execute(ha, {"mode": "act", "domain": "switch", "action": "turn_on", "target": "switch.router"})
    assert verdict == "disallowed" and ha.calls == []
    res, verdict, _ = ctrl.execute(ha, {"mode": "act", "domain": "script", "action": "turn_on", "target": "dangerous_reset"})
    assert verdict == "not_found" and ha.calls == []
    res, verdict, _ = ctrl.execute(ha, {"mode": "act", "domain": "script", "action": "turn_on", "target": "bedtime_scene"})
    assert verdict == "ok" and ha.calls[-1][1]["entity_id"] == "script.bedtime_scene"

    # Unset default room across multiple areas asks Which room? without calling HA
    no_area = H.HomeControl(H.configured_home({"HUB_HOME": "1"})[0])
    no_area.refresh(ha)
    ha.calls.clear()
    res, verdict, _ = no_area.execute(ha, {"mode": "act", "domain": "light", "action": "turn_off"})
    assert verdict == "clarify_area" and res == {"text": "Which room?"} and ha.calls == []


def test_home_todo_lock_read_only_and_hard_denials(monkeypatch, tmp_path):
    H = load_hub(monkeypatch, tmp_path)
    ha = HomeFakeHA()
    # Even a programmatic HomePolicy listing denied domains must be blocked in Python before ha.call()
    policy = H.HomePolicy(act_domains=set(H.HOME_ACT_DOMAINS) | {"lock", "automation", "hassio"})
    ctrl = H.HomeControl(policy)
    ctrl.refresh(ha)
    ha.calls.clear()

    res, verdict, _ = ctrl.execute(ha, {"mode": "query", "domain": "todo"})
    assert verdict == "ok" and res["text"] == "On Shopping List: milk."
    assert ha.calls == [("ha_get_todo", {"entity_id": "todo.shopping_list"})]

    ha.calls.clear()
    res, verdict, _ = ctrl.execute(ha, {"mode": "act", "domain": "todo", "action": "add_item", "value": "oatmeal"})
    assert verdict == "ok" and ha.calls == [("ha_set_todo_item", {"entity_id": "todo.shopping_list", "summary": "oatmeal"})]

    ha.calls.clear()
    res, verdict, _ = ctrl.execute(ha, {"mode": "act", "domain": "todo", "action": "complete_item", "value": "milk"})
    assert verdict == "ok" and ha.calls == [("ha_set_todo_item", {"entity_id": "todo.shopping_list", "item": "milk", "status": "completed"})]

    ha.calls.clear()
    res, verdict, _ = ctrl.execute(ha, {"mode": "query", "domain": "lock"})
    assert verdict == "ok" and res["text"] == "Patio Bolt is locked."
    assert ha.calls == [("ha_get_state", {"entity_id": "lock.patio_bolt"})]

    ha.calls.clear()
    for bad in (
        {"mode": "act", "domain": "lock", "action": "unlock", "target": "patio bolt"},
        {"mode": "act", "domain": "lock", "action": "lock", "target": "lock.patio_bolt"},
        {"mode": "act", "domain": "", "action": "open", "target": "lock.patio_bolt"},
        {"mode": "act", "domain": "automation", "action": "trigger", "target": "automation.x"},
        {"mode": "act", "domain": "hassio", "action": "host_reboot"},
        {"mode": "act", "domain": "homeassistant", "action": "restart"},
        {"mode": "query", "domain": "hassio"},
    ):
        res, verdict, _ = ctrl.execute(ha, bad)
        assert "error" in res and verdict.startswith("denied_")
    assert ha.calls == []


def test_home_ws_rpc_prefetch_timeout_disabled_and_privacy_log(monkeypatch, tmp_path, capsys):
    websockets = pytest.importorskip("websockets")
    from websockets.asyncio.server import serve
    H = load_hub(monkeypatch, tmp_path)
    ha = HomeFakeHA()
    policy, _ = H.configured_home({"HUB_HOME": "1", "HUB_HOME_AREA": "Guest Suite"})
    hub = H.Hub(ha=ha, agents=[], tips=lambda f: [], home=policy)
    off_hub = H.Hub(ha=ha, agents=[], tips=lambda f: [], home=None)

    async def main():
        await hub.gather()
        assert hub.prefetch_text() == ""
        async with serve(hub.serve_client, "127.0.0.1", 0) as s1, serve(off_hub.serve_client, "127.0.0.1", 0) as s2:
            async with websockets.connect("ws://127.0.0.1:%d" % s1.sockets[0].getsockname()[1]) as ws:
                await ws.send(json.dumps({"type": "hello", "token": "sesame", "client": "board"}))
                pre = json.loads(await asyncio.wait_for(ws.recv(), 5))
                assert pre["type"] == "prefetch" and pre["home"] is True and pre["text"] == ""
                rid1 = uuid.uuid4().hex
                await ws.send(json.dumps({
                    "type": "home", "id": rid1, "mode": "act", "domain": "todo",
                    "action": "add_item", "target": "groceries", "value": "canary-secret-item",
                }))
                rep1 = json.loads(await asyncio.wait_for(ws.recv(), 5))
                assert rep1 == {"type": "home_reply", "id": rid1, "text": "Added canary-secret-item to Shopping List."}

                hub.home_ctrl.policy.timeout_s = 0.05
                ha.delay = 0.3
                rid2 = uuid.uuid4().hex
                await ws.send(json.dumps({
                    "type": "home", "id": rid2, "mode": "query", "domain": "lock", "target": "patio bolt",
                }))
                rep2 = json.loads(await asyncio.wait_for(ws.recv(), 5))
                assert rep2 == {"type": "home_reply", "id": rid2, "error": H.HOME_TIMEOUT}

            async with websockets.connect("ws://127.0.0.1:%d" % s2.sockets[0].getsockname()[1]) as ws2:
                await ws2.send(json.dumps({"type": "hello", "token": "sesame", "client": "board"}))
                pre2 = json.loads(await asyncio.wait_for(ws2.recv(), 5))
                assert pre2["home"] is False
                rid3 = uuid.uuid4().hex
                await ws2.send(json.dumps({"type": "home", "id": rid3, "mode": "query", "domain": "light"}))
                rep3 = json.loads(await asyncio.wait_for(ws2.recv(), 5))
                assert rep3 == {"type": "home_reply", "id": rid3, "error": H.HOME_DISABLED}

    asyncio.run(main())
    err = capsys.readouterr().err
    home_logs = [l for l in err.splitlines() if l.startswith("Home ")]
    assert len(home_logs) == 3
    for secret in ("canary-secret-item", "Guest Suite", "Shopping List", "Patio Bolt", "groceries"):
        assert secret not in err


def test_home_string_values_for_climate_fan_humidifier_and_media_player(monkeypatch, tmp_path):
    H = load_hub(monkeypatch, tmp_path)
    sc = H.HomeControl._service_call
    assert sc("climate", "set", "70") == ("set_temperature", {"temperature": 70.0})
    assert sc("climate", "set", "70°F") == ("set_temperature", {"temperature": 70.0})
    assert sc("climate", "set", "21C") == ("set_temperature", {"temperature": 21.0})
    assert sc("climate", "set", "68 degrees") == ("set_temperature", {"temperature": 68.0})
    assert sc("climate", "set", "cool") == ("set_hvac_mode", {"hvac_mode": "cool"})
    assert sc("fan", "set", "50%") == ("set_percentage", {"percentage": 50})
    assert sc("humidifier", "set", "45 percent") == ("set_humidity", {"humidity": 45})
    assert sc("media_player", "volume_set", "50%") == ("volume_set", {"volume_level": 0.5})
    assert sc("media_player", "volume_set", "1%") == ("volume_set", {"volume_level": 0.01})
    assert sc("media_player", "volume_set", "0.4") == ("volume_set", {"volume_level": 0.4})
    assert sc("media_player", "volume_set", "0") == ("volume_set", {"volume_level": 0.0})
    assert sc("media_player", "mute", None) == ("volume_mute", {"is_volume_muted": True})
    assert sc("media_player", "unmute", None) == ("volume_mute", {"is_volume_muted": False})
    assert sc("media_player", "volume_mute", "false") == ("volume_mute", {"is_volume_muted": False})
    assert sc("media_player", "volume_mute", "") == ("volume_mute", {"is_volume_muted": True})
    for dom, act, val in (("climate", "set", True), ("fan", "set", "nan"), ("media_player", "volume_mute", "maybe")):
        with pytest.raises(ValueError):
            sc(dom, act, val)


def test_home_scene_script_empty_target_unallowlisted_query_and_roomless_climate(monkeypatch, tmp_path):
    H = load_hub(monkeypatch, tmp_path)
    ha = HomeFakeHA()
    ha.entities = [e for e in ha.entities if e["entity_id"] != "climate.window_ac"] + [
        {"entity_id": "climate.main_hvac", "friendly_name": "Main HVAC", "state": "cool", "area": None, "aliases": []},
        {"entity_id": "scene.relax", "friendly_name": "Relax", "state": "scening", "area": None, "aliases": []},
        {"entity_id": "scene.reading", "friendly_name": "Reading", "state": "scening", "area": None, "aliases": []},
    ]
    ha.exposed["climate.main_hvac"] = {"conversation": True}
    ha.exposed["scene.relax"] = {"conversation": True}
    ha.exposed["scene.reading"] = {"conversation": True}

    policy, _ = H.configured_home({
        "HUB_HOME": "1", "HUB_HOME_AREA": "suite_2",
        "HUB_HOME_SWITCHES": "switch.coffee_pot", "HUB_HOME_SCRIPTS": "bedtime_scene",
    })
    ctrl = H.HomeControl(policy)
    ctrl.refresh(ha)
    assert {e.entity_id for e in ctrl.catalog.entities if e.domain == "switch"} == {"switch.coffee_pot"}
    assert {e.entity_id for e in ctrl.catalog.entities if e.domain == "script"} == {"script.bedtime_scene"}

    # Un-allowlisted switch/script blocked in query mode too
    ha.calls.clear()
    res, verdict, _ = ctrl.execute(ha, {"mode": "query", "domain": "switch", "target": "switch.router"})
    assert verdict == "disallowed" and ha.calls == []
    res, verdict, _ = ctrl.execute(ha, {"mode": "query", "domain": "script", "target": "script.dangerous_reset"})
    assert verdict == "disallowed" and ha.calls == []
    res, verdict, _ = ctrl.execute(ha, {"mode": "query", "domain": "switch", "target": "core router"})
    assert verdict == "not_found" and ha.calls == []

    # Never sweep scenes or scripts when target is empty
    res, verdict, _ = ctrl.execute(ha, {"mode": "act", "domain": "scene", "action": "turn_on", "target": ""})
    assert verdict == "clarify_target" and res["text"] == "Which one: Relax or Reading?" and ha.calls == []
    res, verdict, _ = ctrl.execute(ha, {"mode": "act", "domain": "script", "action": "turn_on", "target": ""})
    assert verdict == "clarify_target" and res["text"] == "Which script?" and ha.calls == []

    # Single un-area'd climate fallback when HUB_HOME_AREA is set
    res, verdict, _ = ctrl.execute(ha, {"mode": "act", "domain": "climate", "action": "set", "target": "", "value": "70°F"})
    assert verdict == "ok" and ha.calls[-1][1]["entity_id"] == "climate.main_hvac"
    assert ha.calls[-1][1]["data"] == {"temperature": 70.0}
    ha.calls.clear()
    res, verdict, _ = ctrl.execute(ha, {
        "mode": "act", "domain": "climate", "action": "set", "target": "thermostat", "value": "cool",
    })
    assert verdict == "ok" and ha.calls[-1][1]["entity_id"] == "climate.main_hvac"
    assert ha.calls[-1][1]["data"] == {"hvac_mode": "cool"}


def test_home_live_schema_floors_unassigned_orphaned_and_group_sweep(monkeypatch, tmp_path):
    H = load_hub(monkeypatch, tmp_path)
    ha = HomeFakeHA()
    ha.orphaned_areas = [{"area_id": "loft", "name": "Loft", "aliases": ["upper loft"], "floor_id": "missing"}]
    ha.entities.extend([
        {"entity_id": "light.sunroom_group", "friendly_name": "Sunroom All", "state": "on", "area": "Sunroom", "aliases": [], "is_group": True},
        {"entity_id": "light.loft_sconce", "friendly_name": "Loft Sconce", "state": "on", "area": "Loft", "aliases": []},
    ])
    ha.exposed["light.sunroom_group"] = {"conversation": True}
    ha.exposed["light.loft_sconce"] = {"conversation": True}

    policy, _ = H.configured_home({"HUB_HOME": "1", "HUB_HOME_AREA": "suite_2"})
    ctrl = H.HomeControl(policy)
    ctrl.refresh(ha)

    search_calls = [args for name, args in ha.calls if name == "ha_search"]
    assert search_calls and all("is_group" in c["result_fields"] for c in search_calls)
    assert "guest room" in ctrl.catalog.areas
    assert "sunroom" in ctrl.catalog.areas
    assert "upper loft" in ctrl.catalog.areas
    by_id = {e.entity_id: e for e in ctrl.catalog.entities}
    assert by_id["light.suite_group"].is_group is True
    assert by_id["light.ceiling_a"].is_group is False
    assert by_id["light.sunroom_group"].is_group is True
    assert by_id["light.sunroom_spot"].is_group is False

    # Floor-assigned room sweep skips is_group=True light group and actuates only member lights
    ha.calls.clear()
    res, verdict, count = ctrl.execute(ha, {"mode": "act", "domain": "light", "action": "turn_off", "area": "Guest Suite"})
    assert verdict == "ok" and count == 5
    eids = set(ha.calls[-1][1]["entity_id"].split(","))
    assert "light.suite_group" not in eids
    assert {"light.ceiling_a", "light.ceiling_b", "light.night_accent", "light.desk_lamp", "light.floor_lamp"} == eids

    # Unassigned area and orphaned area are resolved and group is skipped in unassigned area sweep
    ha.calls.clear()
    res, verdict, count = ctrl.execute(ha, {"mode": "act", "domain": "light", "action": "turn_off", "area": "Sunroom"})
    assert verdict == "ok" and count == 1 and ha.calls[-1][1]["entity_id"] == "light.sunroom_spot"

    ha.calls.clear()
    res, verdict, count = ctrl.execute(ha, {"mode": "act", "domain": "light", "action": "turn_off", "area": "upper loft"})
    assert verdict == "ok" and count == 1 and ha.calls[-1][1]["entity_id"] == "light.loft_sconce"



# ---- Home Assistant integration bridge (RESPEAKER-65) -----------------------------------
def test_ha_bridge_settings_fail_closed_and_serve_log(monkeypatch, tmp_path, capsys):
    pytest.importorskip("websockets")
    H = load_hub(monkeypatch, tmp_path, HUB_LISTEN="127.0.0.1:0")
    env_text = (HUB.parent / "rsp-hub.env").read_text().splitlines()
    documented = {l.split("=", 1)[0] for l in env_text if l.startswith("HUB_HA_") and "=" in l}
    assert documented == {"HUB_HA_URL_FILE", "HUB_HA_CLIENT_TOKEN_FILE", "HUB_HA_ROOM_SENSORS",
                          "HUB_HA_START_QUIET", "HUB_HA_MEDIA_ORIGIN"}

    assert H.configured_ha_bridge(environ={}) == (None, None)
    empty_tok = tmp_path / "empty-ha-token"
    empty_tok.write_text(" \n")
    assert H.configured_ha_bridge(environ={"HUB_HA_CLIENT_TOKEN_FILE": str(tmp_path / "missing")}) == (None, "HUB_HA_CLIENT_TOKEN_FILE")
    assert H.configured_ha_bridge(environ={"HUB_HA_CLIENT_TOKEN_FILE": str(empty_tok)}) == (None, "HUB_HA_CLIENT_TOKEN_FILE")

    ha_tok = tmp_path / "ha-token"
    ha_tok.write_text("ha-secret\n")
    for k, bad in (
        ("HUB_HA_ROOM_SENSORS", "2"),
        ("HUB_HA_START_QUIET", "22:00-22:00"),
        ("HUB_HA_START_QUIET", "25:00-07:00"),
        ("HUB_HA_MEDIA_ORIGIN", "ftp://127.0.0.1:8123"),
        ("HUB_HA_MEDIA_ORIGIN", "http://user:pw@127.0.0.1:8123"),
        ("HUB_HA_MEDIA_ORIGIN", "http://127.0.0.1:8123/path"),
    ):
        assert H.configured_ha_bridge(environ={"HUB_HA_CLIENT_TOKEN_FILE": str(ha_tok), k: bad}) == (None, k)

    cfg, err_name = H.configured_ha_bridge(environ={
        "HUB_HA_CLIENT_TOKEN_FILE": str(ha_tok),
        "HUB_HA_ROOM_SENSORS": "1",
        "HUB_HA_START_QUIET": "13:00-15:00",
        "HUB_HA_MEDIA_ORIGIN": "https://127.0.0.1:8123/",
    })
    assert err_name is None and cfg.token == "ha-secret" and cfg.room_sensors is True
    assert cfg.quiet == (13 * 60, 15 * 60) and cfg.media_origin == ("https", "127.0.0.1", 8123)
    cfg_no_q, _ = H.configured_ha_bridge(environ={"HUB_HA_CLIENT_TOKEN_FILE": str(ha_tok), "HUB_HA_START_QUIET": ""})
    assert cfg_no_q.quiet is None

    for extra, state, warn in (
        ({}, "off", []),
        ({"HUB_HA_CLIENT_TOKEN_FILE": str(ha_tok)}, "on", []),
        ({"HUB_HA_CLIENT_TOKEN_FILE": str(tmp_path / "missing")}, "off",
         ["HA bridge: HUB_HA_CLIENT_TOKEN_FILE cannot be read; HA bridge off"]),
    ):
        H2 = load_hub(monkeypatch, tmp_path, HUB_LISTEN="127.0.0.1:0", **extra)
        monkeypatch.setattr(H2, "HomeAssistant", lambda url_file: object())
        monkeypatch.setattr(H2.Hub, "keep_gathering", lambda hub: asyncio.sleep(0))
        asyncio.run(asyncio.wait_for(H2.serve(), 10))
        lines = capsys.readouterr().err.splitlines()
        start, = [l for l in lines if l.startswith("rsp-hub: listening on")]
        assert ("; ha_bridge %s;" % state) in start
        assert [l for l in lines if l.startswith("HA bridge:")] == warn


def test_ha_bridge_token_separation_snapshot_and_state_deltas(monkeypatch, tmp_path):
    websockets = pytest.importorskip("websockets")
    from websockets.asyncio.server import serve
    H = load_hub(monkeypatch, tmp_path)
    ha_tok = tmp_path / "ha-token"
    ha_tok.write_text("ha-secret\n")
    cfg, err = H.configured_ha_bridge(environ={"HUB_HA_CLIENT_TOKEN_FILE": str(ha_tok)})
    assert err is None
    hub = H.Hub(ha=None, agents=[], tips=lambda f: [], ha_bridge=cfg)
    off_hub = H.Hub(ha=None, agents=[], tips=lambda f: [], ha_bridge=None)

    async def main():
        try:
            async with serve(hub.serve_client, "127.0.0.1", 0) as s1, serve(off_hub.serve_client, "127.0.0.1", 0) as s2:
                u1 = "ws://127.0.0.1:%d" % s1.sockets[0].getsockname()[1]
                u2 = "ws://127.0.0.1:%d" % s2.sockets[0].getsockname()[1]
                for url, hello in (
                    (u1, {"type": "hello", "token": "sesame", "client": "ha-rsp-voice"}),
                    (u1, {"type": "hello", "token": "ha-secret", "client": "board"}),
                    (u2, {"type": "hello", "token": "ha-secret", "client": "ha-rsp-voice"}),
                ):
                    async with websockets.connect(url) as bad:
                        await bad.send(json.dumps(hello))
                        with pytest.raises(websockets.exceptions.ConnectionClosed) as exc:
                            await asyncio.wait_for(bad.recv(), 5)
                        assert exc.value.rcvd is not None and exc.value.rcvd.code == 1008

                async with websockets.connect(u1) as ha_ws:
                    await ha_ws.send(json.dumps({"type": "hello", "token": "ha-secret", "client": "ha-rsp-voice"}))
                    snap = json.loads(await asyncio.wait_for(ha_ws.recv(), 5))
                    assert snap == {
                        "type": "snapshot", "board_online": False, "state": "offline",
                        "models": [], "default_model": None, "mute": False, "chime": True,
                        "gain": 0.6, "room_sensors": False, "speech": False, "az": None,
                    }
                    async with websockets.connect(u1) as brd:
                        await brd.send(json.dumps({
                            "type": "hello", "token": "sesame", "client": "board", "home_play": True, "starts": True,
                            "models": ["m1", "m2"], "default_model": "m1", "mute": False, "chime": False, "gain": 0.9,
                        }))
                        assert json.loads(await asyncio.wait_for(brd.recv(), 5))["type"] == "prefetch"
                        assert json.loads(await asyncio.wait_for(ha_ws.recv(), 5)) == {
                            "type": "state", "board_online": True, "state": "idle",
                            "models": ["m1", "m2"], "default_model": "m1", "mute": False, "chime": False, "gain": 0.65,
                        }
                        await hub.broadcast({"type": "nudge", "text": "only board"})
                        assert json.loads(await asyncio.wait_for(brd.recv(), 5))["type"] == "nudge"
                        await brd.send(json.dumps({"type": "board_state", "state": "listening", "mute": True}))
                        assert json.loads(await asyncio.wait_for(ha_ws.recv(), 5)) == {
                            "type": "state", "board_online": True, "state": "listening", "mute": True,
                        }
                    assert json.loads(await asyncio.wait_for(ha_ws.recv(), 5)) == {
                        "type": "state", "board_online": False, "state": "offline",
                    }
                    async with websockets.connect(u1) as brd2:
                        await brd2.send(json.dumps({"type": "hello", "token": "sesame", "client": "board", "home_play": True}))
                        await asyncio.wait_for(brd2.recv(), 5)
                        assert json.loads(await asyncio.wait_for(ha_ws.recv(), 5)) == {
                            "type": "state", "board_online": True, "state": "idle",
                        }
        finally:
            await hub.close()
            await off_hub.close()

    asyncio.run(main())


def _wav_bytes(samples=3200, rate=16000):
    import io
    import wave
    buf = io.BytesIO()
    with wave.open(buf, "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(rate)
        w.writeframes(b"\x01\x02" * samples)
    return buf.getvalue()


def test_ha_bridge_media_ssrf_allowlist_and_streaming(monkeypatch, tmp_path):
    import http.server
    import socketserver
    websockets = pytest.importorskip("websockets")
    from websockets.asyncio.server import serve
    H = load_hub(monkeypatch, tmp_path)
    ha_tok = tmp_path / "ha-token"
    ha_tok.write_text("ha-secret\n")
    ha_url = tmp_path / "ha-url"
    ha_url.write_text("http://127.0.0.1:9583/mcp\n")

    cfg_url, err = H.configured_ha_bridge(ha_url_file=ha_url, environ={"HUB_HA_CLIENT_TOKEN_FILE": str(ha_tok)})
    assert err is None
    hub_url = H.Hub(ha=H.HomeAssistant(ha_url), agents=[], tips=lambda f: [], ha_bridge=cfg_url)
    assert hub_url.is_allowed_media_url("http://127.0.0.1:8123/api/tts_proxy/t.wav") is True
    assert hub_url.is_allowed_media_url("http://127.0.0.1:9583/media/x.wav") is True
    for bad in (
        "http://192.0.2.50:8123/a.wav", "http://example.com:8123/a.wav",
        "https://127.0.0.1:8123/a.wav", "http://127.0.0.1:8124/a.wav",
        "file:///etc/passwd", "http://user:pw@127.0.0.1:8123/a.wav", "not-a-url",
    ):
        assert hub_url.is_allowed_media_url(bad) is False

    routes = {"/ok.wav": (200, _wav_bytes(samples=2000, rate=22050)), "/empty.wav": (200, b""), "/missing.wav": (404, b"no")}

    class Handler(http.server.BaseHTTPRequestHandler):
        def log_message(self, *args):
            pass

        def do_GET(self):
            if self.path == "/redir.wav":
                self.send_response(302)
                self.send_header("Location", "http://127.0.0.1:8123/ok.wav")
                self.end_headers()
                return
            code, body = routes.get(self.path, (404, b""))
            self.send_response(code)
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

    class Server(socketserver.ThreadingMixIn, http.server.HTTPServer):
        daemon_threads = True
        allow_reuse_address = True

    srv = Server(("127.0.0.1", 0), Handler)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    try:
        base = "http://127.0.0.1:%d" % srv.server_port
        cfg, _ = H.configured_ha_bridge(environ={"HUB_HA_CLIENT_TOKEN_FILE": str(ha_tok), "HUB_HA_MEDIA_ORIGIN": base})
        ff_cmd = None if shutil.which("ffmpeg") else (sys.executable, "-c", "import sys; sys.stdout.buffer.write(sys.stdin.buffer.read()[44:])")
        hub = H.Hub(ha=None, agents=[], tips=lambda f: [], ha_bridge=cfg, ffmpeg_cmd=ff_cmd)
        async def main():
            try:
                async with serve(hub.serve_client, "127.0.0.1", 0) as s:
                    u = "ws://127.0.0.1:%d" % s.sockets[0].getsockname()[1]
                    async with websockets.connect(u) as ha_ws:
                        await ha_ws.send(json.dumps({"type": "hello", "token": "ha-secret", "client": "ha-rsp-voice"}))
                        assert json.loads(await asyncio.wait_for(ha_ws.recv(), 5))["type"] == "snapshot"
                        async with websockets.connect(u) as s_only:
                            await s_only.send(json.dumps({"type": "hello", "token": "sesame", "client": "b", "starts": True}))
                            await asyncio.wait_for(s_only.recv(), 5)
                            assert json.loads(await asyncio.wait_for(ha_ws.recv(), 5))["board_online"] is True
                            await ha_ws.send(json.dumps({"type": "ha_play", "id": "p0", "url": base + "/ok.wav"}))
                            assert json.loads(await asyncio.wait_for(ha_ws.recv(), 5))["outcome"] == "no_speaker"
                        assert json.loads(await asyncio.wait_for(ha_ws.recv(), 5))["board_online"] is False

                        async with websockets.connect(u) as brd:
                            await brd.send(json.dumps({"type": "hello", "token": "sesame", "client": "board", "home_play": True}))
                            assert json.loads(await asyncio.wait_for(brd.recv(), 5))["type"] == "prefetch"
                            assert json.loads(await asyncio.wait_for(ha_ws.recv(), 5))["board_online"] is True

                            for pid, url in (("bad1", "http://192.0.2.50:8123/a.wav"), ("bad2", base + "/redir.wav"),
                                             ("bad3", base + "/missing.wav"), ("bad4", base + "/empty.wav")):
                                await ha_ws.send(json.dumps({"type": "ha_play", "id": pid, "url": url}))
                                msg = json.loads(await asyncio.wait_for(ha_ws.recv(), 5))
                                assert msg["type"] == "play_state" and msg["id"] == pid and msg["outcome"] == "failed"

                            await ha_ws.send(json.dumps({"type": "ha_play", "id": "p1", "url": base + "/ok.wav", "announce": True, "chime": False}))
                            assert json.loads(await asyncio.wait_for(brd.recv(), 5)) == {"type": "play_start", "id": "p1", "chime": False, "announce": True}
                            chunks = []
                            while True:
                                fm = json.loads(await asyncio.wait_for(brd.recv(), 5))
                                if fm["type"] == "play_chunk":
                                    raw = base64.b64decode(fm["pcm_b64"])
                                    assert len(raw) % 2 == 0 and len(raw) > 0
                                    chunks.append(raw)
                                else:
                                    assert fm == {"type": "play_end", "id": "p1"}
                                    break
                            assert sum(map(len, chunks)) > 0
                            await brd.send(json.dumps({"type": "play_result", "id": "p1", "outcome": "playing"}))
                            got = [json.loads(await asyncio.wait_for(ha_ws.recv(), 5)) for _ in range(2)]
                            assert {"type": "state", "state": "playing"} in got
                            assert {"type": "play_state", "id": "p1", "outcome": "playing"} in got
                            await ha_ws.send(json.dumps({"type": "ha_play", "id": "p2", "url": base + "/ok.wav"}))
                            assert json.loads(await asyncio.wait_for(ha_ws.recv(), 5))["outcome"] == "busy"
                            await ha_ws.send(json.dumps({"type": "ha_stop", "id": "st1"}))
                            assert json.loads(await asyncio.wait_for(brd.recv(), 5)) == {"type": "play_stop", "id": "p1"}
                            await brd.send(json.dumps({"type": "play_result", "id": "p1", "outcome": "stopped"}))
                            done = [json.loads(await asyncio.wait_for(ha_ws.recv(), 5)) for _ in range(2)]
                            assert {"type": "state", "state": "idle"} in done
                            assert {"type": "play_state", "id": "p1", "outcome": "stopped"} in done

                            await ha_ws.send(json.dumps({"type": "ha_play", "id": "p3", "url": base + "/ok.wav"}))
                            assert json.loads(await asyncio.wait_for(brd.recv(), 5))["type"] == "play_start"
                            while json.loads(await asyncio.wait_for(brd.recv(), 5))["type"] == "play_chunk":
                                pass
                            await brd.send(json.dumps({"type": "play_result", "id": "p3", "outcome": "played"}))
                            assert json.loads(await asyncio.wait_for(ha_ws.recv(), 5)) == {"type": "play_state", "id": "p3", "outcome": "played"}
            finally:
                await hub.close()

        asyncio.run(main())
    finally:
        srv.shutdown()
        srv.server_close()


def test_ha_bridge_start_quiet_isolation_set_clamp_and_room_sensors(monkeypatch, tmp_path):
    websockets = pytest.importorskip("websockets")
    from websockets.asyncio.server import serve
    H = load_hub(monkeypatch, tmp_path)
    ha_tok = tmp_path / "ha-token"
    ha_tok.write_text("ha-secret\n")
    sock = tmp_path / "bridge.sock"
    clock = [datetime.datetime(2026, 12, 4, 23, 15).astimezone()]

    cfg_off, _ = H.configured_ha_bridge(environ={"HUB_HA_CLIENT_TOKEN_FILE": str(ha_tok), "HUB_HA_START_QUIET": "22:00-07:00"})
    hub_q = H.Hub(ha=None, agents=[], tips=lambda f: [], bridge=H.FrankBridge(str(sock)),
                  starts=H.StartLimits(per_day=1), ha_bridge=cfg_off, now_fn=lambda: clock[0])

    async def main_q():
        try:
            async with serve(hub_q.serve_client, "127.0.0.1", 0) as s:
                u = "ws://127.0.0.1:%d" % s.sockets[0].getsockname()[1]
                async with websockets.connect(u) as ha_ws, websockets.connect(u) as brd:
                    await ha_ws.send(json.dumps({"type": "hello", "token": "ha-secret", "client": "ha-rsp-voice"}))
                    assert json.loads(await asyncio.wait_for(ha_ws.recv(), 5))["room_sensors"] is False
                    await brd.send(json.dumps({"type": "hello", "token": "sesame", "client": "board", "home_play": True, "starts": True}))
                    await asyncio.wait_for(brd.recv(), 5)
                    assert json.loads(await asyncio.wait_for(ha_ws.recv(), 5))["board_online"] is True

                    # Quiet hours block at 23:15 and 06:30 without touching board
                    for hh, mm in ((23, 15), (6, 30)):
                        clock[0] = datetime.datetime(2026, 12, 5, hh, mm).astimezone()
                        await ha_ws.send(json.dumps({"type": "ha_start", "id": "q%d" % hh, "text": "Hello"}))
                        assert json.loads(await asyncio.wait_for(ha_ws.recv(), 5))["outcome"] == "not_now"

                    # Daytime 14:00 succeeds and is isolated from Frank's re/counters
                    clock[0] = datetime.datetime(2026, 12, 5, 14, 0).astimezone()
                    await ha_ws.send(json.dumps({"type": "ha_start", "id": "hs1", "text": "Dinner ready", "prompt": "Short", "listen": False, "expires_in": 20}))
                    b_start = json.loads(await asyncio.wait_for(brd.recv(), 5))
                    assert b_start == {"type": "start", "id": "hs1", "from": "home", "text": "Dinner ready",
                                       "prompt": "Short", "listen": False, "expires_in": 20}
                    await brd.send(json.dumps({"type": "start_result", "id": "hs1", "outcome": "speaking"}))
                    assert json.loads(await asyncio.wait_for(ha_ws.recv(), 5)) == {"type": "start_state", "id": "hs1", "outcome": "speaking"}
                    await brd.send(json.dumps({"type": "session", "state": "open", "start": "hs1"}))
                    assert hub_q.starts.counted == [] and hub_q.starts.spoken == {}

                    # ha_set clamps 0.9 -> 0.65 and rejects invalid gain; room_activity dropped when ROOM_SENSORS=0
                    await ha_ws.send(json.dumps({"type": "ha_set", "id": "badg", "gain": True}))
                    assert json.loads(await asyncio.wait_for(ha_ws.recv(), 5)) == {"type": "set_ack", "id": "badg", "ok": False, "error": "Invalid gain."}
                    await ha_ws.send(json.dumps({"type": "ha_set", "id": "g1", "gain": 0.9, "mute": True}))
                    assert json.loads(await asyncio.wait_for(brd.recv(), 5)) == {"type": "board_set", "id": "g1", "mute": True, "gain": 0.65}
                    await brd.send(json.dumps({"type": "board_set_ack", "id": "g1", "ok": True}))
                    got = [json.loads(await asyncio.wait_for(ha_ws.recv(), 5)) for _ in range(2)]
                    assert {"type": "set_ack", "id": "g1", "ok": True} in got
                    assert {"type": "state", "board_online": True, "mute": True, "gain": 0.65} in got

                    await brd.send(json.dumps({"type": "room_activity", "speech": True, "az": 120, "text": "secret"}))
                    await ha_ws.send(json.dumps({"type": "ha_set", "id": "g2", "chime": False}))
                    assert json.loads(await asyncio.wait_for(brd.recv(), 5)) == {"type": "board_set", "id": "g2", "chime": False}
                    await brd.send(json.dumps({"type": "board_set_ack", "id": "g2", "ok": True}))
                    assert [json.loads(await asyncio.wait_for(ha_ws.recv(), 5)) for _ in range(2)]  # no speech/az arrived
                    assert hub_q.board_status["speech"] is False and hub_q.board_status["az"] is None
        finally:
            await hub_q.close()

    asyncio.run(main_q())


def test_ha_bridge_room_sensors_enabled_and_rsp_voice_client_wire(monkeypatch, tmp_path):
    websockets = pytest.importorskip("websockets")
    from websockets.asyncio.server import serve
    client_path = Path(__file__).resolve().parents[1] / "ha" / "custom_components" / "rsp_voice" / "client.py"
    spec = importlib.util.spec_from_file_location("rsp_voice_client_test", str(client_path))
    cmod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(cmod)

    H = load_hub(monkeypatch, tmp_path)
    ha_tok = tmp_path / "ha-token"
    ha_tok.write_text("ha-secret\n")
    cfg, err = H.configured_ha_bridge(environ={"HUB_HA_CLIENT_TOKEN_FILE": str(ha_tok), "HUB_HA_ROOM_SENSORS": "1"})
    assert err is None
    hub = H.Hub(ha=None, agents=[], tips=lambda f: [], ha_bridge=cfg,
                now_fn=lambda: datetime.datetime(2026, 12, 5, 14, 0).astimezone())

    class WsAdapter:
        def __init__(self, ws):
            self._ws = ws

        async def send_json(self, payload):
            await self._ws.send(json.dumps(payload))

        async def recv_json(self):
            try:
                return json.loads(await self._ws.recv())
            except websockets.exceptions.ConnectionClosed as e:
                if e.rcvd is not None and e.rcvd.code == 1008:
                    raise cmod.RspVoiceAuthError("bad token") from e
                raise cmod.RspVoiceConnectionError(str(e)) from e

        async def close(self):
            await self._ws.close()

    async def ws_connect(url):
        return WsAdapter(await websockets.connect(url))

    async def main():
        try:
            async with serve(hub.serve_client, "127.0.0.1", 0) as s:
                u = "ws://127.0.0.1:%d" % s.sockets[0].getsockname()[1]
                client = cmod.RspVoiceClient(u, "ha-secret", ws_connect=ws_connect, command_timeout=5.0, start_timeout=5.0)
                await client.async_connect()
                try:
                    assert client.hub_connected is True and client.board_online is False and client.room_sensors is True
                    async with websockets.connect(u) as brd:
                        await brd.send(json.dumps({"type": "hello", "token": "sesame", "client": "board",
                                                   "home_play": True, "starts": True, "models": ["m1"]}))
                        await asyncio.wait_for(brd.recv(), 5)
                        for _ in range(40):
                            if client.entity_available:
                                break
                            await asyncio.sleep(0.02)
                        assert client.entity_available and client.models == ["m1"]

                        await brd.send(json.dumps({"type": "room_activity", "speech": True, "az": 270, "text": "private"}))
                        for _ in range(40):
                            if client.speech is True and client.az == 270:
                                break
                            await asyncio.sleep(0.02)
                        assert client.speech is True and client.az == 270

                        async def board_echo():
                            m1 = json.loads(await asyncio.wait_for(brd.recv(), 5))
                            assert m1["type"] == "board_set" and m1["gain"] == 0.65 and m1["chime"] is False
                            await brd.send(json.dumps({"type": "board_set_ack", "id": m1["id"], "ok": True}))
                            m2 = json.loads(await asyncio.wait_for(brd.recv(), 5))
                            assert m2["type"] == "start" and m2["from"] == "home" and m2["text"] == "Check stove"
                            await brd.send(json.dumps({"type": "start_result", "id": m2["id"], "outcome": "speaking"}))

                        bt = asyncio.create_task(board_echo())
                        assert (await client.async_set(gain=0.9, chime=False))["ok"] is True
                        assert client.gain == 0.65 and client.chime is False
                        assert (await client.async_start("Check stove", listen=True))["outcome"] == "speaking"
                        await bt
                finally:
                    await client.async_stop_client()
        finally:
            await hub.close()

    asyncio.run(main())


def test_ha_bridge_corrupt_large_media_no_queue_deadlock(monkeypatch, tmp_path):
    import contextlib
    import http.server
    import socketserver
    websockets = pytest.importorskip("websockets")
    from websockets.asyncio.server import serve
    H = load_hub(monkeypatch, tmp_path)
    ha_tok = tmp_path / "ha-token"
    ha_tok.write_text("ha-secret\n")
    corrupt_body = (b"NOT_AUDIO" * ((24 * 32768) // 9 + 1))[:24 * 32768]

    class Handler(http.server.BaseHTTPRequestHandler):
        def log_message(self, *args):
            pass

        def do_GET(self):
            self.send_response(200)
            self.send_header("Content-Length", str(len(corrupt_body)))
            self.end_headers()
            with contextlib.suppress(BrokenPipeError, ConnectionResetError, OSError):
                self.wfile.write(corrupt_body)

    class Server(socketserver.ThreadingMixIn, http.server.HTTPServer):
        daemon_threads = True
        allow_reuse_address = True

    srv = Server(("127.0.0.1", 0), Handler)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    try:
        base = "http://127.0.0.1:%d" % srv.server_port
        cfg, err = H.configured_ha_bridge(environ={"HUB_HA_CLIENT_TOKEN_FILE": str(ha_tok), "HUB_HA_MEDIA_ORIGIN": base})
        assert err is None
        cmds = [(sys.executable, "-c", "import sys; sys.stdin.buffer.read(64); sys.exit(1)")]
        if shutil.which("ffmpeg"):
            cmds.append(None)

        async def run_one(ff_cmd):
            hub = H.Hub(ha=None, agents=[], tips=lambda f: [], ha_bridge=cfg, ffmpeg_cmd=ff_cmd)
            try:
                async with serve(hub.serve_client, "127.0.0.1", 0) as s:
                    u = "ws://127.0.0.1:%d" % s.sockets[0].getsockname()[1]
                    async with websockets.connect(u) as ha_ws, websockets.connect(u) as brd:
                        await ha_ws.send(json.dumps({"type": "hello", "token": "ha-secret", "client": "ha-rsp-voice"}))
                        assert json.loads(await asyncio.wait_for(ha_ws.recv(), 3))["type"] == "snapshot"
                        await brd.send(json.dumps({"type": "hello", "token": "sesame", "client": "board", "home_play": True}))
                        await asyncio.wait_for(brd.recv(), 3)
                        assert json.loads(await asyncio.wait_for(ha_ws.recv(), 3))["board_online"] is True

                        t0 = time.monotonic()
                        await ha_ws.send(json.dumps({"type": "ha_play", "id": "corrupt1", "url": base + "/corrupt.bin"}))
                        msg = json.loads(await asyncio.wait_for(ha_ws.recv(), 3.0))
                        assert time.monotonic() - t0 < 3.0
                        assert msg["type"] == "play_state" and msg["id"] == "corrupt1" and msg["outcome"] == "failed"
            finally:
                await hub.close()

        for cmd in cmds:
            asyncio.run(run_one(cmd))
    finally:
        srv.shutdown()
        srv.server_close()


def test_home_climate_and_room_domains_across_rooms_and_unaread(monkeypatch, tmp_path):
    H = load_hub(monkeypatch, tmp_path)
    ha = HomeFakeHA()
    ha.floors = [{"floor_id": "main", "name": "Main", "areas": [
        {"area_id": "study", "name": "Study", "aliases": [], "floor_id": "main"},
        {"area_id": "north_hall", "name": "North Hall", "aliases": [], "floor_id": "main"},
        {"area_id": "east_parlor", "name": "East Parlor", "aliases": [], "floor_id": "main"},
    ]}]
    ha.unassigned_areas = []
    ha.entities = [
        {"entity_id": "light.study_lamp", "friendly_name": "Study Lamp", "state": "off", "area": "Study", "aliases": []},
        {"entity_id": "climate.crest_north", "friendly_name": "Crest Thermostat", "state": "heat", "area": "North Hall", "aliases": []},
        {"entity_id": "climate.crest_east", "friendly_name": "Crest Thermostat", "state": "cool", "area": "East Parlor", "aliases": []},
        {"entity_id": "climate.breeze", "friendly_name": "Breeze Unit", "state": "heat_cool", "area": None, "aliases": []},
        {"entity_id": "fan.hall_fan", "friendly_name": "Hall Fan", "state": "off", "area": None, "aliases": []},
        {"entity_id": "humidifier.east_mist", "friendly_name": "Mist Unit", "state": "on", "area": "East Parlor", "aliases": []},
        {"entity_id": "person.alex", "friendly_name": "Alex", "state": "home", "area": None, "aliases": []},
        {"entity_id": "person.sam", "friendly_name": "Sam", "state": "not_home", "area": None, "aliases": []},
        {"entity_id": "weather.forecast_home", "friendly_name": "Forecast", "state": "sunny", "area": None, "aliases": []},
        {"entity_id": "weather.forecast_dup", "friendly_name": "Forecast", "state": "sunny", "area": None, "aliases": []},
    ]
    ha.exposed = {e["entity_id"]: {"conversation": True} for e in ha.entities}
    ha.states = {
        "climate.crest_north": {"state": "heat", "attributes": {"current_temperature": 68, "temperature": 70}},
        "climate.crest_east": {"state": "cool", "attributes": {"current_temperature": 74, "temperature": 72}},
        "climate.breeze": {"state": "heat_cool", "attributes": {"current_temperature": 71, "temperature": 71}},
        "humidifier.east_mist": {"state": "on", "attributes": {}},
        "person.alex": {"state": "home", "attributes": {}},
        "person.sam": {"state": "not_home", "attributes": {}},
        "weather.forecast_home": {"state": "sunny", "attributes": {"temperature": 62}},
        "weather.forecast_dup": {"state": "sunny", "attributes": {"temperature": 62}},
    }
    policy, err = H.configured_home({"HUB_HOME": "1", "HUB_HOME_AREA": "Study"})
    assert err is None
    ctrl = H.HomeControl(policy)
    ctrl.refresh(ha)
    ha.calls.clear()

    # Multi-climate across rooms + un-area'd listed with (Room) & temps for empty/generic targets
    for target in ("", "thermostats", "climate devices"):
        res, verdict, count = ctrl.execute(ha, {"mode": "query", "domain": "climate", "target": target})
        assert verdict == "ok" and count == 3
        txt = res["text"]
        assert "Crest Thermostat (North Hall) is heat, currently 68, set to 70" in txt
        assert "Crest Thermostat (East Parlor) is cool, currently 74, set to 72" in txt
        assert "Breeze Unit is heat cool, currently 71, set to 71" in txt

    # Roomless act across multiple climate entities clarifies with (Room) and does 0 service calls
    ha.calls.clear()
    res, verdict, _ = ctrl.execute(ha, {"mode": "act", "domain": "climate", "action": "set_temperature", "value": 70})
    assert verdict == "clarify_target" and "Crest Thermostat (North Hall)" in res["text"]
    assert "Crest Thermostat (East Parlor)" in res["text"] and ha.calls == []

    # Targeted room + generic domain word actuates only that room's thermostat
    res, verdict, _ = ctrl.execute(ha, {"mode": "act", "domain": "climate", "action": "set_temperature",
                                            "target": "north hall thermostat", "value": 69})
    assert verdict == "ok" and ha.calls[-1][1]["entity_id"] == "climate.crest_north"

    # Single climate outside default room: query lists it with (Room), roomless act asks Which room?
    ha_one = HomeFakeHA()
    ha_one.floors, ha_one.unassigned_areas, ha_one.states = ha.floors, [], ha.states
    ha_one.entities = [e for e in ha.entities if e["entity_id"] in ("light.study_lamp", "climate.crest_north")]
    ha_one.exposed = {e["entity_id"]: {"conversation": True} for e in ha_one.entities}
    ctrl1 = H.HomeControl(policy)
    ctrl1.refresh(ha_one)
    ha_one.calls.clear()
    res1, v1, _ = ctrl1.execute(ha_one, {"mode": "query", "domain": "climate"})
    assert v1 == "ok" and "Crest Thermostat (North Hall)" in res1["text"]
    ha_one.calls.clear()
    res_act, v_act, _ = ctrl1.execute(ha_one, {"mode": "act", "domain": "climate", "action": "set_temperature", "value": 70})
    assert v_act == "clarify_area" and res_act == {"text": "Which room?"} and ha_one.calls == []

    # Fan un-area'd, humidifier in another room, person generic nouns, duplicate weather
    res_f, vf, _ = ctrl.execute(ha, {"mode": "query", "domain": "fan"})
    assert vf == "ok" and "Hall Fan" in res_f["text"]
    ha.calls.clear()
    res_fa, vfa, _ = ctrl.execute(ha, {"mode": "act", "domain": "fan", "action": "turn_on"})
    assert vfa == "ok" and ha.calls[-1][1]["entity_id"] == "fan.hall_fan"
    res_h, vh, _ = ctrl.execute(ha, {"mode": "query", "domain": "humidifier"})
    assert vh == "ok" and "Mist Unit (East Parlor)" in res_h["text"]
    for pt in ("everyone", "who is home"):
        res_p, vp, _ = ctrl.execute(ha, {"mode": "query", "domain": "person", "target": pt})
        assert vp == "ok" and "Alex is home" in res_p["text"] and "Sam is not home" in res_p["text"]
    res_w, vw, _ = ctrl.execute(ha, {"mode": "query", "domain": "weather"})
    assert vw == "ok" and res_w["text"] == "Forecast is sunny, 62 degrees."


def test_home_lock_queries_and_unmatched_suggestions(monkeypatch, tmp_path):
    H = load_hub(monkeypatch, tmp_path)
    ha = HomeFakeHA()
    ha.floors = [{"floor_id": "main", "name": "Main", "areas": [
        {"area_id": "study", "name": "Study", "aliases": [], "floor_id": "main"},
        {"area_id": "front_entry", "name": "Front Entry", "aliases": [], "floor_id": "main"},
        {"area_id": "east_parlor", "name": "East Parlor", "aliases": [], "floor_id": "main"},
        {"area_id": "porch", "name": "Porch", "aliases": [], "floor_id": "main"},
    ]}]
    ha.unassigned_areas = []
    ha.entities = [
        {"entity_id": "lock.acme_bolt_x1", "friendly_name": "Acme Bolt X1", "state": "locked", "area": "East Parlor", "aliases": []},
        {"entity_id": "lock.porch_bolt", "friendly_name": "Porch Bolt", "state": "unlocked", "area": None, "aliases": []},
        {"entity_id": "light.garden_light", "friendly_name": "Garden Light", "state": "on", "area": "Study", "aliases": []},
        {"entity_id": "media_player.porch_speaker", "friendly_name": "Porch Speaker", "state": "playing", "area": None, "aliases": []},
    ]
    ha.exposed = {
        "lock.acme_bolt_x1": {"conversation": False},
        "lock.porch_bolt": {"conversation": False},
        "light.garden_light": {"conversation": True},
        "media_player.porch_speaker": {"conversation": True},
    }
    ha.states = {
        "lock.acme_bolt_x1": {"state": "locked", "attributes": {}},
        "lock.porch_bolt": {"state": "unlocked", "attributes": {}},
    }
    policy, err = H.configured_home({"HUB_HOME": "1", "HUB_HOME_AREA": "Study"})
    assert err is None
    ctrl = H.HomeControl(policy)
    ctrl.refresh(ha)

    for q in ({"mode": "query", "domain": "lock"}, {"mode": "query", "domain": "lock", "target": "locks"}):
        res, v, c = ctrl.execute(ha, q)
        assert v == "ok" and c == 2
        assert "Acme Bolt X1 (East Parlor) is locked" in res["text"]
        assert "Porch Bolt is unlocked" in res["text"]

    for target in ("the acme bolt", "east parlor lock"):
        res, v, c = ctrl.execute(ha, {"mode": "query", "domain": "lock", "target": target})
        assert v == "ok" and c == 1 and res["text"] == "Acme Bolt X1 (East Parlor) is locked."

    for q, label in (
        ({"mode": "query", "domain": "lock", "area": "front entry"}, "front entry"),
        ({"mode": "query", "domain": "lock", "target": "front entry lock"}, "front entry lock"),
        ({"mode": "query", "domain": "lock", "area": "front entry", "target": "front entry lock"}, "front entry lock"),
    ):
        res, v, _ = ctrl.execute(ha, q)
        assert v == "ok" and res["text"].startswith("No lock matched %s; in Home Assistant: " % label)
        assert "Acme Bolt X1 (East Parlor) is locked" in res["text"] and "Porch Bolt is unlocked" in res["text"]

    # Interior substring "den" must NOT match "Garden Light", while un-area'd "Porch Speaker" matches area="porch"
    ha.calls.clear()
    res_den, v_den, _ = ctrl.execute(ha, {"mode": "act", "domain": "light", "action": "turn_off", "target": "den light"})
    assert v_den == "not_found" and ha.calls == []
    res_sp, v_sp, _ = ctrl.execute(ha, {"mode": "act", "domain": "media_player", "action": "pause", "area": "porch"})
    assert v_sp == "ok" and ha.calls[-1][1]["entity_id"] == "media_player.porch_speaker"

    ha.calls.clear()
    for bad in (
        {"mode": "act", "domain": "lock", "action": "unlock", "target": "the acme bolt"},
        {"mode": "act", "domain": "lock", "action": "lock", "target": "porch bolt"},
        {"mode": "act", "domain": "", "action": "open", "target": "lock.acme_bolt_x1"},
    ):
        res, v, _ = ctrl.execute(ha, bad)
        assert v == "denied_lock"
    assert ha.calls == []


def test_home_partial_catalog_and_transient_error_resilience(monkeypatch, tmp_path):
    H = load_hub(monkeypatch, tmp_path)
    ha = HomeFakeHA()
    ha.floors = [{"floor_id": "main", "name": "Main", "areas": [
        {"area_id": "study", "name": "Study", "aliases": [], "floor_id": "main"},
        {"area_id": "east_parlor", "name": "East Parlor", "aliases": [], "floor_id": "main"},
    ]}]
    ha.unassigned_areas = []
    ha.entities = [
        {"entity_id": "light.study_lamp", "friendly_name": "Study Lamp", "state": "on", "area": "Study", "aliases": []},
        {"entity_id": "climate.crest_north", "friendly_name": "Crest Thermostat", "state": "heat", "area": "East Parlor", "aliases": []},
    ]
    ha.states = {
        "climate.crest_north": {"state": "heat", "attributes": {"current_temperature": 68, "temperature": 70}},
        "lock.acme_bolt_x1": {"state": "locked", "attributes": {}},
    }
    mode = {"lock_partial": True, "climate_raise": False, "expose_lock": False}
    orig_call = ha.call

    def wrapped_call(name, args):
        if name == "ha_search":
            dom = args.get("domain_filter")
            if dom == "lock" and mode["lock_partial"]:
                ha.calls.append((name, args))
                return {"partial": True, "entities": []}
            if dom == "lock" and mode["expose_lock"]:
                return {"entities": [{"entity_id": "lock.acme_bolt_x1", "friendly_name": "Acme Bolt X1",
                                      "state": "locked", "area": "East Parlor", "aliases": []}]}
            if dom == "climate" and mode["climate_raise"]:
                raise RuntimeError("transient climate search error")
        return orig_call(name, args)

    ha.call = wrapped_call
    ctrl = H.HomeControl(H.configured_home({"HUB_HOME": "1", "HUB_HOME_AREA": "Study"})[0])
    ctrl.refresh(ha)
    assert "lock" in ctrl.catalog.incomplete_domains

    # Subsequent query on incomplete lock domain refreshes on demand and succeeds
    mode["lock_partial"] = False
    mode["expose_lock"] = True
    res, v, _ = ctrl.execute(ha, {"mode": "query", "domain": "lock"})
    assert v == "ok" and "Acme Bolt X1 (East Parlor) is locked" in res["text"]
    assert "lock" not in ctrl.catalog.incomplete_domains

    # Transient per-domain exception preserves prior climate entities and marks climate incomplete
    mode["climate_raise"] = True
    ctrl.refresh(ha)
    assert "climate" in ctrl.catalog.incomplete_domains
    assert any(e.entity_id == "climate.crest_north" for e in ctrl.catalog.entities)
    mode["climate_raise"] = False
    res_c, vc, _ = ctrl.execute(ha, {"mode": "query", "domain": "climate"})
    assert vc == "ok" and "Crest Thermostat (East Parlor)" in res_c["text"]
    assert "climate" not in ctrl.catalog.incomplete_domains

    # Non-partial empty domain older than 5s also triggers on-demand refresh
    ctrl2 = H.HomeControl(H.configured_home({"HUB_HOME": "1", "HUB_HOME_AREA": "Study"})[0])
    mode["expose_lock"] = False
    ctrl2.refresh(ha)
    assert not any(e.domain == "lock" for e in ctrl2.catalog.entities)
    ctrl2.catalog.built_at -= 6.0
    mode["expose_lock"] = True
    res2, v2, _ = ctrl2.execute(ha, {"mode": "query", "domain": "lock"})
    assert v2 == "ok" and "Acme Bolt X1 (East Parlor) is locked" in res2["text"]


def test_home_size_limits_and_two_sided_boundaries(monkeypatch, tmp_path):
    H = load_hub(monkeypatch, tmp_path)
    expected = {
        "HOME_QUERY_LIST_MAX": 5, "HOME_CLARIFY_MAX": 4, "HOME_CLARIFY_MIN": 2,
        "HOME_QUERY_STATE_MAX": 10, "HOME_UNMATCHED_LABEL_MAX": 80,
        "HOME_SEARCH_LIMIT": 200, "HOME_EMPTY_DOMAIN_RECHECK_S": 5.0,
    }
    for name, val in expected.items():
        assert getattr(H, name) == val

    def make_ctrl(entities, areas=None, states=None):
        ha = HomeFakeHA()
        ha.floors = [{"floor_id": "main", "name": "Main", "areas": areas or [
            {"area_id": "study", "name": "Study", "aliases": []},
            {"area_id": "north_hall", "name": "North Hall", "aliases": []},
            {"area_id": "east_parlor", "name": "East Parlor", "aliases": []},
        ]}]
        ha.unassigned_areas = []
        ha.entities = entities
        ha.exposed = {e["entity_id"]: {"conversation": True} for e in entities}
        ha.states = (
            states if states is not None
            else {e["entity_id"]: {"state": e.get("state", "unknown"), "attributes": {}} for e in entities}
        )
        ctrl = H.HomeControl(H.configured_home({"HUB_HOME": "1", "HUB_HOME_AREA": "Study"})[0])
        ctrl.refresh(ha)
        ha.calls.clear()
        return ha, ctrl

    def lock_row(i, area="East Parlor", name_prefix="Bolt"):
        return {"entity_id": "lock.%s_%d" % (name_prefix.lower(), i),
                "friendly_name": "%s %d" % (name_prefix, i), "state": "locked", "area": area, "aliases": []}

    # 1) HOME_QUERY_LIST_MAX (5 vs 6): unmatched query fallback (5 -> ok list, 6 -> not_found)
    ha5, c5 = make_ctrl([lock_row(i) for i in range(5)])
    ha6, c6 = make_ctrl([lock_row(i) for i in range(6)])
    assert c5.execute(ha5, {"mode": "query", "domain": "lock", "target": "ghost lock"})[1] == "ok"
    assert c6.execute(ha6, {"mode": "query", "domain": "lock", "target": "ghost lock"})[1] == "not_found"

    # 2) HOME_QUERY_LIST_MAX (5 vs 6): roomless climate query (1 in Study + N-1 outside -> 5 all, 6 Study only)
    def clim(i, area="East Parlor"):
        return {"entity_id": "climate.c_%d" % i, "friendly_name": "Crest %d" % i,
                "state": "heat", "area": area, "aliases": []}
    ha_c5, cc5 = make_ctrl([clim(0, "Study")] + [clim(i, "East Parlor") for i in range(1, 5)])
    ha_c6, cc6 = make_ctrl([clim(0, "Study")] + [clim(i, "East Parlor") for i in range(1, 6)])
    assert cc5.execute(ha_c5, {"mode": "query", "domain": "climate"})[1:] == ("ok", 5)
    res_c6, v_c6, cnt_c6 = cc6.execute(ha_c6, {"mode": "query", "domain": "climate"})
    assert (v_c6, cnt_c6) == ("ok", 1) and "Crest 0" in res_c6["text"]

    # 3) HOME_QUERY_LIST_MAX (5 vs 6): multi-hit tnorm query with default-room hit
    assert cc5.execute(ha_c5, {"mode": "query", "domain": "climate", "target": "crest"})[1:] == ("ok", 5)
    res_m6, v_m6, cnt_m6 = cc6.execute(ha_c6, {"mode": "query", "domain": "climate", "target": "crest"})
    assert (v_m6, cnt_m6) == ("ok", 1) and "Crest 0" in res_m6["text"]

    # 4) HOME_QUERY_LIST_MAX (5 vs 6): multi-hit query outside default room & empty-area cross-match
    assert c5.execute(ha5, {"mode": "query", "domain": "lock", "target": "bolt"})[1:] == ("ok", 5)
    res_l6, v_l6, _ = c6.execute(ha6, {"mode": "query", "domain": "lock", "target": "bolt"})
    assert v_l6 == "clarify_target" and "Bolt 3" in res_l6["text"] and "Bolt 4" not in res_l6["text"]
    assert c5.execute(ha5, {"mode": "query", "domain": "lock", "area": "bolt"})[1:] == ("ok", 5)
    assert c6.execute(ha6, {"mode": "query", "domain": "lock", "area": "bolt"})[1] == "clarify_target"
    # 5) HOME_CLARIFY_MIN (1 vs 2) & HOME_CLARIFY_MAX (4 vs 5): roomless act when Study has 0 devices
    def light_row(i, area="North Hall"):
        return {"entity_id": "light.n_%d" % i, "friendly_name": "Lamp %d" % i,
                "state": "off", "area": area, "aliases": []}
    for n, expect_v in ((1, "clarify_area"), (2, "clarify_target"), (4, "clarify_target"), (5, "clarify_area")):
        ha_n, cn = make_ctrl([light_row(i) for i in range(n)])
        res_a, va, _ = cn.execute(ha_n, {"mode": "act", "domain": "light", "action": "turn_on"})
        assert va == expect_v
        if n == 4:
            for i in range(4):
                assert "Lamp %d" % i in res_a["text"]

    # 6) _clarify_target truncation on act with tnorm (4 vs 5) + scene/script (1 vs 2)
    ha_4, cl4 = make_ctrl([light_row(i, "Study") for i in range(4)])
    ha_5, cl5 = make_ctrl([light_row(i, "Study") for i in range(5)])
    assert "Lamp 3" in cl4.execute(ha_4, {"mode": "act", "domain": "light", "action": "turn_on", "target": "lamp"})[0]["text"]
    r5 = cl5.execute(ha_5, {"mode": "act", "domain": "light", "action": "turn_on", "target": "lamp"})[0]["text"]
    assert "Lamp 3" in r5 and "Lamp 4" not in r5

    sc1 = {"entity_id": "scene.s1", "friendly_name": "Quiet", "state": "scening", "area": None, "aliases": []}
    sc2 = {"entity_id": "scene.s2", "friendly_name": "Read", "state": "scening", "area": None, "aliases": []}
    _, cs1 = make_ctrl([sc1])
    _, cs2 = make_ctrl([sc1, sc2])
    assert cs1.execute(ha_4, {"mode": "act", "domain": "scene", "action": "turn_on"})[0] == {"text": "Which scene?"}
    assert cs2.execute(ha_4, {"mode": "act", "domain": "scene", "action": "turn_on"})[0] == {"text": "Which one: Quiet or Read?"}

    # 7) HOME_QUERY_STATE_MAX (10 vs 11): explicit area lights & todo items
    ha_10, cl10 = make_ctrl([light_row(i, "North Hall") for i in range(10)])
    assert cl10.execute(ha_10, {"mode": "query", "domain": "light", "area": "North Hall"})[:2] == ({"text": "All 10 are off."}, "ok")
    assert len([c for c in ha_10.calls if c[0] == "ha_get_state"]) == 10
    ha_11, cl11 = make_ctrl([light_row(i, "North Hall") for i in range(11)])
    res_q11, v_q11, cnt_q11 = cl11.execute(ha_11, {"mode": "query", "domain": "light", "area": "North Hall"})
    assert (v_q11, cnt_q11) == ("ok", 11) and res_q11["text"] == "All 10 are off."
    assert len([c for c in ha_11.calls if c[0] == "ha_get_state"]) == 10

    todo_e = {"entity_id": "todo.tasks", "friendly_name": "Tasks", "state": "11", "area": None, "aliases": []}
    ha_td, ctd = make_ctrl([todo_e])
    ha_td.todo_items = [{"summary": "item-%d" % i, "status": "needs_action"} for i in range(10)]
    res_td10, v_td10, _ = ctd.execute(ha_td, {"mode": "query", "domain": "todo"})
    assert v_td10 == "ok" and "item-9" in res_td10["text"]
    ha_td.todo_items = [{"summary": "item-%d" % i, "status": "needs_action"} for i in range(11)]
    res_td, v_td, _ = ctd.execute(ha_td, {"mode": "query", "domain": "todo"})
    assert v_td == "ok" and "item-9" in res_td["text"] and "item-10" not in res_td["text"]

    # 8) HOME_UNMATCHED_LABEL_MAX (80 vs 85 chars)
    lbl80, lbl85 = "x" * 80, "y" * 85
    assert "No lock matched %s; in Home Assistant:" % lbl80 in c5.execute(ha5, {"mode": "query", "domain": "lock", "target": lbl80})[0]["text"]
    txt85 = c5.execute(ha5, {"mode": "query", "domain": "lock", "target": lbl85})[0]["text"]
    assert "No lock matched %s; in Home Assistant:" % ("y" * 80) in txt85 and lbl85 not in txt85

    # 9) HOME_EMPTY_DOMAIN_RECHECK_S (4.9s vs 5.1s)
    now_box = [100.0]
    monkeypatch.setattr(H.time, "monotonic", lambda: now_box[0])
    ha_empty = HomeFakeHA()
    ha_empty.floors = [{"floor_id": "main", "name": "Main", "areas": [{"area_id": "study", "name": "Study", "aliases": []}]}]
    ha_empty.unassigned_areas = []
    ha_empty.entities = [light_row(0, "Study")]
    ha_empty.exposed = {"light.n_0": {"conversation": True}, "lock.bolt_0": {"conversation": True}}
    ce = H.HomeControl(H.configured_home({"HUB_HOME": "1", "HUB_HOME_AREA": "Study"})[0])
    ce.refresh(ha_empty)
    ha_empty.entities.append(lock_row(0, "Study"))
    now_box[0] = 104.9
    assert ce.execute(ha_empty, {"mode": "query", "domain": "lock"})[1] == "not_found"
    now_box[0] = 105.1
    assert ce.execute(ha_empty, {"mode": "query", "domain": "lock"})[1] == "ok"

    # 10) HOME_SEARCH_LIMIT (200 included vs 201 truncated when server enforces ha_search limit)
    class LimitFakeHA(HomeFakeHA):
        def call(self, name, args):
            out = super().call(name, args)
            if name == "ha_search" and args.get("limit") is not None:
                out = {"entities": list(out["entities"][:int(args["limit"])])}
            return out

    ha_201 = LimitFakeHA()
    ha_201.floors = [{"floor_id": "main", "name": "Main", "areas": [{"area_id": "study", "name": "Study", "aliases": []}]}]
    ha_201.unassigned_areas = []
    ha_201.entities = [lock_row(i, "Study") for i in range(201)]
    ha_201.exposed = {e["entity_id"]: {"conversation": True} for e in ha_201.entities}
    ha_201.states = {e["entity_id"]: {"state": "locked", "attributes": {}} for e in ha_201.entities}
    c201 = H.HomeControl(H.configured_home({"HUB_HOME": "1", "HUB_HOME_AREA": "Study"})[0])
    c201.refresh(ha_201)
    search_calls = [c[1] for c in ha_201.calls if c[0] == "ha_search"]
    assert search_calls and all(args["limit"] == 200 for args in search_calls)
    assert c201.execute(ha_201, {"mode": "query", "domain": "lock", "target": "bolt 199"})[1] == "ok"
    assert c201.execute(ha_201, {"mode": "query", "domain": "lock", "target": "bolt 200"})[1] == "not_found"


def test_ha_bridge_connect_disconnect_logs(monkeypatch, tmp_path, capsys):
    websockets = pytest.importorskip("websockets")
    from websockets.asyncio.server import serve
    H = load_hub(monkeypatch, tmp_path)
    ha_tok = tmp_path / "ha-token"
    ha_tok.write_text("ha-secret\n")
    cfg, err = H.configured_ha_bridge(environ={"HUB_HA_CLIENT_TOKEN_FILE": str(ha_tok)})
    assert err is None
    hub = H.Hub(ha=None, agents=[], tips=lambda f: [], ha_bridge=cfg)

    async def main():
        try:
            async with serve(hub.serve_client, "127.0.0.1", 0) as srv:
                url = "ws://127.0.0.1:%d" % srv.sockets[0].getsockname()[1]
                # Rejected wrong token must log neither connected nor disconnected
                async with websockets.connect(url) as bad:
                    await bad.send(json.dumps({"type": "hello", "token": "wrong", "client": "ha-rsp-voice"}))
                    with pytest.raises(websockets.exceptions.ConnectionClosed) as exc:
                        await asyncio.wait_for(bad.recv(), 5)
                    assert exc.value.rcvd is not None and exc.value.rcvd.code == 1008
                # Valid ha-rsp-voice connect and clean disconnect
                async with websockets.connect(url) as ha_ws:
                    await ha_ws.send(json.dumps({"type": "hello", "token": "ha-secret", "client": "ha-rsp-voice"}))
                    snap = json.loads(await asyncio.wait_for(ha_ws.recv(), 5))
                    assert snap["type"] == "snapshot"
                for _ in range(25):
                    if not hub.ha_clients:
                        break
                    await asyncio.sleep(0.02)
        finally:
            await hub.close()

    asyncio.run(main())
    err_out = capsys.readouterr().err
    lines = err_out.splitlines()
    assert lines.count("client ha-rsp-voice connected") == 1
    assert lines.count("client ha-rsp-voice disconnected") == 1
    for secret in ("ha-secret", "sesame", "127.0.0.1", "ws://"):
        assert secret not in err_out
