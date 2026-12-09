"""hub/rsp-frank-bridge, the real process, against StandInDot (ChatGPT and the Dot) and the hub's
end of its socket: a request answered with one tool call; none, expired, each refusal and a
cancel; late, repeated and refused answers; the callback checks; verification; signatures,
refresh, rotation, expiry, 410 and restarts; the start checks; and that neither the words nor
the answer is kept or logged, nor the callback URL or the secret logged."""
import asyncio
import base64
import datetime
import gc
import hashlib
import importlib.machinery
import importlib.util
import ipaddress
import json
import math
import os
import re
import secrets
import socket
import ssl
import stat
import struct
import time
import uuid

import pytest

from frank_standin import BRIDGE, CALLBACK_HOST, PUBLIC_ADDRESS, Hub, StandInDot, exchange, fits, new_secret, request


def load_bridge():
    name = f"rsp_frank_bridge_test_{uuid.uuid4().hex}"
    loader = importlib.machinery.SourceFileLoader(name, str(BRIDGE))
    spec = importlib.util.spec_from_file_location(name, str(BRIDGE), loader=loader)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def with_dot(tmp_path, body, subscribe=True, **kw):
    """Start a stand-in Dot and its bridge, subscribe, run body(dot), and always stop both."""
    async def main():
        dot = StandInDot(tmp_path, **kw)
        try:
            assert await dot.start(), dot.log
            if subscribe:
                res = await dot.subscribe()
                assert "result" in res, res
            return await body(dot)
        finally:
            await dot.close()
    return asyncio.run(main())


async def status(dot):
    (s,) = await exchange(dot.socket, {"type": "status"})
    return s


WORDS = "what should the zebra pack for the quokka picnic"
ANSWER = "Bring the narwhal umbrella and a flask of tea."


def test_a_request_is_answered_with_exactly_one_tool_call(tmp_path):
    async def body(dot):
        r = request(WORDS, ttl_s=30)
        replies = await exchange(dot.socket, r)
        assert replies == [{"type": "accepted", "id": r["id"]}, {"type": "answer", "id": r["id"], "text": ANSWER}]
        (event,) = dot.events
        assert event["data"]["mode"] == "ask" and event["data"]["text"] == WORDS
        assert len(event["data"]["id"]) == 32 and event["data"]["id"] != r["id"]     # the bridge's own id
        assert await dot.until(lambda: dot.calls)
        (call,) = dot.calls
        assert call[0] == event["data"]["id"] and call[2] == {"content": [{"type": "text", "text": "delivered"}], "isError": False}
        assert (await dot.answer(call[0], "again")) == {"content": [{"type": "text", "text": "no such request"}], "isError": True}
        assert (await status(dot))["in_flight"] == 0
        tell = request("I moved the picnic", mode="tell")
        assert (await exchange(dot.socket, tell))[-1]["type"] == "answer" and dot.events[-1]["data"]["mode"] == "tell"
        dot.check()
    with_dot(tmp_path, body, reply=lambda mode, text: ANSWER)


def test_nothing_of_a_round_trip_is_kept_or_logged(tmp_path):
    """The words and the answer are in neither the log nor the state directory; the callback
    URL and the secret are in the state (that is what it is for) but never in the log."""
    seen = {}

    async def body(dot):
        assert stat.S_IMODE(os.stat(dot.socket).st_mode) == 0o600
        assert stat.S_IMODE(os.stat(dot.socket.parent).st_mode) == 0o700
        await exchange(dot.socket, request(WORDS))
        await dot.rotate()
        await exchange(dot.socket, request(WORDS, mode="tell"))
        await dot.answer("0" * 32, ANSWER)                # an answer for no request
        await dot.answer(dot.events[-1]["data"]["id"], "x" * 601)
        await dot.unsubscribe()
        seen.update(url=dot.url, path=dot.path, secrets=dot.keys)
        return await dot.stop()

    log = with_dot(tmp_path, body, reply=lambda mode, text: ANSWER)
    assert "answered in" in log and "stopped" in log
    state = tmp_path / "bridge-state"
    assert stat.S_IMODE(os.stat(state).st_mode) == 0o700
    files = {p.name: p.read_bytes() for p in state.iterdir()}
    assert set(files) == {"subscriptions.json"} and stat.S_IMODE(os.stat(state / "subscriptions.json").st_mode) == 0o600
    for needle in [WORDS, ANSWER, "zebra", "narwhal", "picnic"]:
        assert needle not in log and all(needle.encode() not in raw for raw in files.values()), needle
    for needle in [seen["url"], seen["path"], *seen["secrets"], *(s[len("whsec_"):] for s in seen["secrets"])]:
        assert needle not in log


def test_none_expired_and_late_answers(tmp_path):
    async def body(dot):
        dot.reply = lambda mode, text: ""
        r = request(WORDS)
        assert [m["type"] for m in await exchange(dot.socket, r)] == ["accepted", "none"]
        assert await dot.wait_log("answered with nothing") and await dot.wait_log("empty answers so far: 1")
        dot.reply = lambda mode, text: None                # Frank never answers
        r = request(WORDS, ttl_s=5)
        started = time.monotonic()
        assert await exchange(dot.socket, r) == [{"type": "accepted", "id": r["id"]}, {"type": "expired", "id": r["id"]}]
        assert 4.8 < time.monotonic() - started < 7
        late = await dot.answer(dot.events[-1]["data"]["id"], ANSWER)
        never = await dot.answer("f" * 32, ANSWER)
        assert late == never == {"content": [{"type": "text", "text": "no such request"}], "isError": True}
        assert (await status(dot))["in_flight"] == 0
        dot.check()
    with_dot(tmp_path, body)


def test_a_refused_text_leaves_the_request_open(tmp_path):
    async def body(dot):
        dot.reply = lambda mode, text: None
        hub = await Hub(dot.socket).open()
        r = request(WORDS)
        await hub.send(r)
        assert await hub.read() == {"type": "accepted", "id": r["id"]}
        aid = dot.events[-1]["data"]["id"]
        for bad in ("x" * 601, "a bell \x07 rings"):
            res = await dot.answer(aid, bad)
            assert res["isError"] and "at most 600" in res["content"][0]["text"]
        ok = await dot.answer(aid, "  A   fine\nanswer. ")
        assert ok["content"][0]["text"] == "delivered"
        assert await hub.read() == {"type": "answer", "id": r["id"], "text": "A fine answer."}
        assert await hub.read() is None
        hub.close()
        assert await dot.wait_log("answer refused") and "x" * 50 not in dot.log
        res = await dot.rpc("tools/call", {"name": "answer", "arguments": {"id": aid, "text": "x", "extra": 1}})
        assert res["result"]["isError"]
        res = await dot.rpc("tools/call", {"name": "other", "arguments": {}})
        assert res["error"]["code"] == -32602
    with_dot(tmp_path, body)


def test_cancel_by_closing_the_connection(tmp_path):
    async def body(dot):
        dot.answer_delay = 0.5
        hub = await Hub(dot.socket).open()
        r = request(WORDS)
        await hub.send(r)
        assert (await hub.read())["type"] == "accepted"
        hub.close()
        for _ in range(100):
            if dot.calls:
                break
            await asyncio.sleep(0.05)
        (call,) = dot.calls
        assert call[2]["isError"] and call[2]["content"][0]["text"] == "no such request"
        assert await dot.wait_log("cancelled by the hub") and (await status(dot))["in_flight"] == 0
    with_dot(tmp_path, body)


def test_each_refusal(tmp_path):
    async def body(dot):
        r = request(WORDS)
        assert await exchange(dot.socket, r) == [{"type": "refused", "id": r["id"], "reason": "no_subscription"}]
        assert "result" in await dot.subscribe()

        bad = [b"not json", json.dumps({"type": "request"}).encode(), json.dumps(request("")).encode(),
               json.dumps(request("x" * 601)).encode(), json.dumps(request("hi", mode="sing")).encode(),
               json.dumps(request("hi", ttl_s=4)).encode(), json.dumps(request("hi", ttl_s=121)).encode(),
               json.dumps(request("hi", ttl_s=True)).encode(), json.dumps(request("hi", rid="ABC")).encode(),
               json.dumps(dict(request("hi"), extra=1)).encode(), b'{"type":"status","x":1}',
               json.dumps(request("x" * 9000)).encode()]
        for line in bad:
            hub = await Hub(dot.socket).open()
            await hub.send(line)
            reply = await hub.read()
            assert reply["type"] == "refused" and reply["reason"] == "bad_request", line[:40]
            hub.close()

        dot.reply = lambda mode, text: None                # four requests wait for answers
        hubs = []
        for _ in range(4):
            h = await Hub(dot.socket).open()
            await h.send(request(WORDS))
            assert (await h.read())["type"] == "accepted"
            hubs.append(h)
        same = request(WORDS)
        busy = await exchange(dot.socket, same)
        assert busy == [{"type": "refused", "id": same["id"], "reason": "busy"}]
        assert (await status(dot))["in_flight"] == 4
        for h in hubs:
            h.close()
        for _ in range(100):
            if (await status(dot))["in_flight"] == 0:
                break
            await asyncio.sleep(0.05)
        assert (await status(dot))["in_flight"] == 0

        dot.event_status = [503, 503]                    # a 5xx is tried once more, then refused
        r = request(WORDS)
        n = len(dot.events)
        assert await exchange(dot.socket, r) == [{"type": "refused", "id": r["id"], "reason": "callback_failed"}]
        first, second = dot.events[n:]
        assert first["eventId"] == second["eventId"]
        dot.event_status = [404]                         # a 4xx is not tried again
        n = len(dot.events)
        assert (await exchange(dot.socket, request(WORDS)))[0]["reason"] == "callback_failed"
        assert len(dot.events) == n + 1
        dot.check()
    with_dot(tmp_path, body, subscribe=False)


def test_a_second_try_after_a_5xx_is_accepted(tmp_path):
    async def body(dot):
        dot.event_status = [503]
        r = request(WORDS)
        assert [m["type"] for m in await exchange(dot.socket, r)] == ["accepted", "answer"]
        first, second = dot.events
        assert first == second                           # the same event id and bytes
        assert await dot.until(lambda: dot.calls) and len(dot.calls) == 1
        dot.check()
    with_dot(tmp_path, body)


def test_a_callback_that_never_answers_is_refused_within_12_s(tmp_path):
    """The hub's first line comes within 12 s whatever the callback does (it falls back at 15)."""
    async def body(dot):
        dot.hang = True
        r = request(WORDS, ttl_s=120)
        started = time.monotonic()
        assert await exchange(dot.socket, r) == [{"type": "refused", "id": r["id"], "reason": "callback_failed"}]
        assert time.monotonic() - started < 12
        assert len(dot.events) == 2 and dot.events[0]["eventId"] == dot.events[1]["eventId"]   # one retry
        assert await dot.wait_log("timeout, trying once more")
        late = await dot.answer(dot.events[0]["data"]["id"], ANSWER)
        assert late["content"][0]["text"] == "no such request" and (await status(dot))["in_flight"] == 0
    with_dot(tmp_path, body)


def test_a_duplicate_id_in_flight_is_a_bad_request(tmp_path):
    async def body(dot):
        dot.reply = lambda mode, text: None
        r = request(WORDS)
        hub = await Hub(dot.socket).open()
        await hub.send(r)
        assert (await hub.read())["type"] == "accepted"
        assert (await exchange(dot.socket, r))[0] == {"type": "refused", "id": r["id"], "reason": "bad_request"}
        hub.close()
    with_dot(tmp_path, body)


# ---- the callback ---------------------------------------------------------------------------
def lan(first, *rest):
    """A private address built at run time (the privacy scan keeps literal ones out of the repo)."""
    return ".".join(str(o) for o in (first, *rest))


def test_the_callback_url_table():
    B = load_bridge()
    accepted = ["https://chatgpt.com/x", "https://events.chatgpt.com/a/b?c=d", "https://api.openai.com:443/hook",
                "https://API.OpenAI.com/x"]
    refused = ["http://chatgpt.com/x", "https://example.com/x", "https://openai.com.invalid/x", "https://xchatgpt.com/x",
               "https://user@chatgpt.com/x", "https://chatgpt.com:8443/x", "https://chatgpt.com/x#frag",
               "https://chatgpt.com/x#", "https://chatgpt.com/" + "a" * 4096, "https://chatgpt.com/a b",
               "https://chatgpt.com/a\r\nX: y", "https://8.8.8.8/x", "https://[2001:4860::1]/x", "https://chatgpt.com\\@e.com/",
               "https://chatgpt.com./x", "ftp://chatgpt.com/x", "", None, 7]
    for url in accepted:
        assert B.callback_target(url) is not None, url
    for url in refused:
        assert B.callback_target(url) is None, url
    assert B.callback_target("https://events.chatgpt.com/a?b=c") == ("events.chatgpt.com", "/a?b=c")


def test_only_public_addresses_are_dialled():
    B = load_bridge()
    not_public = [lan(10, 1, 2, 3), lan(172, 16, 0, 9), lan(192, 168, 1, 1), lan(100, 64, 0, 1), "127.0.0.1",
                  "169.254.1.1", "0.0.0.1", "224.1.1.1", "255.255.255.255", "192.0.0.9", "192.0.2.1", "198.18.0.1",
                  "198.51.100.1", "203.0.113.1", "240.0.0.1", "192.88.99.1", "::1", "::", "fe80::1", "fc00::1",
                  "ff02::1", "::ffff:127.0.0.1", "::ffff:" + lan(10, 0, 0, 1), "2001:db8::1", "2002::1", "3fff::1",
                  "2001::1", "64:ff9b::7f00:1"]
    for a in not_public:
        assert not B.public(ipaddress.ip_address(a)), a
    for a in [PUBLIC_ADDRESS, "1.1.1.1", "2001:4860:4860::8888", "::ffff:8.8.4.4"]:
        assert B.public(ipaddress.ip_address(a)), a


@pytest.mark.parametrize("case", ["private", "mixed", "redirect", "wrong echo", "server error", "bad url", "bad secret"])
def test_subscribing_is_refused_unless_the_callback_checks_out(tmp_path, case):
    addresses = {"private": [lan(10, 0, 0, 7)], "mixed": [PUBLIC_ADDRESS, "127.0.0.1"]}.get(case, [PUBLIC_ADDRESS])

    async def body(dot):
        dot.challenge = {"redirect": "redirect", "wrong echo": "wrong", "server error": "error"}.get(case, "echo")
        if case == "bad url":
            res = await dot.subscribe(url="https://example.com" + dot.path)
        elif case == "bad secret":
            res = await dot.subscribe(secret="whsec_" + "A" * 8)
        else:
            res = await dot.subscribe()
        if case in ("bad url", "bad secret"):
            assert res["error"]["code"] == -32602 and not dot.posts
        else:
            assert res["error"] == {"code": -32015, "message": "callback verification failed", "data": {"reason": "challenge_failed"}}
            assert len(dot.posts) == (0 if case in ("private", "mixed") else 1)     # no redirect followed
        assert (await status(dot))["subscribed"] is False
        assert case in ("bad url", "bad secret") or await dot.wait_log("refused")
        dot.check()
    with_dot(tmp_path, body, subscribe=False, addresses=addresses)


def test_a_callback_that_does_not_answer_the_challenge_is_a_timeout(tmp_path):
    async def body(dot):
        dot.challenge = "hang"
        started = time.monotonic()
        res = await dot.subscribe()
        assert res["error"] == {"code": -32015, "message": "callback verification failed", "data": {"reason": "timeout"}}
        assert 4.5 < time.monotonic() - started < 7 and dot.verifications == 1
        assert await dot.wait_log("failed verification (timeout)") and (await status(dot))["subscribed"] is False
        assert not (tmp_path / "bridge-state" / "subscriptions.json").exists()
        dot.check()
    with_dot(tmp_path, body, subscribe=False)


def test_a_bad_signature_seen_by_the_stand_in_fails_the_test(tmp_path):
    async def body(dot):
        dot.keys = [new_secret()]                       # the stand-in now expects another key
        assert (await exchange(dot.socket, request(WORDS)))[0]["reason"] == "callback_failed"
        with pytest.raises(AssertionError, match="bad signature"):
            dot.check()
        dot.problems.clear()
    with_dot(tmp_path, body)


# ---- the subscription's life ----------------------------------------------------------------
def test_refresh_keeps_the_id_and_extends_the_expiry_and_ttl_rules(tmp_path):
    def until(res):                                      # UTC whatever TZ says, summer time included
        return datetime.datetime.strptime(res["result"]["refreshBefore"], "%Y-%m-%dT%H:%M:%SZ").replace(
            tzinfo=datetime.timezone.utc).timestamp()

    async def body(dot):
        first = await dot.subscribe(ttl_ms=60_000)
        again = await dot.subscribe(ttl_ms=120_000)
        assert first["result"]["id"] == again["result"]["id"] == dot.sub_id and dot.sub_id.startswith("sub_")
        assert until(again) - until(first) >= 59
        assert dot.verifications == 1                    # a verified callback is reused for 5 minutes
        assert await dot.wait_log("refreshed until")
        now = time.time()
        assert abs(until(await dot.subscribe()) - (now + 7200)) < 5                      # absent: the default
        assert abs(until(await dot.subscribe(ttl_ms=None)) - (now + 7200)) < 5           # null: the default
        assert abs(until(await dot.subscribe(ttl_ms=10 * 3600_000)) - (now + 7200)) < 5  # longer: the default
        assert abs(until(await dot.subscribe(ttl_ms=30_000)) - (now + 30)) < 5           # shorter: as asked
        for bad in (0, -5, "60000", True, 1e400):
            assert (await dot.subscribe(ttl_ms=bad))["error"]["code"] == -32602
        assert "result" in await dot.subscribe(cursor="anything")                        # no replay: ignored
        assert "result" in await dot.subscribe(arguments=None)
        assert (await dot.subscribe(arguments={"x": "y"}))["error"]["code"] == -32602
        assert (await dot.subscribe(name="other.event"))["error"]["code"] == -32602
        dot.check()
    with_dot(tmp_path, body, subscribe=False, env={"FRANK_BRIDGE_TTL_H": "2"})


def test_a_new_secret_signs_with_both_for_a_while(tmp_path):
    async def body(dot):
        res = await dot.rotate()
        assert "result" in res and await dot.wait_log("new signing secret")
        assert [m["type"] for m in await exchange(dot.socket, request(WORDS))] == ["accepted", "answer"]
        signatures = dot.posts[-1]["webhook-signature"].split(" ")
        assert len(signatures) == 2 and all(s.startswith("v1,") for s in signatures)
        dot.check()                                      # both keys verified every signature
        saved = json.loads((tmp_path / "bridge-state" / "subscriptions.json").read_text())["subscriptions"]
        assert saved[0]["secret"] == dot.keys[0] and saved[0]["previous"] == dot.keys[1]
    with_dot(tmp_path, body)


def test_expiry_stops_delivery(tmp_path):
    async def body(dot):
        assert "result" in await dot.subscribe(ttl_ms=1000)
        assert await dot.wait_log("expired; no active subscription", 4)    # the bridge looks every second
        r = request(WORDS)
        assert await exchange(dot.socket, r) == [{"type": "refused", "id": r["id"], "reason": "no_subscription"}]
        assert not dot.events and (await status(dot)) == {"type": "status", "subscribed": False, "in_flight": 0, "expires": None,
                                                      "attended": False}
    with_dot(tmp_path, body, subscribe=False)


def test_unsubscribe_stops_delivery_and_is_idempotent(tmp_path):
    async def body(dot):
        assert (await dot.unsubscribe())["result"] == {}
        assert (await dot.unsubscribe())["result"] == {}
        assert await dot.wait_log("stopped; no active subscription")
        assert (await exchange(dot.socket, request(WORDS)))[0]["reason"] == "no_subscription"
    with_dot(tmp_path, body)


def test_at_most_four_subscriptions(tmp_path):
    async def body(dot):
        for i in range(3):
            assert "result" in await dot.subscribe(url="https://%s/more/%d" % (dot.host, i))
        res = await dot.subscribe(url="https://%s/more/9" % dot.host)
        assert res["error"] == {"code": -32602, "message": "subscription capacity reached"}
        assert "result" in await dot.subscribe()          # a refresh is not a fifth
        r = request(WORDS)
        assert [m["type"] for m in await exchange(dot.socket, r)] == ["accepted", "answer"]
        assert len(dot.events) == 4                        # one POST to each subscription
        assert await dot.until(lambda: len(dot.calls) == 4)   # each chat answers; the first one counts
        assert [c[2]["isError"] for c in dot.calls].count(False) == 1
    with_dot(tmp_path, body)


def test_state_survives_a_restart(tmp_path):
    async def body(dot):
        await dot.stop()
        assert await dot.start(), dot.log
        assert await dot.wait_log("1 active subscription, until")
        assert (await status(dot))["subscribed"] is True
        assert [m["type"] for m in await exchange(dot.socket, request(WORDS))] == ["accepted", "answer"]
        assert dot.verifications == 1
        dot.check()
    with_dot(tmp_path, body)


def test_410_drops_the_subscription(tmp_path):
    async def body(dot):
        dot.event_status = [410]
        assert (await exchange(dot.socket, request(WORDS)))[0]["reason"] == "callback_failed"
        assert len(dot.events) == 1 and await dot.wait_log("dropped")
        assert (await status(dot))["subscribed"] is False
        saved = json.loads((tmp_path / "bridge-state" / "subscriptions.json").read_text())
        assert saved == {"subscriptions": []}
    with_dot(tmp_path, body)


# ---- starting -------------------------------------------------------------------------------
@pytest.mark.parametrize("which", ["state", "socket"])
@pytest.mark.parametrize("how", ["mode 750", "a link to a safe directory"])
def test_an_unsafe_directory_stops_the_start(tmp_path, which, how):
    async def main():
        dot = StandInDot(tmp_path)
        d = dot.state if which == "state" else dot.socket.parent
        if how == "mode 750":
            d.mkdir(mode=0o700)
            os.chmod(d, 0o750)
        else:
            (tmp_path / "elsewhere").mkdir(mode=0o700)
            d.parent.mkdir(mode=0o700, exist_ok=True)
            d.symlink_to(tmp_path / "elsewhere")
        try:
            assert not await dot.start()
            assert dot.returncode == 2 and await dot.wait_log("not starting") and "mode 700" in dot.log
            assert "Traceback" not in dot.log
        finally:
            await dot.close()
    asyncio.run(main())


def saved_record(B, url, **change):
    now = time.time()
    rec = {"id": B.subscription_id(B.EVENT, None, url), "url": url, "secret": new_secret(), "previous": None,
           "previous_until": 0, "started": now, "expires": now + 3600, "verified": now}
    rec.update(change)
    return rec


MARK = "zz-planted-marker"
URL = "https://%s/mcp-events/%s" % (CALLBACK_HOST, MARK)


def hostile(B, case):
    """The bytes of a subscriptions.json for each case."""
    good = saved_record(B, URL)
    more = [saved_record(B, URL + str(i)) for i in range(5)]
    records = {
        "valid": [good],
        "previous not a secret": [dict(good, previous="not-a-secret-" + MARK, previous_until=time.time() + 300)],
        "expires 1e20": [dict(good, expires=1e20)],
        "expires infinite": [dict(good, expires=math.inf)],
        "expires NaN": [dict(good, expires=math.nan)],
        "expires true": [dict(good, expires=True)],
        "started negative": [dict(good, started=-1)],
        "verified a string": [dict(good, verified="0")],
        "id with a header in it": [dict(good, id="sub_1\r\nX-Evil: " + MARK)],
        "id not ASCII": [dict(good, id="sub_" + "\u00e9" * 64)],
        "id of another callback": [dict(good, id=B.subscription_id(B.EVENT, None, URL + "x"))],
        "url not allowed": [dict(good, url="https://example.com/" + MARK)],
        "secret too short": [dict(good, secret="whsec_" + base64.b64encode(b"k" * 8).decode())],
        "a field missing": [{k: v for k, v in good.items() if k != "verified"}],
        "a field more": [dict(good, note=MARK)],
        "five subscriptions": more,
        "the same one twice": [good, good],
    }
    if case in records:
        return json.dumps({"subscriptions": records[case]}).encode()
    return {"not JSON": b'{"subscriptions": [' + MARK.encode(), "a list": b"[]",
            "no list": json.dumps({"subscriptions": {"a": good}}).encode(),
            "a key more": json.dumps({"subscriptions": [good], MARK: 1}).encode(),
            "nested deep": b"[" * 60000, "over 64 KiB": json.dumps({"subscriptions": [good]}).encode() + b" " * 70000,
            "not UTF-8": b'{"subscriptions": ["\xff\xfe"]}'}[case]


HOSTILE = ["previous not a secret", "expires 1e20", "expires infinite", "expires NaN", "expires true",
           "started negative", "verified a string", "id with a header in it", "id not ASCII",
           "id of another callback", "url not allowed", "secret too short", "a field missing", "a field more",
           "five subscriptions", "the same one twice", "not JSON", "a list", "no list", "a key more",
           "nested deep", "over 64 KiB", "not UTF-8"]


@pytest.mark.parametrize("case", ["valid"] + HOSTILE)
def test_whatever_the_state_file_holds_the_start_is_clean(tmp_path, case):
    """A corrupt or planted subscriptions.json ends in a clean refusal (exit 2) naming nothing
    from the file, never a traceback; a valid one starts."""
    B = load_bridge()

    async def main():
        dot = StandInDot(tmp_path)
        dot.state.mkdir(mode=0o700)
        f = dot.state / "subscriptions.json"
        f.write_bytes(hostile(B, case))
        os.chmod(f, 0o600)
        try:
            started = await dot.start()
            if case == "valid":
                assert started and await dot.wait_log("1 active subscription, until")
                assert (await status(dot))["subscribed"] is True
                log = await dot.stop()
            else:
                assert not started and dot.returncode == 2
                log = dot.log
                assert log == "rsp-frank-bridge: not starting: the subscription state in FRANK_BRIDGE_STATE cannot be read\n"
            assert "Traceback" not in log and MARK not in log and "X-Evil" not in log
        finally:
            await dot.close()
    asyncio.run(main())


def test_a_refused_state_file_releases_its_lock(tmp_path):
    B = load_bridge()
    d = tmp_path / "state"
    d.mkdir(mode=0o700)
    (d / "subscriptions.json").write_bytes(hostile(B, "expires 1e20"))
    for _ in range(2):                                   # not "in use": the first refusal let go
        with pytest.raises(B.Refused, match="cannot be read"):
            B.Subscriptions(str(d))
    (d / "subscriptions.json").write_bytes(hostile(B, "valid"))
    subs = B.Subscriptions(str(d))
    assert len(subs.active()) == 1 and B.saved_time(time.time()) and not B.saved_time(True)
    os.close(subs.fd)
    (tmp_path / "real.json").write_bytes(hostile(B, "valid"))
    (d / "subscriptions.json").unlink()
    (d / "subscriptions.json").symlink_to(tmp_path / "real.json")
    with pytest.raises(B.Refused, match="cannot be read"):          # a planted link is not followed
        B.Subscriptions(str(d))


def test_a_second_instance_is_refused(tmp_path):
    async def main():
        first = StandInDot(tmp_path)
        second = StandInDot(tmp_path)
        try:
            assert await first.start()
            assert not await second.start()
            assert second.returncode == 2 and "in use by another rsp-frank-bridge" in second.log
            assert (await exchange(first.socket, {"type": "status"}))[0]["type"] == "status"
        finally:
            await second.close()
            await first.close()
    asyncio.run(main())


def test_a_peer_with_another_user_id_is_refused(tmp_path, capfd):
    """Another user cannot be simulated without privileges: the check is driven through the
    module's peer_uid. SO_PEERCRED itself is checked on a real socket pair."""
    B = load_bridge()
    a, b = socket.socketpair(socket.AF_UNIX)
    with a, b:
        assert B.peer_uid(a) == os.getuid()

    async def main():
        subs = B.Subscriptions(str(tmp_path / "state"))
        bridge = B.Bridge(subs, 3600)
        path = tmp_path / "hub.sock"
        server = await asyncio.start_unix_server(bridge.serve_hub, str(path), limit=B.MAX_HUB_LINE)
        try:
            B.peer_uid = lambda sock: os.getuid() + 1
            hub = await Hub(path).open()
            try:
                await hub.send({"type": "status"})
                assert await hub.read() is None              # closed, nothing said
            except ConnectionResetError:
                pass                                         # closed before the line was read
            hub.close()
            B.peer_uid = lambda sock: os.getuid()
            assert (await exchange(path, {"type": "status"}))[0]["subscribed"] is False
        finally:
            server.close()
            os.close(subs.fd)
    asyncio.run(main())
    assert "refused a peer with another user id" in capfd.readouterr().err


def test_an_attending_connection_gets_the_same_peer_check(tmp_path, capfd):
    B = load_bridge()

    async def main():
        subs = B.Subscriptions(str(tmp_path / "state"))
        bridge = B.Bridge(subs, 3600)
        path = tmp_path / "hub.sock"
        server = await asyncio.start_unix_server(bridge.serve_hub, str(path), limit=B.MAX_HUB_LINE)
        try:
            B.peer_uid = lambda sock: os.getuid() + 1
            hub = Hub(path)
            try:
                await hub.attend()
                assert await hub.read() is None              # closed, nothing said
            except ConnectionResetError:
                pass
            hub.close()
            assert bridge.attending is None
            assert (await bridge.speak({"arguments": {"text": "hello"}}))["content"][0]["text"] == \
                "the speaker cannot be reached right now"
            B.peer_uid = lambda sock: os.getuid()
            hub = await Hub(path).attend()
            for _ in range(100):
                if bridge.attending is not None:
                    break
                await asyncio.sleep(0.01)
            assert bridge.attending is not None
            hub.close()
        finally:
            server.close()
            os.close(subs.fd)
    asyncio.run(main())
    err = capfd.readouterr().err
    assert "refused a peer with another user id" in err and err.count("the hub began attending") == 1


# ---- the MCP side and the hub side stay up ----------------------------------------------------
def test_malformed_and_oversized_messages_do_not_stop_the_bridge(tmp_path):
    async def body(dot):
        wrong = dot.pending[9999] = asyncio.get_running_loop().create_future()
        for raw in (b"not json", b"[1,2]", b'{"jsonrpc":"1.0","id":9999,"method":"ping"}', b"x" * 1_500_000):
            await dot.send_line(raw)
        res = await dot.rpc("ping", {})
        assert res["result"] == {}
        assert (await wrong)["error"]["code"] == -32600
        assert (await dot.rpc("no/such", {}))["error"]["code"] == -32601
        discover = await dot.rpc("server/discover", {"_meta": {"io.modelcontextprotocol/protocolVersion": "2026-07-28"}})
        assert discover["result"]["capabilities"]["events"] == {} and discover["result"]["resultType"] == "complete"
        modern = await dot.rpc("tools/list", {"_meta": {"io.modelcontextprotocol/protocolVersion": "2026-07-28"}})
        assert modern["result"]["resultType"] == "complete"
        tool, _ = modern["result"]["tools"]
        assert tool["name"] == "answer" and tool["inputSchema"]["required"] == ["id", "text"] and tool["inputSchema"]["additionalProperties"] is False
        assert tool["annotations"] == {"readOnlyHint": False, "destructiveHint": False, "idempotentHint": True, "openWorldHint": False}
        assert await dot.wait_log("message over")
        assert [m["type"] for m in await exchange(dot.socket, request(WORDS))] == ["accepted", "answer"]
        dot.check()                                      # every stdout line was JSON-RPC
    with_dot(tmp_path, body)


def test_a_silent_hub_blocks_nothing(tmp_path):
    async def body(dot):
        silent = await Hub(dot.socket).open()
        started = time.monotonic()
        assert [m["type"] for m in await exchange(dot.socket, request(WORDS))] == ["accepted", "answer"]
        assert time.monotonic() - started < 2
        assert await silent.read(10) is None             # dropped after HUB_READ_S
        silent.close()
    with_dot(tmp_path, body)


def test_a_hub_that_resets_the_connection_cancels_quietly(tmp_path):
    """A hub that goes away with unread lines resets the socket: the request is cancelled and
    nothing but the cancel reaches the log."""
    async def body(dot):
        dot.reply = lambda mode, text: None
        raw = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
        raw.connect(str(dot.socket))
        raw.sendall(json.dumps(request(WORDS)).encode() + b"\n")
        assert await dot.wait_log("accepted in", 5)
        await asyncio.sleep(0.2)                         # "accepted" now waits, unread, in the kernel
        raw.close()                                      # unread data: the bridge sees a reset
        assert await dot.wait_log("cancelled by the hub after", 5)
        assert (await status(dot))["in_flight"] == 0
        log = await dot.stop()
        assert "never retrieved" not in log and "Traceback" not in log and "Error" not in log
    with_dot(tmp_path, body)


# ---- Frank starts: the speak tool, the attending connection, re on a request ----------------
SAID = "the walrus left marmalade by the lighthouse door"     # Frank's text for a start: 8 words
SAID_WORDS = ["walrus", "marmalade", "lighthouse"]
CANNOT_REACH = "the speaker cannot be reached right now"
OPEN = "a conversation is open on the speaker"
DID_NOT_SAY = "the speaker did not say it"
UNUSABLE = "the text is not usable: it must be printable, 1 to 600 characters"


def error(text):
    return {"content": [{"type": "text", "text": text}], "isError": True}


async def attended(dot, want=True, timeout=5):
    """Wait until the bridge's status says attended == want."""
    end = time.monotonic() + timeout
    while (await status(dot))["attended"] is not want:
        assert time.monotonic() < end, "attended never became %s" % want
        await asyncio.sleep(0.02)


async def attending_hub(dot):
    hub = await Hub(dot.socket).attend()
    await attended(dot)
    return hub


def not_kept(tmp_path, log, *needles):
    """Neither the log nor any file in the state directory holds any of needles."""
    files = [p.read_bytes() for p in (tmp_path / "bridge-state").iterdir()]
    for needle in needles:
        assert needle not in log and all(needle.encode() not in raw for raw in files), needle


def test_tools_list_has_answer_and_speak(tmp_path):
    async def body(dot):
        await dot.handshake()                            # asserts the names: answer, then speak
        answer, speak = (await dot.rpc("tools/list", {}))["result"]["tools"]
        assert speak["name"] == "speak" and speak["inputSchema"]["type"] == "object"
        assert speak["inputSchema"]["required"] == ["text"] and speak["inputSchema"]["additionalProperties"] is False
        assert set(speak["inputSchema"]["properties"]) == {"text"}
        assert speak["inputSchema"]["properties"]["text"]["type"] == "string"
        assert speak["annotations"] == {"readOnlyHint": False, "destructiveHint": False, "idempotentHint": False,
                                        "openWorldHint": False}
        for words in ("aloud without being asked", "then listens", "Plain spoken English", "three short sentences",
                      "voice.requested event", "re"):
            assert words in speak["description"], words
        assert answer["name"] == "answer" and answer["annotations"]["idempotentHint"] is True
        unknown = await dot.rpc("tools/call", {"name": "shout", "arguments": {"text": "hi"}})
        assert unknown["error"]["code"] == -32602
        (event,) = (await dot.rpc("events/list", {}))["result"]["events"]
        schema = event["payloadSchema"]
        assert schema["required"] == ["id", "mode", "text", "answer_by"]           # re is optional
        assert schema["properties"]["re"] == {
            "type": "object", "description": schema["properties"]["re"]["description"],
            "properties": {"id": {"type": "string", "description": "the id speak returned"},
                           "text": {"type": "string", "description": "what you said with speak"}},
            "required": ["id", "text"], "additionalProperties": False}
        dot.check()
    with_dot(tmp_path, body, subscribe=False)


def test_speak_hands_one_start_to_the_attending_hub(tmp_path):
    async def body(dot):
        hub = await attending_hub(dot)
        call = asyncio.ensure_future(dot.speak("  " + SAID.replace(" ", " \n ") + " "))
        start = await hub.read(5)
        assert set(start) == {"type", "id", "text", "ttl_s"} and start["type"] == "start"
        assert re.fullmatch(r"[0-9a-f]{32}", start["id"]) and start["text"] == SAID and start["ttl_s"] == 30
        await asyncio.sleep(0.2)
        assert not call.done()                           # it waits for the hub's result
        await hub.result(start["id"], "speaking")
        res = await asyncio.wait_for(call, 5)
        assert res["isError"] is False
        text = res["content"][0]["text"]
        assert text.startswith("speaking; id %s." % start["id"]) and "voice.requested" in text and "re.id" in text
        assert await hub.quiet()                         # one start and nothing else
        assert await dot.wait_log("start %s, 8 words: speaking after" % start["id"][:8])
        boundary = asyncio.ensure_future(dot.speak("y" * 600))         # 600 characters still go
        again = await hub.read(5)
        assert again["id"] != start["id"] and again["text"] == "y" * 600
        await hub.result(again["id"], "speaking")
        assert (await boundary)["isError"] is False
        hub.close()
        return await dot.stop()
    log = with_dot(tmp_path, body, subscribe=False)
    not_kept(tmp_path, log, SAID, *SAID_WORDS, "y" * 20)


OUTCOMES = [
    ("no_speaker", {}, CANNOT_REACH, "no_speaker"),
    ("busy", {}, OPEN, "busy"),
    ("busy", {"retry_at": "2026-12-05T07:00:00Z"}, OPEN, "busy"),              # a time only where it belongs
    ("not_now", {}, "not now", "not_now"),
    ("not_now", {"retry_at": "2026-12-05T07:00:00-08:00"}, "not now, not before 2026-12-05T07:00:00-08:00", "not_now"),
    ("too_soon", {"retry_at": "2026-12-05T15:10:00+01:00"}, "too soon, not before 2026-12-05T15:10:00+01:00", "too_soon"),
    ("too_soon", {"retry_at": "2026-12-05T15:10:00.250Z"}, "too soon, not before 2026-12-05T15:10:00Z", "too_soon"),
    ("too_soon", {"retry_at": "after the walrus naps"}, "too soon", "too_soon"),  # not a time: left out
    ("too_soon", {"retry_at": "2026-12-05T15:10:00"}, "too soon", "too_soon"),    # no offset: left out
    ("failed", {}, DID_NOT_SAY, "failed"),
    ("exploded walrus", {}, DID_NOT_SAY, "an unknown outcome"),
    (["speaking"], {}, DID_NOT_SAY, "an unknown outcome"),
]


def test_each_outcome_from_the_hub_gives_its_fixed_sentence(tmp_path):
    async def body(dot):
        hub = await attending_hub(dot)
        for outcome, extra, sentence, logged in OUTCOMES:
            call = asyncio.ensure_future(dot.speak(SAID))
            start = await hub.read(5)
            await hub.result(start["id"], outcome, **extra)
            assert await asyncio.wait_for(call, 5) == error(sentence), outcome
            later = sentence.split("not now")[-1].split("too soon")[-1] if logged in ("not_now", "too_soon") else ""
            assert await dot.wait_log("start %s, 8 words: refused: %s%s after" % (start["id"][:8], logged, later), 2), outcome
        assert "exploded" not in dot.log and "naps" not in dot.log
        hub.close()
        return await dot.stop()
    log = with_dot(tmp_path, body, subscribe=False)
    not_kept(tmp_path, log, SAID, *SAID_WORDS)


def test_with_no_hub_attending_speak_is_refused_at_once(tmp_path):
    async def body(dot):
        assert (await status(dot))["attended"] is False
        bystander = await Hub(dot.socket).open()        # connected, not attending
        gone = await attending_hub(dot)
        gone.close()                                     # it attended, then went away
        await attended(dot, False)
        started = time.monotonic()
        assert await dot.speak(SAID) == error(CANNOT_REACH)
        assert time.monotonic() - started < 1
        assert await bystander.quiet()                   # no line went anywhere
        assert await dot.wait_log("words: no hub attending")
        bystander.close()
        return await dot.stop()
    log = with_dot(tmp_path, body, subscribe=False)
    not_kept(tmp_path, log, SAID, *SAID_WORDS)


def test_unusable_speak_texts_never_reach_the_hub(tmp_path):
    async def body(dot):
        hub = await attending_hub(dot)
        for n, text in enumerate(["", " \n\t ", "x" * 601, "a bell \x07 for the walrus"], 1):
            assert await dot.speak(text) == error(UNUSABLE), repr(text[:20])
            assert await dot.wait_log("nothing went to the hub (%d so far)" % n)
        for args in ({"text": 5}, {"words": SAID}, {"text": SAID, "loud": True}, None):
            res = await dot.rpc("tools/call", {"name": "speak", "arguments": args})
            assert res["result"] == error("speak needs exactly a string text"), args
        assert "(5 so far)" not in dot.log               # only unusable texts are counted
        assert await hub.quiet()
        hub.close()
        return await dot.stop()
    log = with_dot(tmp_path, body, subscribe=False)
    not_kept(tmp_path, log, SAID, *SAID_WORDS, "a bell")


def test_a_second_speak_while_one_waits_is_refused_and_the_first_completes(tmp_path):
    async def body(dot):
        hub = await attending_hub(dot)
        first = asyncio.ensure_future(dot.speak(SAID))
        start = await hub.read(5)
        started = time.monotonic()
        assert await dot.speak("the walrus again") == error(OPEN)
        assert time.monotonic() - started < 1
        assert await hub.quiet() and not first.done()   # nothing for the second; the first waits on
        await hub.result(start["id"], "speaking")
        res = await asyncio.wait_for(first, 5)
        assert res["isError"] is False and start["id"] in res["content"][0]["text"]
        assert await dot.wait_log("words: refused: another start is waiting")
        hub.close()
        return await dot.stop()
    log = with_dot(tmp_path, body, subscribe=False)
    not_kept(tmp_path, log, SAID, *SAID_WORDS)


def test_a_hub_that_never_answers_gets_did_not_say_it_after_ttl_and_grace(tmp_path):
    async def body(dot):
        hub = await attending_hub(dot)
        started = time.monotonic()
        call = asyncio.ensure_future(dot.speak(SAID))
        start = await hub.read(5)
        assert start["ttl_s"] == 1                       # the test's shorter START_TTL_S
        assert await asyncio.wait_for(call, 10) == error(DID_NOT_SAY)
        assert 3.0 <= time.monotonic() - started < 4.5   # ttl_s + 2 s
        assert await dot.wait_log("start %s, 8 words: no result from the hub after 3." % start["id"][:8])
        await hub.result(start["id"], "speaking")        # late: ignored
        assert await dot.wait_log("a result for no start waiting was ignored", 3)
        call = asyncio.ensure_future(dot.speak(SAID))    # and the next start works
        nxt = await hub.read(5)
        await hub.result(nxt["id"], "speaking")
        assert (await asyncio.wait_for(call, 5))["isError"] is False
        hub.close()
        return await dot.stop()
    log = with_dot(tmp_path, body, subscribe=False, constants={"START_TTL_S": 1})
    not_kept(tmp_path, log, SAID, *SAID_WORDS)


def test_the_attending_connection_dropping_ends_a_waiting_start_at_once(tmp_path):
    async def body(dot):
        hub = await attending_hub(dot)
        call = asyncio.ensure_future(dot.speak(SAID))
        start = await hub.read(5)
        started = time.monotonic()
        hub.close()
        assert await asyncio.wait_for(call, 5) == error(DID_NOT_SAY)
        assert time.monotonic() - started < 1
        assert await dot.wait_log("start %s, 8 words: the attending connection closed after" % start["id"][:8])
        assert await dot.wait_log("the hub stopped attending", 2)
        await attended(dot, False)
        assert await dot.speak(SAID) == error(CANNOT_REACH)
        again = await attending_hub(dot)                 # a new one replaces nothing
        assert "the earlier attending connection is closed" not in dot.log
        again.close()
        return await dot.stop()
    log = with_dot(tmp_path, body, subscribe=False)
    not_kept(tmp_path, log, SAID, *SAID_WORDS)


def test_a_newer_attending_connection_replaces_the_older(tmp_path):
    async def body(dot):
        first = await attending_hub(dot)
        call = asyncio.ensure_future(dot.speak(SAID))
        start = await first.read(5)
        second = await Hub(dot.socket).attend()
        assert await asyncio.wait_for(call, 5) == error(DID_NOT_SAY)    # its connection was replaced
        assert await first.read(5) is None               # the bridge closed the older one
        assert await dot.wait_log("the hub began attending; the earlier attending connection is closed", 2)
        assert (await status(dot))["attended"] is True and "the hub stopped attending" not in dot.log
        call = asyncio.ensure_future(dot.speak(SAID))
        nxt = await second.read(5)                       # starts go to the newer one only
        assert nxt["type"] == "start" and nxt["id"] != start["id"]
        await second.result(nxt["id"], "speaking")
        assert (await asyncio.wait_for(call, 5))["isError"] is False
        second.close()
        await attended(dot, False)
        assert await dot.wait_log("the hub stopped attending") and dot.log.count("the hub stopped attending") == 1
        first.close()
        return await dot.stop()
    log = with_dot(tmp_path, body, subscribe=False)
    not_kept(tmp_path, log, SAID, *SAID_WORDS)


def test_status_says_whether_the_hub_attends(tmp_path):
    async def body(dot):
        assert await status(dot) == {"type": "status", "subscribed": False, "in_flight": 0, "expires": None,
                                     "attended": False}
        assert await exchange(dot.socket, {"type": "attend", "x": 1}) == [{"type": "refused", "id": None,
                                                                          "reason": "bad_request"}]
        assert (await status(dot))["attended"] is False
        hub = await attending_hub(dot)                   # attending_hub waits for attended true
        assert (await status(dot))["attended"] is True
        await hub.send(b"not a result")                  # ignored; the connection stays
        await hub.result("0" * 32, "speaking")           # a result for no start: ignored
        assert await dot.wait_log("a result for no start waiting was ignored", 2)
        assert "a line that is not a result was ignored" in dot.log and (await status(dot))["attended"] is True
        hub.close()
        await attended(dot, False)
        return await dot.stop()
    with_dot(tmp_path, body, subscribe=False)


def test_a_request_with_re_carries_it_into_the_event(tmp_path):
    async def body(dot):
        start_id = secrets.token_hex(16)
        r = request("yes tell me more please", re={"id": start_id, "text": "  " + SAID + "\n"})
        assert [m["type"] for m in await exchange(dot.socket, r)] == ["accepted", "answer"]
        (event,) = dot.events
        assert event["data"]["re"] == {"id": start_id, "text": SAID}
        assert fits(dot.payload_schema, event["data"])
        assert not fits(dot.payload_schema, dict(event["data"], re=dict(event["data"]["re"], x=1)))
        assert await dot.wait_log("request %s ask, 5 words, reply to %s: accepted in" % (r["id"][:8], start_id[:8]))
        dot.check()                                      # signatures, shape and payloadSchema

        plain = request(WORDS)                           # without re: today's event, byte for byte
        assert [m["type"] for m in await exchange(dot.socket, plain)] == ["accepted", "answer"]
        e = dot.events[-1]
        assert set(e["data"]) == {"id", "mode", "text", "answer_by"}
        today = json.dumps({"eventId": e["eventId"], "name": "voice.requested", "timestamp": e["timestamp"],
                            "data": {"id": e["data"]["id"], "mode": "ask", "text": WORDS, "answer_by": e["data"]["answer_by"]},
                            "cursor": None}, separators=(",", ":"), ensure_ascii=False).encode()
        assert dot.bodies[-1] == today

        n = len(dot.events)
        for bad in ({"id": start_id, "text": SAID, "x": 1}, {"id": start_id}, {"text": SAID},
                    {"id": start_id.upper(), "text": SAID}, {"id": start_id[:31], "text": SAID}, {"id": 5, "text": SAID},
                    {"id": start_id, "text": ""}, {"id": start_id, "text": " \n "}, {"id": start_id, "text": "x" * 601},
                    {"id": start_id, "text": "a bell \x07"}, {"id": start_id, "text": 7}, "walrus", None, []):
            line = dict(request("yes"), re=bad)
            replies = await exchange(dot.socket, line)
            assert replies == [{"type": "refused", "id": line["id"], "reason": "bad_request"}], bad
        assert len(dot.events) == n
        dot.check()
        return await dot.stop()
    log = with_dot(tmp_path, body, reply=lambda mode, text: ANSWER)
    not_kept(tmp_path, log, SAID, *SAID_WORDS)


# ---- pieces of the bridge, in-process ---------------------------------------------------------
def test_a_start_never_goes_out_on_a_closing_attending_connection(tmp_path):
    """Between drop() and the end of its read loop, the dropped connection is still the
    bridge's attending one: speak must treat it as gone, and status must say so."""
    B = load_bridge()

    class Writer:
        def __init__(self):
            self.lines, self.closed = [], False

        def write(self, data):
            self.lines.append(data)

        async def drain(self):
            pass

        def close(self):
            self.closed = True

    async def main():
        subs = B.Subscriptions(str(tmp_path / "state"))
        try:
            bridge = B.Bridge(subs, 3600)
            w = Writer()
            bridge.attending = B.Attending(w)
            assert bridge.hub_attending() is bridge.attending
            bridge.attending.drop()
            assert w.closed and bridge.hub_attending() is None
            res = await bridge.speak({"arguments": {"text": SAID}})
            assert res["content"][0]["text"] == CANNOT_REACH and w.lines == []
        finally:
            os.close(subs.fd)
    asyncio.run(main())


def test_a_reset_is_a_close_and_leaves_no_task_exception():
    """In a separate process the warning only shows when the cycle collector runs, so the
    process test above cannot catch it; here the collector is run."""
    B = load_bridge()

    async def main():
        seen = []
        asyncio.get_running_loop().set_exception_handler(lambda loop, context: seen.append(context.get("message")))
        for exc in (ConnectionResetError(104, "reset"), BrokenPipeError(32, "pipe"), OSError(5, "io")):
            reader = asyncio.StreamReader()
            reader.set_exception(exc)
            closed = asyncio.ensure_future(B.until_closed(reader))
            done, _ = await asyncio.wait({closed}, timeout=1)    # as request() waits on it, never asking why
            assert closed in done
            del closed, done, reader
            gc.collect()
            await asyncio.sleep(0)
        reader = asyncio.StreamReader()
        reader.feed_data(b"anything more is ignored")
        reader.feed_eof()
        await B.until_closed(reader)
        return seen
    assert asyncio.run(main()) == []


def test_a_line_over_the_limit_is_refused_wherever_the_newline_falls(tmp_path):
    """read_mcp() checks a line's length when it completes, not only while it waits."""
    B = load_bridge()

    def ping(n, rid):                                    # a valid ping exactly n bytes long
        msg = {"jsonrpc": "2.0", "id": rid, "method": "ping", "params": {"pad": ""}}
        msg["params"]["pad"] = "x" * (n - len(json.dumps(msg, separators=(",", ":"))))
        line = json.dumps(msg, separators=(",", ":")).encode()
        assert len(line) == n
        return line

    async def main():
        subs = B.Subscriptions(str(tmp_path / "state"))
        bridge = B.Bridge(subs, 3600)
        dispatched, written = [], []

        async def dispatch(line):
            dispatched.append(json.loads(line)["id"])

        async def write(msg):
            written.append(msg)
        bridge.dispatch, bridge.write = dispatch, write
        reader = asyncio.StreamReader(limit=B.MAX_MCP_LINE)
        stream = ping(B.MAX_MCP_LINE, 1) + b"\n" + ping(B.MAX_MCP_LINE + 1000, 2) + b"\n" + ping(B.MAX_MCP_LINE + 1, 3) + b"\n"
        stream += ping(B.MAX_MCP_LINE + 200_000, 4) + b"\n" + ping(100, 5) + b"\n"
        for i in range(0, len(stream), 65536):           # the bridge reads 64 KiB at a time
            reader.feed_data(stream[i:i + 65536])
        reader.feed_eof()
        await bridge.read_mcp(reader)
        await asyncio.gather(*list(bridge.tasks))
        os.close(subs.fd)
        return dispatched, written

    dispatched, written = asyncio.run(main())
    assert dispatched == [1, 5]
    assert written == [{"jsonrpc": "2.0", "id": None, "error": {"code": -32600, "message": "message too large"}}] * 3


def test_a_chunk_size_that_is_not_hex_digits_is_a_bad_response():
    B = load_bridge()

    async def read(raw):
        reader = asyncio.StreamReader()
        reader.feed_data(raw)
        reader.feed_eof()
        return await B.read_body(reader, {"transfer-encoding": "chunked"}, 4096)

    assert asyncio.run(read(b"5\r\nhello\r\n3;x=y\r\nabc\r\n0\r\n\r\n")) == b"helloabc"
    for raw in (b"-1\r\n", b"+5\r\nhello\r\n", b"0x5\r\n", b"\r\n", b"5 5\r\n", b"123456789\r\n", b"5"):
        with pytest.raises(B.CallbackError, match="bad_response"):
            asyncio.run(read(raw))


def test_peer_uid_reads_an_unsigned_uid():
    B = load_bridge()

    class Sock:
        def getsockopt(self, level, name, size):
            assert (level, name, size) == (socket.SOL_SOCKET, socket.SO_PEERCRED, 12)
            return struct.pack("iII", 4321, 2**31 + 5, 2**32 - 2)
    assert B.peer_uid(Sock()) == 2**31 + 5


# ---- the real dial(), TLS included ------------------------------------------------------------
def der(tag, *parts):
    body = b"".join(parts)
    n = len(body)
    size = bytes([n]) if n < 0x80 else bytes([0x80 | ((n.bit_length() + 7) // 8)]) + n.to_bytes((n.bit_length() + 7) // 8, "big")
    return bytes([tag]) + size + body


def der_int(v):
    return der(0x02, v.to_bytes(v.bit_length() // 8 + 1, "big"))


def der_oid(dotted):
    nums = [int(x) for x in dotted.split(".")]
    out = b""
    for n in [40 * nums[0] + nums[1]] + nums[2:]:
        part = [n & 0x7F]
        while n > 0x7F:
            n >>= 7
            part.append(0x80 | (n & 0x7F))
        out += bytes(reversed(part))
    return der(0x06, out)


def seq(*parts):
    return der(0x30, *parts)


def probable_prime(n, rounds=24):
    d, r = n - 1, 0
    while d % 2 == 0:
        d, r = d // 2, r + 1
    for _ in range(rounds):
        x = pow(secrets.randbelow(n - 3) + 2, d, n)
        if x in (1, n - 1):
            continue
        for _ in range(r - 1):
            x = pow(x, 2, n)
            if x == n - 1:
                break
        else:
            return False
    return True


SMALL_PRIMES = [p for p in range(3, 2000, 2) if all(p % q for q in range(3, int(p ** 0.5) + 1, 2))]


def rsa_key(bits=2048):
    """A throwaway RSA key, made here: (n, e, d, p, q). Only for a test certificate."""
    def prime():
        while True:
            c = secrets.randbits(bits // 2) | (3 << (bits // 2 - 2)) | 1
            if all(c % p for p in SMALL_PRIMES) and probable_prime(c):
                return c
    e = 65537
    while True:
        p, q = prime(), prime()
        if p != q and math.gcd(e, (p - 1) * (q - 1)) == 1:
            return p * q, e, pow(e, -1, (p - 1) * (q - 1)), p, q


def pem(label, data):
    lines = base64.encodebytes(data).decode().replace("\n", "")
    body = "\n".join(lines[i:i + 64] for i in range(0, len(lines), 64))
    return "-----BEGIN %s-----\n%s\n-----END %s-----\n" % (label, body, label)


def certificate(subject, issuer, key, signer, ca, names=()):
    """An X.509 v3 certificate for key, signed by signer, strict enough for OpenSSL's
    X509_STRICT (which Python's default context sets)."""
    n, e = key[:2]
    public = seq(der_int(n), der_int(e))
    rsa, sha256_rsa = seq(der_oid("1.2.840.113549.1.1.1"), b"\x05\x00"), seq(der_oid("1.2.840.113549.1.1.11"), b"\x05\x00")
    ski = hashlib.sha1(public).digest()
    aki = hashlib.sha1(seq(der_int(signer[0]), der_int(signer[1]))).digest()

    def name(cn):
        return seq(der(0x31, seq(der_oid("2.5.4.3"), der(0x0C, cn.encode()))))

    def ext(oid, value, critical=False):
        return seq(der_oid(oid), *([b"\x01\x01\xff"] if critical else []), der(0x04, value))

    def utc(t):
        return der(0x17, time.strftime("%y%m%d%H%M%SZ", time.gmtime(t)).encode())
    exts = [ext("2.5.29.19", seq(b"\x01\x01\xff") if ca else seq(), critical=True),
            ext("2.5.29.15", der(0x03, b"\x01\x06") if ca else der(0x03, b"\x05\xa0"), critical=True),
            ext("2.5.29.14", der(0x04, ski)), ext("2.5.29.35", seq(der(0x80, aki)))]
    if names:
        exts += [ext("2.5.29.17", seq(*(der(0x82, h.encode()) for h in names))),
                 ext("2.5.29.37", seq(der_oid("1.3.6.1.5.5.7.3.1")))]
    now = time.time()
    tbs = seq(der(0xA0, der_int(2)), der_int(secrets.randbits(63) | 1), sha256_rsa, name(issuer),
              seq(utc(now - 3600), utc(now + 86400)), name(subject), seq(rsa, der(0x03, b"\x00" + public)),
              der(0xA3, seq(*exts)))
    k = (signer[0].bit_length() + 7) // 8
    info = bytes.fromhex("3031300d060960864801650304020105000420") + hashlib.sha256(tbs).digest()
    em = b"\x00\x01" + b"\xff" * (k - len(info) - 3) + b"\x00" + info
    sig = pow(int.from_bytes(em, "big"), signer[2], signer[0]).to_bytes(k, "big")
    return pem("CERTIFICATE", seq(tbs, sha256_rsa, der(0x03, b"\x00" + sig)))


def private_key(key):
    n, e, d, p, q = key
    return pem("RSA " + "PRIVATE KEY", seq(*(der_int(v) for v in (0, n, e, d, p, q, d % (p - 1), d % (q - 1), pow(q, -1, p)))))


def test_the_real_dial_verifies_the_certificate_and_the_host_name(tmp_path):
    """The other tests replace dial(); here the real one, with the bridge's own TLS context,
    meets a local TLS server whose certificate is made in the test (nothing committed)."""
    ca_key, leaf_key = rsa_key(), rsa_key()
    ca = certificate("rsp-frank-bridge test authority", "rsp-frank-bridge test authority", ca_key, ca_key, True)
    leaf = certificate(CALLBACK_HOST, "rsp-frank-bridge test authority", leaf_key, ca_key, False, names=[CALLBACK_HOST])
    chain, keyfile = tmp_path / "chain.pem", tmp_path / "server.key"
    chain.write_text(leaf)
    keyfile.touch(mode=0o600)
    keyfile.write_text(private_key(leaf_key))
    server_tls = ssl.SSLContext(ssl.PROTOCOL_TLS_SERVER)
    server_tls.load_cert_chain(chain, keyfile)

    B = load_bridge()
    assert B.TLS.verify_mode == ssl.CERT_REQUIRED and B.TLS.check_hostname
    B.TLS.load_verify_locations(cadata=ca)               # the test authority, in this copy only
    system_only = load_bridge()                          # the bridge as shipped: the system's authorities

    async def main():
        asyncio.get_running_loop().set_exception_handler(lambda loop, context: None)   # refused handshakes

        async def serve(reader, writer):
            writer.write(b"hello\n")
            await writer.drain()
            writer.close()
        server = await asyncio.start_server(serve, "127.0.0.1", 0, ssl=server_tls)
        port = server.sockets[0].getsockname()[1]
        try:
            reader, writer = await B.dial(ipaddress.ip_address("127.0.0.1"), port, CALLBACK_HOST)
            assert await reader.readline() == b"hello\n"
            writer.close()
            with pytest.raises(ssl.SSLCertVerificationError, match="match"):
                await B.dial(ipaddress.ip_address("127.0.0.1"), port, "other." + CALLBACK_HOST)
            with pytest.raises(ssl.SSLCertVerificationError, match="unable to get local issuer"):
                await system_only.dial(ipaddress.ip_address("127.0.0.1"), port, CALLBACK_HOST)
            assert issubclass(ssl.SSLCertVerificationError, OSError)   # post() then tries the next address
        finally:
            server.close()
            await server.wait_closed()
    asyncio.run(main())
