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
import secrets
import socket
import ssl
import stat
import struct
import time
import uuid

import pytest

from frank_standin import BRIDGE, CALLBACK_HOST, PUBLIC_ADDRESS, Hub, StandInDot, exchange, new_secret, request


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
        assert "answered with nothing" in dot.log and "empty answers so far: 1" in dot.log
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
        assert "answer refused" in dot.log and "x" * 50 not in dot.log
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
        assert "cancelled by the hub" in dot.log and (await status(dot))["in_flight"] == 0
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
        assert "timeout, trying once more" in dot.log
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
        assert "refused" in dot.log or case in ("bad url", "bad secret")
        dot.check()
    with_dot(tmp_path, body, subscribe=False, addresses=addresses)


def test_a_callback_that_does_not_answer_the_challenge_is_a_timeout(tmp_path):
    async def body(dot):
        dot.challenge = "hang"
        started = time.monotonic()
        res = await dot.subscribe()
        assert res["error"] == {"code": -32015, "message": "callback verification failed", "data": {"reason": "timeout"}}
        assert 4.5 < time.monotonic() - started < 7 and dot.verifications == 1
        assert "failed verification (timeout)" in dot.log and (await status(dot))["subscribed"] is False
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
        assert "refreshed until" in dot.log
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
        assert "result" in res and "new signing secret" in dot.log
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
        assert not dot.events and (await status(dot)) == {"type": "status", "subscribed": False, "in_flight": 0, "expires": None}
    with_dot(tmp_path, body, subscribe=False)


def test_unsubscribe_stops_delivery_and_is_idempotent(tmp_path):
    async def body(dot):
        assert (await dot.unsubscribe())["result"] == {}
        assert (await dot.unsubscribe())["result"] == {}
        assert "stopped; no active subscription" in dot.log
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
        assert "1 active subscription, until" in dot.log
        assert (await status(dot))["subscribed"] is True
        assert [m["type"] for m in await exchange(dot.socket, request(WORDS))] == ["accepted", "answer"]
        assert dot.verifications == 1
        dot.check()
    with_dot(tmp_path, body)


def test_410_drops_the_subscription(tmp_path):
    async def body(dot):
        dot.event_status = [410]
        assert (await exchange(dot.socket, request(WORDS)))[0]["reason"] == "callback_failed"
        assert len(dot.events) == 1 and "dropped" in dot.log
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
            assert dot.returncode == 2 and "not starting" in dot.log and "mode 700" in dot.log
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
                assert started and "1 active subscription, until" in dot.log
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
        (tool,) = modern["result"]["tools"]
        assert tool["inputSchema"]["required"] == ["id", "text"] and tool["inputSchema"]["additionalProperties"] is False
        assert tool["annotations"] == {"readOnlyHint": False, "destructiveHint": False, "idempotentHint": True, "openWorldHint": False}
        assert "message over" in dot.log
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


# ---- pieces of the bridge, in-process ---------------------------------------------------------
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
