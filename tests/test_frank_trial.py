"""tools/bin/rsp-frank-trial against an in-process rsp-hub and a stand-in Dot: timed answered
trials and their summary, a trial that times out while a late reply for it arrives, a hub
without Frank, a wrong token, a hub that closes the connection mid-trial, --json; and output
that never carries the token, the prefetch text or (without --show-answers) the answers."""
import asyncio
import importlib.machinery
import importlib.util
import json
import re
import socket
import statistics
import subprocess
import sys
import time
import uuid
from pathlib import Path

import pytest

from test_rsp_hub import load_hub

TOOL = Path(__file__).resolve().parents[1] / "tools" / "bin" / "rsp-frank-trial"


def load_tool():
    name = f"rsp_frank_trial_test_{uuid.uuid4().hex}"
    loader = importlib.machinery.SourceFileLoader(name, str(TOOL))
    spec = importlib.util.spec_from_file_location(name, str(TOOL), loader=loader)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


class StandInDot:
    """Answers each direct request after the delay set for it; counts passive requests."""

    def __init__(self, delays=()):
        self.delays, self.prompts, self.contributions = list(delays), [], 0

    async def request(self, prompt, expires_at):
        self.prompts.append(prompt)
        n = len(self.prompts)
        await asyncio.sleep(self.delays[n - 1] if n <= len(self.delays) else 0.05)
        return {"kind": "answer", "text": "Answer canary %d." % n}

    async def contribute(self, topics, expires_at):
        self.contributions += 1
        return {"kind": "none"}


class Setup:
    """A hub with a private prefetch, its token, and what it was sent."""

    def __init__(self, monkeypatch, tmp_path, dot):
        pytest.importorskip("websockets")
        self.token = "test-token-" + uuid.uuid4().hex
        self.token_file = tmp_path / "hub-token-for-trial"
        self.token_file.write_text(self.token + "\n")
        H = load_hub(monkeypatch, tmp_path, HUB_TOKEN_FILE=str(self.token_file))
        self.hub = H.Hub(ha=None, agents=[], tips=lambda f: [], dot=dot)
        self.place = "Prefetch-canary-" + uuid.uuid4().hex[:8]
        self.hub.facts = {"personal": ["The person is at %s." % self.place]}
        assert self.place in self.hub.prefetch_text()
        self.seen = []
        on_message = self.hub.on_message

        async def spy(ws, m):
            self.seen.append(m)
            if m.get("type") == "frank":
                await self.on_frank(ws, m)
            await on_message(ws, m)

        self.hub.on_message = spy

    async def on_frank(self, ws, m):
        pass

    def run(self, *args, token_file=None):
        """Serve the hub here and run the tool against it; return (exit, stdout, stderr, seconds)."""
        from websockets.asyncio.server import serve

        async def main():
            async with serve(self.hub.serve_client, "127.0.0.1", 0) as server:
                url = "ws://127.0.0.1:%d" % server.sockets[0].getsockname()[1]
                return await run_tool("--hub", url, "--token-file", str(token_file or self.token_file), *args)

        return asyncio.run(main())

    def assert_private(self, text, answers=False):
        assert self.token not in text
        assert self.place not in text
        assert ("Answer canary" in text) is answers


async def run_tool(*args, timeout=60):
    started = time.monotonic()
    proc = await asyncio.create_subprocess_exec(sys.executable, "-B", str(TOOL), *args,
                                                stdout=asyncio.subprocess.PIPE, stderr=asyncio.subprocess.PIPE)
    out, err = await asyncio.wait_for(proc.communicate(), timeout)
    return proc.returncode, out.decode(), err.decode(), time.monotonic() - started


TRIAL = re.compile(r"^trial (\d+)/(\d+)  (ask |tell) +([\d.]+) s  (.*)$")
SUMMARY = re.compile(r"^(\d+) trials, (\d+) answered(?:; median ([\d.]+) s, min ([\d.]+) s, max ([\d.]+) s)?$")


def trials(out):
    return [TRIAL.match(l).groups() for l in out.splitlines() if TRIAL.match(l)]


def test_five_answered_trials_and_the_summary(monkeypatch, tmp_path):
    delays = [0.3, 0.1, 0.5, 0.2, 0.4]
    t = Setup(monkeypatch, tmp_path, StandInDot(delays))
    code, out, err, _ = t.run("-n", "5", "--gap", "0", "--wait", "10")
    assert code == 0, err
    rows = trials(out)
    assert [(n, total, mode.strip(), said) for n, total, mode, _, said in rows] == \
        [(str(i), "5", "ask", "answer") for i in range(1, 6)]
    seconds = [float(s) for _, _, _, s, _ in rows]
    for took, delay in zip(seconds, delays):
        assert delay <= took < delay + 0.5                # send to the matching reply
    (summary,) = [SUMMARY.match(l).groups() for l in out.splitlines() if SUMMARY.match(l)]
    assert summary == ("5", "5", "%.2f" % sorted(seconds)[2], "%.2f" % min(seconds), "%.2f" % max(seconds))
    # the built-in questions, in order; only frank requests reached the hub: no session, no heard text
    questions = load_tool().QUESTIONS
    assert all(json.dumps(q) in p for q, p in zip(questions, t.hub.dot.prompts, strict=True))
    assert [m["type"] for m in t.seen] == ["frank"] * 5 and {m["mode"] for m in t.seen} == {"ask"}
    assert t.hub.dot.contributions == 0 and not t.hub.sessions
    t.assert_private(out + err)



def test_asks_and_tells_are_used_in_turn_and_answers_shown_when_asked(monkeypatch, tmp_path):
    t = Setup(monkeypatch, tmp_path, StandInDot())
    code, out, err, _ = t.run("-n", "3", "--gap", "0", "--wait", "10", "--ask", "first question",
                              "--tell", "a note to keep", "--show-answers")
    assert code == 0, err
    assert [(m["mode"], m["text"]) for m in t.seen] == [("ask", "first question"), ("tell", "a note to keep"),
                                                        ("ask", "first question")]
    assert [(mode.strip(), said) for _, _, mode, _, said in trials(out)] == \
        [("ask", "answer: Answer canary 1."), ("tell", "answer: Answer canary 2."), ("ask", "answer: Answer canary 3.")]
    t.assert_private(out + err, answers=True)


class NothingOnSecond(StandInDot):
    async def request(self, prompt, expires_at):
        answer = await super().request(prompt, expires_at)
        return {"kind": "none"} if len(self.prompts) == 2 else answer


def test_the_hubs_error_sentence_is_the_trials_result(monkeypatch, tmp_path):
    t = Setup(monkeypatch, tmp_path, NothingOnSecond())
    code, out, err, _ = t.run("-n", "3", "--gap", "0", "--wait", "10")
    assert code == 1, err
    assert [said for *_, said in trials(out)] == ["answer", "Frank had nothing to say about that.", "answer"]
    assert "3 trials, 2 answered" in out
    t.assert_private(out + err)


class FirstTimesOut(StandInDot):
    """The first request is answered only once the second has arrived, so its late reply
    reaches the tool while the tool waits for the second; the second is answered after it."""

    def __init__(self):
        super().__init__()
        self.second, self.first_done = asyncio.Event(), asyncio.Event()

    async def request(self, prompt, expires_at):
        self.prompts.append(prompt)
        n = len(self.prompts)
        if n == 1:
            await self.second.wait()
            self.first_done.set()
            return {"kind": "answer", "text": "Stale answer for trial one."}
        if n == 2:
            self.second.set()
            await self.first_done.wait()
            await asyncio.sleep(0.3)
        return {"kind": "answer", "text": "Answer canary %d." % n}


def test_a_trial_that_times_out_and_a_late_reply_for_it_is_ignored(monkeypatch, tmp_path):
    t = Setup(monkeypatch, tmp_path, FirstTimesOut())
    code, out, err, _ = t.run("-n", "3", "--gap", "0", "--wait", "1", "--show-answers")
    assert code == 1, err
    first, second, third = trials(out)
    assert first[4] == "no reply within 1 s" and 1.0 <= float(first[3]) < 1.5
    assert second[4] == "answer: Answer canary 2." and 0.3 <= float(second[3]) < 0.8
    assert third[4] == "answer: Answer canary 3."
    assert "Stale answer" not in out
    (summary,) = [SUMMARY.match(l).groups() for l in out.splitlines() if SUMMARY.match(l)]
    answered = [float(second[3]), float(third[3])]          # the timed-out trial is left out
    assert summary == ("3", "2", "%.2f" % round(statistics.median(answered), 2),
                       "%.2f" % min(answered), "%.2f" % max(answered))
    assert float(summary[4]) < float(first[3])


@pytest.mark.parametrize("where", ["prefetch", "reply"])
@pytest.mark.parametrize("as_json", [False, True])
def test_a_hub_without_frank_exits_3(monkeypatch, tmp_path, where, as_json):
    t = Setup(monkeypatch, tmp_path, None if where == "prefetch" else StandInDot())
    if where == "reply":
        async def unplug(ws, m):                          # Frank goes away after the hello
            t.hub.dot = None
        t.on_frank = unplug
    code, out, err, _ = t.run("-n", "3", "--gap", "0", "--wait", "10", *(["--json"] if as_json else []))
    assert code == 3
    assert len(t.seen) == (0 if where == "prefetch" else 1)
    if as_json:
        report = json.loads(out)
        assert report["exit"] == 3 and "Frank is not connected" in report["error"] and report["answered"] == 0
    else:
        assert "Frank is not connected" in err and "trials" not in out
    t.assert_private(out + err)


def test_a_wrong_token_or_no_hub_exits_2(monkeypatch, tmp_path):
    t = Setup(monkeypatch, tmp_path, StandInDot())
    wrong = tmp_path / "wrong-token"
    wrong.write_text("wrong-" + uuid.uuid4().hex)
    code, out, err, _ = t.run("-n", "1", token_file=wrong)
    assert code == 2 and "refused the token" in err and out == ""
    assert wrong.read_text() not in out + err and not t.seen
    t.assert_private(out + err)

    code, out, err, _ = t.run("-n", "1", token_file=tmp_path / "missing")
    assert code == 2 and "cannot read the token file" in err

    with socket.socket() as s:                            # a port with nothing listening
        s.bind(("127.0.0.1", 0))
        port = s.getsockname()[1]
    code, out, err, _ = asyncio.run(run_tool("--hub", "ws://127.0.0.1:%d" % port, "--token-file", str(t.token_file)))
    assert code == 2 and "cannot connect" in err
    t.assert_private(out + err)


@pytest.mark.parametrize("option", [("--wait", "nan"), ("--gap", "nan"), ("--wait", "inf"), ("--gap", "inf"),
                                    ("--wait", "0"), ("--gap", "-1"), ("-n", "0")])
def test_numbers_out_of_range_are_refused_before_anything_else(tmp_path, option):
    # Refused by the usage check; otherwise the missing token file would be the error.
    code, out, err, _ = asyncio.run(run_tool("--hub", "ws://127.0.0.1:9", "--token-file", str(tmp_path / "none"), *option))
    assert code == 2 and "usage:" in err and "cannot" not in err and out == ""


def test_a_hub_that_closes_at_once_gets_a_clear_message(tmp_path):
    websockets = pytest.importorskip("websockets")
    from websockets.asyncio.server import serve
    T = load_tool()
    token_file = tmp_path / "token"
    token_file.write_text("test-" + uuid.uuid4().hex)

    async def shut(ws):
        await ws.close(1011, "going away")

    async def main():
        async with serve(shut, "127.0.0.1", 0) as server:
            url = "ws://127.0.0.1:%d" % server.sockets[0].getsockname()[1]
            async with websockets.connect(url) as ws:
                await ws.wait_closed()                    # closed before the hello is sent
                with pytest.raises(T.Failed, match="closed the connection before it answered the hello"):
                    await T.greet(ws, token_file.read_text())
            return await run_tool("--hub", url, "--token-file", str(token_file))

    code, out, err, _ = asyncio.run(main())
    assert code == 2 and "closed the connection before it answered the hello (code 1011, going away)" in err
    assert token_file.read_text() not in out + err


def test_a_hub_that_closes_mid_trial_ends_the_run(monkeypatch, tmp_path):
    t = Setup(monkeypatch, tmp_path, StandInDot([0.1, 30]))

    async def close_on_second(ws, m):
        if len(t.seen) == 2:
            await ws.close()
    t.on_frank = close_on_second
    code, out, err, took = t.run("-n", "3", "--gap", "0", "--wait", "30")
    assert code == 2 and "closed the connection during trial 2" in err
    assert took < 10                                      # a clear message, not a hang
    assert [said for *_, said in trials(out)] == ["answer"] and "1 trials, 1 answered" in out
    t.assert_private(out + err)


@pytest.mark.parametrize("show", [False, True])
def test_json_gives_the_trials_and_summary_as_one_object(monkeypatch, tmp_path, show):
    t = Setup(monkeypatch, tmp_path, StandInDot([0.2, 0.1]))
    code, out, err, _ = t.run("-n", "2", "--gap", "0", "--wait", "10", "--json", *(["--show-answers"] if show else []))
    assert code == 0, err
    assert len(out.splitlines()) == 1 and err == ""
    report = json.loads(out)
    assert {k: report[k] for k in ("count", "answered", "error", "exit")} == {"count": 2, "answered": 2, "error": None, "exit": 0}
    seconds = [r["seconds"] for r in report["trials"]]
    assert report["min"] == min(seconds) and report["max"] == max(seconds)
    assert report["median"] == round(sum(seconds) / 2, 2)
    assert [(r["n"], r["mode"], r["answered"]) for r in report["trials"]] == [(1, "ask", True), (2, "ask", True)]
    assert [r.get("answer") for r in report["trials"]] == (["Answer canary 1.", "Answer canary 2."] if show else [None, None])
    t.assert_private(out + err, answers=show)


def test_help_exits_0():
    res = subprocess.run([sys.executable, "-B", str(TOOL), "--help"], capture_output=True, text=True, timeout=30)
    assert res.returncode == 0 and "--show-answers" in res.stdout
