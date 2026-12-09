"""StandInDot plays ChatGPT and Frank (the person's Dot) for hub/rsp-frank-bridge, so tests run
the real bridge process end to end with no ChatGPT and no network.

The bridge runs as a subprocess through a small launcher that loads hub/rsp-frank-bridge as a
module and replaces only its resolve() and dial(): the callback's host name resolves to the
addresses the test chooses, and a dial to one of those addresses connects in plain TCP to the
stand-in's callback server on 127.0.0.1. Every callback check in the bridge stays on (https,
domain, port, public address, no redirects); nothing in the bridge can switch them off.

    dot = StandInDot(tmp_path, reply=lambda mode, text: "Two meetings today.")
    assert await dot.start()        # the callback server, then the bridge (False if it exits)
    await dot.subscribe()           # initialize, events/list, tools/list, events/subscribe
    hub_socket = dot.socket         # what the hub's HUB_FRANK_BRIDGE names
    ...                             # each delivered event is checked, then answered with one
                                    # tools/call answer: reply(mode, text) gives the text
    log = await dot.stop()          # closes the bridge's stdin; returns its stderr
    dot.check()                     # AssertionError on a bad signature or any protocol slip

reply(mode, text) returns the answer text ("" when Frank cannot help) or None to leave the
request unanswered; answer_delay waits before the call. dot.events holds the delivered events
(dot.bodies their raw bytes), each checked against the payloadSchema events/list published;
dot.calls the answer calls with their results. dot.speak(text) calls the speak tool.

Hub(path) is the hub's end of the socket: one request per connection, or, after attend(), the
connection the hub keeps open, where read() gives a start and result() answers it.
constants={"START_TTL_S": 1} makes the launcher shorten a bridge constant for one test.
"""
import asyncio
import base64
import datetime
import hashlib
import hmac
import json
import os
import secrets
import shutil
import sys
import tempfile
import time
from pathlib import Path

BRIDGE = Path(__file__).resolve().parents[1] / "hub" / "rsp-frank-bridge"
CALLBACK_HOST = "events.chatgpt.com"
PUBLIC_ADDRESS = "8.8.8.8"          # resolve() answers with it; nothing ever connects to it

LAUNCHER = r'''
import asyncio, importlib.machinery, importlib.util, ipaddress, json, sys
path, port, table = sys.argv[1], int(sys.argv[2]), json.loads(sys.argv[3])
constants = json.loads(sys.argv[4]) if len(sys.argv) > 4 else {}
loader = importlib.machinery.SourceFileLoader("rsp_frank_bridge", path)
spec = importlib.util.spec_from_file_location("rsp_frank_bridge", path, loader=loader)
bridge = importlib.util.module_from_spec(spec)
spec.loader.exec_module(bridge)

async def resolve(host):                       # the test's DNS
    return [ipaddress.ip_address(a) for a in table.get(host, [])]

async def dial(ip, dial_port, host):           # the stand-in, for a resolved address only
    if str(ip) not in table.get(host, []) or dial_port != 443:
        raise OSError("dialled an address that was not resolved")
    return await asyncio.open_connection("127.0.0.1", port)

bridge.resolve, bridge.dial = resolve, dial
for name, value in constants.items():          # a shorter wait for one test; no setting does this
    assert isinstance(getattr(bridge, name), (int, float)), name
    setattr(bridge, name, value)
sys.exit(bridge.main([]))
'''


def new_secret(size=32):
    return "whsec_" + base64.b64encode(secrets.token_bytes(size)).decode()


def sign(secret, msg_id, stamp, body):
    """Standard Webhooks v1, written independently of the bridge."""
    key = base64.b64decode(secret[len("whsec_"):])
    digest = hmac.new(key, msg_id.encode() + b"." + stamp.encode() + b"." + body, hashlib.sha256).digest()
    return "v1," + base64.b64encode(digest).decode()


class StandInDot:
    def __init__(self, workdir, reply=None, *, host=CALLBACK_HOST, addresses=(PUBLIC_ADDRESS,), env=None,
                 constants=None):
        self.dir = Path(workdir)
        self.state = self.dir / "bridge-state"
        run = self.dir / "run"
        if len(str(run / "hub.sock")) > 100:       # Unix socket paths are short
            run = Path(tempfile.mkdtemp(prefix="rfb-"))
            self.cleanup = run
        else:
            self.cleanup = None
        self.socket = run / "hub.sock"
        self.reply = reply if reply is not None else (lambda mode, text: "Stand-in answer.")
        self.answer_delay = 0.0
        self.host, self.table = host, {host: list(addresses)}
        self.path = "/mcp-events/" + secrets.token_urlsafe(18)
        self.url = "https://%s%s" % (host, self.path)
        self.paths = {self.path}            # callback paths of every subscription made
        self.secret = new_secret()
        self.keys = [self.secret]           # every one of these must sign each request
        self.challenge = "echo"             # echo / wrong / redirect / error / hang (never answers)
        self.hang = False                   # the callback takes events but never answers
        self.event_status = []              # statuses for the next events (then 200)
        self.env = dict(env or {})
        self.constants = dict(constants or {})
        self.payload_schema = None          # from events/list; every event's data must fit it
        self.instructions = None            # the instructions initialize gave
        self.sub_id = None
        self.events, self.calls, self.problems, self.posts = [], [], [], []
        self.bodies, self.speaks = [], []
        self.verifications = 0
        self.proc, self.server, self.returncode = None, None, None
        self.stderr = bytearray()
        self.pending, self.next_id, self.tasks = {}, 0, set()
        self.shook = False

    # -- the bridge process
    async def start(self, timeout=10):
        if self.server is None:
            self.server = await asyncio.start_server(self.http, "127.0.0.1", 0)
        port = self.server.sockets[0].getsockname()[1]
        env = dict(os.environ, FRANK_BRIDGE_STATE=str(self.state), FRANK_BRIDGE_SOCKET=str(self.socket), **self.env)
        self.proc = await asyncio.create_subprocess_exec(
            sys.executable, "-B", "-c", LAUNCHER, str(BRIDGE), str(port), json.dumps(self.table), json.dumps(self.constants),
            stdin=asyncio.subprocess.PIPE, stdout=asyncio.subprocess.PIPE, stderr=asyncio.subprocess.PIPE, env=env)
        self.stderr.clear()
        self.shook, self.returncode = False, None
        self.readers = [asyncio.ensure_future(self.read_stdout()), asyncio.ensure_future(self.read_stderr())]
        return await self.wait_log("waiting for ChatGPT", timeout)

    async def wait_log(self, text, timeout=10):
        """True once the bridge has logged text; False if it exited without it, or after timeout s.
        Its log comes through a pipe, so a line can arrive after an answer the bridge sent later
        on its socket: check what it logged with this, not by reading self.log at once."""
        end = time.monotonic() + timeout
        while text.encode() not in self.stderr:
            if self.proc.returncode is not None:      # all it wrote is read once the readers end
                await asyncio.wait(self.readers, timeout=max(0.05, end - time.monotonic()))
                self.returncode = self.proc.returncode
                return text.encode() in self.stderr
            if time.monotonic() > end:
                return False
            await asyncio.sleep(0.02)
        return True

    async def stop(self, timeout=10):
        """Close the bridge's stdin (the tunnel going away); return what it logged."""
        if self.proc is None:
            return ""
        if self.proc.returncode is None:
            self.proc.stdin.close()
            try:
                await asyncio.wait_for(self.proc.wait(), timeout)
            except asyncio.TimeoutError:
                self.proc.kill()
                await self.proc.wait()
                self.problems.append("the bridge did not exit when its stdin closed")
        await asyncio.gather(*self.readers, return_exceptions=True)
        self.returncode = self.proc.returncode
        return self.log

    async def close(self):
        await self.stop()
        for t in list(self.tasks):
            t.cancel()
        if self.server is not None:
            self.server.close()
        if self.cleanup:
            shutil.rmtree(self.cleanup, ignore_errors=True)

    @property
    def log(self):
        return self.stderr.decode("utf-8", "replace")

    async def read_stderr(self):
        while chunk := await self.proc.stderr.read(4096):
            self.stderr += chunk

    async def read_stdout(self):
        while line := await self.proc.stdout.readline():
            try:
                msg = json.loads(line)
            except ValueError:
                msg = None
            if not isinstance(msg, dict) or msg.get("jsonrpc") != "2.0":
                self.problems.append("stdout carried something other than JSON-RPC")
                continue
            future = self.pending.pop(msg.get("id"), None)
            if future is not None and not future.done():
                future.set_result(msg)
            elif msg.get("id") is not None:
                self.problems.append("a response to no request")
            else:
                self.unsolicited = msg

    # -- ChatGPT's side of MCP
    async def send_line(self, raw):
        self.proc.stdin.write(raw if raw.endswith(b"\n") else raw + b"\n")
        await self.proc.stdin.drain()

    async def rpc(self, method, params=None, timeout=15):
        self.next_id += 1
        rid = self.next_id
        future = asyncio.get_running_loop().create_future()
        self.pending[rid] = future
        msg = {"jsonrpc": "2.0", "id": rid, "method": method}
        if params is not None:
            msg["params"] = params
        await self.send_line(json.dumps(msg).encode())
        return await asyncio.wait_for(future, timeout)

    async def handshake(self):
        init = await self.rpc("initialize", {"protocolVersion": "2025-03-26", "capabilities": {},
                                             "clientInfo": {"name": "stand-in", "version": "1"}})
        assert init["result"]["capabilities"] == {"tools": {}, "events": {}}, init
        self.instructions = init["result"].get("instructions")
        await self.send_line(b'{"jsonrpc":"2.0","method":"notifications/initialized"}')
        events = (await self.rpc("events/list", {}))["result"]["events"]
        assert [e["name"] for e in events] == ["voice.requested"] and events[0]["delivery"] == ["webhook"]
        self.payload_schema = events[0]["payloadSchema"]
        tools = (await self.rpc("tools/list", {}))["result"]["tools"]
        assert [t["name"] for t in tools] == ["answer", "speak"], tools
        self.shook = True

    def delivery(self, secret=None, url=None):
        out = {"mode": "webhook", "url": url or self.url}
        if secret is not False:
            out["secret"] = secret or self.secret
        return out

    async def subscribe(self, ttl_ms="default", secret=None, url=None, **extra):
        """events/subscribe; returns the JSON-RPC response. Remembers the subscription id."""
        if not self.shook:
            await self.handshake()
        if url:
            self.paths.add(url.split(self.host, 1)[-1])
        params = {"name": "voice.requested", "arguments": {}, "delivery": self.delivery(secret, url), "cursor": None, **extra}
        if ttl_ms != "default":
            params["ttlMs"] = ttl_ms
        res = await self.rpc("events/subscribe", params)
        if "result" in res:
            self.sub_id = res["result"]["id"]
        return res

    async def rotate(self):
        """Refresh with a new secret: deliveries must then carry both signatures."""
        old, self.secret = self.secret, new_secret()
        self.keys = [self.secret, old]
        return await self.subscribe()

    async def unsubscribe(self, url=None):
        return await self.rpc("events/unsubscribe", {"name": "voice.requested", "arguments": {},
                                                     "delivery": self.delivery(False, url)})

    async def answer(self, rid, text):
        res = await self.rpc("tools/call", {"name": "answer", "arguments": {"id": rid, "text": text}})
        self.calls.append((rid, text, res.get("result")))
        return res.get("result")

    async def speak(self, text, timeout=15):
        """tools/call speak; the tool result (or the JSON-RPC error response)."""
        res = await self.rpc("tools/call", {"name": "speak", "arguments": {"text": text}}, timeout)
        self.speaks.append((text, res.get("result")))
        return res.get("result", res)

    # -- the callback
    async def http(self, reader, writer):
        try:
            head = await asyncio.wait_for(reader.readuntil(b"\r\n\r\n"), 10)
            lines = head.decode("latin-1").split("\r\n")
            method, target, _ = lines[0].split(" ", 2)
            headers = {k.strip().lower(): v.strip() for k, _, v in (h.partition(":") for h in lines[1:] if h)}
            body = await reader.readexactly(int(headers.get("content-length", "0")))
            status, reply = self.receive(method, target, headers, body)
            verification = json.loads(body).get("type") == "verification"
            if (self.hang and status != 302 and not verification) or (self.challenge == "hang" and verification):
                await asyncio.sleep(60)
            if status == 302:
                head = "HTTP/1.1 302 Found\r\nLocation: https://other.chatgpt.com/x\r\nContent-Length: 0\r\nConnection: close\r\n\r\n"
                writer.write(head.encode())
            else:
                writer.write(("HTTP/1.1 %d X\r\nContent-Type: application/json\r\nContent-Length: %d\r\nConnection: close\r\n\r\n"
                              % (status, len(reply))).encode() + reply)
            await writer.drain()
        except (asyncio.IncompleteReadError, asyncio.TimeoutError, ConnectionError, ValueError) as e:
            self.problems.append("callback request unreadable (%s)" % type(e).__name__)
        finally:
            writer.close()

    def receive(self, method, target, headers, body):
        self.posts.append(headers)
        if method != "POST" or target not in self.paths or headers.get("host") != self.host:
            self.problems.append("callback request to the wrong place")
        if headers.get("content-type") != "application/json":
            self.problems.append("callback content type")
        msg_id, stamp = headers.get("webhook-id", ""), headers.get("webhook-timestamp", "")
        given = headers.get("webhook-signature", "").split(" ")
        for key in self.keys:
            want = sign(key, msg_id, stamp, body)
            if not any(hmac.compare_digest(want, g) for g in given):
                self.problems.append("bad signature")
                return 401, b"{}"
        if not stamp.isdigit() or abs(time.time() - int(stamp)) > 300:
            self.problems.append("stale or missing webhook-timestamp")
        if not headers.get("x-mcp-subscription-id", "").startswith("sub_"):
            self.problems.append("missing X-MCP-Subscription-Id")
        msg = json.loads(body)
        if msg.get("type") == "verification":
            self.verifications += 1
            if self.challenge == "redirect":
                return 302, b""
            if self.challenge == "error":
                return 500, b"{}"
            echo = msg["challenge"] if self.challenge == "echo" else "not-" + msg["challenge"]
            return 200, json.dumps({"challenge": echo}).encode()
        self.bodies.append(body)
        self.check_event(msg, msg_id, headers)
        status = self.event_status.pop(0) if self.event_status else 200
        if 200 <= status < 300:
            self.spawn(self.respond(msg["data"]))
        return status, b"{}"

    def check_event(self, msg, msg_id, headers):
        self.events.append(msg)
        data = msg.get("data")
        if (set(msg) != {"eventId", "name", "timestamp", "data", "cursor"} or msg["name"] != "voice.requested"
                or msg["eventId"] != msg_id or msg["cursor"] is not None or not isinstance(data, dict)
                or set(data) - {"re"} != {"id", "mode", "text", "answer_by"} or data["mode"] not in ("ask", "tell")):
            self.problems.append("event shape")
        elif self.payload_schema is not None and not fits(self.payload_schema, data):
            self.problems.append("event data does not fit the published payloadSchema")
        if self.sub_id and headers.get("x-mcp-subscription-id") != self.sub_id:
            self.problems.append("event for another subscription id")

    async def respond(self, data):
        text = self.reply(data["mode"], data["text"])
        if text is None:
            return
        await asyncio.sleep(self.answer_delay)
        await self.answer(data["id"], text)

    def spawn(self, coro):
        t = asyncio.ensure_future(coro)
        self.tasks.add(t)
        t.add_done_callback(self.tasks.discard)

    async def until(self, ready, timeout=5):
        """Wait until ready() is true (an answer call is recorded after the hub may have its
        answer). False on timeout."""
        end = time.monotonic() + timeout
        while not ready():
            if time.monotonic() > end:
                return False
            await asyncio.sleep(0.02)
        return True

    def check(self):
        assert not self.problems, "stand-in Dot saw: " + "; ".join(self.problems)


class Hub:
    """The hub's end of the bridge socket: one request per connection."""

    def __init__(self, path):
        self.path = str(path)
        self.reader = self.writer = None

    async def open(self):
        self.reader, self.writer = await asyncio.open_unix_connection(self.path)
        return self

    async def send(self, msg):
        self.writer.write((msg if isinstance(msg, bytes) else json.dumps(msg).encode()) + b"\n")
        await self.writer.drain()

    async def read(self, timeout=15):
        """The next line as a dict, or None when the bridge closed the connection."""
        line = await asyncio.wait_for(self.reader.readline(), timeout)
        return json.loads(line) if line else None

    def close(self):
        self.writer.close()

    async def attend(self):
        """Open the connection the hub keeps open for starts."""
        await self.open()
        await self.send({"type": "attend"})
        return self

    async def result(self, start_id, outcome, **extra):
        await self.send({"type": "result", "id": start_id, "outcome": outcome, **extra})

    async def quiet(self, timeout=0.3):
        """True when no line comes within timeout and the connection stays open."""
        try:
            await asyncio.wait_for(self.reader.readline(), timeout)
        except asyncio.TimeoutError:
            return True
        return False


def request(text, mode="ask", ttl_s=30, rid=None, re=None):
    out = {"type": "request", "id": rid or secrets.token_hex(16), "mode": mode, "text": text, "ttl_s": ttl_s}
    if re is not None:
        out["re"] = re
    return out


def fits(schema, value):
    """value against the part of JSON Schema the bridge's payloadSchema uses; written
    independently of the bridge. A keyword it does not know fails the check."""
    known = {"type", "description", "properties", "required", "additionalProperties", "enum", "format"}
    if set(schema) - known:
        return False
    if schema.get("type") == "object":
        props = schema.get("properties", {})
        if not isinstance(value, dict) or any(k not in value for k in schema.get("required", [])):
            return False
        if schema.get("additionalProperties") is False and any(k not in props for k in value):
            return False
        return all(fits(props[k], v) for k, v in value.items() if k in props)
    if schema.get("type") == "string":
        if not isinstance(value, str) or ("enum" in schema and value not in schema["enum"]):
            return False
        if schema.get("format") == "date-time":
            try:
                return datetime.datetime.fromisoformat(value.replace("Z", "+00:00")).tzinfo is not None
            except ValueError:
                return False
        return True
    return False


async def exchange(path, msg, timeout=30):
    """Send one line and read every reply until the bridge closes the connection."""
    hub = await Hub(path).open()
    try:
        await hub.send(msg)
        out = []
        while (m := await hub.read(timeout)) is not None:
            out.append(m)
        return out
    finally:
        hub.close()
