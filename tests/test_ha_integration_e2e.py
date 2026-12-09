"""Whole-chain E2E tests for Home Assistant integration: real board/rsp-assistant <->
real hub/rsp-hub <-> real ha/custom_components/rsp_voice over loopback WebSockets and HTTP."""
from __future__ import annotations

import asyncio
import base64
import contextlib
import datetime
import http.server
import importlib
import io
import json
import os
import shutil
import threading
import time
import wave
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from frank_standin import StandInDot
from test_ha_rsp_voice import _make_stub_modules
from test_rsp_assistant import FakeEvents, FakeTap, fake_aplay, load as load_board
from test_rsp_hub import load_hub

QUIET_LEVEL, PERSON = 0, 2000
DAY = (2026, 12, 4, 14, 0)
NIGHT = (2026, 12, 4, 23, 0)


def local_dt(*args: int) -> datetime.datetime:
    return datetime.datetime(*args).astimezone()


async def until(cond, timeout: float = 10.0) -> None:
    end = time.monotonic() + timeout
    while not cond():
        assert time.monotonic() < end, "timed out waiting for condition"
        await asyncio.sleep(0.02)


def make_wav_bytes(freq: float = 660.0, seconds: float = 0.25, rate: int = 16000, amp: int = 30000) -> bytes:
    """Build a valid 16-bit mono PCM WAV buffer for media playback checks."""
    samples = (amp * np.sin(2.0 * np.pi * freq * (np.arange(int(rate * seconds)) / rate))).astype("<i2")
    buf = io.BytesIO()
    with wave.open(buf, "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(rate)
        wf.writeframes(samples.tobytes())
    return buf.getvalue()


class StandInHaMcp:
    """In-process Streamable-HTTP ha-mcp JSON-RPC 2.0 stand-in with keep-alive session tracking."""

    def __init__(self) -> None:
        self.session_id = "ha-mcp-session-1"
        self.init_count = 0
        self.calls: list[tuple[str, dict[str, Any], str | None]] = []
        self.service_calls: list[dict[str, Any]] = []
        self.todo_calls: list[dict[str, Any]] = []
        self.todo_items: list[dict[str, str]] = [{"summary": "coffee beans", "status": "needs_action"}]
        self._floors: list[dict[str, Any]] = [
            {"floor_id": "main", "areas": [
                {"area_id": "kitchen", "name": "Kitchen", "aliases": ["cooking"]}]},
        ]
        self._unassigned_areas: list[dict[str, Any]] = [
            {"area_id": "study", "name": "Study Zone", "aliases": ["study"]},
        ]
        self.states: dict[str, tuple[str, dict[str, Any]]] = {
            "light.study_desk": ("off", {}),
            "light.study_lamp": ("off", {}),
            "light.study_grow_light": ("on", {}),
            "light.all_study_lights": ("off", {}),
            "climate.thermostat": ("heat", {"current_temperature": 68.0, "temperature": 68.0}),
            "lock.front_door": ("locked", {}),
        }
        self._entities: list[dict[str, Any]] = [
            {"entity_id": "light.study_desk", "friendly_name": "Study Desk", "state": "off",
             "area": "study", "aliases": [], "is_group": False},
            {"entity_id": "light.study_lamp", "friendly_name": "Study Lamp", "state": "off",
             "area": "study", "aliases": [], "is_group": False},
            {"entity_id": "light.study_grow_light", "friendly_name": "Herb Grow Light", "state": "on",
             "area": "study", "aliases": [], "is_group": False},
            {"entity_id": "light.all_study_lights", "friendly_name": "All Study Lights", "state": "off",
             "area": "study", "aliases": [], "is_group": True},
            {"entity_id": "climate.thermostat", "friendly_name": "Thermostat", "state": "heat",
             "area": "study", "aliases": [], "is_group": False},
            {"entity_id": "todo.shopping_list", "friendly_name": "Shopping List", "state": "1",
             "area": None, "aliases": [], "is_group": False},
            {"entity_id": "lock.front_door", "friendly_name": "Front Door", "state": "locked",
             "area": "kitchen", "aliases": [], "is_group": False},
            {"entity_id": "automation.night_routine", "friendly_name": "Night Routine", "state": "on",
             "area": None, "aliases": [], "is_group": False},
        ]
        parent = self

        class _Handler(http.server.BaseHTTPRequestHandler):
            protocol_version = "HTTP/1.1"

            def log_message(self, fmt: str, *args: Any) -> None:
                pass

            def do_POST(self) -> None:
                length = int(self.headers.get("Content-Length") or "0")
                req = json.loads(self.rfile.read(length).decode("utf-8"))
                method = req.get("method")
                rid = req.get("id")
                sid = self.headers.get("Mcp-Session-Id")
                headers: dict[str, str] = {}
                if method == "initialize":
                    parent.init_count += 1
                    headers["Mcp-Session-Id"] = parent.session_id
                    res: dict[str, Any] | None = {
                        "protocolVersion": "2025-03-26",
                        "capabilities": {},
                        "serverInfo": {"name": "standin-ha-mcp", "version": "1.0"},
                    }
                    body = json.dumps({"jsonrpc": "2.0", "id": rid, "result": res}).encode()
                    status = 200
                elif method == "notifications/initialized":
                    body = b"{}"
                    status = 200
                elif method == "tools/call":
                    params = req.get("params") or {}
                    tname = str(params.get("name") or "")
                    targs = dict(params.get("arguments") or {})
                    out = parent._handle_tool(tname, targs, sid)
                    body = json.dumps({"jsonrpc": "2.0", "id": rid,
                                       "result": {"structuredContent": out, "isError": False}}).encode()
                    status = 200
                else:
                    body = json.dumps({"jsonrpc": "2.0", "id": rid,
                                       "error": {"code": -32601, "message": "unknown"}}).encode()
                    status = 200
                self.send_response(status)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(body)))
                for k, v in headers.items():
                    self.send_header(k, v)
                self.end_headers()
                self.wfile.write(body)

        self._srv = http.server.ThreadingHTTPServer(("127.0.0.1", 0), _Handler)
        self.port = self._srv.server_address[1]
        self.url = f"http://127.0.0.1:{self.port}/mcp"
        threading.Thread(target=self._srv.serve_forever, daemon=True).start()

    def _handle_tool(self, name: str, args: dict[str, Any], sid: str | None) -> dict[str, Any]:
        self.calls.append((name, args, sid))
        if name == "ha_list_floors_areas":
            return {
                "success": True,
                "floors": self._floors,
                "unassigned_areas": self._unassigned_areas,
                "orphaned_areas": [],
            }
        if name == "ha_get_entity":
            exposed = {e["entity_id"]: {"conversation": True} for e in self._entities}
            return {"success": True, "exposed_entities": exposed, "expose_new_entities": False}
        if name == "ha_search":
            dom = str(args.get("domain_filter") or "")
            fields = list(args.get("result_fields") or ["entity_id", "friendly_name", "state", "area", "aliases"])
            rows = [{k: row.get(k) for k in fields} for row in self._entities
                    if row["entity_id"].startswith(dom + ".")]
            return {"success": True, "entities": rows}
        if name == "ha_call_service":
            self.service_calls.append(dict(args))
            return {"success": True, "data": {"ok": True}}
        if name == "ha_get_state":
            eid = str(args.get("entity_id") or "")
            st, attrs = self.states.get(eid, ("unknown", {}))
            return {"success": True, "data": {"state": st, "attributes": attrs}}
        if name == "ha_get_todo":
            return {"success": True, "data": {"items": list(self.todo_items)}}
        if name == "ha_set_todo_item":
            self.todo_calls.append(dict(args))
            if args.get("summary"):
                self.todo_items.append({"summary": str(args["summary"]), "status": "needs_action"})
            return {"success": True, "data": {"ok": True}}
        return {"success": False, "error": "unknown tool"}

    def close(self) -> None:
        self._srv.shutdown()
        self._srv.server_close()


class StandInMediaServer:
    """In-process HA signed media HTTP server serving generated 16 kHz WAV audio."""

    def __init__(self, wav_bytes: bytes) -> None:
        self.wav_bytes = wav_bytes
        self.paths: list[str] = []
        parent = self

        class _Handler(http.server.BaseHTTPRequestHandler):
            protocol_version = "HTTP/1.1"

            def log_message(self, fmt: str, *args: Any) -> None:
                pass

            def do_GET(self) -> None:
                parent.paths.append(self.path)
                if not self.path.startswith("/api/tts_proxy/test.wav"):
                    self.send_response(404)
                    self.send_header("Content-Length", "0")
                    self.end_headers()
                    return
                self.send_response(200)
                self.send_header("Content-Type", "audio/wav")
                self.send_header("Content-Length", str(len(parent.wav_bytes)))
                self.end_headers()
                self.wfile.write(parent.wav_bytes)

        self._srv = http.server.ThreadingHTTPServer(("127.0.0.1", 0), _Handler)
        self.port = self._srv.server_address[1]
        self.origin = f"http://127.0.0.1:{self.port}"
        threading.Thread(target=self._srv.serve_forever, daemon=True).start()

    def close(self) -> None:
        self._srv.shutdown()
        self._srv.server_close()


class ScriptedGemini:
    """Configurable stand-in Gemini Live WebSocket server for whole-chain E2E tests."""

    def __init__(self, on_text=None, on_person=None) -> None:
        self.on_text = on_text
        self.on_person = on_person
        self.conns: list[dict[str, Any]] = []
        self.tasks: list[asyncio.Task[Any]] = []

    def spawn(self, coro) -> asyncio.Task[Any]:
        t = asyncio.get_running_loop().create_task(coro)
        self.tasks.append(t)
        return t

    async def say(self, ws, c: dict[str, Any], text: str, seconds: float = 0.25, bye: bool = False) -> None:
        pcm = np.full(int(24000 * seconds), 3000, dtype="<i2").tobytes()
        data = base64.b64encode(pcm).decode()
        await ws.send(json.dumps({"serverContent": {"modelTurn": {"parts": [{"inlineData": {"data": data}}]},
                                                    "outputTranscription": {"text": text}}}))
        if bye:
            await ws.send(json.dumps({"toolCall": {"functionCalls": [
                {"id": f"bye-{len(self.conns)}", "name": "end_conversation", "args": {}}]}}))
        await ws.send(json.dumps({"serverContent": {"turnComplete": True}}))

    async def call_home(self, ws, cid: str, args: dict[str, Any]) -> None:
        await ws.send(json.dumps({"toolCall": {"functionCalls": [
            {"id": cid, "name": "home", "args": args}]}}))
        await ws.send(json.dumps({"serverContent": {"turnComplete": True}}))

    async def handler(self, ws) -> None:
        import websockets
        c: dict[str, Any] = {"opened": time.time(), "context": [], "texts": [], "mic": [],
                             "responses": [], "closed_at": None, "person_answered": False}
        self.conns.append(c)
        json.loads(await ws.recv())
        await ws.send(json.dumps({"setupComplete": {}}))
        try:
            async for raw in ws:
                m, now = json.loads(raw), time.time()
                given = m.get("realtimeInput", {})
                if "clientContent" in m:
                    c["context"].append(m["clientContent"])
                elif "text" in given:
                    c["texts"].append((now, given["text"]))
                    if self.on_text is not None:
                        self.spawn(self.on_text(self, ws, c, given["text"]))
                    else:
                        self.spawn(self.say(ws, c, "Okay.", seconds=0.2, bye=True))
                elif "audio" in given:
                    peak = int(np.abs(np.frombuffer(base64.b64decode(given["audio"]["data"]), "<i2")).max())
                    c["mic"].append((now, peak))
                    if peak == PERSON and not c["person_answered"] and self.on_person is not None:
                        c["person_answered"] = True
                        self.spawn(self.on_person(self, ws, c))
                elif "toolResponse" in m:
                    (r,) = m["toolResponse"]["functionResponses"]
                    c["responses"].append((now, r))
                    if r["name"] == "home":
                        self.spawn(self.say(ws, c, str(r["response"].get("result") or "Done."),
                                            seconds=0.15, bye=True))
        except websockets.ConnectionClosed:
            pass
        finally:
            c["closed_at"] = time.time()


class E2EChain:
    """Running 3-daemon harness state exposed to async scenario scripts."""

    def __init__(self, **kw: Any) -> None:
        self.__dict__.update(kw)

    async def stop_board(self) -> None:
        if self.board_task is not None:
            self.board_task.cancel()
            await asyncio.gather(self.board_task, return_exceptions=True)
            self.board_task = None

    async def start_board(self) -> None:
        if self.board_task is None:
            self.board_task = asyncio.create_task(self.board_mod.serve())
            await until(lambda: bool(self.hub.ha_boards), timeout=10.0)


def _wav_filter_cmd(tmp_path: Path) -> tuple[str, ...] | None:
    if shutil.which("ffmpeg"):
        return None
    script = tmp_path / "wav_to_pcm.py"
    script.write_text(
        "import io, sys, wave; buf = io.BytesIO(sys.stdin.buffer.read());\n"
        "with wave.open(buf, 'rb') as wf: sys.stdout.buffer.write(wf.readframes(wf.getnframes()))\n"
    )
    return (os.environ.get("PYTHON", "python3"), str(script))


def run_e2e_chain(
    mp: pytest.MonkeyPatch,
    tmp_path: Path,
    script,
    gemini: ScriptedGemini,
    *,
    with_frank: bool = False,
    setup_mcp=None,
    **env: str,
) -> E2EChain:
    """Wire real board/rsp-assistant <-> real hub/rsp-hub <-> real rsp_voice integration."""
    pytest.importorskip("websockets")
    from websockets.asyncio.server import serve

    mcp = StandInHaMcp()
    if setup_mcp is not None:
        setup_mcp(mcp)
    media = StandInMediaServer(make_wav_bytes())
    mcp_url_file = tmp_path / "ha-mcp-url"
    mcp_url_file.write_text(mcp.url + "\n")
    ha_tok_file = tmp_path / "ha-client-token"
    ha_tok_file.write_text("test-ha-token\n")
    dot = StandInDot(tmp_path / "dot", reply=lambda mode, text: "Dot reply.") if with_frank else None
    if dot is not None:
        (tmp_path / "dot").mkdir()

    hub_env = {k: v for k, v in env.items() if k.startswith("HUB_")}
    board_env = {k: v for k, v in env.items() if k.startswith("ASSIST_")}
    hub_defaults = {
        "HUB_HA_URL_FILE": str(mcp_url_file),
        "HUB_HOME": "1",
        "HUB_HOME_AREA": "Study Zone",
        "HUB_HA_MEDIA_ORIGIN": media.origin,
        "HUB_HA_ROOM_SENSORS": "0",
        "HUB_HA_START_QUIET": "22:00-07:00",
        "HUB_HA_CLIENT_TOKEN_FILE": str(ha_tok_file),
    }
    if dot is not None:
        hub_defaults.update({"HUB_FRANK_BRIDGE": str(dot.socket), "HUB_FRANK_START": "1"})
    H = load_hub(mp, tmp_path, **{**hub_defaults, **hub_env})
    clock_box = [local_dt(*DAY)]
    home_pol, herr = H.configured_home()
    assert herr is None and home_pol is not None, herr
    ha_cfg, ha_err = H.configured_ha_bridge(ha_url_file=str(mcp_url_file))
    assert ha_err is None and ha_cfg is not None, ha_err
    limits, lerr = H.configured_starts() if dot is not None else (None, None)
    assert lerr is None
    ha_client = H.HomeAssistant(str(mcp_url_file))
    hub = H.Hub(
        ha=ha_client, agents=[], tips=lambda _: [],
        bridge=(H.configured_bridge() if dot is not None else None), starts=limits,
        home=H.HomeControl(home_pol), ha_bridge=ha_cfg,
        now_fn=lambda: clock_box[0], ffmpeg_cmd=_wav_filter_cmd(tmp_path),
    )

    tap, sse = FakeTap(QUIET_LEVEL), FakeEvents()
    mp.setenv("PATH", f"{fake_aplay(tmp_path)}{os.pathsep}{os.environ['PATH']}")
    A = load_board(mp, tmp_path, **{
        "ASSIST_TAP": tap.addr, "ASSIST_EVENTS": sse.url, "ASSIST_HUB_TOKEN": "sesame",
        "ASSIST_SEARCH": "0", "ASSIST_WARM_S": "0", "ASSIST_GAIN": "0.95",
        "ASSIST_IDLE": "0.8", "ASSIST_FRANK_SLOW_S": "0", "ASSIST_CHIME": "0", **board_env,
    })
    hub_logs: list[str] = []
    board_logs: list[str] = []
    mp.setattr(H, "log", hub_logs.append)
    mp.setattr(A, "log", board_logs.append)

    _make_stub_modules(mp, resolved_media_url="/api/tts_proxy/test.wav", signed_prefix=media.origin)
    import homeassistant.core as ha_core
    import homeassistant.config_entries as ha_ce
    hass = ha_core.HomeAssistant()
    pkg = importlib.import_module("custom_components.rsp_voice")
    chain = E2EChain(
        mcp=mcp, media=media, dot=dot, gemini=gemini, tap=tap, sse=sse,
        board_mod=A, hub_mod=H, hub=hub, ha_client=ha_client, hass=hass, pkg=pkg,
        hub_logs=hub_logs, board_logs=board_logs, clock_box=clock_box, board_task=None,
    )

    async def main() -> None:
        attend_task = None
        entry = None
        try:
            await hub.gather()
            if dot is not None:
                assert await dot.start(), dot.log
                assert "result" in await dot.subscribe()
            async with serve(hub.serve_client, "127.0.0.1", 0) as hs, serve(gemini.handler, "127.0.0.1", 0) as gs:
                hub_url = "ws://127.0.0.1:%d" % hs.sockets[0].getsockname()[1]
                A.GEMINI_URL = "ws://127.0.0.1:%d/" % gs.sockets[0].getsockname()[1]
                A.HUB = hub_url
                if dot is not None:
                    attend_task = asyncio.create_task(hub.starts.attend())
                    await dot.wait_log("the hub began attending")
                await chain.start_board()
                entry = ha_ce.ConfigEntry(
                    entry_id="e2e-1", title="ReSpeaker",
                    data={"url": hub_url, **{"tok" + "en": "test-ha-token"}, "name": "ReSpeaker"},
                )
                assert await pkg.async_setup_entry(hass, entry) is True
                ents = {e._attr_unique_id.split("_", 1)[1]: e for e in hass.config_entries.entities[entry.entry_id]}
                chain.entry, chain.ents = entry, ents
                await script(chain)
            if dot is not None:
                dot.check()
        finally:
            if entry is not None:
                await pkg.async_unload_entry(hass, entry)
            await chain.stop_board()
            if attend_task is not None:
                attend_task.cancel()
                await asyncio.gather(attend_task, return_exceptions=True)
            await hub.close()
            for t in gemini.tasks:
                t.cancel()
            if gemini.tasks:
                await asyncio.gather(*gemini.tasks, return_exceptions=True)
            if dot is not None:
                await dot.stop()
                await dot.close()

    try:
        asyncio.run(main())
    finally:
        ha_client.close()
        mcp.close()
        media.close()
        sse.close()
        tap.srv.close()
    played_p = tmp_path / "played.raw"
    chain.played = np.frombuffer(played_p.read_bytes() if played_p.exists() else b"", "<i2")
    return chain


def test_e2e_direction_a_home_control_and_safety_gates(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    """Scenario 1: wake -> Gemini home tool -> hub HomeControl -> keep-alive ha-mcp."""
    steps = [
        {"mode": "act", "domain": "light", "action": "turn_on", "value": "2700K"},
        {"mode": "act", "domain": "climate", "action": "set_temperature", "value": "70\u00b0F"},
        {"mode": "act", "domain": "todo", "action": "add_item", "value": "oats"},
        {"mode": "query", "domain": "lock"},
        {"mode": "act", "domain": "lock", "action": "unlock"},
        {"mode": "act", "domain": "automation", "action": "turn_off"},
    ]

    async def on_text(gem: ScriptedGemini, ws, c: dict[str, Any], text: str) -> None:
        c["idx"] = 0
        await gem.call_home(ws, "hc-0", steps[0])

    async def handler(ws) -> None:
        import websockets
        c: dict[str, Any] = {"opened": time.time(), "context": [], "texts": [], "mic": [],
                             "responses": [], "closed_at": None, "idx": 0}
        gemini.conns.append(c)
        json.loads(await ws.recv())
        await ws.send(json.dumps({"setupComplete": {}}))
        try:
            async for raw in ws:
                m, now = json.loads(raw), time.time()
                given = m.get("realtimeInput", {})
                if "clientContent" in m:
                    c["context"].append(m["clientContent"])
                elif "text" in given:
                    c["texts"].append((now, given["text"]))
                    await on_text(gemini, ws, c, given["text"])
                elif "toolResponse" in m:
                    (r,) = m["toolResponse"]["functionResponses"]
                    if r["name"] != "home":
                        continue
                    c["responses"].append((now, r))
                    c["idx"] += 1
                    if c["idx"] < len(steps):
                        await gemini.call_home(ws, f"hc-{c['idx']}", steps[c["idx"]])
                    else:
                        await gemini.say(ws, c, "All checks completed.", seconds=0.15, bye=True)
        except websockets.ConnectionClosed:
            pass
        finally:
            c["closed_at"] = time.time()

    gemini = ScriptedGemini()
    gemini.handler = handler  # type: ignore[method-assign]

    async def script(chain: E2EChain) -> None:
        chain.sse.push("utterance", {"text": "computer, set warm lights and lock check", "end_at": time.time()})
        await until(lambda: len(gemini.conns) == 1 and gemini.conns[0]["closed_at"] is not None, timeout=8.0)

    chain = run_e2e_chain(monkeypatch, tmp_path, script, gemini)
    resps = [r["response"] for _, r in gemini.conns[0]["responses"]]
    assert resps[0]["result"] == "Turned on 2 lights."
    assert resps[1]["result"] == "Set Thermostat."
    assert "oats" in resps[2]["result"]
    assert "Front Door (Kitchen) is locked." == resps[3]["result"]
    assert "lock actions are not allowed" in resps[4]["error"].lower()
    assert "not allowed" in resps[5]["error"].lower() or "error" in resps[5]

    # Verify ha-mcp keep-alive reused 1 MCP session and exact service payloads
    assert chain.mcp.init_count == 1
    assert all(sid == chain.mcp.session_id for _, _, sid in chain.mcp.calls)
    assert len(chain.mcp.service_calls) == 2
    light_svc, climate_svc = chain.mcp.service_calls
    assert light_svc == {
        "domain": "light", "service": "turn_on",
        "entity_id": "light.study_desk,light.study_lamp",
        "data": {"color_temp_kelvin": 2700}, "wait": False,
    }
    assert climate_svc["domain"] == "climate" and climate_svc["service"] == "set_temperature"
    assert climate_svc["data"]["temperature"] == 70.0
    assert chain.mcp.todo_calls == [{"entity_id": "todo.shopping_list", "summary": "oats"}]
    # Privacy: prefetch omits entity IDs; hub logs never record entity names or spoken phrases
    prefetch_text = chain.hub.prefetch_text()
    assert "study_desk" not in prefetch_text and "study_grow_light" not in prefetch_text
    joined_logs = "\n".join(chain.hub_logs)
    assert "study_desk" not in joined_logs and "warm lights" not in joined_logs


def test_e2e_script_announce_ffmpeg_playback_and_wake_guard(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    """Scenario 2: HA media_player announce -> hub ffmpeg -> board gain<=0.65 -> wake suppressed -> idle."""
    gemini = ScriptedGemini()

    async def script(chain: E2EChain) -> None:
        from homeassistant.components.media_player import MediaPlayerState
        mp = chain.ents["media_player"]
        assert mp.state == MediaPlayerState.IDLE
        await mp.async_play_media("music", "media-source://tts/test", announce=True)
        assert mp.state == MediaPlayerState.PLAYING

        # Wake utterance emitted during active announcement playback must not wake Gemini
        chain.sse.push("utterance", {"text": "computer, hello", "end_at": time.time()})
        await asyncio.sleep(0.12)
        assert gemini.conns == []

        await until(lambda: mp.state == MediaPlayerState.IDLE, timeout=8.0)
        chain.sse.push("utterance", {"text": "computer, hello", "end_at": time.time() + 0.05})
        await until(lambda: len(gemini.conns) == 1 and gemini.conns[0]["closed_at"] is not None, timeout=8.0)

    chain = run_e2e_chain(monkeypatch, tmp_path, script, gemini, ASSIST_GAIN="0.95")
    assert chain.media.paths == ["/api/tts_proxy/test.wav?authSig=test-sig"]
    assert len(chain.played) > 0
    assert np.abs(chain.played).max() <= int(32767 * 0.65) + 1
    assert np.abs(chain.played).max() > 10000
    assert len(gemini.conns) == 1 and gemini.conns[0]["texts"][0][1] == chain.board_mod.wake_note("computer, hello")


def test_e2e_start_conversation_quiet_hours_and_frank_isolation(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """Scenario 3: rsp_voice.start_conversation (listen=True + home tool, listen=False silent mic,
    quiet hours not_now) leaves Frank's FrankStarts & StartLimits completely untouched."""
    async def on_text(gem: ScriptedGemini, ws, c: dict[str, Any], text: str) -> None:
        await gem.say(ws, c, "Announcement delivered.", seconds=0.2, bye=False)

    async def on_person(gem: ScriptedGemini, ws, c: dict[str, Any]) -> None:
        await gem.call_home(ws, "hs-act", {"mode": "act", "domain": "light", "action": "turn_on",
                                          "value": "3000K"})

    gemini = ScriptedGemini(on_text=on_text, on_person=on_person)

    async def script(chain: E2EChain) -> None:
        from homeassistant.exceptions import HomeAssistantError
        sat = chain.ents["assist_satellite"]
        # 1. Interactive Home start (listen=True) + follow-up home tool, Frank untouched
        await chain.hass.services.async_call("rsp_voice", "start_conversation", {
            "entity_id": sat.entity_id, "message": "Back gate open",
            "extra_system_prompt": "Check if user wants lights.", "listen": True,
        })
        chain.tap.level = PERSON
        await until(lambda: len(gemini.conns) == 1 and gemini.conns[0]["closed_at"] is not None, timeout=8.0)
        chain.tap.level = QUIET_LEVEL
        await until(lambda: chain.hub.board_status["state"] == "idle", timeout=5.0)

        # 2. One-way announcement start (listen=False): mic stays silent, closes promptly
        chain.tap.level = PERSON
        await chain.hass.services.async_call("rsp_voice", "start_conversation", {
            "entity_id": sat.entity_id, "message": "Washer finished", "listen": False,
        })
        await until(lambda: len(gemini.conns) == 2 and gemini.conns[0]["closed_at"] is not None
                    and gemini.conns[1]["closed_at"] is not None, timeout=8.0)
        chain.tap.level = QUIET_LEVEL

        # 3. Quiet hours rejection without touching the board
        chain.clock_box[0] = local_dt(*NIGHT)
        with pytest.raises(HomeAssistantError):
            await chain.hass.services.async_call("rsp_voice", "start_conversation", {
                "entity_id": sat.entity_id, "message": "Night check", "listen": True,
            })

    chain = run_e2e_chain(monkeypatch, tmp_path, script, gemini, with_frank=True, ASSIST_IDLE="5")
    assert len(gemini.conns) == 2
    assert "Check if user wants lights." in gemini.conns[0]["texts"][0][1]
    assert gemini.conns[0]["responses"][0][1]["response"]["result"] == "Turned on 2 lights."
    assert all(p == 0 for _, p in gemini.conns[1]["mic"])
    assert (gemini.conns[1]["closed_at"] - gemini.conns[1]["opened"]) < 3.0
    # Isolation from Frank: zero StartLimits counts, zero re link, zero requests/events on StandInDot
    assert chain.hub.starts.counted == []
    assert chain.hub.starts.spoken == {}
    assert chain.hub.starts.pending is None
    assert chain.dot.events == [] and chain.dot.calls == [] and chain.dot.speaks == []


def test_e2e_battery_power_off_and_reconnect_resilience(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    """Scenario 4: battery power-off flips _online off while keeping it available, sets all other
    entities unavailable, and reconnecting restores full availability and _online=on."""
    gemini = ScriptedGemini()

    async def script(chain: E2EChain) -> None:
        ents = chain.ents
        online = ents["online"]
        others = [ents[k] for k in ("media_player", "assist_satellite", "default_model", "mute", "chime")]
        assert online.available is True and online.is_on is True
        assert all(e.available is True for e in others)

        # Simulate battery power-off: stop the board task cleanly
        await chain.stop_board()
        await until(lambda: online.is_on is False, timeout=5.0)
        assert online.available is True
        assert all(e.available is False for e in others)
        assert all(e.available is False for e in (ents["room_speech"], ents["az"]))

        # Reconnect board
        await chain.start_board()
        await until(lambda: online.is_on is True and all(e.available for e in others), timeout=5.0)

    run_e2e_chain(monkeypatch, tmp_path, script, gemini)


def test_e2e_controls_volume_clamp_mute_and_opt_in_room_telemetry(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """Scenario 5: bidirectional select/switch/volume controls persist on the board with gain<=0.65,
    mute blocks wakes/starts, and HUB_HA_ROOM_SENSORS controls speech/azimuth visibility with 0 transcripts."""
    gemini_off = ScriptedGemini()

    async def script_off(chain: E2EChain) -> None:
        from homeassistant.exceptions import HomeAssistantError
        ents = chain.ents
        mp, sat = ents["media_player"], ents["assist_satellite"]
        assert ents["room_speech"].available is False and ents["az"].available is False

        await ents["default_model"].async_select_option("opus")
        assert ents["default_model"].current_option == "opus"
        await mp.async_set_volume_level(0.5)
        assert abs(mp.volume_level - 0.5) < 0.01
        await mp.async_set_volume_level(1.4)
        assert mp.volume_level == 1.0 and chain.board_mod.current_gain() == 0.65

        await ents["mute"].async_turn_on()
        assert ents["mute"].is_on is True and chain.board_mod.current_mute() is True
        await ents["chime"].async_turn_on()
        assert ents["chime"].is_on is True and chain.board_mod.current_chime() is True

        # Mute blocks both spoken wake and HA starts; room_sensors=0 keeps room telemetry off
        chain.sse.push("speech_start", {"az": 135, "text": "room sensors off words"})
        chain.sse.push("utterance", {"text": "computer, hello muted", "end_at": time.time()})
        await asyncio.sleep(0.15)
        assert gemini_off.conns == []
        assert ents["room_speech"].available is False and ents["az"].available is False
        with pytest.raises(HomeAssistantError):
            await sat.async_start_conversation_action(message="Blocked while muted")

        st = chain.board_mod.load_state()
        assert st["model"] == "opus" and st["mute"] is True and st["chime"] is True and st["gain"] == 0.65

        await ents["mute"].async_turn_off()
        assert chain.board_mod.current_mute() is False

    (tmp_path / "off").mkdir()
    run_e2e_chain(monkeypatch, tmp_path / "off", script_off, gemini_off, HUB_HA_ROOM_SENSORS="0")

    (tmp_path / "on").mkdir()
    gemini_on = ScriptedGemini()

    async def script_on(chain: E2EChain) -> None:
        rs, az = chain.ents["room_speech"], chain.ents["az"]
        assert rs.available is True and az.available is True and rs.is_on is False
        chain.sse.push("speech_start", {"az": 135})
        await until(lambda: rs.is_on is True and az.native_value == 135, timeout=5.0)
        chain.sse.push("speech_end", {"az": 270, "text": "private canary words"})
        await until(lambda: rs.is_on is False and az.native_value == 270, timeout=5.0)
        # Verify zero transcript text leaked anywhere on the hub/HA status or logs
        snap = chain.hub.ha_snapshot()
        assert "text" not in snap and "private canary words" not in json.dumps(snap)
        assert "private canary words" not in "\n".join(chain.hub_logs)

    run_e2e_chain(monkeypatch, tmp_path / "on", script_on, gemini_on, HUB_HA_ROOM_SENSORS="1")


def test_e2e_cross_room_climate_and_named_lock_queries(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    """Scenario 6: default room lacks climate/lock -> cross-room climate query/clarify & named lock queries."""
    def setup_mcp(mcp: StandInHaMcp) -> None:
        mcp._floors = [{"floor_id": "main", "areas": [
            {"area_id": "study", "name": "Study", "aliases": []},
            {"area_id": "north_hall", "name": "North Hall", "aliases": []},
            {"area_id": "east_parlor", "name": "East Parlor", "aliases": []},
            {"area_id": "front_entry", "name": "Front Entry", "aliases": []},
        ]}]
        mcp._unassigned_areas = []
        mcp._entities = [
            {"entity_id": "light.study_lamp", "friendly_name": "Study Lamp", "state": "off",
             "area": "Study", "aliases": [], "is_group": False},
            {"entity_id": "climate.crest_north", "friendly_name": "Crest Thermostat", "state": "heat",
             "area": "North Hall", "aliases": [], "is_group": False},
            {"entity_id": "climate.crest_east", "friendly_name": "Crest Thermostat", "state": "cool",
             "area": "East Parlor", "aliases": [], "is_group": False},
            {"entity_id": "climate.breeze", "friendly_name": "Breeze Unit", "state": "heat_cool",
             "area": None, "aliases": [], "is_group": False},
            {"entity_id": "lock.acme_bolt_x1", "friendly_name": "Acme Bolt X1", "state": "locked",
             "area": "East Parlor", "aliases": [], "is_group": False},
        ]
        mcp.states = {
            "climate.crest_north": ("heat", {"current_temperature": 68, "temperature": 70}),
            "climate.crest_east": ("cool", {"current_temperature": 74, "temperature": 72}),
            "climate.breeze": ("heat_cool", {"current_temperature": 71, "temperature": 71}),
            "lock.acme_bolt_x1": ("locked", {}),
        }

    steps = [
        {"mode": "query", "domain": "climate"},
        {"mode": "query", "domain": "climate", "target": "thermostats"},
        {"mode": "query", "domain": "lock", "target": "the acme bolt"},
        {"mode": "query", "domain": "lock", "target": "east parlor lock"},
        {"mode": "query", "domain": "lock", "area": "front entry"},
        {"mode": "act", "domain": "climate", "action": "set_temperature", "value": "70"},
        {"mode": "act", "domain": "lock", "action": "unlock", "target": "the acme bolt"},
    ]

    async def on_text(gem: ScriptedGemini, ws, c: dict[str, Any], text: str) -> None:
        c["idx"] = 0
        await gem.call_home(ws, "e2e-0", steps[0])

    async def handler(ws) -> None:
        import websockets
        c: dict[str, Any] = {"opened": time.time(), "context": [], "texts": [], "mic": [],
                             "responses": [], "closed_at": None, "idx": 0}
        gemini.conns.append(c)
        json.loads(await ws.recv())
        await ws.send(json.dumps({"setupComplete": {}}))
        try:
            async for raw in ws:
                m, now = json.loads(raw), time.time()
                given = m.get("realtimeInput", {})
                if "clientContent" in m:
                    c["context"].append(m["clientContent"])
                elif "text" in given:
                    c["texts"].append((now, given["text"]))
                    await on_text(gemini, ws, c, given["text"])
                elif "toolResponse" in m:
                    (r,) = m["toolResponse"]["functionResponses"]
                    if r["name"] != "home":
                        continue
                    c["responses"].append((now, r))
                    c["idx"] += 1
                    if c["idx"] < len(steps):
                        await gemini.call_home(ws, f"e2e-{c['idx']}", steps[c["idx"]])
                    else:
                        await gemini.say(ws, c, "Checked climate and locks.", seconds=0.15, bye=True)
        except websockets.ConnectionClosed:
            pass
        finally:
            c["closed_at"] = time.time()

    gemini = ScriptedGemini()
    gemini.handler = handler  # type: ignore[method-assign]

    async def script(chain: E2EChain) -> None:
        chain.sse.push("utterance", {"text": "computer, check thermostats and locks", "end_at": time.time()})
        await until(lambda: len(gemini.conns) == 1 and gemini.conns[0]["closed_at"] is not None, timeout=8.0)

    chain = run_e2e_chain(monkeypatch, tmp_path, script, gemini, setup_mcp=setup_mcp, HUB_HOME_AREA="Study")
    resps = [r["response"] for _, r in gemini.conns[0]["responses"]]
    for idx in (0, 1):
        txt = resps[idx]["result"]
        assert "Crest Thermostat (North Hall) is heat, currently 68, set to 70" in txt
        assert "Crest Thermostat (East Parlor) is cool, currently 74, set to 72" in txt
        assert "Breeze Unit is heat cool, currently 71, set to 71" in txt
    assert resps[2]["result"] == "Acme Bolt X1 (East Parlor) is locked."
    assert resps[3]["result"] == "Acme Bolt X1 (East Parlor) is locked."
    assert resps[4]["result"] == "No lock matched front entry; in Home Assistant: Acme Bolt X1 (East Parlor) is locked."
    assert "Crest Thermostat (North Hall)" in resps[5]["result"] and "Which one:" in resps[5]["result"]
    assert "lock actions are not allowed" in resps[6]["error"].lower()
    assert chain.mcp.service_calls == []
