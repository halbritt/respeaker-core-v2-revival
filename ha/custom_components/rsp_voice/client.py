"""WebSocket client for communicating with rsp-hub."""
from __future__ import annotations

import asyncio
import contextlib
import json
import logging
import math
import uuid
from collections.abc import Awaitable, Callable
from typing import Any

_LOGGER = logging.getLogger(__name__)

CLIENT_NAME = "ha-rsp-voice"
MAX_GAIN = 0.65
MAX_TEXT_LEN = 600


class RspVoiceError(Exception):
    """Base error for rsp_voice client failures."""


class RspVoiceAuthError(RspVoiceError):
    """Raised when rsp-hub rejects authentication (WS close code 1008)."""


class RspVoiceConnectionError(RspVoiceError):
    """Raised when connecting to or communicating with rsp-hub fails."""


class RspVoiceCommandError(RspVoiceError):
    """Raised when rsp-hub or the board refuses or fails a command."""


class _AiohttpWsAdapter:
    """Wrap aiohttp.ClientWebSocketResponse to match our test WS interface."""

    def __init__(self, ws: Any) -> None:
        self._ws = ws

    async def send_json(self, payload: dict[str, Any]) -> None:
        try:
            await self._ws.send_json(payload)
        except Exception as err:
            raise RspVoiceConnectionError(str(err)) from err

    async def recv_json(self) -> dict[str, Any]:
        import aiohttp

        while True:
            msg = await self._ws.receive()
            if msg.type == aiohttp.WSMsgType.TEXT:
                data = json.loads(msg.data)
                if not isinstance(data, dict):
                    raise RspVoiceConnectionError("Expected JSON object frame")
                return data
            if msg.type == aiohttp.WSMsgType.CLOSE:
                code = msg.data if isinstance(msg.data, int) else self._ws.close_code
                if code == 1008:
                    raise RspVoiceAuthError("Invalid rsp-hub token")
                raise RspVoiceConnectionError(f"WebSocket closed ({code})")
            if msg.type in (aiohttp.WSMsgType.CLOSED, aiohttp.WSMsgType.CLOSING):
                if self._ws.close_code == 1008:
                    raise RspVoiceAuthError("Invalid rsp-hub token")
                raise RspVoiceConnectionError("WebSocket closed")
            if msg.type == aiohttp.WSMsgType.ERROR:
                raise RspVoiceConnectionError(str(self._ws.exception() or "WebSocket error"))

    async def close(self) -> None:
        await self._ws.close()


def make_aiohttp_ws_connect(hass: Any) -> Callable[[str], Awaitable[_AiohttpWsAdapter]]:
    """Build an async WebSocket connector using HA Core's built-in aiohttp session."""

    async def _connect(url: str) -> _AiohttpWsAdapter:
        from homeassistant.helpers.aiohttp_client import async_get_clientsession

        session = async_get_clientsession(hass)
        try:
            ws = await session.ws_connect(url, heartbeat=30)
        except Exception as err:
            raise RspVoiceConnectionError(str(err)) from err
        return _AiohttpWsAdapter(ws)

    return _connect


class RspVoiceClient:
    """Stateful push WebSocket client for rsp-hub."""

    def __init__(
        self,
        url: str,
        token: str,
        *,
        ws_connect: Callable[[str], Awaitable[Any]] | None = None,
        command_timeout: float = 15.0,
        announce_timeout: float = 120.0,
        start_timeout: float = 35.0,
        handshake_timeout: float = 10.0,
        reconnect_min: float = 1.0,
        reconnect_max: float = 30.0,
    ) -> None:
        self.url = url.strip()
        self.token = token
        self._ws_connect = ws_connect
        self._command_timeout = command_timeout
        self._announce_timeout = announce_timeout
        self._start_timeout = start_timeout
        self._handshake_timeout = handshake_timeout
        self._reconnect_min = reconnect_min
        self._reconnect_max = reconnect_max

        self.hub_connected: bool = False
        self.board_online: bool = False
        self.board_state: str = "offline"
        self.models: list[str] = []
        self.default_model: str | None = None
        self.mute: bool = False
        self.chime: bool = True
        self.gain: float = 0.6
        self.room_sensors: bool = False
        self.speech: bool = False
        self.az: int | None = None
        self.active_play_id: str | None = None

        self._ws: Any = None
        self._task: asyncio.Task[None] | None = None
        self._stopped = False
        self._listeners: list[Callable[[], None]] = []
        self._play_started: dict[str, asyncio.Future[dict[str, Any]]] = {}
        self._play_finished: dict[str, asyncio.Future[dict[str, Any]]] = {}
        self._start_waiters: dict[str, asyncio.Future[dict[str, Any]]] = {}
        self._set_waiters: dict[str, asyncio.Future[dict[str, Any]]] = {}

    @property
    def entity_available(self) -> bool:
        """Return True when both the hub WS and the battery board are connected."""
        return self.hub_connected and self.board_online

    def add_listener(self, cb: Callable[[], None]) -> Callable[[], None]:
        """Register a state change callback and return an unsubscribe function."""
        self._listeners.append(cb)

        def _remove() -> None:
            with contextlib.suppress(ValueError):
                self._listeners.remove(cb)

        return _remove

    def _notify(self) -> None:
        for cb in list(self._listeners):
            try:
                cb()
            except Exception:
                _LOGGER.exception("Error in rsp_voice state listener")

    async def _connect_ws(self) -> Any:
        if self._ws_connect is None:
            raise RspVoiceConnectionError("No ws_connect factory configured")
        return await self._ws_connect(self.url)

    async def _handshake(self, ws: Any) -> dict[str, Any]:
        await ws.send_json({"type": "hello", "token": self.token, "client": CLIENT_NAME})
        try:
            msg = await asyncio.wait_for(ws.recv_json(), timeout=self._handshake_timeout)
        except TimeoutError as err:
            raise RspVoiceConnectionError("Timed out waiting for rsp-hub snapshot") from err
        if not isinstance(msg, dict) or msg.get("type") != "snapshot":
            raise RspVoiceConnectionError("Expected snapshot after hello")
        return msg

    async def async_test_connection(self) -> dict[str, Any]:
        """Perform a one-shot hello -> snapshot check for ConfigFlow."""
        ws = await self._connect_ws()
        try:
            return await self._handshake(ws)
        finally:
            with contextlib.suppress(Exception):
                await ws.close()

    async def async_connect(self) -> None:
        """Connect, perform initial handshake, and launch background reader/reconnect loop."""
        self._stopped = False
        ws = await self._connect_ws()
        try:
            snap = await self._handshake(ws)
        except BaseException:
            with contextlib.suppress(Exception):
                await ws.close()
            raise
        self._apply_fields(snap)
        self._ws = ws
        self.hub_connected = True
        self._notify()
        self._task = asyncio.create_task(self._run_loop(ws))

    async def async_stop_client(self) -> None:
        """Stop the background WebSocket loop and fail any pending commands."""
        self._stopped = True
        ws, self._ws = self._ws, None
        if ws is not None:
            with contextlib.suppress(Exception):
                await ws.close()
        task, self._task = self._task, None
        if task is not None:
            task.cancel()
            with contextlib.suppress(asyncio.CancelledError):
                await task
        self.hub_connected = False
        self.active_play_id = None
        self._fail_pending("Client stopped")

    async def _run_loop(self, initial_ws: Any) -> None:
        ws: Any = initial_ws
        delay = self._reconnect_min
        while not self._stopped:
            try:
                if ws is None:
                    ws = await self._connect_ws()
                    snap = await self._handshake(ws)
                    self._apply_fields(snap)
                    self._ws = ws
                    self.hub_connected = True
                    delay = self._reconnect_min
                    self._notify()
                await self._read_loop(ws)
            except asyncio.CancelledError:
                raise
            except RspVoiceAuthError as err:
                _LOGGER.error("rsp-hub authentication failed: %s", err)
                delay = self._reconnect_max
            except Exception as err:
                _LOGGER.debug("rsp-hub connection error: %s", err)
            finally:
                if ws is not None:
                    with contextlib.suppress(Exception):
                        await ws.close()
                ws = None
                self._ws = None
                was_connected = self.hub_connected
                self.hub_connected = False
                self.active_play_id = None
                self._fail_pending("Connection to rsp-hub lost")
                if was_connected:
                    self._notify()
            if self._stopped:
                break
            await asyncio.sleep(delay)
            delay = min(self._reconnect_max, delay * 2)

    async def _read_loop(self, ws: Any) -> None:
        while not self._stopped:
            msg = await ws.recv_json()
            kind = msg.get("type")
            if kind in ("snapshot", "state"):
                self._apply_fields(msg)
                self._notify()
            elif kind == "play_state":
                self._handle_play_state(msg)
            elif kind == "start_state":
                self._resolve_waiter(self._start_waiters, msg.get("id"), msg)
            elif kind == "set_ack":
                self._resolve_waiter(self._set_waiters, msg.get("id"), msg)

    def _apply_fields(self, msg: dict[str, Any]) -> None:
        if "board_online" in msg:
            self.board_online = bool(msg["board_online"])
        if "state" in msg and isinstance(msg["state"], str):
            self.board_state = msg["state"]
        if "models" in msg and isinstance(msg["models"], list):
            self.models = [str(m) for m in msg["models"]]
        if "default_model" in msg:
            dm = msg["default_model"]
            self.default_model = str(dm) if isinstance(dm, str) else None
        if "mute" in msg:
            self.mute = bool(msg["mute"])
        if "chime" in msg:
            self.chime = bool(msg["chime"])
        if "gain" in msg:
            g = msg["gain"]
            if isinstance(g, (int, float)) and not isinstance(g, bool) and math.isfinite(g):
                self.gain = min(MAX_GAIN, max(0.0, float(g)))
        if "room_sensors" in msg:
            self.room_sensors = bool(msg["room_sensors"])
        if "speech" in msg:
            self.speech = bool(msg["speech"])
        if "az" in msg:
            az = msg["az"]
            self.az = int(az) if isinstance(az, (int, float)) and not isinstance(az, bool) else None
        if not self.board_online:
            self.active_play_id = None
            self._fail_pending("ReSpeaker board is offline")

    def _handle_play_state(self, msg: dict[str, Any]) -> None:
        rid = msg.get("id")
        outcome = msg.get("outcome")
        if outcome == "playing":
            self.active_play_id = str(rid) if rid else None
            self._resolve_waiter(self._play_started, rid, msg)
            self._notify()
            return
        if self.active_play_id == rid:
            self.active_play_id = None
            if self.board_state == "playing":
                self.board_state = "idle"
        self._resolve_waiter(self._play_started, rid, msg)
        self._resolve_waiter(self._play_finished, rid, msg)
        self._notify()

    @staticmethod
    def _resolve_waiter(
        waiters: dict[str, asyncio.Future[dict[str, Any]]],
        rid: Any,
        msg: dict[str, Any],
    ) -> None:
        if not isinstance(rid, str):
            return
        fut = waiters.pop(rid, None)
        if fut is not None and not fut.done():
            fut.set_result(msg)

    @staticmethod
    def _pop_consume_future(
        waiters: dict[str, asyncio.Future[dict[str, Any]]],
        rid: str,
    ) -> None:
        fut = waiters.pop(rid, None)
        if fut is not None and fut.done() and not fut.cancelled():
            _ = fut.exception()

    def _fail_pending(self, reason: str) -> None:
        for waiters in (self._play_started, self._play_finished, self._start_waiters, self._set_waiters):
            for rid in list(waiters):
                fut = waiters.pop(rid, None)
                if fut is not None and not fut.done():
                    fut.set_exception(RspVoiceConnectionError(reason))

    async def _send_and_wait(
        self,
        payload: dict[str, Any],
        waiters: dict[str, asyncio.Future[dict[str, Any]]],
        timeout: float,
    ) -> dict[str, Any]:
        if not self.hub_connected:
            raise RspVoiceConnectionError("Not connected to rsp-hub")
        if not self.board_online:
            raise RspVoiceConnectionError("ReSpeaker board is offline")
        ws = self._ws
        if ws is None:
            raise RspVoiceConnectionError("Not connected to rsp-hub")
        rid = payload["id"]
        fut: asyncio.Future[dict[str, Any]] = asyncio.get_running_loop().create_future()
        waiters[rid] = fut
        try:
            await ws.send_json(payload)
            return await asyncio.wait_for(fut, timeout=timeout)
        except TimeoutError as err:
            raise RspVoiceCommandError(f"Timed out waiting for rsp-hub ({payload['type']})") from err
        finally:
            self._pop_consume_future(waiters, rid)

    async def async_play(
        self,
        url: str,
        *,
        announce: bool = True,
        chime: bool | None = None,
        wait_for_finish: bool = False,
        timeout: float | None = None,
    ) -> dict[str, Any]:
        """Send ha_play and await 'playing' (within command_timeout), then optionally 'played'."""
        if not self.hub_connected:
            raise RspVoiceConnectionError("Not connected to rsp-hub")
        if not self.board_online or self._ws is None:
            raise RspVoiceConnectionError("ReSpeaker board is offline")
        rid = uuid.uuid4().hex
        payload = {
            "type": "ha_play",
            "id": rid,
            "url": url,
            "announce": bool(announce),
            "chime": self.chime if chime is None else bool(chime),
        }
        loop = asyncio.get_running_loop()
        started_fut: asyncio.Future[dict[str, Any]] = loop.create_future()
        finished_fut: asyncio.Future[dict[str, Any]] | None = loop.create_future() if wait_for_finish else None
        self._play_started[rid] = started_fut
        if finished_fut is not None:
            self._play_finished[rid] = finished_fut
        start_wait = min(self._command_timeout, timeout) if timeout is not None else self._command_timeout
        finish_wait = timeout if timeout is not None else self._announce_timeout
        try:
            await self._ws.send_json(payload)
            try:
                msg = await asyncio.wait_for(started_fut, timeout=start_wait)
            except TimeoutError as err:
                raise RspVoiceCommandError("Timed out waiting for rsp-hub (ha_play)") from err
            if msg.get("outcome") != "playing":
                raise RspVoiceCommandError(msg.get("error") or f"Playback {msg.get('outcome') or 'failed'}")
            if finished_fut is None:
                return msg
            try:
                done_msg = await asyncio.wait_for(finished_fut, timeout=finish_wait)
            except TimeoutError as err:
                raise RspVoiceCommandError("Timed out waiting for playback completion") from err
            if done_msg.get("outcome") != "played":
                raise RspVoiceCommandError(done_msg.get("error") or f"Playback {done_msg.get('outcome') or 'failed'}")
            return done_msg
        finally:
            self._pop_consume_future(self._play_started, rid)
            self._pop_consume_future(self._play_finished, rid)

    async def async_stop(self) -> None:
        """Send ha_stop to interrupt active playback."""
        if not self.hub_connected:
            raise RspVoiceConnectionError("Not connected to rsp-hub")
        if not self.board_online or self._ws is None:
            raise RspVoiceConnectionError("ReSpeaker board is offline")
        await self._ws.send_json({"type": "ha_stop", "id": uuid.uuid4().hex})

    async def async_start(
        self,
        text: str,
        *,
        prompt: str = "",
        listen: bool = True,
        expires_in: int = 30,
        timeout: float | None = None,
    ) -> dict[str, Any]:
        """Send ha_start and await start_state 'speaking'."""
        clean_text = " ".join(text.split())
        if not clean_text or len(clean_text) > MAX_TEXT_LEN:
            raise RspVoiceCommandError("Start text must be 1 to 600 characters")
        clean_prompt = " ".join(prompt.split())[:MAX_TEXT_LEN]
        payload = {
            "type": "ha_start",
            "id": uuid.uuid4().hex,
            "text": clean_text,
            "prompt": clean_prompt,
            "listen": bool(listen),
            "expires_in": int(expires_in),
        }
        wait_s = timeout if timeout is not None else max(self._start_timeout, float(expires_in) + 5.0)
        msg = await self._send_and_wait(payload, self._start_waiters, wait_s)
        outcome = msg.get("outcome")
        if outcome != "speaking":
            raise RspVoiceCommandError(msg.get("error") or f"Start {outcome or 'failed'}")
        return msg

    async def async_set(
        self,
        *,
        default_model: str | None = None,
        mute: bool | None = None,
        chime: bool | None = None,
        gain: float | None = None,
        timeout: float | None = None,
    ) -> dict[str, Any]:
        """Send ha_set and await set_ack."""
        payload: dict[str, Any] = {"type": "ha_set", "id": uuid.uuid4().hex}
        if default_model is not None:
            payload["default_model"] = str(default_model)
        if mute is not None:
            payload["mute"] = bool(mute)
        if chime is not None:
            payload["chime"] = bool(chime)
        if gain is not None:
            payload["gain"] = min(MAX_GAIN, max(0.0, float(gain)))
        msg = await self._send_and_wait(payload, self._set_waiters, timeout or self._command_timeout)
        if not msg.get("ok"):
            raise RspVoiceCommandError(msg.get("error") or "Setting update rejected")
        self._apply_fields({k: v for k, v in payload.items() if k in ("default_model", "mute", "chime", "gain")})
        self._notify()
        return msg
