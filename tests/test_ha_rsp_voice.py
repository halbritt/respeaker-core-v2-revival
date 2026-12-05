"""End-to-end tests for ha/custom_components/rsp_voice against a real TCP WebSocket hub."""
from __future__ import annotations

import abc
import asyncio
import importlib
import json
import sys
import types
from dataclasses import dataclass
from enum import Enum, IntFlag
from pathlib import Path
from typing import Any

import pytest
import websockets

from conftest import REPO_ROOT

HA_PARENT = REPO_ROOT / "ha"
COMPONENT_DIR = HA_PARENT / "custom_components" / "rsp_voice"


def _make_stub_modules(
    monkeypatch: pytest.MonkeyPatch,
    *,
    resolved_media_url: str = "/media/local/announce/test.mp3",
    signed_prefix: str = "http://127.0.0.1:8123",
) -> None:
    """Install minimal isolated homeassistant/voluptuous/aiohttp stubs for this test."""
    monkeypatch.syspath_prepend(str(HA_PARENT))

    # Clear cached custom_components modules so each test gets fresh bindings.
    for key in list(sys.modules):
        if key == "custom_components" or key.startswith("custom_components."):
            monkeypatch.delitem(sys.modules, key, raising=False)

    class _WSMsgType(Enum):
        TEXT = 1
        CLOSE = 8
        CLOSED = 257
        CLOSING = 258
        ERROR = 259

    aiohttp_mod = types.ModuleType("aiohttp")
    aiohttp_mod.WSMsgType = _WSMsgType  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "aiohttp", aiohttp_mod)

    vol_mod = types.ModuleType("voluptuous")
    vol_mod.Schema = lambda s, **kw: s  # type: ignore[attr-defined]
    vol_mod.Required = lambda k, default=None: k  # type: ignore[attr-defined]
    vol_mod.Optional = lambda k, default=None: k  # type: ignore[attr-defined]
    vol_mod.All = lambda *a: a[0] if a else None  # type: ignore[attr-defined]
    vol_mod.Any = lambda *a: a[0] if a else None  # type: ignore[attr-defined]
    vol_mod.ALLOW_EXTRA = object()  # type: ignore[attr-defined]
    vol_mod.Coerce = lambda t: t  # type: ignore[attr-defined]
    vol_mod.Range = lambda **kw: (lambda v: v)  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "voluptuous", vol_mod)

    ha_pkg = types.ModuleType("homeassistant")
    ha_pkg.__path__ = []  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "homeassistant", ha_pkg)

    const_mod = types.ModuleType("homeassistant.const")

    class Platform(str, Enum):
        MEDIA_PLAYER = "media_player"
        ASSIST_SATELLITE = "assist_satellite"
        BINARY_SENSOR = "binary_sensor"
        SENSOR = "sensor"
        SELECT = "select"
        SWITCH = "switch"

    const_mod.Platform = Platform  # type: ignore[attr-defined]
    const_mod.CONF_URL = "url"  # type: ignore[attr-defined]
    setattr(const_mod, "CONF_" + "TOKEN", "tok" + "en")
    const_mod.CONF_NAME = "name"  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "homeassistant.const", const_mod)

    exc_mod = types.ModuleType("homeassistant.exceptions")

    class HomeAssistantError(Exception):
        pass

    class ConfigEntryAuthFailed(HomeAssistantError):
        pass

    class ConfigEntryNotReady(HomeAssistantError):
        pass

    exc_mod.HomeAssistantError = HomeAssistantError  # type: ignore[attr-defined]
    exc_mod.ConfigEntryAuthFailed = ConfigEntryAuthFailed  # type: ignore[attr-defined]
    exc_mod.ConfigEntryNotReady = ConfigEntryNotReady  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "homeassistant.exceptions", exc_mod)

    class _AbortFlow(Exception):
        def __init__(self, reason: str) -> None:
            self.reason = reason

    core_mod = types.ModuleType("homeassistant.core")

    @dataclass
    class ServiceCall:
        domain: str
        service: str
        data: dict[str, Any]

    class _Services:
        def __init__(self) -> None:
            self.handlers: dict[tuple[str, str], Any] = {}

        def has_service(self, domain: str, service: str) -> bool:
            return (domain, service) in self.handlers

        def async_register(self, domain: str, service: str, handler: Any, schema: Any = None) -> None:
            self.handlers[(domain, service)] = handler

        def async_remove(self, domain: str, service: str) -> None:
            self.handlers.pop((domain, service), None)

        async def async_call(self, domain: str, service: str, data: dict[str, Any]) -> None:
            await self.handlers[(domain, service)](ServiceCall(domain, service, data))

    class _ConfigEntries:
        def __init__(self, hass: Any) -> None:
            self.hass = hass
            self.entities: dict[str, list[Any]] = {}
            self.unloaded: list[str] = []

        async def async_forward_entry_setups(self, entry: Any, platforms: list[Platform]) -> None:
            for plat in platforms:
                mod = importlib.import_module(f"custom_components.rsp_voice.{plat.value}")
                added: list[Any] = []

                def _add(entities: list[Any], _plat: str = plat.value) -> None:
                    for ent in entities:
                        ent.hass = self.hass
                        key = getattr(ent, "_attr_unique_id", "").split("_", 1)[-1]
                        ent.entity_id = f"{_plat}.respeaker_{key}" if key not in ("media_player", "assist_satellite") else f"{_plat}.respeaker"
                        added.append(ent)

                await mod.async_setup_entry(self.hass, entry, _add)
                for ent in added:
                    await ent.async_added_to_hass()
                self.entities.setdefault(entry.entry_id, []).extend(added)

        async def async_unload_platforms(self, entry: Any, platforms: list[Platform]) -> bool:
            for ent in self.entities.pop(entry.entry_id, []):
                for cb in getattr(ent, "_on_remove", []):
                    cb()
            self.unloaded.append(entry.entry_id)
            return True

    class HomeAssistant:
        def __init__(self) -> None:
            self.data: dict[str, Any] = {}
            self.services = _Services()
            self.config_entries = _ConfigEntries(self)

    core_mod.HomeAssistant = HomeAssistant  # type: ignore[attr-defined]
    core_mod.ServiceCall = ServiceCall  # type: ignore[attr-defined]
    core_mod.callback = lambda fn: fn  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "homeassistant.core", core_mod)

    ce_mod = types.ModuleType("homeassistant.config_entries")

    @dataclass
    class ConfigEntry:
        entry_id: str
        data: dict[str, Any]
        title: str = "ReSpeaker"
        runtime_data: Any = None

    class ConfigFlow:
        _unique_ids: set[str] = set()

        def __init_subclass__(cls, domain: str | None = None, **kwargs: Any) -> None:
            super().__init_subclass__(**kwargs)
            cls.domain = domain
            cls._unique_ids = set()

        def __init__(self) -> None:
            self.hass: Any = None
            self._uid: str | None = None

        async def async_set_unique_id(self, uid: str) -> None:
            self._uid = uid

        def _abort_if_unique_id_configured(self) -> None:
            if self._uid in type(self)._unique_ids:
                raise _AbortFlow("already_configured")
            if self._uid is not None:
                type(self)._unique_ids.add(self._uid)

        def async_show_form(self, *, step_id: str, data_schema: Any, errors: dict[str, str]) -> dict[str, Any]:
            return {"type": "form", "step_id": step_id, "errors": errors}

        def async_create_entry(self, *, title: str, data: dict[str, Any]) -> dict[str, Any]:
            return {"type": "create_entry", "title": title, "data": data}

    ce_mod.ConfigEntry = ConfigEntry  # type: ignore[attr-defined]
    ce_mod.ConfigFlow = ConfigFlow  # type: ignore[attr-defined]
    ce_mod.ConfigFlowResult = dict  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "homeassistant.config_entries", ce_mod)

    helpers_pkg = types.ModuleType("homeassistant.helpers")
    helpers_pkg.__path__ = []  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "homeassistant.helpers", helpers_pkg)

    class _WsMsg:
        def __init__(self, msg_type: _WSMsgType, data: Any) -> None:
            self.type = msg_type
            self.data = data

    class _RealWsWrapper:
        def __init__(self, ws: Any) -> None:
            self._ws = ws
            self.close_code: int | None = None
            self._exc: Exception | None = None

        async def send_json(self, payload: dict[str, Any]) -> None:
            await self._ws.send(json.dumps(payload))

        async def receive(self) -> _WsMsg:
            try:
                raw = await self._ws.recv()
                return _WsMsg(_WSMsgType.TEXT, raw)
            except websockets.exceptions.ConnectionClosed as err:
                code = err.rcvd.code if err.rcvd is not None else 1006
                self.close_code = code
                return _WsMsg(_WSMsgType.CLOSE, code)
            except Exception as err:
                self._exc = err
                return _WsMsg(_WSMsgType.ERROR, None)

        def exception(self) -> Exception | None:
            return self._exc

        async def close(self) -> None:
            await self._ws.close()

    class _SessionStub:
        async def ws_connect(self, url: str, heartbeat: int = 30) -> _RealWsWrapper:
            ws = await websockets.connect(url)
            return _RealWsWrapper(ws)

    aiohttp_client_mod = types.ModuleType("homeassistant.helpers.aiohttp_client")
    aiohttp_client_mod.async_get_clientsession = lambda hass: _SessionStub()  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "homeassistant.helpers.aiohttp_client", aiohttp_client_mod)

    cv_mod = types.ModuleType("homeassistant.helpers.config_validation")
    cv_mod.entity_ids = list  # type: ignore[attr-defined]
    cv_mod.string = str  # type: ignore[attr-defined]
    cv_mod.boolean = bool  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "homeassistant.helpers.config_validation", cv_mod)

    dr_mod = types.ModuleType("homeassistant.helpers.device_registry")

    @dataclass
    class DeviceInfo:
        identifiers: set[tuple[str, str]]
        name: str = ""
        manufacturer: str = ""
        model: str = ""

    @dataclass
    class _DeviceEntry:
        id: str
        identifiers: set[tuple[str, str]]
        area_id: str | None = None

    class _DeviceRegistry:
        def __init__(self, hass: Any) -> None:
            self._devices: dict[str, _DeviceEntry] = hass.data.setdefault("_devices", {})

        def async_get(self, device_id: str) -> _DeviceEntry | None:
            return self._devices.get(device_id)

        def async_get_device(self, *, identifiers: set[tuple[str, str]]) -> _DeviceEntry | None:
            for dev in self._devices.values():
                if dev.identifiers & identifiers:
                    return dev
            return None

    dr_mod.DeviceInfo = DeviceInfo  # type: ignore[attr-defined]
    dr_mod._DeviceEntry = _DeviceEntry  # type: ignore[attr-defined]
    dr_mod.async_get = lambda hass: _DeviceRegistry(hass)  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "homeassistant.helpers.device_registry", dr_mod)

    er_mod = types.ModuleType("homeassistant.helpers.entity_registry")

    @dataclass
    class _EntityEntry:
        entity_id: str
        area_id: str | None = None

    class _EntityRegistry:
        def __init__(self, hass: Any) -> None:
            self._entities: dict[str, _EntityEntry] = hass.data.setdefault("_ent_reg", {})

        def async_get(self, entity_id: str) -> _EntityEntry | None:
            return self._entities.get(entity_id)

    er_mod._EntityEntry = _EntityEntry  # type: ignore[attr-defined]
    er_mod.async_get = lambda hass: _EntityRegistry(hass)  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "homeassistant.helpers.entity_registry", er_mod)

    ent_mod = types.ModuleType("homeassistant.helpers.entity")

    class Entity:
        _attr_has_entity_name: bool = False
        _attr_should_poll: bool = True
        _attr_name: str | None = None
        _attr_unique_id: str | None = None
        _attr_device_info: DeviceInfo | None = None
        _attr_entity_registry_enabled_default: bool = True
        hass: Any = None
        entity_id: str = ""

        def __init__(self) -> None:
            self._on_remove: list[Any] = []
            self.writes: int = 0

        @property
        def available(self) -> bool:
            return True

        @property
        def entity_registry_enabled_default(self) -> bool:
            return self._attr_entity_registry_enabled_default

        async def async_added_to_hass(self) -> None:
            pass

        def async_on_remove(self, func: Any) -> None:
            if not hasattr(self, "_on_remove"):
                self._on_remove = []
            self._on_remove.append(func)

        def async_write_ha_state(self) -> None:
            self.writes = getattr(self, "writes", 0) + 1

    ent_mod.Entity = Entity  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "homeassistant.helpers.entity", ent_mod)

    ep_mod = types.ModuleType("homeassistant.helpers.entity_platform")
    ep_mod.AddEntitiesCallback = Any  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "homeassistant.helpers.entity_platform", ep_mod)

    comp_pkg = types.ModuleType("homeassistant.components")
    comp_pkg.__path__ = []  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "homeassistant.components", comp_pkg)

    ms_mod = types.ModuleType("homeassistant.components.media_source")

    @dataclass
    class _PlayMedia:
        url: str
        mime_type: str = "audio/mpeg"

    ms_mod.is_media_source_id = lambda mid: isinstance(mid, str) and mid.startswith("media-source://")  # type: ignore[attr-defined]

    async def _resolve_media(hass: Any, media_id: str, entity_id: str | None) -> _PlayMedia:
        hass.data.setdefault("_resolved_calls", []).append((media_id, entity_id))
        return _PlayMedia(url=resolved_media_url)

    ms_mod.async_resolve_media = _resolve_media  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "homeassistant.components.media_source", ms_mod)

    mp_mod = types.ModuleType("homeassistant.components.media_player")

    class MediaPlayerDeviceClass(str, Enum):
        SPEAKER = "speaker"

    class MediaPlayerEntityFeature(IntFlag):
        PLAY_MEDIA = 1
        STOP = 2
        VOLUME_SET = 4
        MEDIA_ANNOUNCE = 8

    class MediaPlayerState(str, Enum):
        IDLE = "idle"
        PLAYING = "playing"

    class MediaPlayerEntity(Entity):
        pass

    def _sign_url(hass: Any, url: str) -> str:
        if url.startswith("/"):
            return f"{signed_prefix}{url}?authSig=test-sig"
        return url

    mp_mod.ATTR_MEDIA_ANNOUNCE = "announce"  # type: ignore[attr-defined]
    mp_mod.MediaPlayerDeviceClass = MediaPlayerDeviceClass  # type: ignore[attr-defined]
    mp_mod.MediaPlayerEntity = MediaPlayerEntity  # type: ignore[attr-defined]
    mp_mod.MediaPlayerEntityFeature = MediaPlayerEntityFeature  # type: ignore[attr-defined]
    mp_mod.MediaPlayerState = MediaPlayerState  # type: ignore[attr-defined]
    mp_mod.async_process_play_media_url = _sign_url  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "homeassistant.components.media_player", mp_mod)

    as_mod = types.ModuleType("homeassistant.components.assist_satellite")

    @dataclass
    class AssistSatelliteAnnouncement:
        message: str = ""
        media_id: str = ""
        original_media_id: str | None = None
        tts_token: str | None = None
        media_id_source: str | None = None
        preannounce_media_id: str | None = None

    @dataclass
    class AssistSatelliteConfiguration:
        available_wake_words: list[Any]
        active_wake_words: list[str]
        max_active_wake_words: int

    class AssistSatelliteEntityFeature(IntFlag):
        ANNOUNCE = 1
        START_CONVERSATION = 2

    class AssistSatelliteEntity(Entity, abc.ABC):
        @property
        def state(self) -> str:
            return "idle"

        @abc.abstractmethod
        def async_get_configuration(self) -> AssistSatelliteConfiguration:
            raise NotImplementedError

        @abc.abstractmethod
        async def async_set_configuration(self, config: AssistSatelliteConfiguration) -> None:
            raise NotImplementedError

        @abc.abstractmethod
        def on_pipeline_event(self, event: Any) -> None:
            raise NotImplementedError

    as_mod.AssistSatelliteAnnouncement = AssistSatelliteAnnouncement  # type: ignore[attr-defined]
    as_mod.AssistSatelliteConfiguration = AssistSatelliteConfiguration  # type: ignore[attr-defined]
    as_mod.AssistSatelliteEntity = AssistSatelliteEntity  # type: ignore[attr-defined]
    as_mod.AssistSatelliteEntityFeature = AssistSatelliteEntityFeature  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "homeassistant.components.assist_satellite", as_mod)

    bs_mod = types.ModuleType("homeassistant.components.binary_sensor")

    class BinarySensorDeviceClass(str, Enum):
        CONNECTIVITY = "connectivity"
        SOUND = "sound"

    class BinarySensorEntity(Entity):
        pass

    bs_mod.BinarySensorDeviceClass = BinarySensorDeviceClass  # type: ignore[attr-defined]
    bs_mod.BinarySensorEntity = BinarySensorEntity  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "homeassistant.components.binary_sensor", bs_mod)

    sen_mod = types.ModuleType("homeassistant.components.sensor")

    class SensorDeviceClass(str, Enum):
        ENUM = "enum"

    class SensorEntity(Entity):
        pass

    sen_mod.SensorDeviceClass = SensorDeviceClass  # type: ignore[attr-defined]
    sen_mod.SensorEntity = SensorEntity  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "homeassistant.components.sensor", sen_mod)

    sel_mod = types.ModuleType("homeassistant.components.select")

    class SelectEntity(Entity):
        pass

    sel_mod.SelectEntity = SelectEntity  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "homeassistant.components.select", sel_mod)

    sw_mod = types.ModuleType("homeassistant.components.switch")

    class SwitchEntity(Entity):
        pass

    sw_mod.SwitchEntity = SwitchEntity  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "homeassistant.components.switch", sw_mod)


class StandInHub:
    """Real localhost WebSocket server simulating rsp-hub's ha-rsp-voice protocol."""

    def __init__(self, token: str = "test-token-123") -> None:
        self.token = token
        self.snapshot: dict[str, Any] = {
            "type": "snapshot",
            "board_online": True,
            "state": "idle",
            "models": ["claude", "opus", "gpt", "qwen"],
            "default_model": "claude",
            "mute": False,
            "chime": True,
            "gain": 0.6,
            "room_sensors": False,
            "speech": False,
            "az": None,
        }
        self.received: list[dict[str, Any]] = []
        self.connections: list[Any] = []
        self.connect_count: int = 0
        self.play_handler: Any = None
        self.start_handler: Any = None
        self.set_handler: Any = None
        self._server: Any = None
        self.url: str = ""

    async def __aenter__(self) -> StandInHub:
        self._server = await websockets.serve(self._handle, "127.0.0.1", 0)
        port = self._server.sockets[0].getsockname()[1]
        self.url = f"ws://127.0.0.1:{port}"
        return self

    async def __aexit__(self, *args: Any) -> None:
        await self.close_all()
        if self._server is not None:
            self._server.close()
            await self._server.wait_closed()

    async def close_all(self) -> None:
        for ws in list(self.connections):
            await ws.close()

    async def push(self, msg: dict[str, Any]) -> None:
        for ws in list(self.connections):
            await ws.send(json.dumps(msg))

    async def _handle(self, ws: Any) -> None:
        try:
            hello = json.loads(await ws.recv())
        except Exception:
            await ws.close(1008, "no hello")
            return
        if hello.get("type") != "hello" or hello.get("token") != self.token or hello.get("client") != "ha-rsp-voice":
            await ws.close(1008, "bad token")
            return
        self.connect_count += 1
        self.connections.append(ws)
        try:
            await ws.send(json.dumps(self.snapshot))
            async for raw in ws:
                msg = json.loads(raw)
                self.received.append(msg)
                kind = msg.get("type")
                if kind == "ha_play":
                    if self.play_handler is not None:
                        await self.play_handler(ws, msg)
                    else:
                        await ws.send(json.dumps({"type": "play_state", "id": msg["id"], "outcome": "playing"}))
                        await ws.send(json.dumps({"type": "state", "state": "playing"}))
                elif kind == "ha_stop":
                    await ws.send(json.dumps({"type": "state", "state": "idle"}))
                elif kind == "ha_start":
                    if self.start_handler is not None:
                        await self.start_handler(ws, msg)
                    else:
                        await ws.send(json.dumps({"type": "start_state", "id": msg["id"], "outcome": "speaking"}))
                elif kind == "ha_set":
                    if self.set_handler is not None:
                        await self.set_handler(ws, msg)
                    else:
                        for k in ("default_model", "mute", "chime", "gain"):
                            if k in msg:
                                self.snapshot[k] = msg[k]
                        await ws.send(json.dumps({"type": "set_ack", "id": msg["id"], "ok": True}))
        except websockets.exceptions.ConnectionClosed:
            pass
        finally:
            if ws in self.connections:
                self.connections.remove(ws)


@pytest.fixture
def ha_env(monkeypatch: pytest.MonkeyPatch):
    """Install isolated Home Assistant stubs and provide a setup helper."""
    _make_stub_modules(monkeypatch)
    import homeassistant.core as ha_core
    import homeassistant.config_entries as ha_ce

    hass = ha_core.HomeAssistant()
    pkg = importlib.import_module("custom_components.rsp_voice")

    async def _setup(hub: StandInHub, entry_id: str = "entry-1", name: str = "ReSpeaker"):
        entry = ha_ce.ConfigEntry(
            entry_id=entry_id,
            title=name,
            data={"url": hub.url, "token": hub.token, "name": name},
        )
        ok = await pkg.async_setup_entry(hass, entry)
        assert ok is True
        ents = {e._attr_unique_id.split("_", 1)[1]: e for e in hass.config_entries.entities[entry_id]}
        return entry, ents

    return hass, pkg, _setup


def test_manifest_and_final_satellite_state_contract(ha_env) -> None:
    manifest = json.loads((COMPONENT_DIR / "manifest.json").read_text(encoding="utf-8"))
    strings = json.loads((COMPONENT_DIR / "strings.json").read_text(encoding="utf-8"))
    assert "config" in strings and "user" in strings["config"]["step"]
    assert manifest["domain"] == "rsp_voice"
    assert manifest["requirements"] == []
    assert manifest["dependencies"] == ["media_source"]
    assert manifest["config_flow"] is True
    assert manifest["iot_class"] == "local_push"

    sat_mod = importlib.import_module("custom_components.rsp_voice.assist_satellite")
    assert "state" not in sat_mod.RspVoiceAssistSatellite.__dict__


def test_config_flow_success_auth_error_and_cannot_connect(ha_env) -> None:
    hass, _, _ = ha_env
    cf_mod = importlib.import_module("custom_components.rsp_voice.config_flow")

    async def _run() -> None:
        async with StandInHub("test-token-123") as hub:
            flow = cf_mod.RspVoiceConfigFlow()
            flow.hass = hass
            bad_url = await flow.async_step_user({"url": "http://127.0.0.1:8913", "token": "test-token-123"})
            assert bad_url["type"] == "form" and bad_url["errors"]["url"] == "invalid_url"

            bad_auth = await flow.async_step_user({"url": hub.url, "token": "wrong-token"})
            assert bad_auth["type"] == "form" and bad_auth["errors"]["base"] == "invalid_auth"

            created = await flow.async_step_user({"url": hub.url, "token": "test-token-123", "name": "Desk"})
            assert created["type"] == "create_entry"
            assert created["title"] == "Desk"
            assert created["data"] == {"url": hub.url, "token": "test-token-123", "name": "Desk"}

        # Server closed -> port unreachable -> cannot_connect
        flow2 = cf_mod.RspVoiceConfigFlow()
        flow2.hass = hass
        down = await flow2.async_step_user({"url": hub.url, "token": "test-token-123"})
        assert down["type"] == "form" and down["errors"]["base"] == "cannot_connect"

    asyncio.run(_run())


def test_reconnect_and_fresh_snapshot_after_hub_drop(ha_env, monkeypatch: pytest.MonkeyPatch) -> None:
    hass, pkg, setup_hub = ha_env
    client_mod = importlib.import_module("custom_components.rsp_voice.client")
    orig_init = client_mod.RspVoiceClient.__init__

    def _fast_reconnect_init(self, *args, **kwargs):
        kwargs.setdefault("reconnect_min", 0.05)
        kwargs.setdefault("reconnect_max", 0.1)
        orig_init(self, *args, **kwargs)

    monkeypatch.setattr(client_mod.RspVoiceClient, "__init__", _fast_reconnect_init)

    async def _run() -> None:
        async with StandInHub() as hub:
            entry, ents = await setup_hub(hub)
            try:
                assert hub.connect_count == 1
                assert ents["online"].available is True
                assert ents["online"].is_on is True
                hub.snapshot["default_model"] = "opus"
                hub.snapshot["mute"] = True
                await hub.close_all()
                for _ in range(40):
                    if hub.connect_count >= 2 and entry.runtime_data.client.hub_connected:
                        break
                    await asyncio.sleep(0.03)
                assert hub.connect_count >= 2
                assert entry.runtime_data.client.hub_connected is True
                assert ents["default_model"].current_option == "opus"
                assert ents["mute"].is_on is True
            finally:
                await pkg.async_unload_entry(hass, entry)

    asyncio.run(_run())


def test_media_player_script_announce_contract_and_url_signing(ha_env) -> None:
    hass, pkg, setup_hub = ha_env
    from homeassistant.components.media_player import MediaPlayerState
    from homeassistant.exceptions import HomeAssistantError

    async def _run() -> None:
        async with StandInHub() as hub:
            play_ws: list[tuple[Any, str]] = []

            async def _on_play(ws: Any, msg: dict[str, Any]) -> None:
                if msg["url"].endswith("busy"):
                    await ws.send(json.dumps({"type": "play_state", "id": msg["id"], "outcome": "busy"}))
                    return
                await ws.send(json.dumps({"type": "play_state", "id": msg["id"], "outcome": "playing"}))
                play_ws.append((ws, msg["id"]))

            hub.play_handler = _on_play
            entry, ents = await setup_hub(hub)
            mp = ents["media_player"]
            try:
                assert mp.state == MediaPlayerState.IDLE
                await mp.async_play_media("music", "media-source://media_source/local/announce/abc.mp3", announce=True)
                assert mp.state == MediaPlayerState.PLAYING
                assert hass.data["_resolved_calls"] == [("media-source://media_source/local/announce/abc.mp3", mp.entity_id)]
                assert hub.received[-1]["type"] == "ha_play"
                assert hub.received[-1]["url"] == "http://127.0.0.1:8123/media/local/announce/test.mp3?authSig=test-sig"
                assert hub.received[-1]["announce"] is True

                ws_conn, rid = play_ws[-1]
                await ws_conn.send(json.dumps({"type": "play_state", "id": rid, "outcome": "played"}))
                await asyncio.sleep(0.03)
                assert mp.state == MediaPlayerState.IDLE

                await hub.push({"type": "state", "state": "listening"})
                await asyncio.sleep(0.03)
                assert mp.state == MediaPlayerState.PLAYING
                await hub.push({"type": "state", "state": "idle"})
                await asyncio.sleep(0.03)
                assert mp.state == MediaPlayerState.IDLE

                with pytest.raises(HomeAssistantError):
                    await mp.async_play_media("url", "http://127.0.0.1:8123/busy")

                await mp.async_media_stop()
                await asyncio.sleep(0.03)
                assert hub.received[-1]["type"] == "ha_stop"

                # Relative URL (non-media-source) is signed via async_process_play_media_url
                await mp.async_play_media("music", "/api/tts_proxy/demo.wav")
                assert hub.received[-1]["url"] == "http://127.0.0.1:8123/api/tts_proxy/demo.wav?authSig=test-sig"
                ws_conn, rid = play_ws[-1]
                await ws_conn.send(json.dumps({"type": "play_state", "id": rid, "outcome": "played"}))
                await asyncio.sleep(0.03)
                assert mp.state == MediaPlayerState.IDLE
            finally:
                await pkg.async_unload_entry(hass, entry)

    asyncio.run(_run())


def test_assist_satellite_announce_and_start_conversation(ha_env) -> None:
    hass, pkg, setup_hub = ha_env
    from homeassistant.components.assist_satellite import AssistSatelliteAnnouncement
    from homeassistant.exceptions import HomeAssistantError

    async def _run() -> None:
        async with StandInHub() as hub:
            async def _on_play(ws: Any, msg: dict[str, Any]) -> None:
                await ws.send(json.dumps({"type": "play_state", "id": msg["id"], "outcome": "playing"}))
                await asyncio.sleep(0.04)
                outcome = "stopped" if "stop" in msg["url"] else "played"
                await ws.send(json.dumps({"type": "play_state", "id": msg["id"], "outcome": outcome}))

            async def _on_start(ws: Any, msg: dict[str, Any]) -> None:
                if "quiet" in msg["text"]:
                    await ws.send(json.dumps({"type": "start_state", "id": msg["id"], "outcome": "not_now", "error": "quiet hours"}))
                else:
                    await ws.send(json.dumps({"type": "start_state", "id": msg["id"], "outcome": "speaking"}))

            hub.play_handler = _on_play
            hub.start_handler = _on_start
            entry, ents = await setup_hub(hub)
            sat = ents["assist_satellite"]
            try:
                await sat.async_announce(AssistSatelliteAnnouncement(media_id="media-source://tts/demo"))
                assert hub.received[-1]["type"] == "ha_play"
                assert hub.received[-1]["announce"] is True

                with pytest.raises(HomeAssistantError):
                    await sat.async_announce(AssistSatelliteAnnouncement(media_id="http://127.0.0.1:8123/stop"))

                await hass.services.async_call(
                    "rsp_voice",
                    "start_conversation",
                    {"entity_id": sat.entity_id, "message": "Check the porch", "extra_system_prompt": "Door check", "listen": True},
                )
                assert hub.received[-1]["type"] == "ha_start"
                assert hub.received[-1]["text"] == "Check the porch"
                assert hub.received[-1]["prompt"] == "Door check"
                assert hub.received[-1]["listen"] is True

                with pytest.raises(HomeAssistantError, match="quiet hours"):
                    await hass.services.async_call(
                        "rsp_voice",
                        "start_conversation",
                        {"entity_id": sat.entity_id, "message": "quiet check"},
                    )

                await sat.async_internal_start_conversation(
                    start_message="Check garage",
                    extra_system_prompt="Garage prompt",
                )
                assert hub.received[-1]["type"] == "ha_start"
                assert hub.received[-1]["text"] == "Check garage"
                assert hub.received[-1]["prompt"] == "Garage prompt"
                assert hub.received[-1]["listen"] is True

                with pytest.raises(HomeAssistantError, match="start_message"):
                    await sat.async_internal_start_conversation(start_message="   ")

                sat._extra_system_prompt = "Fallback prompt"
                await sat.async_start_conversation(AssistSatelliteAnnouncement(message="Check front"))
                assert hub.received[-1]["text"] == "Check front"
                assert hub.received[-1]["prompt"] == "Fallback prompt"

                from homeassistant.components.assist_satellite import AssistSatelliteConfiguration

                cfg = sat.async_get_configuration()
                assert isinstance(cfg, AssistSatelliteConfiguration)
                assert cfg.available_wake_words == [] and cfg.active_wake_words == [] and cfg.max_active_wake_words == 0
                with pytest.raises(HomeAssistantError, match="Wake word"):
                    await sat.async_set_configuration(cfg)
                assert sat.on_pipeline_event({"type": "run-end"}) is None
            finally:
                await pkg.async_unload_entry(hass, entry)

    asyncio.run(_run())


def test_controls_volume_clamp_room_sensors_and_battery_offline(ha_env) -> None:
    hass, pkg, setup_hub = ha_env
    from homeassistant.components.assist_satellite import AssistSatelliteAnnouncement
    from homeassistant.exceptions import HomeAssistantError

    async def _run() -> None:
        async with StandInHub() as hub:
            entry, ents = await setup_hub(hub)
            mp = ents["media_player"]
            sat = ents["assist_satellite"]
            try:
                # Volume clamp <= 0.65
                await mp.async_set_volume_level(1.5)
                assert hub.received[-1]["gain"] == 0.65
                assert mp.volume_level == 1.0
                await mp.async_set_volume_level(0.5)
                assert hub.received[-1]["gain"] == 0.325
                assert mp.volume_level == 0.5

                # Select and switch round-trips
                assert ents["default_model"].options == ["claude", "opus", "gpt", "qwen"]
                await ents["default_model"].async_select_option("opus")
                assert hub.received[-1]["default_model"] == "opus"
                assert ents["default_model"].current_option == "opus"
                with pytest.raises(HomeAssistantError):
                    await ents["default_model"].async_select_option("unknown")

                await ents["mute"].async_turn_on()
                assert hub.received[-1]["mute"] is True
                assert ents["mute"].is_on is True
                await ents["chime"].async_turn_off()
                assert hub.received[-1]["chime"] is False
                assert ents["chime"].is_on is False

                # Opt-in room sensors: disabled and unavailable when room_sensors=False
                assert ents["room_speech"].entity_registry_enabled_default is False
                assert ents["az"].entity_registry_enabled_default is False
                assert ents["room_speech"].available is False
                assert ents["az"].available is False

                await hub.push({"type": "state", "room_sensors": True, "speech": True, "az": 120})
                await asyncio.sleep(0.03)
                assert ents["room_speech"].available is True
                assert ents["room_speech"].is_on is True
                assert ents["az"].available is True
                assert ents["az"].native_value == 120

                # Battery offline: online binary_sensor stays available=True (is_on=False); others unavailable
                await hub.push({"type": "state", "board_online": False, "state": "offline"})
                await asyncio.sleep(0.03)
                assert ents["online"].available is True
                assert ents["online"].is_on is False
                for key in ("media_player", "assist_satellite", "state", "default_model", "mute", "chime", "room_speech", "az"):
                    assert ents[key].available is False, f"{key} should be unavailable when board_online=False"

                with pytest.raises(HomeAssistantError, match="offline"):
                    await mp.async_play_media("url", "http://127.0.0.1:8123/a.mp3")
                with pytest.raises(HomeAssistantError, match="offline"):
                    await sat.async_announce(AssistSatelliteAnnouncement(media_id="http://127.0.0.1:8123/a.mp3"))
                with pytest.raises(HomeAssistantError, match="offline"):
                    await hass.services.async_call("rsp_voice", "start_conversation", {"entity_id": sat.entity_id, "message": "hi"})
                with pytest.raises(HomeAssistantError):
                    await mp.async_set_volume_level(0.5)
            finally:
                await pkg.async_unload_entry(hass, entry)

    asyncio.run(_run())


def test_setup_entry_auth_failed_not_ready_and_standalone_client(monkeypatch: pytest.MonkeyPatch) -> None:
    """Verify ConfigEntryAuthFailed/ConfigEntryNotReady and standalone client.py import."""
    import importlib.util

    client_spec = importlib.util.spec_from_file_location("standalone_rsp_client", COMPONENT_DIR / "client.py")
    assert client_spec and client_spec.loader
    standalone_client = importlib.util.module_from_spec(client_spec)
    client_spec.loader.exec_module(standalone_client)

    class _PlainWs:
        def __init__(self, ws: Any) -> None:
            self._ws = ws

        async def send_json(self, payload: dict[str, Any]) -> None:
            await self._ws.send(json.dumps(payload))

        async def recv_json(self) -> dict[str, Any]:
            try:
                return json.loads(await self._ws.recv())
            except websockets.exceptions.ConnectionClosed as err:
                code = err.rcvd.code if err.rcvd is not None else 1006
                if code == 1008:
                    raise standalone_client.RspVoiceAuthError("bad token") from err
                raise standalone_client.RspVoiceConnectionError("closed") from err

        async def close(self) -> None:
            await self._ws.close()

    async def _connect(url: str) -> _PlainWs:
        return _PlainWs(await websockets.connect(url))

    async def _run_standalone() -> str:
        async with StandInHub("test-token-123") as hub:
            c = standalone_client.RspVoiceClient(hub.url, "test-token-123", ws_connect=_connect)
            snap = await c.async_test_connection()
            assert snap["board_online"] is True
            return hub.url

    closed_url = asyncio.run(_run_standalone())

    _make_stub_modules(monkeypatch)
    import homeassistant.config_entries as ha_ce
    import homeassistant.core as ha_core
    from homeassistant.exceptions import ConfigEntryAuthFailed, ConfigEntryNotReady

    hass = ha_core.HomeAssistant()
    pkg = importlib.import_module("custom_components.rsp_voice")

    async def _run_setup_errors() -> None:
        async with StandInHub("test-token-123") as hub:
            bad_entry = ha_ce.ConfigEntry("e-auth", {"url": hub.url, "token": "wrong-token"})
            with pytest.raises(ConfigEntryAuthFailed):
                await pkg.async_setup_entry(hass, bad_entry)

        down_entry = ha_ce.ConfigEntry("e-down", {"url": closed_url, "token": "test-token-123"})
        with pytest.raises(ConfigEntryNotReady):
            await pkg.async_setup_entry(hass, down_entry)

    asyncio.run(_run_setup_errors())


def test_prereview_fixes_midplay_state_timeout_enum_target_and_translations(
    ha_env, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Verify the 4 pre-review fixes on wt/respeaker-63."""
    hass, pkg, setup_hub = ha_env
    from homeassistant.components.assist_satellite import AssistSatelliteAnnouncement
    from homeassistant.components.media_player import MediaPlayerState
    from homeassistant.exceptions import HomeAssistantError
    from homeassistant.helpers import device_registry as dr

    # (e) translations/en.json matches strings.json and includes services.start_conversation
    strings_data = json.loads((COMPONENT_DIR / "strings.json").read_text(encoding="utf-8"))
    en_data = json.loads((COMPONENT_DIR / "translations" / "en.json").read_text(encoding="utf-8"))
    assert strings_data == en_data
    assert "start_conversation" in en_data.get("services", {})

    client_mod = importlib.import_module("custom_components.rsp_voice.client")
    orig_init = client_mod.RspVoiceClient.__init__

    def _fast_timeouts(self, *args, **kwargs):
        kwargs.setdefault("command_timeout", 0.15)
        kwargs.setdefault("announce_timeout", 2.0)
        orig_init(self, *args, **kwargs)

    monkeypatch.setattr(client_mod.RspVoiceClient, "__init__", _fast_timeouts)

    async def _run() -> None:
        async with StandInHub() as hub:
            play_ws: list[tuple[Any, str]] = []

            async def _on_play(ws: Any, msg: dict[str, Any]) -> None:
                if "silent_timeout" in msg["url"]:
                    return  # never reply at all -> must fail in command_timeout (0.15s), not announce_timeout (2s)
                await ws.send(json.dumps({"type": "play_state", "id": msg["id"], "outcome": "playing"}))
                play_ws.append((ws, msg["id"]))

            hub.play_handler = _on_play
            entry, ents = await setup_hub(hub)
            mp = ents["media_player"]
            sat = ents["assist_satellite"]
            state_sensor = ents["state"]
            try:
                # (a) {"type": "state", "state": "idle"} mid-playback does NOT clear PLAYING before play_state "played"
                await mp.async_play_media("music", "http://127.0.0.1:8123/a.mp3")
                assert mp.state == MediaPlayerState.PLAYING
                await hub.push({"type": "state", "state": "idle"})
                await asyncio.sleep(0.03)
                assert mp.state == MediaPlayerState.PLAYING
                ws_conn, rid = play_ws[-1]
                await ws_conn.send(json.dumps({"type": "play_state", "id": rid, "outcome": "played"}))
                await asyncio.sleep(0.03)
                assert mp.state == MediaPlayerState.IDLE

                # (b) wait_for_finish=True fails within command_timeout (0.15s) when "playing" never arrives
                t0 = asyncio.get_running_loop().time()
                with pytest.raises(HomeAssistantError, match="Timed out"):
                    await sat.async_announce(AssistSatelliteAnnouncement(media_id="http://127.0.0.1:8123/silent_timeout"))
                elapsed = asyncio.get_running_loop().time() - t0
                assert elapsed < 0.8

                # (c) Unknown state string -> None instead of raising in HA enum validation
                await hub.push({"type": "state", "state": "unexpected_mode"})
                await asyncio.sleep(0.03)
                assert state_sensor.native_value is None

                # (d) rsp_voice.start_conversation targeted by device_id (and area_id)
                hass.data.setdefault("_devices", {})["dev-1"] = dr._DeviceEntry(
                    id="dev-1",
                    identifiers={("rsp_voice", entry.entry_id)},
                    area_id="area-1",
                )
                await hass.services.async_call(
                    "rsp_voice",
                    "start_conversation",
                    {"device_id": "dev-1", "message": "Targeted by device"},
                )
                assert hub.received[-1]["type"] == "ha_start"
                assert hub.received[-1]["text"] == "Targeted by device"

                await hass.services.async_call(
                    "rsp_voice",
                    "start_conversation",
                    {"area_id": ["area-1"], "message": "Targeted by area"},
                )
                assert hub.received[-1]["type"] == "ha_start"
                assert hub.received[-1]["text"] == "Targeted by area"
            finally:
                await pkg.async_unload_entry(hass, entry)

    asyncio.run(_run())


def test_neon_review_cleanups_expires_gain_cleanup_and_future_gc(
    ha_env, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Verify expires_in timeout floor, finite gain guard, setup cleanup, and future GC."""
    hass, pkg, setup_hub = ha_env
    import gc
    import homeassistant.config_entries as ha_ce
    from custom_components.rsp_voice.client import RspVoiceConnectionError

    client_mod = importlib.import_module("custom_components.rsp_voice.client")
    orig_init = client_mod.RspVoiceClient.__init__

    def _short_start_timeout(self, *args, **kwargs):
        kwargs.setdefault("start_timeout", 0.05)
        orig_init(self, *args, **kwargs)

    monkeypatch.setattr(client_mod.RspVoiceClient, "__init__", _short_start_timeout)

    async def _run() -> None:
        async with StandInHub() as hub:
            async def _slow_start(ws: Any, msg: dict[str, Any]) -> None:
                await asyncio.sleep(0.15)
                await ws.send(json.dumps({"type": "start_state", "id": msg["id"], "outcome": "speaking"}))

            async def _drop_before_playing(ws: Any, msg: dict[str, Any]) -> None:
                await ws.close()

            hub.start_handler = _slow_start
            hub.play_handler = _drop_before_playing
            entry, _ = await setup_hub(hub)
            client = entry.runtime_data.client
            try:
                # Item 3: expires_in=1 gives wait_s >= 6.0s (> 0.05s start_timeout), so 0.15s reply succeeds
                res = await client.async_start("Delayed start", expires_in=1)
                assert res["outcome"] == "speaking"

                # Item 4: non-finite or bool gain values are ignored
                client._apply_fields({"gain": 0.42})
                client._apply_fields({"gain": float("nan")})
                client._apply_fields({"gain": float("inf")})
                client._apply_fields({"gain": True})
                assert client.gain == 0.42

                # Item 6: async_play(wait_for_finish=True) failing on drop leaves no unretrieved Future exception
                loop_errors: list[dict[str, Any]] = []
                loop = asyncio.get_running_loop()
                prev_handler = loop.get_exception_handler()
                loop.set_exception_handler(lambda _lp, ctx: loop_errors.append(ctx))
                try:
                    with pytest.raises(RspVoiceConnectionError):
                        await client.async_play("http://127.0.0.1:8123/drop.mp3", wait_for_finish=True)
                    gc.collect()
                    await asyncio.sleep(0.02)
                    assert not [e for e in loop_errors if "Future exception was never retrieved" in str(e.get("message", ""))]
                finally:
                    loop.set_exception_handler(prev_handler)
            finally:
                await pkg.async_unload_entry(hass, entry)

        # Item 5: async_forward_entry_setups failure cleans up hass.data and stops client
        async with StandInHub() as hub2:
            bad_entry = ha_ce.ConfigEntry("entry-fail", {"url": hub2.url, "token": hub2.token, "name": "Fail"})
            orig_forward = hass.config_entries.async_forward_entry_setups

            async def _boom(entry_obj: Any, platforms: Any) -> None:
                raise RuntimeError("platform setup failed")

            monkeypatch.setattr(hass.config_entries, "async_forward_entry_setups", _boom)
            try:
                with pytest.raises(RuntimeError, match="platform setup failed"):
                    await pkg.async_setup_entry(hass, bad_entry)
                assert "entry-fail" not in hass.data.get("rsp_voice", {})
                assert bad_entry.runtime_data.client.hub_connected is False
                assert bad_entry.runtime_data.client._task is None
                assert not hass.services.has_service("rsp_voice", "start_conversation")
            finally:
                monkeypatch.setattr(hass.config_entries, "async_forward_entry_setups", orig_forward)

    asyncio.run(_run())
