"""ReSpeaker Voice integration for Home Assistant."""
from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

import voluptuous as vol
from homeassistant.config_entries import ConfigEntry
from homeassistant.core import HomeAssistant, ServiceCall
from homeassistant.exceptions import ConfigEntryAuthFailed, ConfigEntryNotReady, HomeAssistantError
from homeassistant.helpers import config_validation as cv, device_registry as dr, entity_registry as er

from .client import RspVoiceAuthError, RspVoiceClient, RspVoiceConnectionError, make_aiohttp_ws_connect
from .const import (
    ATTR_EXPIRES_IN,
    ATTR_EXTRA_SYSTEM_PROMPT,
    ATTR_LISTEN,
    ATTR_MESSAGE,
    CONF_NAME,
    CONF_TOKEN,
    CONF_URL,
    DEFAULT_NAME,
    DOMAIN,
    PLATFORMS,
    SERVICE_START_CONVERSATION,
)

if TYPE_CHECKING:
    from .assist_satellite import RspVoiceAssistSatellite

START_CONVERSATION_SCHEMA = vol.Schema(
    {
        vol.Optional("entity_id"): cv.entity_ids,
        vol.Optional("device_id"): vol.Any(cv.string, [cv.string]),
        vol.Optional("area_id"): vol.Any(cv.string, [cv.string]),
        vol.Required(ATTR_MESSAGE): cv.string,
        vol.Optional(ATTR_EXTRA_SYSTEM_PROMPT, default=""): cv.string,
        vol.Optional(ATTR_LISTEN, default=True): cv.boolean,
        vol.Optional(ATTR_EXPIRES_IN, default=30): vol.All(vol.Coerce(int), vol.Range(min=5, max=120)),
    },
    extra=vol.ALLOW_EXTRA,
)


@dataclass
class RspVoiceRuntime:
    """Runtime objects held per config entry."""

    entry: ConfigEntry
    client: RspVoiceClient
    name: str
    satellite: RspVoiceAssistSatellite | None = None


def _as_str_list(raw: Any) -> list[str]:
    if raw is None:
        return []
    if isinstance(raw, str):
        return [raw]
    if isinstance(raw, (list, tuple, set)):
        return [str(item) for item in raw]
    return [str(raw)]


def _resolve_satellites(
    hass: HomeAssistant,
    entity_ids: list[str],
    device_ids: list[str],
    area_ids: list[str],
) -> list[RspVoiceAssistSatellite]:
    runtimes: dict[str, RspVoiceRuntime] = hass.data.get(DOMAIN, {})
    pairs = [(rt.entry.entry_id, rt.satellite) for rt in runtimes.values() if rt.satellite is not None]
    if not (entity_ids or device_ids or area_ids):
        if len(pairs) == 1:
            return [pairs[0][1]]
        raise HomeAssistantError("Specify target for rsp_voice.start_conversation")

    wanted_entities = set(entity_ids)
    wanted_devices = set(device_ids)
    wanted_areas = set(area_ids)
    dev_reg = dr.async_get(hass) if (wanted_devices or wanted_areas) else None
    ent_reg = er.async_get(hass) if wanted_areas else None
    matched: list[RspVoiceAssistSatellite] = []

    for entry_id, sat in pairs:
        hit = sat.entity_id in wanted_entities
        if not hit and dev_reg is not None and wanted_devices:
            for did in wanted_devices:
                dev = dev_reg.async_get(did)
                if dev is not None and (DOMAIN, entry_id) in dev.identifiers:
                    hit = True
                    break
        if not hit and wanted_areas:
            ent = ent_reg.async_get(sat.entity_id) if ent_reg is not None else None
            ent_area = getattr(ent, "area_id", None) if ent is not None else None
            if ent_area is not None:
                hit = ent_area in wanted_areas
            elif dev_reg is not None:
                dev = dev_reg.async_get_device(identifiers={(DOMAIN, entry_id)})
                hit = dev is not None and getattr(dev, "area_id", None) in wanted_areas
        if hit:
            matched.append(sat)

    if not matched:
        raise HomeAssistantError("No matching ReSpeaker assist_satellite target")
    return matched


def _register_services(hass: HomeAssistant) -> None:
    if hass.services.has_service(DOMAIN, SERVICE_START_CONVERSATION):
        return

    async def _handle_start_conversation(call: ServiceCall) -> None:
        targets = _resolve_satellites(
            hass,
            _as_str_list(call.data.get("entity_id")),
            _as_str_list(call.data.get("device_id")),
            _as_str_list(call.data.get("area_id")),
        )
        for sat in targets:
            await sat.async_start_conversation_action(
                message=call.data[ATTR_MESSAGE],
                extra_system_prompt=call.data.get(ATTR_EXTRA_SYSTEM_PROMPT, ""),
                listen=bool(call.data.get(ATTR_LISTEN, True)),
                expires_in=int(call.data.get(ATTR_EXPIRES_IN, 30)),
            )

    hass.services.async_register(
        DOMAIN,
        SERVICE_START_CONVERSATION,
        _handle_start_conversation,
        schema=START_CONVERSATION_SCHEMA,
    )


async def async_setup_entry(hass: HomeAssistant, entry: ConfigEntry) -> bool:
    """Set up ReSpeaker Voice from a config entry."""
    url = entry.data[CONF_URL]
    token = entry.data[CONF_TOKEN]
    name = entry.data.get(CONF_NAME, DEFAULT_NAME)
    client = RspVoiceClient(url, token, ws_connect=make_aiohttp_ws_connect(hass))
    try:
        await client.async_connect()
    except RspVoiceAuthError as err:
        raise ConfigEntryAuthFailed(str(err)) from err
    except RspVoiceConnectionError as err:
        raise ConfigEntryNotReady(str(err)) from err

    runtime = RspVoiceRuntime(entry=entry, client=client, name=name)
    entry.runtime_data = runtime
    hass.data.setdefault(DOMAIN, {})[entry.entry_id] = runtime
    _register_services(hass)
    try:
        await hass.config_entries.async_forward_entry_setups(entry, PLATFORMS)
    except BaseException:
        hass.data.get(DOMAIN, {}).pop(entry.entry_id, None)
        if not hass.data.get(DOMAIN) and hass.services.has_service(DOMAIN, SERVICE_START_CONVERSATION):
            hass.services.async_remove(DOMAIN, SERVICE_START_CONVERSATION)
        await client.async_stop_client()
        raise
    return True


async def async_unload_entry(hass: HomeAssistant, entry: ConfigEntry) -> bool:
    """Unload a ReSpeaker Voice config entry."""
    unload_ok = await hass.config_entries.async_unload_platforms(entry, PLATFORMS)
    runtime = hass.data.get(DOMAIN, {}).pop(entry.entry_id, None)
    if runtime is not None:
        await runtime.client.async_stop_client()
    if not hass.data.get(DOMAIN) and hass.services.has_service(DOMAIN, SERVICE_START_CONVERSATION):
        hass.services.async_remove(DOMAIN, SERVICE_START_CONVERSATION)
    return unload_ok
