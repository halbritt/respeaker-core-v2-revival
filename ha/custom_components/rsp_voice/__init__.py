"""ReSpeaker Voice integration for Home Assistant."""
from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

import voluptuous as vol
from homeassistant.config_entries import ConfigEntry
from homeassistant.core import HomeAssistant, ServiceCall
from homeassistant.exceptions import ConfigEntryAuthFailed, ConfigEntryNotReady, HomeAssistantError
from homeassistant.helpers import config_validation as cv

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
        vol.Required(ATTR_MESSAGE): cv.string,
        vol.Optional(ATTR_EXTRA_SYSTEM_PROMPT, default=""): cv.string,
        vol.Optional(ATTR_LISTEN, default=True): cv.boolean,
        vol.Optional(ATTR_EXPIRES_IN, default=30): vol.All(vol.Coerce(int), vol.Range(min=5, max=120)),
    }
)


@dataclass
class RspVoiceRuntime:
    """Runtime objects held per config entry."""

    entry: ConfigEntry
    client: RspVoiceClient
    name: str
    satellite: RspVoiceAssistSatellite | None = None


def _resolve_satellites(hass: HomeAssistant, entity_ids: list[str] | None) -> list[RspVoiceAssistSatellite]:
    runtimes: dict[str, RspVoiceRuntime] = hass.data.get(DOMAIN, {})
    sats = [rt.satellite for rt in runtimes.values() if rt.satellite is not None]
    if entity_ids:
        wanted = set(entity_ids)
        matched = [sat for sat in sats if sat.entity_id in wanted]
        if not matched:
            raise HomeAssistantError(f"No ReSpeaker assist_satellite matches {sorted(wanted)}")
        return matched
    if len(sats) == 1:
        return sats
    raise HomeAssistantError("Specify entity_id for rsp_voice.start_conversation")


def _register_services(hass: HomeAssistant) -> None:
    if hass.services.has_service(DOMAIN, SERVICE_START_CONVERSATION):
        return

    async def _handle_start_conversation(call: ServiceCall) -> None:
        raw_ids: Any = call.data.get("entity_id")
        if isinstance(raw_ids, str):
            entity_ids: list[str] | None = [raw_ids]
        elif isinstance(raw_ids, list):
            entity_ids = [str(eid) for eid in raw_ids]
        else:
            entity_ids = None
        targets = _resolve_satellites(hass, entity_ids)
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
    await hass.config_entries.async_forward_entry_setups(entry, PLATFORMS)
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
