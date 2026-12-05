"""Base entity for ReSpeaker Voice."""
from __future__ import annotations

from homeassistant.config_entries import ConfigEntry
from homeassistant.helpers.device_registry import DeviceInfo
from homeassistant.helpers.entity import Entity

from .client import RspVoiceClient
from .const import DOMAIN


class RspVoiceEntity(Entity):
    """Shared device metadata, availability, and push-subscription base."""

    _attr_has_entity_name = True
    _attr_should_poll = False

    def __init__(
        self,
        entry: ConfigEntry,
        client: RspVoiceClient,
        device_name: str,
        key: str,
    ) -> None:
        self._entry = entry
        self._client = client
        self._attr_unique_id = f"{entry.entry_id}_{key}"
        self._attr_device_info = DeviceInfo(
            identifiers={(DOMAIN, entry.entry_id)},
            name=device_name,
            manufacturer="Seeed Studio",
            model="ReSpeaker Core v2",
        )

    @property
    def available(self) -> bool:
        """Return True when both rsp-hub and the battery board are online."""
        return self._client.entity_available

    async def async_added_to_hass(self) -> None:
        """Subscribe to push updates from RspVoiceClient."""
        await super().async_added_to_hass()
        self.async_on_remove(self._client.add_listener(self._handle_client_update))

    def _handle_client_update(self) -> None:
        self.async_write_ha_state()


async def async_resolve_play_url(hass: object, entity_id: str, media_id: str) -> str:
    """Resolve media-source:// URIs and sign/absolutize local HA media URLs."""
    from homeassistant.components import media_source
    from homeassistant.components.media_player import async_process_play_media_url

    url = media_id
    if media_source.is_media_source_id(media_id):
        sourced = await media_source.async_resolve_media(hass, media_id, entity_id)
        url = sourced.url
    return async_process_play_media_url(hass, url)
