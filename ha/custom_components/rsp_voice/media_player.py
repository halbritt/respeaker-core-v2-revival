"""Media player platform for ReSpeaker Voice (script.announce compatible)."""
from __future__ import annotations

from typing import Any

from homeassistant.components.media_player import (
    ATTR_MEDIA_ANNOUNCE,
    MediaPlayerDeviceClass,
    MediaPlayerEntity,
    MediaPlayerEntityFeature,
    MediaPlayerState,
)
from homeassistant.config_entries import ConfigEntry
from homeassistant.core import HomeAssistant
from homeassistant.exceptions import HomeAssistantError
from homeassistant.helpers.entity_platform import AddEntitiesCallback

from .client import RspVoiceClient, RspVoiceError
from .const import ACTIVE_PLAY_STATES, MAX_GAIN
from .entity import RspVoiceEntity, async_resolve_play_url


async def async_setup_entry(
    hass: HomeAssistant,
    entry: ConfigEntry,
    async_add_entities: AddEntitiesCallback,
) -> None:
    """Set up the ReSpeaker media player entity."""
    runtime = entry.runtime_data
    async_add_entities([RspVoiceMediaPlayer(entry, runtime.client, runtime.name)])


class RspVoiceMediaPlayer(RspVoiceEntity, MediaPlayerEntity):
    """Media player exposing ReSpeaker speaker playback for script.announce."""

    _attr_name = None
    _attr_device_class = MediaPlayerDeviceClass.SPEAKER
    _attr_supported_features = (
        MediaPlayerEntityFeature.PLAY_MEDIA
        | MediaPlayerEntityFeature.MEDIA_ANNOUNCE
        | MediaPlayerEntityFeature.STOP
        | MediaPlayerEntityFeature.VOLUME_SET
    )

    def __init__(self, entry: ConfigEntry, client: RspVoiceClient, device_name: str) -> None:
        super().__init__(entry, client, device_name, "media_player")

    @property
    def state(self) -> MediaPlayerState | None:
        """Report PLAYING during active playback or conversation, IDLE otherwise."""
        if not self.available:
            return None
        if self._client.board_state in ACTIVE_PLAY_STATES or self._client.active_play_id is not None:
            return MediaPlayerState.PLAYING
        return MediaPlayerState.IDLE

    @property
    def volume_level(self) -> float:
        """Map board gain (0.0..0.65) to HA volume_level (0.0..1.0)."""
        return round(min(1.0, max(0.0, self._client.gain / MAX_GAIN)), 4)

    async def async_set_volume_level(self, volume: float) -> None:
        """Set board gain clamped to [0.0, 0.65]."""
        clamped = min(1.0, max(0.0, float(volume)))
        gain = round(min(MAX_GAIN, max(0.0, clamped * MAX_GAIN)), 4)
        try:
            await self._client.async_set(gain=gain)
        except RspVoiceError as err:
            raise HomeAssistantError(str(err)) from err

    async def async_play_media(
        self,
        media_type: str,
        media_id: str,
        **kwargs: Any,
    ) -> None:
        """Play media or announcement; return once rsp-hub confirms 'playing'."""
        if not self.available:
            raise HomeAssistantError("ReSpeaker board is offline")
        try:
            signed_url = await async_resolve_play_url(self.hass, self.entity_id, media_id)
            announce = bool(kwargs.get(ATTR_MEDIA_ANNOUNCE, False))
            await self._client.async_play(signed_url, announce=announce, wait_for_finish=False)
        except RspVoiceError as err:
            raise HomeAssistantError(str(err)) from err
        self.async_write_ha_state()

    async def async_media_stop(self) -> None:
        """Stop active playback on the board."""
        try:
            await self._client.async_stop()
        except RspVoiceError as err:
            raise HomeAssistantError(str(err)) from err
