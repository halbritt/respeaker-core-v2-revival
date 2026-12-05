"""Assist satellite platform for ReSpeaker Voice."""
from __future__ import annotations

from homeassistant.components.assist_satellite import (
    AssistSatelliteAnnouncement,
    AssistSatelliteEntity,
    AssistSatelliteEntityFeature,
)
from homeassistant.config_entries import ConfigEntry
from homeassistant.core import HomeAssistant
from homeassistant.exceptions import HomeAssistantError
from homeassistant.helpers.entity_platform import AddEntitiesCallback

from .client import RspVoiceClient, RspVoiceError
from .entity import RspVoiceEntity, async_resolve_play_url


async def async_setup_entry(
    hass: HomeAssistant,
    entry: ConfigEntry,
    async_add_entities: AddEntitiesCallback,
) -> None:
    """Set up the ReSpeaker Assist satellite entity."""
    runtime = entry.runtime_data
    entity = RspVoiceAssistSatellite(entry, runtime.client, runtime.name)
    runtime.satellite = entity
    async_add_entities([entity])


class RspVoiceAssistSatellite(RspVoiceEntity, AssistSatelliteEntity):
    """Assist satellite supporting announcements and Gemini Live conversation starts."""

    _attr_name = None
    _attr_supported_features = (
        AssistSatelliteEntityFeature.ANNOUNCE
        | AssistSatelliteEntityFeature.START_CONVERSATION
    )

    def __init__(self, entry: ConfigEntry, client: RspVoiceClient, device_name: str) -> None:
        super().__init__(entry, client, device_name, "assist_satellite")

    async def async_announce(self, announcement: AssistSatelliteAnnouncement) -> None:
        """Play announcement media on the board and await terminal 'played' outcome."""
        if not self.available:
            raise HomeAssistantError("ReSpeaker board is offline")
        media_id = getattr(announcement, "media_id", None)
        if not media_id:
            raise HomeAssistantError("Announcement has no media_id")
        try:
            signed_url = await async_resolve_play_url(self.hass, self.entity_id, media_id)
            await self._client.async_play(signed_url, announce=True, wait_for_finish=True)
        except RspVoiceError as err:
            raise HomeAssistantError(str(err)) from err

    async def async_start_conversation(self, start_announcement: AssistSatelliteAnnouncement) -> None:
        """Start an interactive Gemini Live conversation on the board."""
        message = str(getattr(start_announcement, "message", None) or "").strip()
        if not message:
            raise HomeAssistantError("start_conversation requires a message")
        extra_prompt = str(getattr(start_announcement, "extra_system_prompt", None) or "")
        await self.async_start_conversation_action(
            message=message,
            extra_system_prompt=extra_prompt,
            listen=True,
        )

    async def async_start_conversation_action(
        self,
        *,
        message: str,
        extra_system_prompt: str = "",
        listen: bool = True,
        expires_in: int = 30,
    ) -> None:
        """Execute rsp_voice.start_conversation via rsp-hub ha_start."""
        if not self.available:
            raise HomeAssistantError("ReSpeaker board is offline")
        try:
            await self._client.async_start(
                message,
                prompt=extra_system_prompt,
                listen=listen,
                expires_in=expires_in,
            )
        except RspVoiceError as err:
            raise HomeAssistantError(str(err)) from err
