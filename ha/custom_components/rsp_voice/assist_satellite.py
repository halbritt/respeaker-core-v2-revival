"""Assist satellite platform for ReSpeaker Voice."""
from __future__ import annotations

from typing import TYPE_CHECKING, Any

from homeassistant.components.assist_satellite import (
    AssistSatelliteAnnouncement,
    AssistSatelliteConfiguration,
    AssistSatelliteEntity,
    AssistSatelliteEntityFeature,
)
from homeassistant.config_entries import ConfigEntry
from homeassistant.core import HomeAssistant, callback
from homeassistant.exceptions import HomeAssistantError
from homeassistant.helpers.entity_platform import AddEntitiesCallback

from .client import RspVoiceClient, RspVoiceError
from .entity import RspVoiceEntity, async_resolve_play_url

if TYPE_CHECKING:
    from homeassistant.components.assist_pipeline import PipelineEvent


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

    @callback
    def async_get_configuration(self) -> AssistSatelliteConfiguration:
        """Return wake-word configuration (managed on the board)."""
        return AssistSatelliteConfiguration(
            available_wake_words=[],
            active_wake_words=[],
            max_active_wake_words=0,
        )

    async def async_set_configuration(self, config: AssistSatelliteConfiguration) -> None:
        """Reject HA-side wake-word updates since wake detection runs on the board."""
        raise HomeAssistantError("Wake word configuration is managed on the ReSpeaker speaker")

    @callback
    def on_pipeline_event(self, event: PipelineEvent | Any) -> None:
        """Receive Assist pipeline events (no-op for on-device Gemini Live sessions)."""
        return None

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

    async def async_internal_start_conversation(
        self,
        start_message: str | None = None,
        start_media_id: str | None = None,
        extra_system_prompt: str | None = None,
        preannounce: bool = True,
        preannounce_media_id: Any = None,
    ) -> None:
        """Start an on-device Gemini Live conversation, bypassing HA's built-in pipeline gate."""
        message = (start_message or "").strip()
        if not message:
            raise HomeAssistantError("start_conversation requires start_message")
        await self.async_start_conversation_action(
            message=message,
            extra_system_prompt=extra_system_prompt or "",
            listen=True,
        )

    async def async_start_conversation(self, start_announcement: AssistSatelliteAnnouncement) -> None:
        """Start an interactive Gemini Live conversation on the board."""
        message = str(getattr(start_announcement, "message", None) or "").strip()
        if not message:
            raise HomeAssistantError("start_conversation requires a message")
        extra_prompt = str(getattr(self, "_extra_system_prompt", None) or "")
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
