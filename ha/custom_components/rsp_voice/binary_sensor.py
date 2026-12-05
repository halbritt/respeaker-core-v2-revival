"""Binary sensor platform for ReSpeaker Voice."""
from __future__ import annotations

from homeassistant.components.binary_sensor import (
    BinarySensorDeviceClass,
    BinarySensorEntity,
)
from homeassistant.config_entries import ConfigEntry
from homeassistant.core import HomeAssistant
from homeassistant.helpers.entity_platform import AddEntitiesCallback

from .client import RspVoiceClient
from .entity import RspVoiceEntity


async def async_setup_entry(
    hass: HomeAssistant,
    entry: ConfigEntry,
    async_add_entities: AddEntitiesCallback,
) -> None:
    """Set up ReSpeaker binary sensors."""
    runtime = entry.runtime_data
    async_add_entities(
        [
            RspVoiceOnlineBinarySensor(entry, runtime.client, runtime.name),
            RspVoiceRoomSpeechBinarySensor(entry, runtime.client, runtime.name),
        ]
    )


class RspVoiceOnlineBinarySensor(RspVoiceEntity, BinarySensorEntity):
    """Connectivity sensor reflecting whether the battery board is connected to rsp-hub."""

    _attr_name = "Online"
    _attr_device_class = BinarySensorDeviceClass.CONNECTIVITY

    def __init__(self, entry: ConfigEntry, client: RspVoiceClient, device_name: str) -> None:
        super().__init__(entry, client, device_name, "online")

    @property
    def available(self) -> bool:
        """Stay available whenever rsp-hub itself is connected, even if board is off."""
        return self._client.hub_connected

    @property
    def is_on(self) -> bool:
        """Return True when the board is connected to rsp-hub."""
        return self._client.board_online


class RspVoiceRoomSpeechBinarySensor(RspVoiceEntity, BinarySensorEntity):
    """Opt-in boolean room speech activity sensor (no transcripts)."""

    _attr_name = "Room speech"
    _attr_device_class = BinarySensorDeviceClass.SOUND
    _attr_entity_registry_enabled_default = False

    def __init__(self, entry: ConfigEntry, client: RspVoiceClient, device_name: str) -> None:
        super().__init__(entry, client, device_name, "room_speech")

    @property
    def available(self) -> bool:
        """Available only when board is online and room_sensors is enabled on rsp-hub."""
        return self._client.entity_available and self._client.room_sensors

    @property
    def is_on(self) -> bool:
        """Return True when room speech activity is detected."""
        return self._client.speech
