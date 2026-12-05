"""Sensor platform for ReSpeaker Voice."""
from __future__ import annotations

from homeassistant.components.sensor import SensorDeviceClass, SensorEntity
from homeassistant.config_entries import ConfigEntry
from homeassistant.core import HomeAssistant
from homeassistant.helpers.entity_platform import AddEntitiesCallback

from .client import RspVoiceClient
from .const import SPEAKER_STATES
from .entity import RspVoiceEntity


async def async_setup_entry(
    hass: HomeAssistant,
    entry: ConfigEntry,
    async_add_entities: AddEntitiesCallback,
) -> None:
    """Set up ReSpeaker sensors."""
    runtime = entry.runtime_data
    async_add_entities(
        [
            RspVoiceStateSensor(entry, runtime.client, runtime.name),
            RspVoiceAzimuthSensor(entry, runtime.client, runtime.name),
        ]
    )


class RspVoiceStateSensor(RspVoiceEntity, SensorEntity):
    """Current ReSpeaker voice assistant state."""

    _attr_name = "State"
    _attr_device_class = SensorDeviceClass.ENUM
    _attr_options = SPEAKER_STATES

    def __init__(self, entry: ConfigEntry, client: RspVoiceClient, device_name: str) -> None:
        super().__init__(entry, client, device_name, "state")

    @property
    def native_value(self) -> str | None:
        """Return current speaker state string if valid for the enum, else None."""
        return self._client.board_state if self._client.board_state in SPEAKER_STATES else None


class RspVoiceAzimuthSensor(RspVoiceEntity, SensorEntity):
    """Opt-in talker azimuth direction sensor in degrees (0..359)."""

    _attr_name = "Talker azimuth"
    _attr_native_unit_of_measurement = "°"
    _attr_entity_registry_enabled_default = False

    def __init__(self, entry: ConfigEntry, client: RspVoiceClient, device_name: str) -> None:
        super().__init__(entry, client, device_name, "az")

    @property
    def available(self) -> bool:
        """Available only when board is online and room_sensors is enabled on rsp-hub."""
        return self._client.entity_available and self._client.room_sensors

    @property
    def native_value(self) -> int | None:
        """Return latest talker azimuth or None when unknown."""
        return self._client.az
