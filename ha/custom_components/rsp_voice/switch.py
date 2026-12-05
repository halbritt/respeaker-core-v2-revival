"""Switch platform for ReSpeaker Voice."""
from __future__ import annotations

from typing import Any

from homeassistant.components.switch import SwitchEntity
from homeassistant.config_entries import ConfigEntry
from homeassistant.core import HomeAssistant
from homeassistant.exceptions import HomeAssistantError
from homeassistant.helpers.entity_platform import AddEntitiesCallback

from .client import RspVoiceClient, RspVoiceError
from .entity import RspVoiceEntity


async def async_setup_entry(
    hass: HomeAssistant,
    entry: ConfigEntry,
    async_add_entities: AddEntitiesCallback,
) -> None:
    """Set up ReSpeaker switch entities."""
    runtime = entry.runtime_data
    async_add_entities(
        [
            RspVoiceBoolSwitch(entry, runtime.client, runtime.name, "mute", "Mute"),
            RspVoiceBoolSwitch(entry, runtime.client, runtime.name, "chime", "Chime"),
        ]
    )


class RspVoiceBoolSwitch(RspVoiceEntity, SwitchEntity):
    """Switch backed by a boolean setting on rsp-hub (mute or chime)."""

    def __init__(
        self,
        entry: ConfigEntry,
        client: RspVoiceClient,
        device_name: str,
        field: str,
        label: str,
    ) -> None:
        super().__init__(entry, client, device_name, field)
        self._field = field
        self._attr_name = label

    @property
    def is_on(self) -> bool:
        """Return current boolean setting state."""
        return bool(getattr(self._client, self._field))

    async def async_turn_on(self, **kwargs: Any) -> None:
        """Enable setting via ha_set."""
        await self._set_value(True)

    async def async_turn_off(self, **kwargs: Any) -> None:
        """Disable setting via ha_set."""
        await self._set_value(False)

    async def _set_value(self, value: bool) -> None:
        try:
            await self._client.async_set(**{self._field: value})
        except RspVoiceError as err:
            raise HomeAssistantError(str(err)) from err
