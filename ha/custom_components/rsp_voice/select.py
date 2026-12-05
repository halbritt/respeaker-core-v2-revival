"""Select platform for ReSpeaker Voice."""
from __future__ import annotations

from homeassistant.components.select import SelectEntity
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
    """Set up ReSpeaker select entities."""
    runtime = entry.runtime_data
    async_add_entities([RspVoiceModelSelect(entry, runtime.client, runtime.name)])


class RspVoiceModelSelect(RspVoiceEntity, SelectEntity):
    """Select entity for the default background reasoning model."""

    _attr_name = "Default model"

    def __init__(self, entry: ConfigEntry, client: RspVoiceClient, device_name: str) -> None:
        super().__init__(entry, client, device_name, "default_model")

    @property
    def options(self) -> list[str]:
        """Return available background model names from rsp-hub snapshot."""
        return list(self._client.models)

    @property
    def current_option(self) -> str | None:
        """Return currently selected default model if in options."""
        if self._client.default_model in self._client.models:
            return self._client.default_model
        return None

    async def async_select_option(self, option: str) -> None:
        """Update the default background model via rsp-hub ha_set."""
        if option not in self._client.models:
            raise HomeAssistantError(f"Unsupported model: {option}")
        try:
            await self._client.async_set(default_model=option)
        except RspVoiceError as err:
            raise HomeAssistantError(str(err)) from err
