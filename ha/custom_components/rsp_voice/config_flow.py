"""Config flow for ReSpeaker Voice."""
from __future__ import annotations

import logging
from typing import Any

import voluptuous as vol
from homeassistant.config_entries import ConfigFlow, ConfigFlowResult

from .client import RspVoiceAuthError, RspVoiceClient, RspVoiceConnectionError, make_aiohttp_ws_connect
from .const import CONF_NAME, CONF_TOKEN, CONF_URL, DEFAULT_NAME, DOMAIN

_LOGGER = logging.getLogger(__name__)

STEP_USER_SCHEMA = vol.Schema(
    {
        vol.Required(CONF_URL): str,
        vol.Required(CONF_TOKEN): str,
        vol.Optional(CONF_NAME, default=DEFAULT_NAME): str,
    }
)


class RspVoiceConfigFlow(ConfigFlow, domain=DOMAIN):
    """Handle a config flow for ReSpeaker Voice."""

    VERSION = 1

    async def async_step_user(self, user_input: dict[str, Any] | None = None) -> ConfigFlowResult:
        """Validate hub WS connection and create config entry."""
        errors: dict[str, str] = {}
        if user_input is not None:
            url = str(user_input[CONF_URL]).strip()
            token = str(user_input[CONF_TOKEN]).strip()
            name = str(user_input.get(CONF_NAME) or DEFAULT_NAME).strip() or DEFAULT_NAME
            if not url.startswith(("ws://", "wss://")):
                errors[CONF_URL] = "invalid_url"
            else:
                client = RspVoiceClient(url, token, ws_connect=make_aiohttp_ws_connect(self.hass))
                try:
                    await client.async_test_connection()
                except RspVoiceAuthError:
                    errors["base"] = "invalid_auth"
                except RspVoiceConnectionError:
                    errors["base"] = "cannot_connect"
                except Exception:
                    _LOGGER.exception("Unexpected error validating rsp-hub connection")
                    errors["base"] = "unknown"
                else:
                    await self.async_set_unique_id(url.rstrip("/"))
                    self._abort_if_unique_id_configured()
                    return self.async_create_entry(
                        title=name,
                        data={CONF_URL: url, CONF_TOKEN: token, CONF_NAME: name},
                    )
        return self.async_show_form(step_id="user", data_schema=STEP_USER_SCHEMA, errors=errors)
