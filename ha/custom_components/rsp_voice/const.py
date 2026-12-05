"""Constants for the ReSpeaker Voice integration."""
from __future__ import annotations

from homeassistant.const import CONF_NAME, CONF_TOKEN, CONF_URL, Platform

DOMAIN = "rsp_voice"

DEFAULT_NAME = "ReSpeaker"
CLIENT_NAME = "ha-rsp-voice"

MAX_GAIN = 0.65
MAX_TEXT_LEN = 600

DEFAULT_COMMAND_TIMEOUT = 15.0
DEFAULT_ANNOUNCE_TIMEOUT = 120.0
DEFAULT_START_TIMEOUT = 35.0
DEFAULT_HANDSHAKE_TIMEOUT = 10.0

RECONNECT_MIN_DELAY = 1.0
RECONNECT_MAX_DELAY = 30.0

ACTIVE_PLAY_STATES = ("playing", "listening", "speaking")
SPEAKER_STATES = ["idle", "listening", "speaking", "playing", "offline"]

SERVICE_START_CONVERSATION = "start_conversation"
ATTR_MESSAGE = "message"
ATTR_EXTRA_SYSTEM_PROMPT = "extra_system_prompt"
ATTR_LISTEN = "listen"
ATTR_EXPIRES_IN = "expires_in"

PLATFORMS: list[Platform] = [
    Platform.MEDIA_PLAYER,
    Platform.ASSIST_SATELLITE,
    Platform.BINARY_SENSOR,
    Platform.SENSOR,
    Platform.SELECT,
    Platform.SWITCH,
]
