#!/usr/bin/env python3
"""Test 1, third approach: Gemini 4 Live with a frontier model behind it.

Google's Live API (gemini-4-live, in preview from 2026-12-02) has the hand-off built in: a tool
declared NON_BLOCKING lets the voice model keep talking while the client works on the call, and
the client's answer carries a scheduling hint (WHEN_IDLE, INTERRUPT or SILENT) that says when the
model should speak it. So this script declares ask_background(task), asks the background model
when the voice model calls it, and returns the answer as the tool result. The server detects
when the person talks over a reply and sends `interrupted`; the simulated speaker then drops the
rest of the reply, as a client must.

Same clips, turn-taking and outputs as qwen_live_probe.py. The key is a Google AI Studio API key
(aistudio.google.com/api-keys), read from --key-file or GEMINI_API_KEY. The free tier costs
nothing, but Google may use free-tier data to improve its products; the paid tier is
USD 3 per million audio tokens in and 12 out, about USD 0.005 and 0.018 a minute.

    python3 gemini_live_probe.py --out runs/gemini clips/*.wav --barge 3
"""
import argparse
import asyncio
import base64
import json
import os
import sys
import time
import urllib.parse
from pathlib import Path

import websockets

import qwen_live_probe as live

URL = "wss://generativelanguage.googleapis.com/ws/google.ai.generativelanguage.v1beta.GenerativeService.BidiGenerateContent"
INSTRUCTIONS = """You are a voice assistant speaking English with one person.
Keep replies short and natural, as in conversation.
You have a tool, ask_background, that reaches a background assistant that is much better at
reasoning, arithmetic, planning and facts. Use it for any question that needs working out, a
calculation, or knowledge you are not sure of. After calling it, tell the person in a few words
that you are working on it. When its result arrives, say that answer to the person in your own
words. Answer small talk, stories and well-known facts yourself."""
TOOL = {
    "name": "ask_background",
    "description": "Hand a question to the background assistant, which reasons carefully and knows more.",
    "parameters": {
        "type": "OBJECT",
        "properties": {"task": {"type": "STRING", "description": "The question, with every detail the person gave"}},
        "required": ["task"],
    },
    "behavior": "NON_BLOCKING",
}


class GeminiProbe(live.Probe):
    def __init__(self, args, clips):
        super().__init__(args, clips)
        self.dialog = []                        # (role, text) from the transcripts
        self.heard = []                         # input transcript of the current turn
        self.speaking = []                      # output transcript of the current turn
        self.interruptions = []
        self.cancelled = []                     # tool calls the server dropped
        self.usage_log = []

    def audio_message(self, data):
        return {"realtimeInput": {"audio": {"data": data, "mimeType": f"audio/pcm;rate={live.IN_RATE}"}}}

    def record(self, direction, event):
        shown = json.loads(json.dumps(event))
        for part in ((shown.get("serverContent") or {}).get("modelTurn") or {}).get("parts", []):
            if "inlineData" in part:
                part["inlineData"]["data"] = f"<{len(part['inlineData'].get('data', ''))} base64 chars>"
        self.log.write(json.dumps({"t": round(self.now(), 3), "dir": direction, "event": shown}) + "\n")

    def flush(self, parts, role, label):
        text = "".join(parts).strip()
        parts.clear()
        if text:
            self.dialog.append((role, text))
            self.say(f"<< {label}: {text}")

    async def receive(self, ws):
        async for message in ws:
            event = json.loads(message)
            self.record("in", event)
            turn = self.turns[-1] if self.turns else None
            if "setupComplete" in event:
                self.say("<< setupComplete")
                self.updated.set()
            if "serverContent" in event:
                await self.content(event["serverContent"], turn)
            if "toolCall" in event:
                for call in event["toolCall"].get("functionCalls", []):
                    task = (call.get("args") or {}).get("task", "")
                    self.say(f"<< hand-off {call.get('id')}: {task}")
                    self.pending[call.get("id")] = asyncio.create_task(self.background(ws, call, task))
            if "toolCallCancellation" in event:
                ids = event["toolCallCancellation"].get("ids", [])
                self.cancelled += ids
                self.say(f"<< tool calls cancelled: {ids}")
                for call_id in ids:
                    task = self.pending.pop(call_id, None)
                    if task:
                        task.cancel()
            if "usageMetadata" in event:
                self.usage = event["usageMetadata"]
                self.usage_log.append(self.usage)
            if "voiceActivity" in event:
                kind = event["voiceActivity"].get("type")
                self.say(f"<< voice activity {kind}")
                if kind == "ACTIVITY_END" and turn and turn.get("speech_end") is None:
                    turn["speech_end"] = self.now()
            if "goAway" in event:
                self.say(f"<< goAway {json.dumps(event['goAway'])}")
            known = {"setupComplete", "serverContent", "toolCall", "toolCallCancellation", "usageMetadata",
                     "goAway", "sessionResumptionUpdate", "voiceActivity"}
            if event and not known & event.keys():      # the server also sends empty messages
                self.say(f"<< {json.dumps(event)[:200]}")

    async def content(self, content, turn):
        for part in (content.get("modelTurn") or {}).get("parts", []):
            if "inlineData" in part:
                self.reply_audio(base64.b64decode(part["inlineData"].get("data", "")))
            elif part.get("text"):
                self.say(f"<< text: {part['text']}")
        if "inputTranscription" in content:
            if turn and turn["first_transcript"] is None:
                turn["first_transcript"] = self.now()
            self.heard.append(content["inputTranscription"].get("text", ""))
        if "outputTranscription" in content:
            self.flush(self.heard, "user", "heard")
            self.subtitles.append(self.now())
            self.speaking.append(content["outputTranscription"].get("text", ""))
        if content.get("interrupted"):
            dropped = self.stop_playback()
            self.interruptions.append(self.now())
            self.say(f"<< interrupted: dropped {dropped:.2f} s of reply not yet played")
        if content.get("turnComplete"):
            self.flush(self.heard, "user", "heard")
            self.flush(self.speaking, "assistant", "says")
            status = content.get("interactionStatus")
            self.say("<< turnComplete" + (f", {status}" if status else ""))

    async def background(self, ws, call, task):
        started = self.now()
        record = {"id": call.get("id"), "summary": task, "created": started}
        lines = [f"{role}: {text}" for role, text in self.dialog]
        prompt = f"Task from the voice model: {task}\nConversation so far:\n" + "\n".join(lines)
        try:
            answer = await asyncio.to_thread(self.ask_backend, prompt)
            record.update(answered=self.now(), answer=answer)
            self.say(f"   background answered in {self.now() - started:.2f} s: {answer}")
            response = {"result": answer}
        except Exception as error:      # tell the voice model, and show it in the summary
            record.update(answered=self.now(), error=repr(error))
            self.say(f"!! background failed: {error!r}")
            response = {"error": f"The background assistant failed: {error}"}
        if self.args.scheduling:
            response["scheduling"] = self.args.scheduling
        await self.send(ws, {"toolResponse": {"functionResponses": [
            {"id": call.get("id"), "name": call.get("name"), "response": response}]}})
        record["returned"] = self.now()
        self.delegations.append(record)
        self.pending.pop(call.get("id"), None)

    def summary(self):
        super().summary()
        extra = []
        for turn in self.turns:
            end, first = turn.get("speech_end"), turn["first_reply"]
            if end is not None:
                extra.append(f"{turn['clip']:22} end of speech detected {end - turn['end']:+.2f} s after the clip, "
                             + (f"first reply audio {first - end:+.2f} s after that" if first is not None else "no reply"))
        if self.interruptions:
            extra.append("interrupted the reply at " + ", ".join(f"{t:.2f}" for t in self.interruptions))
        if self.cancelled:
            extra.append(f"tool calls the server cancelled: {self.cancelled}")
        if extra:
            print("\n".join(extra))
            with open(self.args.out / "summary.txt", "a") as f:
                f.write("\n".join(extra) + "\n")


def setup_message(args):
    generation = {"responseModalities": ["AUDIO"],
                  "speechConfig": {"languageCode": args.language}}
    if args.voice:
        generation["speechConfig"]["voiceConfig"] = {"prebuiltVoiceConfig": {"voiceName": args.voice}}
    if args.thinking:
        generation["thinkingConfig"] = {"thinkingLevel": args.thinking}
    detection = {}
    if args.silence_ms is not None:
        detection["silenceDurationMs"] = args.silence_ms
    if args.end_sensitivity:
        detection["endOfSpeechSensitivity"] = f"END_SENSITIVITY_{args.end_sensitivity}"
    setup = {"model": f"models/{args.model}", "generationConfig": generation,
             "systemInstruction": {"parts": [{"text": args.instructions or INSTRUCTIONS}]},
             "tools": [{"functionDeclarations": [TOOL]}],
             "inputAudioTranscription": {}, "outputAudioTranscription": {}}
    if detection:
        setup["realtimeInputConfig"] = {"automaticActivityDetection": detection}
    return {"setup": setup}


async def run(args):
    key_file = Path(args.key_file).expanduser()
    key = key_file.read_text().strip() if key_file.exists() else os.environ.get("GEMINI_API_KEY", "")
    if not key:
        sys.exit(f"no key: put an AI Studio API key in {key_file} or GEMINI_API_KEY")
    if args.thinking and args.thinking != "MINIMAL" and args.scheduling:
        sys.exit("scheduling works only with MINIMAL thinking; add --scheduling ''")
    clips = [live.read_clip(p) for p in args.clips]
    probe = GeminiProbe(args, clips)
    base = args.url or URL
    url = base + ("&" if "?" in base else "?") + urllib.parse.urlencode({"key": key})
    async with websockets.connect(url, max_size=None) as ws:
        probe.t0 = time.monotonic()
        probe.say(f"connected to {base}")       # never print the key, which is in the query
        receiver = asyncio.create_task(probe.receive(ws))
        await probe.send(ws, setup_message(args))
        try:
            await asyncio.wait_for(probe.updated.wait(), 15)
        except asyncio.TimeoutError:
            probe.say("!! no setupComplete within 15 s")
            receiver.cancel()
            return 1
        streamer = asyncio.create_task(probe.stream(ws))
        try:
            await probe.drive()
        finally:
            probe.closed.set()
            for task in (streamer, receiver, *probe.pending.values()):
                task.cancel()
            probe.write_audio()
            probe.summary()
    return 0


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("clips", nargs="+", type=Path, help="16 kHz mono 16-bit WAV, one per turn")
    ap.add_argument("--out", type=Path, required=True, help="directory for the log and audio")
    ap.add_argument("--key-file", default="~/.config/gemini/api-key")
    ap.add_argument("--url", help="WebSocket URL without the key, for a stand-in server")
    ap.add_argument("--model", default="gemini-4-live")
    ap.add_argument("--voice", help="prebuilt voice name, e.g. Kore; the default for the language otherwise")
    ap.add_argument("--language", default="en-US")
    ap.add_argument("--thinking", choices=["MINIMAL", "LOW", "MEDIUM", "HIGH"],
                    help="thinking level; the server default is MINIMAL")
    ap.add_argument("--scheduling", default="WHEN_IDLE",
                    help="when the voice model speaks a tool result: WHEN_IDLE, INTERRUPT, SILENT, or '' for none")
    ap.add_argument("--silence-ms", type=int, help="end of turn after this much silence (server default ~800)")
    ap.add_argument("--end-sensitivity", choices=["HIGH", "LOW"])
    ap.add_argument("--instructions", help="replace this script's instructions")
    ap.add_argument("--settle", type=float, default=2.0, help="seconds of quiet that end a reply")
    ap.add_argument("--barge", type=float, help="start the last clip this long into the reply before it")
    ap.add_argument("--turn-timeout", type=float, default=60.0)
    ap.add_argument("--backend-url", default="https://openrouter.ai/api/v1")
    ap.add_argument("--backend-model", default="anthropic/claude-sonnet-5.5")
    ap.add_argument("--backend-key-env", default="OPENROUTER_API_KEY")
    ap.add_argument("--backend-max-tokens", type=int, default=400)
    ap.add_argument("--backend-timeout", type=float, default=60.0)
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    return asyncio.run(run(args))


if __name__ == "__main__":
    sys.exit(main())
