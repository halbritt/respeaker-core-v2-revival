#!/usr/bin/env python3
"""Test 1, second approach: Qwen's standalone voice model with our own hand-off.

The live service (qwen_live_probe.py) wraps a voice model and passes tasks to the client. This
script does that work itself with the standalone real-time model (qwen-audio-3.1-realtime-plus
by default), so nothing depends on the preview model the live service uses.

The voice model gets one tool, ask_background(task). When it calls it, the script answers at
once that the work has started, so the voice model can tell the person, and asks the background
model in parallel. When the answer comes back, the script puts it into the conversation and asks
the voice model to speak it. If the person starts talking while the reply plays
(input_audio_buffer.speech_started), the simulated speaker drops the rest of the reply, as a
client must.

Same clips, options and outputs as qwen_live_probe.py, plus --turn and --voice for this model.

    python3 qwen_realtime_probe.py --out runs/realtime clips/*.wav --barge 3
"""
import argparse
import asyncio
import json
import sys
import time
import uuid
from pathlib import Path

import websockets

import qwen_live_probe as live

INSTRUCTIONS = """You are a voice assistant speaking English with one person.
Keep replies short and natural, as in conversation.
You have a tool, ask_background, that reaches a background assistant that is much better at
reasoning, arithmetic, planning and facts. Use it for any question that needs working out, a
calculation, or knowledge you are not sure of. After calling it, tell the person in a few words
that you are working on it. Its answer arrives later as a system message: then say that answer
to the person in your own words. Answer small talk yourself."""
TOOL = {
    "type": "function",
    "function": {
        "name": "ask_background",
        "description": ("Hand a question to the background assistant, which reasons carefully and "
                        "knows more. It answers later, in a system message."),
        "parameters": {
            "type": "object",
            "properties": {"task": {"type": "string",
                                    "description": "The question, with every detail the person gave"}},
            "required": ["task"],
        },
    },
}


class RealtimeProbe(live.Probe):
    APPEND = "input_audio_buffer.append"

    def __init__(self, args, clips):
        super().__init__(args, clips)
        self.idle = asyncio.Event()             # no response in progress
        self.idle.set()
        self.dialog = []                        # (role, text) from the transcripts
        self.speaking = []                      # text of the reply being spoken
        self.interruptions = []
        self.suppress = False                   # drop leftover audio of a cancelled response

    async def respond(self, ws):
        """Ask for a response once the one in progress has finished."""
        await self.idle.wait()
        self.idle.clear()
        await self.send(ws, {"type": "response.create", "response": {"modalities": ["audio", "text"]}})

    async def receive(self, ws):
        async for message in ws:
            event = json.loads(message)
            self.record("in", event)
            kind = event.get("type")
            turn = self.turns[-1] if self.turns else None
            if kind in ("session.created", "session.updated"):
                self.say(f"<< {kind}: {json.dumps(event.get('session', {}))[:300]}")
                if kind == "session.updated":
                    self.updated.set()
            elif kind == "input_audio_buffer.speech_started":
                # as in Qwen's own client: stop playback, cancel the response, drop its leftovers
                self.say("<< speech started")
                if self.play_end > self.now() or not self.idle.is_set():
                    dropped = self.stop_playback()
                    self.interruptions.append(self.now())
                    self.say(f"   interrupted: dropped {dropped:.2f} s of reply not yet played")
                    if not self.idle.is_set():
                        self.suppress = True
                        await self.send(ws, {"type": "response.cancel"})
            elif kind == "input_audio_buffer.speech_stopped":
                self.say("<< speech stopped")
            elif kind == "conversation.item.input_audio_transcription.completed":
                text = event.get("transcript", "")
                if turn and turn["first_transcript"] is None:
                    turn["first_transcript"] = self.now()
                self.dialog.append(("user", text))
                self.say(f"<< heard: {text}")
            elif kind == "response.created":
                self.idle.clear()
                self.suppress = False
            elif kind == "response.done":
                status = (event.get("response") or {}).get("status")
                if status not in (None, "completed"):
                    self.say(f"<< response.done, status {status}")
                self.idle.set()
            elif kind == "response.audio.delta":
                if not self.suppress:
                    self.reply_audio(live.base64.b64decode(event.get("delta", "")))
            elif kind == "response.audio_transcript.delta":
                self.subtitles.append(self.now())
                self.speaking.append(event.get("delta", ""))
            elif kind == "response.audio_transcript.done":
                text = event.get("transcript") or "".join(self.speaking)
                self.speaking.clear()
                self.dialog.append(("assistant", text))
                self.say(f"<< says: {text}")
            elif kind == "response.function_call_arguments.done":
                asyncio.create_task(self.tool_call(ws, event))
            elif kind == "session.closed":
                self.closed.set()
                return
            elif kind == "error":
                self.say(f"<< ERROR {json.dumps(event.get('error', event))}")
            elif kind not in ("response.output_item.added", "response.output_item.done",
                              "response.content_part.added", "response.content_part.done",
                              "conversation.item.created", "response.function_call_arguments.delta",
                              "input_audio_buffer.committed", "response.audio.done", "response.text.delta",
                              "response.text.done", "conversation.item.input_audio_transcription.delta"):
                self.say(f"<< {kind} {json.dumps(event)[:200]}")

    async def tool_call(self, ws, event):
        call_id = event.get("call_id")
        try:
            task = json.loads(event.get("arguments") or "{}").get("task", "")
        except json.JSONDecodeError:
            task = event.get("arguments", "")
        self.say(f"<< hand-off {call_id}: {task}")
        # answer the call at once, so that the voice model can speak while the work goes on
        await self.send(ws, {"type": "conversation.item.create", "item": {
            "type": "function_call_output", "call_id": call_id,
            "output": json.dumps({"status": "working", "note": "The background assistant has started. "
                                  "Its answer will arrive in a later system message."})}})
        await self.respond(ws)
        self.pending[call_id] = asyncio.create_task(self.background(ws, call_id, task))

    async def background(self, ws, call_id, task):
        started = self.now()
        record = {"id": call_id, "summary": task, "created": started}
        lines = [f"{role}: {text}" for role, text in self.dialog]
        prompt = f"Task from the voice model: {task}\nConversation so far:\n" + "\n".join(lines)
        try:
            answer = await asyncio.to_thread(self.ask_backend, prompt)
            record.update(answered=self.now(), answer=answer)
            self.say(f"   background answered in {self.now() - started:.2f} s: {answer}")
            note = f"Background assistant's answer to \"{task}\": {answer}\nSay this to the person now."
        except Exception as error:      # tell the voice model, and show it in the summary
            record.update(answered=self.now(), error=repr(error))
            self.say(f"!! background failed: {error!r}")
            note = f"The background assistant failed on \"{task}\". Tell the person you could not work it out."
        await self.send(ws, {"type": "conversation.item.create", "item": {
            "type": "message", "role": "system", "content": [{"type": "input_text", "text": note}]}})
        await self.respond(ws)
        record["returned"] = self.now()
        self.delegations.append(record)
        self.pending.pop(call_id, None)

    def summary(self):
        super().summary()
        if self.interruptions:
            text = "interrupted the reply at " + ", ".join(f"{t:.2f}" for t in self.interruptions)
            print(text)
            with open(self.args.out / "summary.txt", "a") as f:
                f.write(text + "\n")


async def run(args):
    key = Path(args.key_file).expanduser().read_text().strip()
    if key.startswith("sk-sp-"):
        sys.exit("refusing a Token Plan key (sk-sp-): its terms allow interactive use in coding tools only. "
                 "Use a pay-as-you-go key.")
    clips = [live.read_clip(p) for p in args.clips]
    probe = RealtimeProbe(args, clips)
    url = args.url or f"wss://{args.region}.maas.qwencloudapi.com/api-ws/v1/realtime?model={args.model}"
    turn = {"type": args.turn, "threshold": 0.5}
    if args.turn == "server_vad":
        turn["silence_duration_ms"] = args.silence_ms
    session = {"modalities": ["text", "audio"], "voice": args.voice,
               "instructions": args.instructions or INSTRUCTIONS,
               "input_audio_format": "pcm", "output_audio_format": "pcm",
               "turn_detection": turn, "tools": [TOOL]}
    if args.model.startswith("qwen-audio-3.1"):
        session["input_audio_transcription"] = {"language": "en"}
        session["output_audio"] = {"language": "en"}
    async with websockets.connect(url, additional_headers={"Authorization": f"Bearer {key}"},
                                  max_size=None) as ws:
        probe.t0 = time.monotonic()
        probe.say(f"connected to {url}")
        receiver = asyncio.create_task(probe.receive(ws))
        await probe.send(ws, {"type": "session.update", "event_id": f"evt_{uuid.uuid4().hex[:12]}",
                              "session": session})
        try:
            await asyncio.wait_for(probe.updated.wait(), 15)
        except asyncio.TimeoutError:
            probe.say("!! no session.updated within 15 s")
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
    ap.add_argument("--key-file", default="~/.config/qwen/payg-key")
    ap.add_argument("--region", default="ap-southeast-1")
    ap.add_argument("--url", help="full WebSocket URL, overriding --region and --model")
    ap.add_argument("--model", default="qwen-audio-3.1-realtime-plus",
                    help="qwen-audio-3.1-realtime-plus or -flash, qwen-audio-3.0-realtime-plus or -flash")
    ap.add_argument("--voice", default="Ava_v3.1", help="Ava_v3.1 is an American English voice")
    ap.add_argument("--turn", default="smart_turn_v2", choices=["smart_turn_v2", "smart_turn", "server_vad"])
    ap.add_argument("--silence-ms", type=int, default=500, help="end of turn for server_vad")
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
