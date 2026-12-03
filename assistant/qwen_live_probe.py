#!/usr/bin/env python3
"""Test 1 for a voice assistant: Qwen-Audio-Live with a frontier model behind it.

Streams WAV clips into the live service at real-time speed, in 20 ms frames, as a microphone
would, with silence between them. Times every event, answers each hand-off from the voice model
(`session.delegation.created`) by asking a background model through an OpenAI-compatible chat
endpoint, and returns the answer with `session.commentary.append`.

Turns: each clip after the first starts when the reply to the one before has been quiet for
--settle seconds and no hand-off is outstanding. With --barge, the last clip starts that many
seconds after the reply to the clip before it begins playing, to test interruption.

Writes to --out: events.jsonl (every event with its time, audio replaced by its length),
input.wav (what was sent), reply.wav (the reply as a speaker would play it) and mix.wav
(stereo, the input on the left and the reply on the right, for listening to the turn-taking).

    python3 qwen_live_probe.py --out runs/first clips/*.wav --barge 3
    python3 qwen_live_probe.py --backend-url http://localhost:8081/v1 --backend-model qwen3.8-27b ...

The service needs a pay-as-you-go key. Token Plan keys (sk-sp-...) are for interactive use in
coding tools only, so this script refuses them.
"""
import argparse
import asyncio
import base64
import json
import os
import sys
import time
import urllib.request
import uuid
import wave
from pathlib import Path

import numpy as np
import websockets

IN_RATE = 16000                 # the service takes 16 kHz mono PCM16LE
OUT_RATE = 24000                # and returns 24 kHz mono PCM16LE
FRAME = IN_RATE // 50           # 20 ms
INSTRUCTIONS = """You are a voice assistant speaking English with one person.
Keep replies short and natural, as in conversation.
You have a background assistant that is much better at reasoning, arithmetic, planning and facts.
Hand any question that needs working out, a calculation, or knowledge you are not sure of to the
background assistant, tell the person briefly that you are working on it, and then speak its
answer when it arrives. Answer small talk yourself."""
BACKEND = """You are the reasoning backend of a voice assistant. The voice model hands you a task
with the conversation so far. Your whole reply is read aloud word for word, so it must contain
only the answer: one to three short spoken sentences. Do not show working, headings, labels,
lists or markdown, and write times and numbers the way a person would say them."""


def read_clip(path):
    with wave.open(str(path)) as w:
        if (w.getframerate(), w.getnchannels(), w.getsampwidth()) != (IN_RATE, 1, 2):
            sys.exit(f"{path}: need 16 kHz mono 16-bit; convert with "
                     f"ffmpeg -i {path} -ar 16000 -ac 1 -sample_fmt s16 out.wav")
        return w.readframes(w.getnframes())


def write_wav(path, rate, channels, data):
    with wave.open(str(path), "wb") as w:
        w.setnchannels(channels)
        w.setsampwidth(2)
        w.setframerate(rate)
        w.writeframes(data)


class Probe:
    APPEND = "session.input_audio.append"       # client event that carries one input frame

    def __init__(self, args, clips):
        self.args = args
        self.clips = clips
        self.t0 = None
        self.log = open(args.out / "events.jsonl", "w")
        self.sent = bytearray()                 # every input frame sent, the session timeline
        self.queue = bytearray()                # input still to send
        self.reply = []                         # (play_at seconds, pcm bytes)
        self.play_end = 0.0                     # when the reply queued so far finishes playing
        self.last_audio = None                  # arrival time of the latest reply chunk
        self.pending = {}                       # delegation_id -> task
        self.turns = []                         # per clip: times on the probe clock
        self.delegations = []
        self.usage = None
        self.subtitles = []                     # arrival times of reply subtitles
        self.closed = asyncio.Event()
        self.updated = asyncio.Event()

    def now(self):
        return time.monotonic() - self.t0

    def record(self, direction, event):
        shown = dict(event)
        key = {"session.input_audio.append": "audio", "input_audio_buffer.append": "audio",
               "session.output_audio.delta": "delta", "response.audio.delta": "delta"}.get(shown.get("type"))
        if key in shown:
            shown[key] = f"<{len(shown[key])} base64 chars>"
        self.log.write(json.dumps({"t": round(self.now(), 3), "dir": direction, "event": shown}) + "\n")

    def say(self, text):
        print(f"{self.now():7.2f}  {text}", flush=True)

    # ---- sending ------------------------------------------------------------------------
    async def send(self, ws, event):
        self.record("out", event)
        await ws.send(json.dumps(event))

    async def stream(self, ws):
        """Send one 20 ms frame every 20 ms for the whole session: queued speech, else silence."""
        silence = bytes(FRAME * 2)
        frame_no = 0
        start = time.monotonic()
        while not self.closed.is_set():
            if self.queue:
                chunk = bytes(self.queue[:FRAME * 2])
                del self.queue[:FRAME * 2]
                chunk = chunk.ljust(FRAME * 2, b"\0")
            else:
                chunk = silence
            self.sent += chunk
            # audio frames are not logged one by one; input.wav holds them
            await ws.send(json.dumps(self.audio_message(base64.b64encode(chunk).decode())))
            frame_no += 1
            delay = start + frame_no * 0.02 - time.monotonic()
            if delay > 0:
                await asyncio.sleep(delay)

    def audio_message(self, data):
        """The client event that carries one base64 input frame."""
        return {"type": self.APPEND, "audio": data}

    def speak(self, i):
        """Queue clip i; it reaches the service over the next len/32000 seconds."""
        clip = self.clips[i]
        start = self.now() + len(self.queue) / (2 * IN_RATE)
        self.queue += clip
        end = start + len(clip) / (2 * IN_RATE)
        self.turns.append({"clip": self.args.clips[i].name, "start": start, "end": end,
                           "first_transcript": None, "first_reply": None, "during": None})
        self.say(f">> clip {i + 1} {self.args.clips[i].name}: {len(clip) / (2 * IN_RATE):.1f} s, "
                 f"ends at {end:.2f}")

    async def drive(self):
        """Play the clips one turn at a time."""
        await self.updated.wait()
        await asyncio.sleep(1.0)
        n = len(self.clips)
        for i in range(n):
            if i > 0:
                barge = self.args.barge is not None and i == n - 1
                await self.wait_for_turn(barge)
            self.speak(i)
        await self.wait_for_turn(False)

    async def wait_for_turn(self, barge):
        turn = self.turns[-1]
        deadline = turn["end"] + self.args.turn_timeout
        while self.now() < deadline:
            await asyncio.sleep(0.05)
            if self.now() < turn["end"]:
                continue
            if barge:
                if turn["first_reply"] is not None and self.now() >= turn["first_reply"] + self.args.barge:
                    return
                continue
            playing = self.play_end > self.now()
            quiet = self.last_audio is None or self.now() - max(self.last_audio, self.play_end) >= self.args.settle
            if turn["first_reply"] is not None and not playing and quiet and not self.pending:
                return
        self.say(f"!! turn timed out after {self.args.turn_timeout:.0f} s")

    # ---- receiving ------------------------------------------------------------------------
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
            elif kind == "session.input_transcript.delta":
                if turn and turn["first_transcript"] is None:
                    turn["first_transcript"] = self.now()
                self.say(f"<< heard: {event.get('delta', '')}")
            elif kind == "session.output_transcript.delta":
                self.subtitles.append(self.now())
                self.say(f"<< says: {event.get('delta', '')}")
            elif kind == "session.output_audio.delta":
                self.reply_audio(base64.b64decode(event.get("delta", "")))
            elif kind == "session.delegation.created":
                did = event.get("delegation_id") or event.get("task_id")
                self.say(f"<< hand-off {did}: {event.get('summary', '')}")
                self.pending[did] = asyncio.create_task(self.delegate(ws, did, event))
            elif kind == "session.usage.updated":
                self.usage = event.get("usage")
            elif kind == "session.closed":
                self.say(f"<< session.closed {json.dumps(event)[:200]}")
                self.closed.set()
                return
            elif kind == "error":
                self.say(f"<< ERROR {json.dumps(event.get('error', event))}")
            elif kind not in ("session.commentary.appended", "session.thinking.appended"):
                self.say(f"<< {kind} {json.dumps(event)[:200]}")

    def reply_audio(self, pcm):
        """Queue a reply chunk on the simulated speaker, which plays chunks one after another."""
        turn = self.turns[-1] if self.turns else None
        arrived = self.now()
        play_at = max(arrived, self.play_end)
        self.reply.append((play_at, pcm))
        self.play_end = play_at + len(pcm) / (2 * OUT_RATE)
        self.last_audio = arrived
        if turn and turn["during"] is None and turn["start"] <= arrived < turn["end"]:
            turn["during"] = arrived
            self.say("<< reply audio while the clip is still playing")
        if turn and turn["first_reply"] is None and arrived >= turn["end"]:
            turn["first_reply"] = play_at
            self.say(f"<< first reply audio after the clip, {play_at - turn['end']:+.2f} s after it ended")

    def stop_playback(self):
        """Drop the reply audio not yet played, as a client does when the person interrupts."""
        now = self.now()
        kept = []
        for play_at, pcm in self.reply:
            if play_at >= now:
                continue
            keep = int((now - play_at) * OUT_RATE) * 2
            kept.append((play_at, pcm[:keep]))
        dropped = self.play_end - now
        self.reply = kept
        self.play_end = min(self.play_end, now)
        return max(dropped, 0.0)

    # ---- the background model ------------------------------------------------------------
    def ask_backend(self, task):
        a = self.args
        headers = {"Content-Type": "application/json"}
        key = os.environ.get(a.backend_key_env) if a.backend_key_env else None
        if key:
            headers["Authorization"] = f"Bearer {key}"
        body = {"model": a.backend_model, "max_tokens": a.backend_max_tokens,
                "messages": [{"role": "system", "content": BACKEND}, {"role": "user", "content": task}]}
        request = urllib.request.Request(a.backend_url.rstrip("/") + "/chat/completions",
                                         data=json.dumps(body).encode(), headers=headers)
        with urllib.request.urlopen(request, timeout=a.backend_timeout) as response:
            reply = json.load(response)
        return reply["choices"][0]["message"]["content"].strip()

    async def delegate(self, ws, did, event):
        started = self.now()
        context = event.get("context") or {}
        lines = [f"{m.get('role', '?')}: {m.get('content', '')}" for m in context.get("messages", [])]
        task = (f"Task from the voice model: {event.get('summary', '')}\n"
                f"Conversation summary: {context.get('summary', '')}\n"
                "Conversation so far:\n" + "\n".join(lines))
        record = {"id": did, "summary": event.get("summary", ""), "created": started}
        try:
            answer = await asyncio.to_thread(self.ask_backend, task)
            record.update(answered=self.now(), answer=answer)
            self.say(f"   background answered in {self.now() - started:.2f} s: {answer}")
            await self.send(ws, {"type": "session.commentary.append", "event_id": f"evt_{uuid.uuid4().hex[:12]}",
                                 "delegation_id": did, "content": answer})
        except Exception as error:      # report the failure to the voice model and in the summary
            record.update(answered=self.now(), error=repr(error))
            self.say(f"!! background failed: {error!r}")
            await self.send(ws, {"type": "session.commentary.append", "event_id": f"evt_{uuid.uuid4().hex[:12]}",
                                 "delegation_id": did, "error": {"message": str(error)}})
        record["returned"] = self.now()
        self.delegations.append(record)
        self.pending.pop(did, None)

    # ---- results -------------------------------------------------------------------------
    def write_audio(self):
        out = self.args.out
        write_wav(out / "input.wav", IN_RATE, 1, bytes(self.sent))
        length = int(max(len(self.sent) / (2 * IN_RATE), self.play_end) * OUT_RATE) + OUT_RATE
        track = np.zeros(length, dtype=np.int16)
        for play_at, pcm in self.reply:
            samples = np.frombuffer(pcm, dtype=np.int16)
            at = int(play_at * OUT_RATE)
            track[at:at + len(samples)] = samples[:max(0, length - at)]
        write_wav(out / "reply.wav", OUT_RATE, 1, track.tobytes())
        sent = np.frombuffer(bytes(self.sent), dtype=np.int16).astype(np.float32)
        left = np.interp(np.arange(length) * IN_RATE / OUT_RATE, np.arange(len(sent)), sent, right=0)
        write_wav(out / "mix.wav", OUT_RATE, 2, np.stack([left.astype(np.int16), track], axis=1).tobytes())

    def summary(self):
        def at(t):
            return f"{t:7.2f}" if t is not None else "      -"
        lines = ["", "clip                     ends   heard  talked  reply   end of clip to first reply audio",
                 "                                        over"]
        for turn in self.turns:
            first = turn["first_reply"]
            gap = f"{first - turn['end']:+.2f} s" if first is not None else "no reply"
            lines.append(f"{turn['clip']:22} {turn['end']:6.2f} {at(turn['first_transcript'])} "
                         f"{at(turn['during'])} {at(first)}   {gap}")
        for d in self.delegations:
            after = [t for t in self.subtitles if t >= d["returned"]]
            spoken = f"{after[0] - d['returned']:.2f} s" if after else "not seen"
            lines.append(f"hand-off {d['id']}: background {d['answered'] - d['created']:.2f} s; "
                         f"next reply subtitle {spoken} after the answer was returned"
                         + (f"; ERROR {d['error']}" if "error" in d else ""))
        if self.usage:
            lines.append(f"billed: {json.dumps(self.usage)}")
        text = "\n".join(lines)
        print(text)
        (self.args.out / "summary.txt").write_text(text + "\n")


async def run(args):
    key = Path(args.key_file).expanduser().read_text().strip()
    if key.startswith("sk-sp-"):
        sys.exit("refusing a Token Plan key (sk-sp-): its terms allow interactive use in coding tools only. "
                 "Use a pay-as-you-go key.")
    clips = [read_clip(p) for p in args.clips]
    probe = Probe(args, clips)
    url = args.url or f"wss://{args.region}.maas.qwencloudapi.com/api-ws/v1/live?model={args.service}"
    session = {"model": args.model, "modalities": ["text", "audio"],
               "turn_detection": {"type": "duplex"}, "delegation": {"type": "client"}}
    if args.voice:
        session["voice"] = args.voice
    if not args.no_instructions:
        session["instructions"] = args.instructions or INSTRUCTIONS
    async with websockets.connect(url, additional_headers={"Authorization": f"Bearer {key}"},
                                  max_size=None) as ws:
        probe.t0 = time.monotonic()
        probe.say(f"connected to {url}")
        receiver = asyncio.create_task(probe.receive(ws))
        await probe.send(ws, {"type": "session.update", "event_id": "evt_update", "session": session})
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
            await probe.send(ws, {"type": "session.close", "event_id": "evt_close"})
            try:
                await asyncio.wait_for(probe.closed.wait(), 10)
            except asyncio.TimeoutError:
                probe.say("!! no session.closed within 10 s")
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
    ap.add_argument("--url", help="full WebSocket URL, overriding --region and --service")
    ap.add_argument("--service", default="qwen-audio-3.1-live", help="model= in the URL")
    ap.add_argument("--model", default="qwen-audio-4.0-realtime-preview",
                    help="voice model: qwen-audio-4.0-realtime-preview or qwen-audio-3.1-realtime-flash")
    ap.add_argument("--voice", help="voice ID, e.g. yunshu (the default), xiaoman, wanfeng")
    ap.add_argument("--instructions", help="replace the built-in English instructions of this script")
    ap.add_argument("--no-instructions", action="store_true", help="use the service's own instructions")
    ap.add_argument("--settle", type=float, default=2.0, help="seconds of quiet that end a reply")
    ap.add_argument("--barge", type=float, help="start the last clip this long into the reply before it")
    ap.add_argument("--turn-timeout", type=float, default=60.0)
    ap.add_argument("--backend-url", default="https://openrouter.ai/api/v1")
    ap.add_argument("--backend-model", default="anthropic/claude-sonnet-5.5")
    ap.add_argument("--backend-key-env", default="OPENROUTER_API_KEY",
                    help="environment variable holding the backend key; empty for none")
    ap.add_argument("--backend-max-tokens", type=int, default=400)
    ap.add_argument("--backend-timeout", type=float, default=60.0)
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    return asyncio.run(run(args))


if __name__ == "__main__":
    sys.exit(main())
