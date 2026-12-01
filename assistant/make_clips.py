#!/usr/bin/env python3
"""Make the spoken test clips for qwen_live_probe.py with a local Piper voice.

The clips are synthetic speech, so no recording of a person leaves the house. Each is written
as 16 kHz mono 16-bit WAV, the format the live service takes.

    python3 make_clips.py --voice ~/.cache/respeaker-assistant/voices/en_US-lessac-medium.onnx clips/
"""
import argparse
import subprocess
import sys
import tempfile
import wave
from pathlib import Path

from piper import PiperVoice

CLIPS = {
    # small talk: the voice model should answer this itself, fast
    "1-smalltalk": "Hi there. What's a good name for a grey cat?",
    # needs working out: the instructions ask the voice model to hand this to the background model
    "2-handoff": ("I need to work something out. I leave Seattle at nine in the morning and drive "
                  "a hundred and seventy four miles to Portland at sixty miles an hour, with one "
                  "forty minute stop. What time do I get there?"),
    # a long answer, so that the next clip can interrupt it
    "3-long": "Tell me the whole story of Hamlet, from the beginning, in detail.",
    # spoken over the answer to clip 3
    "4-barge": "Stop, stop. Just tell me who wrote it.",
}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--voice", required=True, help="Piper .onnx voice (its .onnx.json beside it)")
    ap.add_argument("out", type=Path)
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    voice = PiperVoice.load(str(args.voice))
    with tempfile.TemporaryDirectory() as tmp:
        for name, text in CLIPS.items():
            raw = Path(tmp) / f"{name}.wav"
            with wave.open(str(raw), "wb") as w:
                voice.synthesize_wav(text, w)
            dest = args.out / f"{name}.wav"
            # resample to 16 kHz mono 16-bit
            subprocess.run(["ffmpeg", "-loglevel", "error", "-y", "-i", str(raw),
                            "-ar", "16000", "-ac", "1", "-sample_fmt", "s16", str(dest)], check=True)
            with wave.open(str(dest)) as w:
                print(f"{dest}: {w.getnframes() / w.getframerate():.1f} s")
    return 0


if __name__ == "__main__":
    sys.exit(main())
