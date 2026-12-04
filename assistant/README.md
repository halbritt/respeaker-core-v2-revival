# Voice assistant experiments

A real-time voice assistant: a fast voice model holds the conversation and hands anything that
needs real reasoning to a frontier model in the background.

The scripts here are the experiments that chose the design. What runs on the board is
`board/rsp-assistant`, with Gemini 4 Live as the voice; see "Voice assistant" in the
[top-level README](../README.md#voice-assistant).

## Test 1: three voice models in front of a frontier model

- `gemini_live_probe.py` uses Google's Live API with `gemini-4-live` (in preview since
  2026-12-02). The hand-off is part of the API: the tool `ask_background` is declared
  `NON_BLOCKING`, so the voice model keeps talking while the script asks the background model,
  and the answer goes back as the tool result with `scheduling: WHEN_IDLE`, so the voice model
  speaks it when it has finished what it is saying. The server detects when the person talks
  over a reply and stops it. The key is a Google AI Studio API key in `~/.config/gemini/api-key`
  (or `GEMINI_API_KEY`), with no region requirement. The free tier costs nothing, but Google may
  use free-tier data to improve its products. The paid tier is USD 3 per million audio tokens in
  and 12 out, about USD 0.005 and 0.018 a minute. Scheduling works only at the default
  (`MINIMAL`) thinking level; `--thinking LOW|MEDIUM|HIGH` needs `--scheduling ''`.
- `qwen_live_probe.py` uses Qwen's live service (`qwen-audio-3.1-live`). It holds the
  conversation and hands tasks to us. True two-way talk there needs its preview voice model,
  `qwen-audio-4.0-realtime-preview`, which can change or be retired at short notice.
- `qwen_realtime_probe.py` calls the standalone voice model (`qwen-audio-3.1-realtime-plus`)
  directly and does the hand-off itself. The voice model gets one tool, `ask_background`. The
  script answers the tool call at once, so the voice model can say it is working on it, then asks
  the background model. When the answer comes back, the script adds it to the conversation and
  asks the voice model to speak it. When the person talks over a reply, the script stops playback
  and cancels the response, as Qwen's own client does. Turn-taking uses `smart_turn_v2`, which
  judges the end of a turn from meaning as well as silence. This approach uses no preview model,
  and its protocol is close to other providers' real-time APIs.

All three take the same clips and options and write the same files, so their results compare
directly. The rest of this section uses the Qwen live script; the others run the same way.

### The live service

`qwen_live_probe.py` streams WAV clips into Qwen Cloud's live service at real-time speed and
times the replies. The voice model can hand off a task (`session.delegation.created`). The script
answers each hand-off by asking a background model through an OpenAI-compatible endpoint, by
default Claude Sonnet 5.5 on OpenRouter, and returns the answer (`session.commentary.append`).

The four clips in `make_clips.py` test four things:

1. Small talk, which the voice model should answer by itself.
2. A sum, which the voice model should hand off.
3. A request for a long answer.
4. An interruption, spoken over the answer to clip 3.

The clips are made with a local Piper voice, so no recording of a person is sent.

Setup on the workstation (a virtualenv, the voice and the clips, all under `~/.cache`):

    python3 -m venv ~/.cache/respeaker-assistant/venv
    ~/.cache/respeaker-assistant/venv/bin/pip install "websockets>=15" piper-tts
    cd ~/.cache/respeaker-assistant
    venv/bin/python -m piper.download_voices en_US-lessac-medium --download-dir voices
    venv/bin/python ~/git/respeaker-core-v2-revival/assistant/make_clips.py \
        --voice voices/en_US-lessac-medium.onnx clips

Run it:

    venv/bin/python ~/git/respeaker-core-v2-revival/assistant/qwen_live_probe.py \
        --out runs/$(date +%F-%H%M) --barge 3 clips/*.wav

It needs a pay-as-you-go Qwen Cloud key, made in the Singapore region, in
`~/.config/qwen/payg-key`. Token Plan keys (`sk-sp-...`) are for interactive use in coding tools
only, so the script refuses them. The background model's key is read from `OPENROUTER_API_KEY`.
To use the local model on the workstation instead, pass
`--backend-url http://localhost:8081/v1 --backend-model qwen3.8-27b --backend-key-env ''`.

Each run writes the following files:

- `summary.txt`: per clip, the delay from the end of the clip to the first reply audio, and
  whether the model talked over the clip. For each hand-off, how long the background model took.
- `events.jsonl`: every event with its time.
- `mix.wav`: the input on the left and the reply on the right, as a speaker would play it.

The live service is billed per second of session (USD 0.00071 in Singapore). The standalone model is billed separately; see its model page. A run takes about a minute.

Not known before the first run: whether English is supported well (all the voice IDs are
Chinese), the latency from the US west coast to Singapore, and how interruption behaves.
