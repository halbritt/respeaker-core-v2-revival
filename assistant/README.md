# Voice assistant experiments

A real-time voice assistant: a fast voice model holds the conversation and hands anything that
needs real reasoning to a frontier model in the background.

## Test 1: Qwen-Audio-Live with a frontier model behind it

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

Setup on proximal (a virtualenv, the voice and the clips, all under `~/.cache`):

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
To use the local model on proximal instead, pass
`--backend-url http://localhost:8081/v1 --backend-model qwen3.8-27b --backend-key-env ''`.

Each run writes the following files:

- `summary.txt`: per clip, the delay from the end of the clip to the first reply audio, and
  whether the model talked over the clip. For each hand-off, how long the background model took.
- `events.jsonl`: every event with its time.
- `mix.wav`: the input on the left and the reply on the right, as a speaker would play it.

The service is billed per second of session (USD 0.00071 in Singapore). A run takes about a minute.

Not known before the first run: whether English is supported well (all the voice IDs are
Chinese), the latency from the US west coast to Singapore, and how interruption behaves.
