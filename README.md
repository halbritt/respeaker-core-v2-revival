# respeaker-core-v2-revival

Mainline Linux, beamforming and speech-to-text for the discontinued Seeed ReSpeaker Core v2.

A current operating system and audio stack for the Seeed ReSpeaker Core v2 (RK3229,
six-microphone ring, 2x AC108 ADC), whose vendor image is Debian 9 with a 4.4 kernel from 2018.

What is here:

- **OS**: Debian 13 (trixie) with a mainline 6.18 kernel, built with the Armbian framework,
  booted from an SD card by the bootloader already on the board's eMMC.
- **Drivers**: a device tree for the board and a port of Seeed's AC108 codec driver to the
  current ASoC API (8-channel capture: 6 mics + 2 playback-loopback channels).
- **Audio pipeline**: [ODAS](https://github.com/introlab/odas) localises, tracks and beamforms
  talkers; `rsp-stt` cuts the result into utterances and sends them to a
  [whisper.cpp](https://github.com/ggml-org/whisper.cpp) server on another machine.
- **Interfaces**: transcripts with direction as JSON lines, an HTTP event stream, and a small
  listener that passes addressed speech to a command (for example an agent).
- **Tools**: raw recording and offline replay for repeatable experiments, an armhf cross
  toolchain, and the bring-up kit used to get the kernel booting without a serial console.

Status: works on one board. Not yet rebuilt from scratch end to end; see "Known gaps".

## Layout

| Path | Contents |
|---|---|
| `board/` | Runtime: `rsp-stt.py`, its settings and unit, the ODAS config, `rsp-aec.cc` (echo canceller), `rsp-record`, `rsp-replay`, `rsp-listen`, `rsp-leds`, `rsp-assistant` (voice assistant) |
| `hub/` | `rsp-hub`: enrichment (location, forecast, agenda, suggestions), Home Assistant device control and integration bridge; runs on the workstation |
| `ha/` | `ha/custom_components/rsp_voice`: Home Assistant integration for speaker playback, announcements, conversation starts and board controls |
| `newos/port/` | Board device tree, kernel patches (`0001` AC108 driver port, `0002` output gain control for the SoC codec), reference sources |
| `newos/mk-sd-image.sh` | Assembles the SD image from an Armbian rootfs plus our kernel, dtb and services |
| `newos/overlay/`, `newos/debug-initrd/` | Boot safety net and bring-up tools |
| `newos/cross/` | Docker cross toolchain (Debian 13 armhf), the ODAS build with patches, and the `rsp-aec` build |
| `newos/vendor-4.4/` | Vendor kernel config and Seeed's kernel patches, for reference |
| `enclosure/` | Printed case for the board and a Dayton ND65 driver: CAD source, print files and an [assembly guide](enclosure/ASSEMBLY.md) |
| `assistant/` | Voice assistant experiments: a real-time voice model (Gemini 4 Live or Qwen) in front, with a frontier model for reasoning ([test 1](assistant/README.md)) |
| `tools/bin/rsp-serial` | Run a command on the vendor image's USB serial console |
| `tests/` | Host test suite: `mise run test`, or `python3 -m pytest tests` (needs pytest and numpy; some tests skip without `dtc`, a static busybox or the upstream sources). Landing check: `RSP_LANDING=1 mise run test`, which fails instead of skipping when it finds no private term list (`local/private-terms.txt`, gitignored, in this checkout or the main checkout of a linked worktree; or `$RSP_PRIVATE_TERMS`). With no arguments `mise run test` runs the whole suite side by side (`tests/run_suite.py`): it collects every test, cuts the list into units of at most 20 tests, keeps `RSP_TEST_JOBS` pytest processes busy (4 by default), checks that each unit reported every test it was given, and prints the slowest units, with a warning past half of the task's 10-minute limit. Most tests wait rather than compute, so the side by side run still uses about one CPU: 143 s against 457 s one after another (2026-12-08). With arguments, `mise run test -- <paths or options>` runs pytest on them in one process |

Not in the repository (downloaded or generated): the Armbian build tree, Seeed's image, the
Rockchip loader tools, kernel/rootfs output, a static busybox for the initramfs.

## Audio pipeline

```
arecord (8 ch, 16 kHz, S32) --> rsp-aec --FIFO--> odaslive --+-- tracked sources (JSON, TCP 9000)
        |              (hum and own speaker removed)         +-- postfiltered audio (TCP 9002)
        +--> ~/recordings/*.raw (on request)                 +-- separated audio    (TCP 9003)
                                                        |
                              rsp-stt: follow the loudest source, VAD, utterances
                                                        |
                                    whisper server  -->  transcripts.jsonl, /events
```

- `rsp-stt` owns the sound card and feeds ODAS through a FIFO, so it can save the raw capture
  while transcription carries on, and a capture overrun does not end the pipeline.
- On the way, `rsp-aec` high-passes the microphones at 120 Hz and removes the board's own
  speaker (see "Not hearing itself"). The filter is there because ODAS localises steady
  low-frequency sound very well: with brown noise playing in the room from another speaker
  (a sleep sound; at the microphones it was strongest at 60-140 Hz, and is called "the hum"
  below) it tracked that speaker as a talker and produced a 12-second non-speech "utterance" about
  four times a minute, each lighting the LED ring and costing a pass of the speech gate.
  With the filter there were none in ten minutes with the same hum. `STT_AEC_ARGS="--highpass 0"`
  turns it off. Recorded speech with that hum added, replayed five times at different
  offsets: 19% word error rate with the filter, 23% without. With the hum doubled it was the
  other way round (42% against 26%): unfiltered, the hum holds the detector open, so
  everything is sent; filtered, quiet stretches of speech fall below the level detector.
- The level detector's threshold for the ODAS stream is 40 (`STT_ODAS_MIN_RMS`); the
  plain-microphone value of 150 was too high for ODAS's noise-masked output. On the same
  speech-with-hum test the error rate fell from about 19% to about 11%, clean speech stayed
  the same, and six minutes of fan noise produced no transcript at either setting (29 sounds
  reached the speech gate instead of 17).
- A sound that ODAS never tracked is dropped as noise if it is shorter than 2 s
  (`STT_UNTRACKED_MIN_MS`); a longer one goes to the speech gate. In a noisy room ODAS loses
  a talker for seconds at a time, and those seconds used to be discarded unheard. Their
  transcripts carry `"untracked": true` and no direction.
- The postfiltered stream (noise-masked) decides when someone is speaking; the separated
  stream (plain beamformer) is what is sent to Whisper, which recognises it slightly better.
- `STT_ODAS_MODE=dominant` (the program's default) produces one stream that follows the
  loudest tracked source, so a talker who moves, or whose reflection is tracked as a second
  source, stays one utterance. `separate` segments each tracked source on its own.
- `STT_ODAS_MODE=mic` (set in `rsp-stt.env`) detects speech on, and sends, one microphone
  after the echo canceller (`STT_MIC_CHANNEL`, 0). ODAS then only supplies the direction.
  Measured on a 459-word reading with the board talking over part of it, replayed through
  both modes: 9.6% word error rate in `mic` mode against 39% in `dominant` mode, where runs
  of 17 to 36 words were never sent because ODAS had lost the talker or its filtered stream
  had gone quiet. On an older take recorded with clipping microphones the two modes were
  equal (50% and 52%). At a few metres one microphone is recognised as well as a beam from
  this array (5 to 6% for both, cut by hand); the beam is not what was missing.
  - In this mode an utterance is cut where the board's speaker starts and where it has
    stopped, so that the board's voice and a person are judged separately.
  - While the board speaks, a sound counts as speech only where the canceller's output is
    within 9 dB of its input (`STT_BESIDE_DB`). What the canceller leaves of the board's own
    voice no longer resembles what was played, so the own-voice check misses it, but it is
    13 dB or more below the microphone before the canceller; a person is in both alike.
    Replayed with and without this rule: the 459-word reading 7.2% against 9.6% (a board
    prompt that had come through as 17 garbled words is gone, four words of the reader are
    lost), the older clipped take 17% and 27% in two replays against 50%, and two recordings of the board reading
    aloud in an empty room no transcript at all against one and two wrong ones.
  - Over the board's voice a person is heard in pieces, so an utterance there ends only
    after 1.5 s without them (`STT_PLAY_END_SILENCE_MS`).
  - After a start the canceller knows nothing of the speaker, and the first playback put
    three wrong words in the transcript. Until it has heard 3 s of playback
    (`STT_BESIDE_WARM_MS`), everything heard while the board speaks is taken for the board.
  - Limits: the rule needs the speaker to stay within its clean range. At +4.8 dB of playback
    gain a linear filter still removed 19 to 21 dB of the speaker; at 0 dB it removed all of
    it down to the room's noise. With someone moving beside the board while it read aloud,
    parts of the board's speech were still transcribed.
- Utterances end after 1.5 s of silence, or at the next short pause once they pass 12 s, with
  a hard cap of 25 s.
- Before an utterance is sent, a speech gate ([Silero VAD](https://github.com/snakers4/silero-vad)
  through onnxruntime) checks that it contains at least 200 ms of continuous speech. Keyboards,
  doors and fans trigger the energy detector and ODAS, and Whisper writes plausible sentences
  for them. The gate runs only on finished utterances and stops at the first speech it finds,
  so it adds about 0.1-0.3 s to speech and nothing to the capture path.
- Transcripts that are only Whisper's noise artefacts (`*music*`, lone punctuation, a short
  list of stock phrases) are dropped; `STT_ODAS_IGNORE` drops whole directions.
- `STT_SOURCE=arecord` bypasses ODAS and averages the six mics (works on the vendor image).

Each transcript is one JSON object: `ts`, `text`, `audio_s`, `stt_s`, and with ODAS `az`
(azimuth), `el` (elevation), `src` (ODAS track id), `t` (seconds since start), `dyn_db` (level
variation), and `echo` or `untracked` where they apply.

Settings live in `/etc/default/rsp-stt` (`board/rsp-stt.env`); site-specific values such as
the Whisper server address go in `/etc/default/rsp-stt.local`.

### Geometry

Mics up. Azimuth 0 is the middle of the USB-A side and increases counter-clockwise seen from
above: HDMI side 60, micro-USB side 180, microSD side 300. The mics are at the corners of the
hexagon; the silkscreen's Mic 1..6 are capture channels 0..5, at 30, 330, 270, 210, 150 and 90
degrees. Measured accuracy with a talker 1-2 m away: within about 20 degrees.

### Recording and replay

```
rsp-record 120 walk-test           # save the next 120 s of raw capture; second blue LED is lit
rsp-replay ~/recordings/<file>.raw # run it through ODAS + Whisper offline, faster than real time
```

Recordings are headerless S32_LE, 16 kHz, 8 channels (about 61 MB per minute), kept under
`~/recordings` with a 2 GB cap. Replay uses the production settings; any `STT_*` variable in
the environment overrides them, so one take can be compared across settings or ODAS builds.

### Connecting an agent

Set `STT_HTTP=127.0.0.1:8911` (see `board/rsp-stt.env`). `GET /events` is a Server-Sent Events
stream of `speech_start`, `speech_dir` (the talker's direction, once known and when it moves),
`speech_end` and `utterance`; `GET /recent` returns the last
utterances. It carries what is said in the room, so it binds to localhost by default; forward
it with `ssh -L 8911:127.0.0.1:8911 <board>`, or bind it wider and set `STT_HTTP_TOKEN`.

Two taps hand out sound in mic mode, both on the board's loopback. The microphone tap
(`STT_TAP=127.0.0.1:8912`) is the assistant's: one microphone after the canceller, 16-bit mono
(see [Voice assistant](#voice-assistant)). The array tap (`STT_ARRAY_TAP=127.0.0.1:8913`) is for
a program that needs every microphone while `rsp-stt` runs, such as earshot's coach: each TCP
client gets the blocks ODAS gets, byte for byte, 8 channels S32LE at 16 kHz, interleaved,
channels 6-7 the playback loopback (512,000 bytes a second, the same stream as
`arecord | rsp-aec`). A client reads it over SSH with
`bash -c 'exec 3<>/dev/tcp/127.0.0.1/8913 && exec cat <&3'` and sends nothing. Capture never
waits for it: what a client has not taken is kept, up to 2 s of sound; a client further behind
is closed (`array tap: client dropped (behind)`). At most two clients. It only reads the
canceller's output, after ODAS and the assistant's tap have had each block, so they get the same
sound as without it. Only an address in 127.0.0.0/8 is taken: any other value logs one error
line and leaves the array tap off.

`rsp-listen` (standard library only, runs anywhere) consumes the stream and decides which
speech is meant for the agent:

```
rsp-listen --print
rsp-listen --name computer --strip-wake -- ./my-agent   # utterance JSON on stdin, text in $RSP_TEXT
```

- `--name` matches a name anywhere in the sentence ("could you check that, computer?") and
  tolerates the transcriber's spelling of it. `--wake` takes a regular expression instead.
- After an addressed utterance the conversation stays open for `--follow` seconds (default
  20), counted from when the command returns, so follow-ups need no name.
- Follow-ups must come from within `--follow-az` degrees (default 40) of the talker, so a
  television or a second conversation elsewhere in the room is not picked up. The reference
  direction moves with the talker.
- The command gets `addressed` (`name`, `wake` or `follow`) in the JSON and `$RSP_WHY`.

Matching is done on the transcript, so it needs no model on the board, but everything said
in the room is still transcribed first.

### Voice assistant

`rsp-assistant` (service `rsp-assistant`) is a spoken assistant: [Gemini 4 Live](assistant/README.md)
is the voice, and anything that needs real thought goes to a background model of the
speaker's choice.

```
computer, what's a good name for a grey cat?        the voice answers by itself
computer, ask opus how long to boil an egg at altitude
computer, make gpt the default                      kept across restarts
thanks, that's all                                  ends the conversation
```

- **Waiting.** It reads the event stream and waits for an utterance with its name in it
  (`ASSIST_NAME`, default `computer`, anywhere in the sentence). The name is matched on the
  transcript with a closer spelling tolerance than `rsp-listen`'s (0.9: at 0.8 "counter" wakes
  "computer"). It wakes on `rsp-stt`'s early transcripts (`STT_EARLY_MS`, 600 ms: what has been
  said so far, sent to Whisper at a pause and published only as `utterance_early`) rather than
  waiting for the 1.5 s that ends an utterance. A Gemini session is kept open and ready, so
  waking costs no connection time; Google closes a session that is sent nothing after 120 s, so it is
  renewed every `ASSIST_WARM_S` seconds (100). No sound is sent to Google before the name.
- **Confirming.** A sentence with the name in it is not always said to the board: people talk to
  each other, and the transcriber mishears. The whole sentence, name included, goes to the ready
  session quoted in a note from the board, which says that the model calls `not_for_me` and says
  nothing if it was not said to it. Nothing else from the room goes to Google until the model takes
  the wake: by its first sound, or by calling a tool other than `not_for_me`. Then the microphone
  opens from where the wake sentence ended, however late the model takes it: the session keeps what
  the room said meanwhile. After `not_for_me`, or nothing for `ASSIST_WAKE_CONFIRM_S` seconds (8),
  the session closes without the chime and the journal says `session: stopped (wake not
  confirmed)`, without the words. A wake the model has not taken makes no sound of the board's own
  however it ends, also when the connection to the voice model closes or never opens. Later in a
  conversation the model calls `not_for_me` for speech that is not for it; the conversation ends
  with the chime (`session: stopped (not addressed)`). Each sentence with the name gives one
  journal line, without its words: which transcript, which name, exact or how similar, where it
  stood, the direction and what became of it, e.g. `wake: early transcript, name 1, exact, word 6
  of 11, az 140; queued` or `wake: final transcript, name 1, similar 0.94, word 2 of 4; refused
  (muted)`.
- **Talking.** It gives the ready session the time of day and that sentence, then
  streams the microphone to it from `rsp-stt`'s tap (`STT_TAP`, the microphone of mic mode after
  the echo canceller, 16-bit mono on a local TCP port) and plays the replies on the speaker. The
  last 8 s of the tap are kept in memory, so the stream starts where the wake utterance ended
  and nothing said while the session started is lost. A falling two-note chime marks the end:
  when the person says goodbye, or after `ASSIST_IDLE` seconds (20) idle. The idle time counts
  from the assistant's own last act (the wake's confirmation, its last sound, a tool call that ran
  or ended, a suggestion or note it sent), not from talk in the room: speech it does not answer does not hold the
  microphone. A turn that Google heard begin within the idle time is heard out, for at most
  `ASSIST_TURN_MAX_S` (30) from its beginning, and its reply is awaited for 8 s after its end; so
  after its last sound the assistant gives the room 20 s to begin one turn, and if it does not
  answer that turn, the conversation ends. The journal line gives the figures (`20 s idle and a
  turn of 6.2 s not answered`), never the words.
- **Limits that do not need quiet.** Two replies in a row that someone stopped by talking over
  them end the conversation with the chime (`ASSIST_TALKED_OVER_MAX`, 2; 0 turns it off); a reply
  that plays to its end, or the name heard in between, starts the count again. No new turn is
  taken `ASSIST_NAME_MAX_S` (180) after the name was last heard, or `ASSIST_MAX_SESSION` (600)
  after the conversation began: the name is the wake, or `rsp-stt`'s or Google's transcript with
  the name anywhere during the conversation, which renews the time and keeps the context; for a
  conversation that Frank or Home Assistant starts the time counts from its first sound. From
  that moment the microphone sends Google silence, open calls are cancelled, a reply that is
  playing finishes and no later one is played, then the chime. These limits hold while the board
  speaks and while a tool call is open too; an open call holds a conversation only against the
  idle time. The journal says `session: stopped (talked over twice)` or `session: 180 s since the
  name was heard, … s in all; no new turn, closing`.
- **Interrupting.** The canceller takes only about 13 dB off this speaker, so while the board
  speaks (and 0.4 s after) the microphone is replaced by silence, or the assistant would hear
  itself. When `rsp-stt` hears a person besides the board (its `speech_start` event, which the
  board's own voice does not raise), the microphone opens again from 0.8 s before, and once
  Gemini hears them the reply stops (`ASSIST_BARGE=person`). `1` always sends the microphone,
  `0` never does while the board speaks.
- **Stopping.** Mute (the hub's `board_set`, the Home Assistant switch) ends a running conversation
  at once, without the chime, and stops a playback from the hub; a start that has not spoken yet,
  or that comes while muted, is answered busy with the reason "The board is muted.". During a
  conversation `rsp-stt`'s transcripts are read too, and a dismissal ends it with the chime: at
  most four words with one of `ASSIST_STOP_WORDS` in it ("stop", "quiet", "enough", "shut up", "not
  now", "not you", "go away", "cancel"), or the name and one of them in a sentence of any length.
  One right after "don't", "do not" or "never" that open its clause, with nothing before them but
  "no", "please" or the name ("No, don't stop"), asks it to go on; a stop said any other way still
  stops. It counts from the board's first sound, so the wake sentence never ends its own
  conversation; the transcript follows the words by one to three seconds, and talking over the
  board stops the reply sooner. The journal says `session: stopped (dismissed)` or `(muted)`, never
  what was said.
- **The name before a request that leaves the house.** `ask_model` (a background model), `frank`
  and `home` run only in a confirmed conversation and, with `ASSIST_TOOLS_NAME=always` (the
  default), only when the name was heard in the turn that led to the call, that is since the reply
  before it began, in `rsp-stt`'s transcript or in Google's transcript of the turn. A
  conversation's first turn has it in the wake sentence; for a conversation that Frank or Home
  Assistant starts, the person's answer to its message counts as named. So "and the fan too" after
  "turn on the lamp" needs the name, and so does a follow-up that the voice hands to a background
  model, or a second call the model makes itself after it has spoken; answers the voice gives
  itself, Google Search, `set_model` and goodbye need none. `ASSIST_TOOLS_NAME=interrupted` asks
  for the name only after a reply that someone stopped by talking over it. A call that needs the
  name and does not have it waits `ASSIST_TOOL_NAME_WAIT_S` (2) for it, since `rsp-stt`'s
  transcript follows the words by a second or more, and is then not run: no request goes out, the
  model is told to say nothing, the board plays one low note (when chimes are on, at most once in
  5 s) so a person who was talking to it knows to say the name, and the journal says e.g.
  `session: frank not run (the name was not heard since reply 2 began)`, never the request.
- **Background models.** The voice model hands a task to `ask_model` and keeps talking; the
  answer comes back as the tool's result and is spoken when the voice is free (after a first turn,
  with the name; see above). The models are
  a list of spoken names in `ASSIST_MODELS`: Claude Sonnet, Opus, Fable and Haiku, GPT,
  Gemini, Grok, DeepSeek and Kimi through OpenRouter, and `qwen`, the local llama server on
  the workstation. The voice model also has Google Search, for news, weather and other current facts.
- **Playback.** One 16 kHz stream for the whole session: while `rsp-stt` records, the codec runs
  at 16 kHz, and opening fresh 24 kHz streams one after another sometimes fails there
  (`Unable to install hw params`, about one in 25). The 24 kHz voice is resampled in the program
  and scaled to 0.6 (`ASSIST_GAIN`), so its peaks stay below the 5 V amplifier's clipping point.
- **Keys** go in `/etc/default/rsp-assistant.local` (mode 600): `GEMINI_API_KEY` (Google AI
  Studio) and `OPENROUTER_API_KEY`. Without that file the service does not start.

```
rsp-assistant --say "what is 17 times 23"     # one session started from text, for testing
rsp-assistant --list-models
rsp-assistant --ask opus "is 391 prime?"       # one background model, no voice
journalctl -u rsp-assistant -f                 # what was heard, said and asked
```

Measured 2026-12-03. Replies to a typed first sentence started 0.7-0.9 s after it was sent
(1.3-1.4 s when the voice searched, as for the weather); opening a session took 0.35-0.75 s.
Later replies started 1.0-1.3 s after the speaker stopped, about 0.7 s of it Gemini deciding
they had finished. Background models answered a short question in 0.8-6 s (DeepSeek and GPT
fastest, Gemini and Grok slowest). The first version woke on the final transcript (1.5 s of
silence, then Whisper's 0.6 s) and connected on waking: about 4 s from the end of "computer,
..." to the first sound. The journal now logs each reply's wait (`reply N: first sound ...
after the person stopped`).

### Enrichment: rsp-hub

`rsp-hub` runs on the workstation and feeds what the person's own agents know into the
conversation. Gemini stays the only voice. The agents read Home Assistant through its MCP server:
where the person is (a person entity and its zone), the forecast at home, and the calendars in
`HUB_CALENDARS`. A local model (the llama server) reads those facts and writes a few practical
suggestions, each with the topic words that make it worth saying. Calendars and that model stay
on the workstation. What reaches Google is the background text and the suggestions that are
spoken.

- **Background (prefetch).** Every session starts with the current facts, sent with the time of
  day as context that gets no reply of its own. "How's the weather tomorrow" is then answered for
  where the person is, without asking.
- **Suggestions (nudges).** `rsp-assistant` sends the hub what Gemini hears and says. When at
  least two of a suggestion's topics come up, the hub offers it. `rsp-assistant` says it once
  the board is quiet: no reply playing or due, nobody talking, no hand-off pending. At most one
  suggestion per turn and two per conversation; one not said within 25 s is dropped. It goes in
  as a labelled note, which Gemini speaks in its own words. A silent note does not make Gemini
  volunteer anything (tested 2026-12-04).
- **Optional personal Dot (Cairn).** During an open session the hub asks a configured Dot
  for a brief fact or suggestion. It sends a session-opening cue or up to six general topic
  words from a fixed list, such as `weather` and `tomorrow`. Speech, audio, assistant replies
  and Home Assistant records stay out of these requests. Cairn retains cues and completions
  as shareable notes. The Dot should contribute only information suitable for that store.
  The connector polls on an active ChatGPT turn. Its online status alone does not wake a Dot.
- **Dot response format.** The hub expects the Dot to complete the request in Cairn with
  `reply=false` and a JSON body, such as `{"kind":"fact","text":"A ride is planned."}`,
  `{"kind":"nudge","text":"Pack a shell.","topics":["ride","rain"]}` or `{"kind":"none"}`.
  Each note fits on one line of up to 240 characters. Suggestions have one to six distinct
  lowercase topic words and use the same topic matching as local tips. Facts go to Gemini as
  silent background at the next quiet moment. Both share the local tips' turn and conversation
  limits. The hub reads only the configured Dot's completion of its own request. A new
  conversation, a new user turn or expiry ends the wait. The board drops expired offers.
- **Enable the Dot.** Set `HUB_DOT=1`, `HUB_DOT_AGENT_ID` to the connector's agent UUID,
  `HUB_DOT_TOKEN_FILE` to the existing publisher profile's token-file path and
  `HUB_DOT_COLLECTION` to its existing Cairn collection path in the hub environment.
  The service needs the `cairn` CLI on its path. Use a board version that advertises quiet
  offers. The default is `HUB_DOT=0`.
- **Waking the Dot.** The Dot's connector raises an MCP Events event for each request, which
  wakes a subscribed Dot without an open chat. Woken that way it answered in about 24 s
  (tested 2026-12-04), so the hub waits `HUB_DOT_TTL_S` (45 s) for it instead of the 25 s
  given to local suggestions, and logs every answer, including "nothing to add".
  The Dot is subscribed to `cairn.inbox.requested` with the summary filter `Voice enrichment`,
  the summary of every hub request. Cairn grants a subscription for at most 24 h, drops it when
  it expires and logs nothing about it. ChatGPT refreshes it by itself before it expires
  (observed once, 2026-12-05: 6 h 55 min before the expiry, at night, with no owner action). The
  owner renews it with the steps below only when the hub logs
  `Dot wake: no active subscription`. Set `HUB_DOT_WAKE_FILE` to the connector's subscription
  state file (`subscriptions.json` in its MCP Events state directory)
  and the hub looks at it every `HUB_DOT_WAKE_CHECK_S` (60 s) for an entry with the summary
  `HUB_DOT_WAKE_SUMMARY` (`Voice enrichment`). It reads only each entry's summary and expiry,
  and logs a line only when that changes: `Dot wake: subscription active until …`,
  `… subscription renewed; active until …`, `… expires in under 2 h` and `… in under 15 min`
  (once per expiry), `… no active subscription; the Dot will not wake by itself` and
  `… cannot read the subscription state`. The start line ends `wake active`, `none`, `unknown`
  or `unwatched`. Requests still go out without a subscription, because a Dot in an open chat
  still answers. When "ask Frank" then times out, the reply says that Frank is not being woken.
  `HUB_DOT_WAKE_FILE` is empty by default, which turns the watch off.

  **Renew the wake subscription** (owner):
  1. In the Dot's chat, ask it to subscribe to `cairn.inbox.requested` with the exact summary
     filter `Voice enrichment`, to handle each notification at once, and to complete the
     request in Cairn with `reply=false` and the JSON reply.
  2. Confirm in the hub log (`journalctl --user -u rsp-hub | grep 'Dot wake'`): the newest
     line says `subscription active until` or `subscription renewed`, about 24 h ahead.
- **Ask Frank.** "Ask Frank …" or "tell Frank …" goes to the Dot directly. Gemini has a
  `frank` tool and also calls it when a question depends on the person's own plans or history.
  The board sends the person's words to the hub, which passes them to the Dot by one of two
  paths and waits up to `HUB_FRANK_TTL_S` (90 s) in total for the answer. The answer returns as
  the tool's result and Gemini says it. The board waits up to `ASSIST_FRANK_WAIT_S` (100 s).
  - *The bridge* (`HUB_FRANK_BRIDGE`, the path of its socket; see
    [hub/rsp-frank-bridge.md](hub/rsp-frank-bridge.md)): the words reach the Dot inside the
    event and the Dot answers with one tool call. Only a request id, ask or tell, the words and
    the time left go to it, and nothing about the request is kept after it ends.
  - *Cairn*, as before: the hub publishes the request under the same "Voice enrichment" summary
    and waits for `{"kind":"answer","text":"…"}`. Unlike the passive cues, these are the
    person's own words, and Cairn keeps them as a shared note.

  With `HUB_FRANK_BRIDGE` empty (the default) every request goes through Cairn. With it set,
  a request goes to the bridge first. When the bridge cannot take it (no socket, a socket of
  another user, a protocol error, no first line within 15 s, or a refusal before it accepted),
  the hub asks through Cairn with the time that is left, if the Dot is configured and
  `HUB_FRANK_FALLBACK=1` (the default). Each fallback is logged, because it puts the words into
  Cairn: `bridge <id> refused busy; asking through Cairn instead, which keeps the words (… s left)`.
  The `<id>` is there when the request reached the bridge, so that line and the bridge's own
  line for the request can be joined; it is missing for `bridge not reachable`.
  `HUB_FRANK_FALLBACK=0` never falls back; it changes nothing while `HUB_FRANK_BRIDGE` is empty.
  Once the bridge has accepted, there is no second attempt.

  The hub logs each request under the first 8 characters of the board's request id
  (`Frank 3fa9c1d2 ask: …`): the word count, the Cairn event, one result line with the time
  each stage was reached and what came back (`reply kind answer, accepted`, `reply kind none`,
  `reply refused: <reason>` or `delivery <state> without a result`), and
  `the board spoke N words` once the answer was said, but never the words or Frank's text.
  With the bridge on, the result line also names the path (`bridge <id>, accepted +… s`, where
  `<id>` is the request's short id in the bridge's own log; `cairn after bridge <reason>`; or
  `bridge <reason>, no fallback`, `… no Cairn Dot` or `… no time left`), and the hub logs the
  bridge's status at start and when it changes (`Frank bridge: subscription active until …`,
  `… no active subscription`, `… not reachable`). Read one round trip with
  `journalctl --user -u rsp-hub | grep 'Frank 3fa9c1d2'`.

  The bridge grants its subscription (`voice.requested`) for at most `FRANK_BRIDGE_TTL_H`
  (24 h). ChatGPT refreshes it by itself, as the same subscription, with a new 24 h each time
  (observed 2026-12-05 and 2026-12-06: 6 h 50 min and 5 h 31 min before the expiry, the second
  at night, with no owner action), and the hub logs a new
  `Frank bridge: subscription active until …`. A round trip to Frank after a refresh has not yet
  been observed (as of 2026-12-06). The owner acts only when the hub logs
  `Frank bridge: no active subscription`: send the Dot the subscribing message again (step 5 of
  the bridge's [owner setup](hub/rsp-frank-bridge.md#owner-setup)) and check that the hub logs
  `Frank bridge: subscription active until …`, about 24 h ahead.
- **A conversation Frank starts.** Frank can also speak first, with the bridge's `speak` tool.
  The bridge passes the text to the hub, the hub checks its limits and asks the board, and the
  board plays a rising chime (with `ASSIST_CHIME`), has Gemini say the text as a message from
  Frank, and then listens as after any reply (`ASSIST_IDLE`, 20 s). When the person answers,
  Gemini passes it on with the `frank` tool. While that conversation is open, the hub adds `re`
  (the start's id and Frank's text) to each of its requests to the bridge, so Frank gets the
  answer as a reply to what it said, and Frank's answer is spoken as for "ask Frank". A slow
  answer keeps the conversation open, as for any Frank request. Starts need the bridge
  (`HUB_FRANK_BRIDGE`) and a board that takes them (the hub logs `client … connected, takes
  starts`).
  - *Settings* (hub environment; a value that cannot be read turns starts off, and the hub's
    log names it): `HUB_FRANK_START` (`0`, off by default; `1` makes the hub keep a connection
    to the bridge open for starts), `HUB_FRANK_START_QUIET` (`22:00-07:00`, local time, may pass
    midnight; empty means none), `HUB_FRANK_START_AT_HOME` (`1`: no start while Home Assistant
    says the person is not at home; one goes through when it does not know),
    `HUB_FRANK_START_GAP_S` (`600`, the least time between two starts) and
    `HUB_FRANK_START_PER_DAY` (`6`, the most starts on one local calendar day).
  - *Limits*, checked in this order: quiet hours, at home, the gap and the day's count, a board
    connected, no conversation open on it and no other start waiting. Only a start that the
    board began to say counts toward the gap and the day. The board never interrupts: a
    conversation that is open, or a wake waiting to begin, makes it answer busy. It must begin
    within the start's time (30 s from Frank's call) or the start fails.
  - *What Frank is told.* `speak` returns `speaking; id <32 hex>` with the note that a reply
    arrives as a `voice.requested` event whose `re.id` is that id. It means the board has begun
    to say it, not that anybody heard it. Every other case is an error with a fixed sentence:
    `not now` (quiet hours, with `, not before <time>`; the person not at home, without a time
    or a reason), `too soon, not before <time>`, `a conversation is open on the speaker`,
    `the speaker cannot be reached right now` (no board, starts off, the hub not attending) or
    `the speaker did not say it`. A text that is empty, longer than 600 characters or not
    printable gets `the text is not usable: …` and goes nowhere.
  - *What is kept.* The bridge holds Frank's text in memory until the hub's result (32 s at
    most); its state directory holds the subscriptions only. The hub holds the text in memory
    while the conversation it opened is open (15 minutes at most), to send it back as `re`, and
    keeps the times of the starts that counted, without text. Neither the bridge nor the hub
    logs Frank's text or the person's words. The board's journal records what is heard and said
    in every conversation, so Frank's message as spoken, and the person's answer, are in it; its
    line for the start has the word count only (`session: start by Frank (12 words)`). Frank's
    message goes to Google inside the note to Gemini, and the room's sound goes to Google while
    that conversation is open, as after a wake. The answer goes to Frank as any "ask Frank"
    does. A reply that falls back to Cairn goes as an ordinary request, without `re`, and Cairn
    keeps its words.
  - *Reading the log.* `journalctl --user -u rsp-hub | grep 'Frank start'` gives one line per
    start, under the first 8 characters of its id: `Frank start 1a2b3c4d: 12 words; speaking
    after 2.1 s`, or `not sent (quiet hours until 07:00)`, `not sent (not at home)`,
    `not sent (too soon, next 14:10)`, `no board`, `board busy` (with the reason in brackets
    when the hub did not ask the board) or `the board did not say it` (with the reason in
    brackets when there is one, such as `(the board disconnected)`). The bridge's line for the
    same start begins `start 1a2b3c4d`.
    Lines that begin `Frank starts:` give the state of the hub's connection to the bridge
    (`attending the bridge`, `bridge not reachable`, `the bridge does not take starts`,
    `attending connection lost …`), and the hub's start line ends `Frank starts on` or `off`. A
    reply's request line carries the start's short id: `Frank 3fa9c1d2 tell: 7 words, re
    1a2b3c4d`.
- **Connection.** The board connects to `ASSIST_HUB` (a WebSocket) with `ASSIST_HUB_TOKEN`, both
  in `/etc/default/rsp-assistant.local`. Without the hub the conversation works as before.

```
rsp-hub --show                          # gather once; print the background and the suggestions
systemctl --user status rsp-hub         # the service (hub/rsp-hub.service, settings ~/.config/rsp-hub/env)
journalctl --user -u rsp-hub -f         # facts, suggestions, nudges and what became of them
```

Measured 2026-12-04: one gather (location, forecast, 36 h of two calendars, suggestions from
the local model) takes 2.7 s and is repeated every 5 minutes, so sessions never wait for it.

### Home Assistant

- **Spoken home control and state queries (`HUB_HOME=1`).** `rsp-assistant` calls its `home` tool,
  which asks `rsp-hub` to query or act through Home Assistant's MCP server over one persistent HTTP
  session (`Mcp-Session-Id`). Actions run only on Assist-exposed entities in
  `HUB_HOME_ACT_DOMAINS` (`light,climate,fan,humidifier,media_player,scene,todo`), explicit switch
  entity IDs in `HUB_HOME_SWITCHES`, and explicit script IDs in `HUB_HOME_SCRIPTS`. State queries
  read `HUB_HOME_READ_DOMAINS` (`lock,binary_sensor,sensor,weather,person`). Denied domains (`hassio`,
  `homeassistant`, `automation`, `update`, `alarm_control_panel`, `shell_command`, `command_line`,
  `python_script`, and write actions on `lock`) are
  refused in Python before calling Home Assistant. When the speaker names no room, `HUB_HOME_AREA`
  picks the default area (for example `kitchen` or `study`), matching slugs and display names; only
  an explicit "all rooms", "everywhere" or "whole home" expands to the whole house (`area="all"`).
  Room sweeps skip `*grow_light*` and globs in `HUB_HOME_EXCLUDE`, and target individual exposed
  lights rather than light groups. `prefetch` carries no entity or room list, and `rsp-hub` logs only
  the request id, domain, action, entity count, verdict and duration, never spoken words or entity
  names.
- **Speaker, announcements and started conversations (`ha/custom_components/rsp_voice`).** Copy
  `ha/custom_components/rsp_voice` into Home Assistant's `custom_components/` directory, set
  `HUB_HA_CLIENT_TOKEN_FILE` to a separate mode-600 token file (not `HUB_TOKEN_FILE`), configure
  `HUB_HA_START_QUIET` (`22:00-07:00`), `HUB_HA_ROOM_SENSORS` (`0`, off by default) and
  `HUB_HA_MEDIA_ORIGIN`, and add the integration in Home Assistant at `ws://<hub>:8913`.
  - *Announcements (`media_player` and `assist_satellite`, `script.announce` compatible).* Signed
    media URLs are fetched from the allowed origin without redirects, transcoded by `rsp-hub` with
    `ffmpeg` to 16 kHz mono PCM, and scaled on the board to at most `0.65` gain so the 5 V
    amplifier does not clip. The board suppresses wakes during playback and clears trailing wakes at
    the end; `media_player` reports `playing` when sound starts and `idle` once drained.
  - *Started conversations (`rsp_voice.start_conversation` and `assist_satellite`).* With
    `listen: true`, the board speaks the prompt and keeps a 20 s listen window with tools including
    `home`; with `listen: false`, it speaks once with the mic silenced and closes right after the
    turn. Home Assistant starts bypass Frank's `re` tracking and rate limits, and obey
    `HUB_HA_START_QUIET`.
  - *Controls, battery-board offline state and privacy.* `select` changes the default background
    model, `switch` toggles mute (`DND`: ends a running conversation or playback at once, then
    blocks wakes, playback and starts) and chimes, and
    speaker volume scales within `0..0.65`. When the board disconnects, its `_online` sensor reports
    `off` (staying available) while control, speaker and room entities become `unavailable`. When
    `HUB_HA_ROOM_SENSORS=1`, `room_activity` forwards only boolean speech and azimuth (`0..359`),
    never transcripts.

### LED ring

`rsp-leds` (service `rsp-leds`) reads the same event stream and drives the twelve APA102
LEDs over SPI:

| State | Ring |
|---|---|
| Someone is speaking | Blue pointer towards the talker, as soon as the direction is known; it follows them if they move |
| Utterance being transcribed | Amber pointer, for at most 8 s |
| Transcript arrived | Green pointer for 0.6 s |
| Otherwise | Dark, also when the speech service is down |

The ring's supply is switched by GPIO2_A2 (low = on), held by the `rsp-led-power` service.
LED 0 is at Mic 2 (azimuth 330) and the numbers run clockwise seen from above.

### Speaker

The speaker connector (JST PH 2.0) and the 3.5 mm jack are driven by the SoC's own codec,
which shows up as playback device 1 of the same sound card. `/etc/asound.conf` makes it the
default output. Two volume controls: `Master` is the codec's analogue output stage (kernel
patch `0002`; the Armbian driver alone fixes it at step 24), `Speaker` is a software gain:

```
aplay sound.wav                       # any rate or format (90 Hz 24 dB/oct high-pass via speaker)
aplay -D jack sound.wav               # unfiltered playback for the 3.5 mm jack or test sweeps
amixer sset Master 26                 # codec output stage: 0..31, 1.5 dB/step, 26 = 0 dB, 31 = +7.5 dB, default 24 (-3 dB)
amixer sset Speaker -- 0dB            # software gain on top: -40 to +12 dB (step 200 = 0 dB), clips above 0 dB
sudo alsactl store                    # keep both across reboots
```

Default playback (`default` / `speaker`) runs through `swh-plugins` `highpass_iir`
(`controls [ 90 2 ]`, 4-pole `24 dB/oct` Butterworth: `-3.0 dB` at `90 Hz`, `-18.5 dB` at
`60 Hz`, `-34.1 dB` at `40 Hz`) ahead of `Speaker`, so sub-bass below the `0.59 l` box cutoff
is stripped before the 5 V amplifier or the hardware loopback (`pcm.jack` bypasses it).

The codec shares its I2S controller with the microphones, so while they are recording,
playback runs at 16 kHz and ALSA converts; with capture closed it runs natively at 48 kHz.
Into the 4 ohm ND65-4 in the [enclosure](enclosure/README.md#measured), the board's 5 V
speaker amplifier stays linear (`< 1%` THD) up to `(PCM peak dBFS) + (Master dB) ≈ -4.5 dB`
(about `-5 dBFS` at `Master 26`) and clips at the supply rail above that, adding under `0.7 dB`
of fundamental output from `Master 26` to `31`. The codec driver is an Armbian kernel patch,
not mainline.

### Not hearing itself

The sound card's last two channels are a loopback of what the speaker plays. Two stages use
them (`STT_AEC=0` turns both off):

1. **Cancellation.** `rsp-aec` sits between the capture and ODAS and subtracts the speaker
   from the six microphone channels with the Speex echo canceller, one adaptive filter per
   microphone. It takes off about 13 dB and leaves a person's voice as it was, so ODAS can
   still find them. While the loopback is idle it computes nothing and passes the
   microphones on unchanged (delayed by 4 ms, see below). `STT_AEC_ARGS="--engine aec3"`
   selects WebRTC's AEC3, which removes the speaker almost completely and a quieter
   talker with it. Without `/opt/rsp-stt/rsp-aec` the service falls back to a built-in
   canceller (libspeexdsp through ctypes).
2. **Recognising the leftover.** What is left of the speaker is still intelligible, so an
   utterance is dropped as the board's own voice (`drop: own speaker` in the log) when
   - it has no direction or comes from the speaker's direction (`STT_SPEAKER_AZ`, 185
     degrees on this board, within `STT_ECHO_AZ`, default 25), and a tenth of its energy is
     coherent with what was played (`STT_ECHO_SHARE`), or it overlaps playback at all;
   - it comes from anywhere else and its words are the board's. No limit on the sound
     separates the two cases there (a person reading clearly over the board scored up to
     67% played sound, the board alone as little as 49%), so the service also sends Whisper
     what the speaker played during those seconds, takes runs of three or more of those
     words out of the utterance's transcript, and keeps what is left. With half or more
     played sound (`STT_ECHO_SHARE_ELSEWHERE`) at least eight words must be left
     (`STT_ECHO_WORDS`). Such transcripts carry `over_speaker` and `own_words`.
3. **Following the right beam.** The service follows the loudest ODAS beam. While the board
   speaks that is its own, so when something else is tracked as well, the speaker's beam
   is left out of the choice.

**Talking over the board, measured with a person** (2026-11-18): the board read a 70-second
text at its usual volume while someone across the room read poems aloud over it, three
times. At the microphones the speaker was 25 dB louder than the person.

| | What reached a transcript while the board spoke |
|---|---|
| AEC3, one 10% limit (first take, live) | nothing |
| Speex, 50% limit by direction (second take, live) | nothing: the service followed the speaker's beam |
| the same, following the person's beam (third take, live) | three of four passages, the first two mixed with the board's words |
| the same with the word comparison (all three takes, replayed) | every passage; 23 of the board's words removed from one transcript |

The last row has not been run live. On a take of the board speaking alone for 85 s the same
settings let one word through ("So"). Words the board said that Whisper heard differently
stay in the person's transcript ("Chandlery", "the fish farmer"). One person, one room.

The earlier comparison below was made by adding recordings together, and it pointed the
other way for a quiet talker: it did not show that AEC3's suppressor leaves ODAS nothing to
steer to.

Measured on the board (2026-11-18) with a recording of the board reading a poem aloud at a
loud setting, and a recording of a person reading in the same room, replayed through ODAS and Whisper.
The two were also added together at different levels to test talking over the speaker:

| | built-in (speex) | `rsp-aec` (AEC3) |
|---|---|---|
| Speaker's level in the microphones | -10 dB | -16 dB (-30 dB with `--gentle 1`) |
| Speaker alone: its words reaching Whisper, of 96 | 94, all then caught by stage 2 | 0 |
| Person as loud as the speaker: word error rate | 23% | 38% |
| Person 7 dB quieter than the speaker | 81% | 56% |
| Person 17 dB quieter (the recording as made) | not usable | not usable |
| CPU while the speaker plays | about 70% of a core (in Python) | about 55% |
| CPU while it is silent | none | under 1% |

Speex inside `rsp-aec` costs about 16% of a core while the speaker plays (Debian's library
in the same program: 27%). What was tried, on a 110 s take with 70 s of playback, six
microphones, same cancellation (13 dB) in every case:

| Build of the Speex canceller | CPU seconds |
|---|---|
| Debian's libspeexdsp, or the source at `-O2` | 19.9-20.2 |
| `-O3 -ffast-math` (the compiler vectorises the filter loops with NEON) | 14.7 |
| the same with 16 ms blocks (a 512-point transform in place of 320) | 12.3 |
| the same with hand-written NEON for the four filter loops | 12.1 |
| FFTW (NEON) in place of Speex's own FFT, 10 ms / 16 ms blocks | 14.2 / 12.5 |
| fixed-point build | 20.2 |

The third row is what ships. FFTW as built into Speex also plans with `FFTW_PATIENT`, which
took three minutes at start-up on this board. Speex's `--enable-neon` only covers its
resampler.

Things that matter when changing any of this:

- **The speaker limits what any canceller can do.** A least-squares filter fitted offline to
  that recording removes only 12 dB: the rest of what the microphones hear is not a filtered
  copy of the loopback but distortion of the small open speaker at that volume. The linear
  filters (speex, or AEC3 with `--linear`) are at that limit. A cleaner speaker, a lower
  volume or more distance between speaker and microphones will do more than tuning.
- **AEC3 needs the echo to arrive clearly after the loopback.** Here it arrives 1.6 ms after,
  and AEC3's filters then remove 2 dB instead of 10. `rsp-aec` therefore holds the
  microphones back by 4 ms.
- **AEC3's stock suppressor is tuned for a talker louder than the echo** and removes a quiet
  talker with it. `--gentle N` lets N times more echo through before it suppresses; 16 is the
  default (at 64 the speaker's own words started to come through).
- **Debian's `libwebrtc-audio-processing` is built without NEON** and does not install the
  AEC3 headers, and its linear-output mode crashes. `newos/cross/build-aec.sh` builds the
  library (1.3) from source with NEON and links it in; that took one six-channel instance
  from 59% to 41% of a core. Six single-channel instances cost 159%.
- libspeexdsp's NEON option covers its resampler only, not the echo canceller.

`rsp-replay` treats a recording as the live capture: it feeds it to ODAS through `rsp-aec`
and reads what the speaker played from the recording's own loopback channels.

## ODAS

Built from introlab/odas commit 004cb82 plus `newos/cross/patches/`, which
`newos/cross/build-odas.sh` applies in order:

| Patch | What it fixes | State |
|---|---|---|
| `0001` | `steer2demixing_ds_process` wrote through a stale index when every channel was masked for a track (a source near the board's plane), which crashed `odaslive`. Same fix as upstream PR #309. | Running on the board |
| `0002` | ALSA capture: short reads counted as full, and an overrun ended the stream. | Reviewed only: `rsp-stt` feeds ODAS from a FIFO, so this path is not used here |
| `0003`-`0008` | Undefined float-to-index conversions, a stale index in the scan, an uninitialised accumulator, a process-wide FFTW cleanup, overlapping `sprintf`. | Built and replayed: same utterance counts on five recorded takes; not yet the build on the board |

`board/odas-respeaker-core-v2.cfg` also sets each mic's angle to 180 degrees so low sources
are not masked. Build with `newos/cross/cross.sh ./build-odas.sh` and install the resulting
`bin/` and `lib/` under `/opt/odas`. Compiler tuning for the Cortex-A7 made no measurable
difference. `rsp-stt` starts `odaslive -s` (one thread): its own threads spent a third of
their CPU time waking each other. On a ten-minute take that gave the same transcripts for 42%
less CPU; live it uses about 50% of one core where the threaded one used 80-100%
(`STT_ODAS_ARGS=` brings the threads back).

## OS image

`newos/mk-sd-image.sh` lays an Armbian trixie rootfs and our kernel out the way Seeed's
bootloader expects (`/boot/uEnv.txt`, kernel, dtb and initrd on ext4 partition 2). With the
card inserted the board boots it; without it, the system on the eMMC boots.

```
# in newos/armbian-build (Armbian framework; copy newos/port/000*.patch to
# userpatches/kernel/archive/rockchip-6.18/ first):
./compile.sh build BOARD=rk322x-box BRANCH=current RELEASE=trixie BUILD_MINIMAL=yes KERNEL_CONFIGURE=no
sudo WIFI_SSID=<network> ./mk-sd-image.sh --armed                 # bring-up safety net (default)
sudo WIFI_SSID=<network> ./mk-sd-image.sh --armed --release       # release profile
```

Options:

- `--armed`: writes `/boot/uEnv.txt` so the board boots the card on reset (default writes
  `/boot/uEnv.txt.disabled`).
- `--safety=bringup|release` (or `--bringup` / `--release`, or `SAFETY_PROFILE` env; default
  `bringup`): selects the boot safety net profile, written to `/etc/rsp-safety`; `release`
  is also added to the kernel command line in `uEnv.txt`. See the warning below before
  choosing `release`.

Two things that cost the most time, for anyone porting to a similar board:

- **USB PHY probe deferral**: giving the USB PHY ports a `phy-supply` made
  `rockchip_usb2phy_probe()` defer after it had queued work, which then ran on freed memory
  about 4 s into boot. The board dts leaves the property out.
- **Wifi**: the AP6212's firmware cannot do 802.11w; a supplicant config that offers it
  (netplan's does) associates and is dropped. The image uses a plain WPA2 config.

### Boot safety net

The board was brought up without a serial console, so a failed boot has to recover by
itself. Two profiles exist, chosen by `rsp_safety=bringup|release` on the kernel command
line, else the first line of `/etc/rsp-safety`, else `bringup`. An unrecognised value on
the command line means `bringup`.

- **Bring-up (default).** This is the profile the board runs and the only one that has
  booted on hardware.
  - The initramfs (`newos/debug-initrd/init`) mounts the card, reads `/sys/fs/pstore`,
    then loads `dw_wdt.ko` and arms the hardware watchdog. If the previous boot panicked
    or hung, it saves that kernel log to `/boot-debug/`, renames `uEnv.txt` so the
    bootloader falls back to the eMMC system, and resets. `rspkeep` on the command line
    suppresses the fallback.
  - `/sbin/rsp-preinit` runs a dead-man switch: if `rsp-keep.service` has not seen a wifi
    address and a running sshd within 300 s (`rsp_deadman=`), it saves the journal,
    renames `uEnv.txt` and resets.
- **Release (`--release`).** For a card that should keep booting itself after a power cut
  or a long wifi outage. **It has no automatic fallback**: a kernel that panics or hangs
  on every boot will loop, and a board whose wifi never comes up stays unreachable until
  the card is pulled. Do not use it on a board without a serial console or other way in.
  It has not been booted on hardware. Crash logs are still saved (the five most recent are
  kept), the dead-man switch is off, the initramfs does not load the USB serial gadget
  (`rsp_gserial=1` turns it back on), and the watchdog is handed from the initramfs to
  systemd (`RuntimeWatchdogSec=15s`) by stopping the feeder process.
- `newos/debug-initrd/` also has the staged device-tree test runner (`run-stage.sh`), a
  USB-serial shell for the initramfs, and live device-tree overlays used to bisect the boot
  crash. A boot without `rspboot` on the command line is a staged test: when no stage is
  left the initramfs disarms the card and returns to the eMMC system, in either profile.

## Known gaps

- A successor to this audio pipeline, with the microphone array as configuration and without
  ODAS, is planned as a separate project: [earshot](https://github.com/halbritt/earshot).
- The image built by `mk-sd-image.sh` was flashed and cold-booted once (2026-11-17); images
  built after later changes were not booted again.
- The new OS runs from the SD card. The eMMC works under 6.18 (clock limited to 37.5 MHz),
  but installing to it is not scripted.
- A local wake-word model is not set up.
- Speech in loud steady noise: with noise in the speech band within about 5 dB of the
  talker, a fifth to a third of the words were still lost (see the hum measurements under "Audio
  pipeline"). All of this was measured with one talker and one noise source.
- Talking over the board while it speaks (barge-in): see "Not hearing itself". The final
  rule was checked by replaying three takes of one person, not yet live, and words of the
  board's that Whisper mishears stay in the person's transcript. The microphones peak at
  0.90-0.95 of full scale while the board speaks at its usual volume.
- The kernel's USB PHY use-after-free (see above) is worked around in the device tree; a fix
  for the driver is in `newos/port/patches/` and has not been sent upstream.
- CPU frequency: Armbian's `ondemand` governor goes to full speed at 25% load, and the
  pipeline keeps one core about half busy, so the CPU sat at 1464 MHz and 1.40 V for 96%
  of the time (this chip has no deep idle state). `rsp-cpufreq.service` sets the threshold
  to 85%: it then ran 75% of the time at 1200 MHz or below (1.275 V or less) with ODAS at
  60% of a core, and still rises under load. The work done is the same. The saving in
  watts has not been measured; the board has no power sensor.
- Mic gain is 14 dB at the converters, and `rsp-aec --gain 10` (in `STT_AEC_ARGS`) raises
  the microphones by 10 dB after cancellation, so a talker has the level they had at 24 dB.
  At 24 dB the board's own speaker clipped the converters (tens of thousands of samples
  piled up just under 0.9 of full scale on the two microphones nearest the speaker), and a
  clipped echo cannot be cancelled. At 14 dB the peaks were 0.34 to 0.63 of full scale and
  the canceller removed 16 to 17 dB of the speaker, against 8 to 11 dB on the clipped takes
  (different texts, 21 s against 65 s). The noise floor fell with the gain, so quiet speech
  should lose nothing; that was measured in a room with people talking, not in silence.
  With `STT_AEC=0` or without `rsp-aec` there is no make-up gain and the level thresholds
  are 10 dB too high.

## Licences

MIT (`LICENSE`) for everything except the kernel-derived files:

- `newos/port/` (AC108 driver, its kernel patch, Kconfig/Makefile changes and reference
  sources) and `newos/vendor-4.4/` (Seeed's kernel patches and config): GPL-2.0, text in
  `LICENSES/GPL-2.0-only.txt`.
- Device trees and overlays (`*.dts`, `*.dtsi`, `*.dtso`): GPL-2.0-or-later or MIT at your
  option, as in the kernel sources they derive from.

Files that carry their own licence notice or SPDX tag are under that licence. The ODAS patches
in `newos/cross/patches/` are MIT, as ODAS is.
The `rsp-aec` program built by `newos/cross/build-aec.sh` links webrtc-audio-processing
(BSD-3-Clause), abseil (Apache-2.0) and libspeexdsp (BSD-3-Clause); none of them is in this
repository.
