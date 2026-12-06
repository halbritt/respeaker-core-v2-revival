# rsp-frank-bridge

A small MCP server for voice only. When the person says "ask Frank …" or "tell Frank …", rsp-hub
passes their words to the bridge, the bridge hands them to Frank (the person's Dot in ChatGPT)
inside an MCP Events event, and Frank answers with one tool call. Frank can also start: with
its `speak` tool it asks for something to be said on the board, and the bridge passes the text to
the hub over a connection the hub keeps open. A reply from the person comes back as an ordinary
event that also carries `re`. Nothing about a request or a start outlives it.

```text
rsp-hub --request (Unix socket)--> rsp-frank-bridge --voice.requested (signed HTTPS POST)--> ChatGPT
rsp-hub <--answer (same socket)--- rsp-frank-bridge <--answer tool (MCP, through the tunnel)--- Frank
rsp-hub <--start (attending)------ rsp-frank-bridge <--speak tool (MCP, through the tunnel)---- Frank
rsp-hub --result (attending)-----> rsp-frank-bridge --speaking or a fixed refusal-------------> Frank
```

It is one Python 3 file with no dependency beyond the standard library. It runs as the stdio
command of its own OpenAI tunnel profile: JSON-RPC 2.0, one message per line on stdin and
stdout, log lines on stderr. It exits when stdin closes. It opens no network port. Its only
network traffic is the HTTPS POST to the callback ChatGPT gives when it subscribes. The tunnel
client dials out; there is no inbound or public endpoint.

## Retention

- The person's words and Frank's answer exist only in memory, and only until the request is
  answered, cancelled or expired. They are never written to disk and never logged.
- The text of a start (Frank's `speak`) exists only in memory, from the call until the hub's
  result for it or the end of the wait (32 s at most). The same holds for `re` on a request,
  which lives as long as the request. Neither is written to disk or logged.
- The state directory holds the subscriptions only: id, callback URL, signing secrets (the
  current one and, for five minutes after a change, the previous one), and the start, expiry
  and verification times. The callback URL and the secrets never reach a log line.
- Log lines carry the first 8 characters of the hub's request id (or of a start's id), the
  mode, the word count, the outcome and times.
- The Cairn path in rsp-hub is the fallback when the bridge cannot take a request (unless
  `HUB_FRANK_FALLBACK=0`). That path keeps the person's words as a shared Cairn note, and the
  hub logs each fallback.
- With `HUB_FRANK_FALLBACK=0`, or without a Cairn Dot, a request that the bridge cannot take
  goes nowhere else: the board gets the hub's fixed sentence "Frank could not be reached.", and
  the hub's line for the request says `no fallback` (or `no Cairn Dot`).

## What ChatGPT sees

- **Capabilities** `tools` and `events`, from `initialize` (protocol 2025-03-26 to 2025-11-25)
  and from `server/discover` (2026-07-28). `ping` and `notifications/initialized` are handled.
- **Two tools.** `tools/call` picks the tool by name; any other name is error `-32602`.
- **`answer`**, input `{"id": string, "text": string}`, both required and nothing
  else. Annotations: not read-only, not destructive, idempotent, closed world.
  - For an id in flight, it passes the text to the hub, forgets the request and returns
    `delivered`.
  - Empty text means Frank cannot help, and the hub hears `none`.
  - The text must be printable and at most 600 characters after its whitespace is collapsed.
    Otherwise the call gets an error result and the request stays open. The text is checked
    first, so this error says nothing about the id.
  - Any other id, whether unknown, expired, cancelled or already answered, gets the same error
    result, `no such request`.
  - Ids are 128 random bits, made by the bridge, and used once.
- **`speak`**, input `{"text": string}`, required and nothing else. Annotations: not read-only,
  not destructive, not idempotent, closed world. Its description says that the home speaker
  says the text aloud without being asked and then listens; plain spoken English, at most three
  short sentences; a reply arrives as a `voice.requested` event with `re`.
  - The text is checked first, as for `answer` but not empty: printable, 1 to 600 characters
    after its whitespace is collapsed. Otherwise the call gets an error result and nothing goes
    to the hub.
  - The bridge sends the hub a start (below) with a new id, 128 random bits, and waits for the
    hub's result at most `ttl_s` (30 s) and 2 s more. One start waits at a time.
  - `speaking` gives a normal result: `speaking; id <32 hex>`, and that a reply arrives as a
    `voice.requested` event whose data has `re.id` equal to that id. It means the board has
    begun to say it, not that anybody heard it.
  - Every other outcome is an error result with a fixed sentence, and at most a time:

    | Case | Error result |
    | --- | --- |
    | no hub attending, or the hub's `no_speaker` | `the speaker cannot be reached right now` |
    | another start waits, or the hub's `busy` | `a conversation is open on the speaker` |
    | the hub's `not_now` | `not now`, with `, not before <time>` when the hub sent `retry_at` |
    | the hub's `too_soon` | `too soon`, with `, not before <time>` when the hub sent `retry_at` |
    | the hub's `failed`, an outcome the bridge does not know, no result in time, the attending connection gone | `the speaker did not say it` |

    The time is the hub's `retry_at`, written again from the parsed RFC 3339 time, so nothing but
    a time reaches Frank. A refusal is final for that call; the bridge does not retry.
- **One event, `voice.requested`**, webhook delivery only, no subscription arguments. Its
  payload is `{"id", "mode": "ask"|"tell", "text", "answer_by"}`, where `answer_by` is RFC 3339,
  and `re: {"id", "text"}` when the hub's request carried it (a reply to Frank's `speak`). The
  payload schema lists `re` as optional, an object with exactly `id` and `text`. An event
  without `re` is the same as before `speak` existed.
  The event body is `{"eventId", "name", "timestamp", "data", "cursor": null}`.
- **Subscribe and unsubscribe** follow OpenAI's MCP Events page and Cairn's connector (cairn
  93da2e77, `mcpapi/event_*.go`):
  - **Callback checks.** The callback must be `https` on `openai.com` or `chatgpt.com` or one of
    their subdomains, on port 443, with no user info or fragment, and at most 4096 characters.
    Every address its host resolves to must be public. Only a checked address is dialled, and
    TLS is verified for the host name. Redirects are not followed. Every POST has a 5 s limit.
  - **Secret.** `whsec_` followed by base64 of 24 to 64 bytes.
  - **Verification.** A signed challenge goes to the callback before a subscription is active.
    A good verification is reused for 5 minutes. A failure returns JSON-RPC error `-32015` with
    `data.reason` set to `challenge_failed`, or `timeout` when the callback did not answer in
    time.
  - **Subscription id.** It derives from the event name, its (empty) arguments and the callback
    URL, so a refresh keeps the id and extends the expiry.
  - **Secret rotation.** A new secret replaces the old one. For 5 minutes, deliveries carry
    both signatures.
  - **Lifetime.** With `ttlMs` absent or null, or larger than the default, the subscription
    gets `FRANK_BRIDGE_TTL_H`. A smaller `ttlMs` is granted as asked.
  - **Renewal.** ChatGPT refreshed the subscription by itself, with no owner action, before both
    expiries observed (2026-12-05 and 2026-12-06); a round trip to Frank after a refresh is not
    yet observed, and the README ("Ask Frank") gives the owner's step for a lapsed subscription.
  - **Result.** `{"id", "refreshBefore", "cursor": null, "truncated": false}`. A cursor on a
    refresh is ignored, because this event has no replay.
  - **Limit.** At most 4 subscriptions.
  - **State.** Saved by atomic replace in `FRANK_BRIDGE_STATE`, mode 600 in a mode 700
    directory.
- **Delivery.**
  - One POST per request to every active subscription, signed with Standard Webhooks v1
    (`webhook-id`, `webhook-timestamp`, `webhook-signature`). The POST also carries
    `X-MCP-Subscription-Id`.
  - Each POST has 5 s. After a transport error or a 5xx, the same event id is tried once more,
    after 0.5 s, with a fresh timestamp and signature, if there is still time before the first
    line is due to the hub (below).
  - There is no retry after a 4xx. A `410` drops that subscription.
  - The request is accepted once one callback answers 2xx.

## The hub socket (fixed; RESPEAKER-42 and RESPEAKER-43 share it; RESPEAKER-53 added starts and `re`)

- A Unix stream socket owned by the bridge: `FRANK_BRIDGE_SOCKET` here, `HUB_FRANK_BRIDGE` on the
  hub; default `$XDG_RUNTIME_DIR/rsp-frank-bridge/hub.sock`. The directory is mode 700, the
  socket mode 600, and only a peer with the bridge's own user id is accepted (`SO_PEERCRED`).
- One JSON object per line, UTF-8, at most 8 KiB. One request per connection. The hub must send
  its line within 5 s of connecting.
- Hub to bridge: `{"type":"request","id":"<32 hex>","mode":"ask"|"tell","text":"<1 to 600 characters>","ttl_s":<5 to 120>}`
- The request may also carry `"re":{"id":"<32 hex>","text":"<1 to 600 characters>"}`, checked
  like the other fields; anything else in `re` is a `bad_request`. The event's data then
  carries the same `re`.
- Bridge to hub, first line: `{"type":"refused","id":…,"reason":"no_subscription"|"callback_failed"|"busy"|"bad_request"}`
  and close (`id` is null when the request's own id was unusable); or `{"type":"accepted","id":…}`
  once a callback returned 2xx.
- The first line comes within 12 s of the request line in every case; the bridge stops trying
  the callbacks after 11 s (or after `ttl_s`, when that is shorter) and refuses with
  `callback_failed`. The hub closes the connection and counts the bridge as down if nothing has
  come after 15 s, and the bridge then cancels the request as below.
- After `accepted`, exactly one of `{"type":"answer","id":…,"text":…}`, `{"type":"none","id":…}`
  (Frank answered with empty text) or `{"type":"expired","id":…}` (`ttl_s` passed), then close.
- The hub closing the connection cancels the request: the bridge forgets it at once and a later
  `answer` call for it fails.
- Status: `{"type":"status"}` gets `{"type":"status","subscribed":true|false,"expires":"<RFC 3339>"|null,"in_flight":n,"attended":true|false}`
  and close.
- At most 4 requests in flight; more get `busy`.

The attending connection, for starts from Frank:

- Hub to bridge, as the first line of a connection the hub keeps open: `{"type":"attend"}`,
  exactly. Same peer check and line limit as a request. The bridge keeps one attending
  connection; a newer one replaces the older, which the bridge closes. It is not one of the 4
  requests in flight.
- Bridge to hub on it: `{"type":"start","id":"<32 hex>","text":"<1 to 600 characters>","ttl_s":30}`.
  The bridge makes the id (128 random bits).
- Hub to bridge on it, exactly once per start and within `ttl_s`:
  `{"type":"result","id":…,"outcome":"speaking"|"no_speaker"|"busy"|"not_now"|"too_soon"|"failed"}`;
  `too_soon` carries `"retry_at"` (RFC 3339 with offset), `not_now` may. A result for an
  unknown id, or one that comes late, is ignored, and so is a line that is not a result.
- With no result 2 s after `ttl_s`, or when the attending connection drops or is replaced, the
  bridge answers Frank `the speaker did not say it`. A start never goes out on a connection that
  has dropped or been replaced.
- When the attending connection drops, the hub cancels a start that is not yet speaking.

## Settings

Environment variables; `rsp-frank-bridge.env` is an example.

| Setting | Default | Meaning |
| --- | --- | --- |
| `FRANK_BRIDGE_STATE` | `~/.local/state/rsp-frank-bridge` | owner-only directory for the subscriptions |
| `FRANK_BRIDGE_SOCKET` | `$XDG_RUNTIME_DIR/rsp-frank-bridge/hub.sock` | the hub's socket; its directory is separate from the state |
| `FRANK_BRIDGE_TTL_H` | `24` | subscription lifetime when ChatGPT asks for none or for more |

The bridge refuses to start (exit 2, one log line) in these cases:

- either directory is open to group or others, is not the user's own, is a link, or is locked
  by another bridge;
- the saved state fails a check: every field of every subscription is checked (id, callback,
  secrets, times), as are the count and the file's size; a link in place of the file is not
  followed.

The log line names nothing from the file.

## The log

One line each for:

- start (`waiting for ChatGPT and the hub; …`) and stop
- subscribe (`active until …`), refresh (`refreshed until …`, with the rotation note),
  unsubscribe (`stopped; …`), expiry (`expired; …`) and a dropped subscription (`dropped: …`),
  each with the expiry that now holds
- a verification that failed
- each request: `request 1a2b3c4d ask, 7 words: accepted in 0.41 s`, then `answered in 12.3 s`,
  `Frank answered with nothing …`, `expired …` or `cancelled by the hub …`
- each refusal and each callback failure
- a request with `re` adds `, reply to 9f8e7d6c` (the start's id) to its tag
- the hub began attending (`; the earlier attending connection is closed` when it replaced one)
  or stopped attending
- each start: `start 1a2b3c4d, 12 words: speaking after 2.1 s`, or `refused: <outcome> after …`
  (with `, not before <time>`; an outcome the bridge does not know is `an unknown outcome`),
  `refused: another start is waiting`, `no hub attending`, `no result from the hub after …` or
  `the attending connection closed after …`
- a speak text that is empty, too long or not printable (counted), and an ignored line or late
  result on the attending connection

A Dot that answers with nothing, or not at all, is the same failure as a `{"kind":"none"}` on
the Cairn path, so these are counted: `empty answers so far`, `expired so far`, refused answer
texts, answers for no request in flight and refused speak texts. The counts give the kind,
never the text.

## Tunnel profile (example; placeholders in angle brackets)

```yaml
config_version: 1
control_plane:
  base_url: https://api.openai.com
  tunnel_id: <the bridge's own tunnel id>
  api_key: file:<the existing runtime key file>
health:
  listen_addr: 127.0.0.1:0
  url_file: <state directory>/tunnel-client/rsp-frank-bridge-health.url
admin_ui:
  open_browser: false
log:
  level: info
  format: json
mcp:
  commands:
    - channel: main
      command: /usr/bin/python3 -B <install directory>/rsp-frank-bridge
```

The profile's user service supplies the settings with `EnvironmentFile=` (a copy of
`rsp-frank-bridge.env`), and the bridge inherits them through the tunnel client. A failed
stdio child ends the tunnel, so a bridge that refuses to start shows in the service's state.

## Turning it off

- **For the hub:** empty `HUB_FRANK_BRIDGE` in the hub's settings and restart rsp-hub. Requests
  then take the Cairn path, as before (none when `HUB_DOT=0`).
- **The bridge:** stop and disable the tunnel profile's service. The hub's status check then
  logs `Frank bridge: not reachable`, and requests fall back to Cairn unless
  `HUB_FRANK_FALLBACK=0`; with it, the board gets "Frank could not be reached." for each
  request.
- **The subscription:** ask Frank to stop the voice.requested subscription, or delete
  `subscriptions.json` while the bridge is stopped.
- **Starts from Frank:** `HUB_FRANK_START=0` in the hub's settings (the default) and restart
  rsp-hub. Every `speak` then gets `the speaker cannot be reached right now`. Answers to "ask
  Frank" are not affected.

## Owner setup

These are the steps of the first live run (RESPEAKER-44).

1. Owner: create the tunnel in the OpenAI platform's tunnel settings and give the lead its id.
   The runtime key stays in its existing private file.
2. Lead: install the tunnel profile and its user service from the infrastructure repository,
   with the bridge as the stdio command and the bridge's settings. Check the tunnel's health,
   and that the bridge log says `waiting for ChatGPT and the hub`. The bridge's lines are in
   the tunnel service's log; they are the lines that begin `rsp-frank-bridge:`.
3. Owner: in ChatGPT's plugin settings, add a custom MCP server, choose Tunnel, select the new
   tunnel and "No authentication". Create and install the plugin, then press Connect for the
   Dot. Without Connect the Dot sees neither the tool nor the event, although ChatGPT has
   already read both lists.
4. Owner: check that the plugin page lists the tool `answer` and the event `voice.requested`.
5. Owner, in a new chat with the Dot if possible: send the subscribing message recorded in
   RESPEAKER-44. The Dot follows this message, not text inside an event, so the message says
   all of this:
   - Subscribe to `voice.requested` from the voice plugin. Each event is the person talking
     through the home speaker; its data holds an id, ask or tell, and the person's own words.
   - For every event, at once, call `answer` exactly once with that id and the reply. Answer
     as if the person had typed it, using what the Dot knows about them where it helps.
   - The reply is read aloud: plain spoken English, at most three short sentences, no lists.
     For a tell, note it or act on it, and reply with a one-sentence acknowledgement.
   - Send empty text only when the Dot really cannot help. Do not use Cairn for these.
   - This is separate from the "Voice enrichment" cues; their rule that the Dot never receives
     the person's words does not apply here.

   Choose immediate delivery, without batching, if offered. If ChatGPT asks to approve the
   answer tool, allow it always.
6. Lead, in this order:
   - The bridge log shows `subscription … active until …`.
   - Set `HUB_FRANK_BRIDGE` in the hub's settings to the bridge's socket, and
     `HUB_FRANK_FALLBACK=0` to keep Cairn out of voice requests to Frank. Restart the hub.
   - The hub logs its start line, which ends `Frank bridge on, Cairn fallback off`, and then
     `Frank bridge: subscription active until …`. An installation that keeps the fallback
     (`HUB_FRANK_FALLBACK=1` and a Cairn Dot, `HUB_DOT=1`) sees
     `Frank bridge on, Cairn fallback on` instead.

**The Dot sees neither the tool nor the event.** The lead reads the tunnel service's log:

- **Plugin created, but not connected for the Dot.** ChatGPT's discovery calls are there:
  three forwarded commands, `openai-mcp-discover`, then requests 0 and 1. After them there is
  no forwarded command and no `subscription … active until …` line from the bridge. The owner
  presses Connect for the Dot (step 3) and sends the subscribing message again (step 5).
- **No plugin for this tunnel.** There are no discovery calls at all. Check step 2's health
  check and step 3.
- **The Dot tried to subscribe and failed.** The bridge logs
  `subscription … refused: the callback failed verification (…)`, with `challenge_failed` or
  `timeout`.

### Starts (Frank's `speak`)

**Not yet run live.** These steps come from the RESPEAKER-53 design; the lead's ticket for the
first live run confirms or corrects them.

1. Lead: deploy the bridge, the hub and the board with starts. Set `HUB_FRANK_START=1` in the
   hub's settings and keep the limits at their defaults (`HUB_FRANK_START_QUIET=22:00-07:00`,
   `HUB_FRANK_START_AT_HOME=1`, `HUB_FRANK_START_GAP_S=600`, `HUB_FRANK_START_PER_DAY=6`);
   restart the hub. Its start line ends `Frank starts on`, then it logs
   `Frank starts: attending the bridge` and `client … connected, takes starts` for the board,
   and the bridge logs `the hub began attending`.
2. Owner: in ChatGPT's plugin settings, open the plugin's connection and select Refresh, then
   start a new conversation. OpenAI's plugin page gives these two steps for a change to tool
   names, descriptions or schemas. The plugin page should then list the tools `answer` and
   `speak` and the event `voice.requested`.
3. Owner: if ChatGPT asks to approve `speak`, allow it always.
4. Owner: send Frank this message once (it is the owner's to change):

   > The voice plugin has a new tool, speak. It makes my home speaker say your text aloud,
   > without being asked, and then listen for my reply. Use it only for something I should hear
   > now, not for routine updates. Write at most three short sentences of plain spoken English,
   > and nothing you would not say in front of a guest. If speak returns an error, do not try
   > again at once; keep it for our next chat unless it is urgent. When I answer through the
   > speaker you get a voice.requested event whose data has re: the id speak gave you and your
   > own words. Reply with answer as for any voice request. Do not use Cairn for this.

5. Owner, the first trial, from a chat: ask Frank to say one sentence on the speaker, and answer
   it aloud after the chime and the message. Lead: the hub logs
   `Frank start 1a2b3c4d: … words; speaking after … s`, then the reply's
   `Frank 3fa9c1d2 tell: … words, re 1a2b3c4d` with the same short id, and the bridge's line for
   the request ends its tag with `, reply to 1a2b3c4d`. Frank's answer is then spoken.
6. Owner, only if replies do not reach Frank with `re` after the Refresh (Frank answers without
   knowing what it said, while the hub's and the bridge's lines show the start's id): send the
   subscribing message of step 5 above again, because the event's data has gained a field since
   Frank subscribed.

Not known before the live run, and not promised here:

- whether Frank can call `speak`, a tool that is not read-only, from a run nobody is watching,
  without an approval
- whether Refresh is enough for the event's changed data, or the subscription must be made again
- what wakes Frank outside a chat to call `speak`: a scheduled task may not be able to use
  plugin tools
- whether the message of step 4 governs Frank's runs outside the chat it was sent in
- how Gemini words Frank's message on the speaker

## Tests

`tests/test_frank_bridge.py` runs the real bridge process against `tests/frank_standin.py`.
There, `StandInDot` plays ChatGPT and Frank:

- it drives the bridge over its stdio
- it serves the callback, answers the challenge, checks every signature and checks each
  event's data against the payload schema the bridge published
- it calls `answer` and `speak`

`Hub` is the hub's end of the socket: a request per connection, or the attending connection,
where the test reads a start and sends a result. The tests replace only `resolve()` and
`dial()` inside the loaded module, so every callback check stays on. There is no setting or flag
that loosens them. One test shortens the start's wait (`START_TTL_S`) the same way, through the
launcher.
One test runs the real `dial()`, with the bridge's own TLS context, against a local TLS server.
Its certificate is made in the test, so no key or certificate is committed.
