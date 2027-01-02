# bc250-gateway

An OpenAI-compatible HTTP gateway that **powers a machine on when a request
arrives, and off again when it goes idle.**

Some inference boxes (ex-mining APUs, gaming rigs, a spare desktop with one GPU)
are cheap to run and expensive to *leave running*: 70 W of idle draw is the whole
bill. Those machines usually cannot be woken with Wake-on-LAN either — no standby
rail, dead until the 12 V arrives. The only power button is a switched socket.

This gateway sits on an always-on host, in front of the model server:

```
client ──▶ bc250-gateway ──▶ llama-server / vLLM / Ollama (OpenAI-compatible)
               │
               ├─ asleep: run the wake command (socket on) → poll /health
               ├─ stream=true: SSE comments while the machine boots
               ├─ /v1/models: answered from a disk cache, never wakes anything
               └─ idle N minutes: graceful shutdown → wait → cut the power
```

## Why not just `llama-swap` or `drove`?

Those manage **processes**. They load and unload models on one host to keep VRAM
free, and the machine stays at full idle draw — which is exactly the cost this is
meant to remove. Here the unit of control is the **power supply**.

Turnkey alternatives did not fit: `ac101m/sleepy-llm` is the closest (MIT, needs a
JVM, and its shutdown is fire-and-forget — no "wait until the OS is really down,
then cut the plug"). This one is a handful of small modules instead: `gateway.py` (power state
machine, proxy, admin routes), `config.py` (TOML), `scheduler.py` (admission
queue), `batch_api.py` (OpenAI batch endpoints) and `metrics.py` (Prometheus).

## Features

- **Wake on request**, single-flight: N concurrent requests trigger one wake, not N.
- **Off-peak + opportunistic + batch scheduling.** Low-priority work is held
  back outside `[queue] low_allowed_hours` so a background indexer cannot
  decide on its own to wake the machine at 3 a.m.; an already-awake machine
  still accepts it immediately (`low_allow_when_awake`), and optional batch
  windows concentrate the rest into a few predictable slots. Deferred requests
  get a `503` with `Retry-After` — never a silent dead end.
- **SSE keep-alive during boot.** A cold start is ~50 s of firmware and userspace.
  `stream: true` clients receive `: bc250-waking 12s` comments so no read timeout
  fires; the real stream follows untouched.
- **`/v1/models` from a disk cache**, so a dashboard polling the model list never
  costs 70 W.
- **Auto slot-cache (opt-in, `[slot_cache]`)**: a stable `sha256[:12]` fingerprint
  of a chat request's system messages + tool definitions drives
  `/slots/<id>?action=save` after a successful large turn and
  `?action=restore` after a llama-swap reload, before the next completion is
  relayed. Bounded, LRU-capped and fail-open: a slot-cache error never fails or
  parks a request. Disabled unless `enabled = true` and `slot_save_path` is set.
- **Cascade routing (opt-in, experimental, `[cascade]`)**: a virtual alias
  (`bc250-auto-fast`) first tries the already-loaded fast pack (Nemotron-E4B,
  hot TTFT ~0.1 s) with `logprobs`, validates the reply deterministically (JSON
  / JSON schema, tool-call structure, refusal / uncertainty, `avg_logprob`,
  truncation) and silently escalates the original request to Qwen3.6-35B-A3B
  when a check fails. Outside the conditions (pack not hot, long prompt,
  complex code, streaming, feature disabled) the alias is rewritten to the
  heavy model before admission (or refused as unknown when disabled).
  Fail-open everywhere. Disabled by default. See
  [`docs/cascade-routing.md`](docs/cascade-routing.md).
- **Post-wake warmup (opt-in, `[warmup]`)**: right after the card transitions
  `waking -> ready` with no targeted request, one background completion
  (`max_tokens: 1`) asks llama-swap to load the daily-driver model while the
  node is otherwise idle, hiding the 10-25 s GGUF load on the M.2 link behind
  the boot. Never takes a queue slot, never delays a caller, abandoned as soon
  as another request arrives, never retried. Disabled by default.
- **Three-stage sleep**: graceful shutdown command → wait until the host stops
  answering `/health` → wait `plug_off_grace` seconds (90 by default) → *then*
  the power-off command. Cutting the 12 V on a live OS is a cold yank on its
  SSD, and `/health` dies long before the kernel has flushed and unmounted its
  filesystems. If the node answers again during the grace window (a reboot, a
  shutdown that failed), the plug is left alone.
- **A broken transport does not mean a sleeping machine.** A client dropping a
  long stream and a dead board raise the same `httpx.RequestError`; the state
  only flips to `asleep` once `/health` actually fails, and a periodic
  reconciliation moves a wrongly-`asleep` state back to `ready` when the board
  answers again. Getting this wrong once meant the idle timer never restarted
  and the board stayed powered all night.
- **No power cycle on the first failed wake** (`cycle_after_failures`, default 2).
  A dead machine and a machine that moved to another address look identical from
  here; only the second consecutive failure is allowed to cut and restore power.
  The first one returns a `503` with a hint.
- **Occupancy guard**: a command that may veto the shutdown (someone logged in at
  the desktop, a game running, a keep-awake flag).
- **The idle clock starts at the *end* of a request**, and is refreshed on every
  streamed chunk. A generation that runs longer than `idle_timeout` is not idle
  traffic: `active_requests` blocks the shutdown while one is in flight, so a
  40-minute completion is never cut in the middle.
- **No idle keep-alive to the upstream**: a pooled socket would look like traffic
  to anything counting established connections.
- Fail-safe direction is deliberate: **if this process dies, the machine stays
  on.** You lose money, not data.

## Quick start

```bash
python3 -m venv /opt/bc250-gateway/venv
/opt/bc250-gateway/venv/bin/pip install -r requirements.txt

cp config.example.toml /etc/bc250-gateway/config.toml   # then edit
BC250_GATEWAY_CONFIG=/etc/bc250-gateway/config.toml \
  /opt/bc250-gateway/venv/bin/python gateway.py
```

Point an OpenAI client at `http://localhost:8100/v1`. Any API key works unless you
set `gateway.api_key`.

With Docker:

```bash
docker build -t bc250-gateway:0.1.15 .
docker run --rm -p 8100:8100 -v /etc/bc250-gateway:/etc/bc250-gateway:ro \
  -v bc250-state:/var/lib/bc250-gateway bc250-gateway:0.1.15
```

## Configuration

Everything lives in one TOML file (`BC250_GATEWAY_CONFIG`). The three commands are
**argv arrays, run without a shell** — write your own scripts and point at them:

| Key | Meaning |
|---|---|
| `[backend] base_url` | the model server to protect, e.g. `http://10.0.0.10:8080` |
| `[backend] wake_timeout` | how long to poll `/health` after power-on (49-60 s is normal) |
| `[wake] command` | argv that powers the machine **on** (smart plug, IPMI, relay…) |
| `[shutdown] poweroff_command` | argv that shuts the OS down cleanly (e.g. `ssh user@host sudo systemctl poweroff`) |
| `[shutdown] plug_off_command` | argv that cuts the power, **after** the OS is down |
| `[shutdown] pre_sleep_command` | argv that returns non-zero if the machine is **in use** |
| `[shutdown] idle_timeout` | seconds without a real request before sleeping (default 1800) |
| `[wake] cycle_after_failures` | consecutive failed wakes before cutting power (default 2) |
| `[gateway] api_key` | if set, every path requires `Authorization: Bearer <key>` |
| `[[gateway.clients]]` | per-client keys with `name` and `priority` (`"high"` \| `"low"`) |
| `[queue] backend_slots` | admission queue concurrency limit (`0` disables queueing entirely, and neutralises `low_slots` and `park_timeout`) |
| `[queue] low_slots` | how many of those slots low-priority work may hold at once (default `1`, minimum `1`) |
| `[queue] park_timeout` | seconds a low request may wait for a slot before a `429` with `Retry-After: 5` (default `120`). `0` means wait forever — but it is floored to `1` as soon as `backend_slots > 0` and a low client or a `low_models` entry is declared, because such a request would otherwise pin the node awake |
| `[queue] low_can_wake` | whether low-priority work may wake a sleeping node (default `true`; `false` = only ride an awake one, since a wake costs the idle draw) |
| `[queue] low_models` | model IDs treated as `"low"` priority unless `X-BC250-Priority: high` is sent |
| `[queue] model_affinity` | serve the model already in VRAM first, *inside one priority class*, instead of paying a 20-60 s reload (default `true`; only acts when the request names its model) |
| `[queue] affinity_max_skips` | how many grants may pass over the oldest waiting request of a class before it goes next whatever the swap costs (default `3`, minimum `1`: anti-starvation) |
| `[queue] model_slots` | **opt-in** concurrency per model, as a table: `model_slots = { "qwen3-32b" = 2 }` lets that one model hold two slots at once (every other model keeps one). Declare a model only where the backend really serves it with `--parallel N`; empty (default) leaves admission global, and nothing is ever run in parallel on a guess. While a model holds slots, no other model is admitted: its slots have to drain first |
| `[queue] co_resident_groups` | **opt-in** groups of models that live in VRAM together (e.g. `[["Nemotron", "bge-m3"], ["stt-fr", "tts-fr"]]`). Members never block each other or count as a swap (`affine_grants`, no `affinity_max_skips` spent), each keeps its own `model_cap`; any model outside the group waits until the whole group in flight has drained. Empty (default) keeps the previous one-model-at-a-time behaviour |
| `[queue] low_allowed_hours` | windows (`["22:00-06:00"]`, `"HH:MM-HH:MM"`, midnight wrap allowed) when `low` work may run; empty = always (default) |
| `[queue] low_allow_when_awake` | accept `low` work immediately whenever the node is already `ready` (default `true`) |
| `[queue] low_ha_url` / `low_ha_entity` | read the off-peak decision from a Home Assistant boolean entity (`low_ha_token_env`, default `HA_TOKEN`; cached `low_ha_cache_s`, and a failed lookup is cached for the same delay before falling back to `low_allowed_hours`) |
| `[queue] low_batch_delay_s` / `low_batch_window_s` / `low_batch_interval_s` | open low-priority slots `delay_s` into off-peak for `window_s`, repeating every `interval_s` (`interval_s = 0` = once per period). A `window_s` longer than `interval_s` is clamped to it, since the window would never close |
| `[audit] enabled / path / max_bytes / max_lines / backups` | persistent JSONL audit journal of maintenance/wake/plug events (#456, default on). Empty `path` = `maintenance-audit.jsonl` next to `models_cache`; `BC250_GATEWAY_AUDIT_LOG` wins over it. Rotation by bytes (default 1 MB) and lines (10000), 2 archives kept; read with `GET /admin/events` |
| `[batch] enabled` / `state_dir` | OpenAI-compatible `POST /v1/files` + `/v1/batches` (default `false`); `state_dir` holds the uploaded files and jobs |
| `[batch] adapter_wait_s` / `adapter_max_group` | how long the batch adapter waits to coalesce requests and how many it groups per call |
| `[batch] adapter_timeout_s` | how long the adapter waits for the batch it queued before cancelling it and answering a `502` with a diagnostic (default `1800`) |
| `[batch] adapter_result_timeout_s` | overall bound on the client request waiting for that result (default `86400`, one night: a batch may wait for the whole off-peak window) |
| `[slot_cache] enabled` / `slot_save_path` | **opt-in** auto save/restore of the system+tools prefix KV across llama-swap swaps (default `false`). `slot_save_path` must be the `--slot-save-path` llama-server got and must be non-empty; absent/empty disables the feature. See *Auto slot-cache* below |
| `[slot_cache] min_prompt_tokens` / `idle_delay_s` | threshold on `usage.prompt_tokens` (or the chars/4 estimate when no usage is sent) before a save is considered (default `2000`), and idle debounce before the background save (default `15`) |
| `[slot_cache] restore_timeout_s` / `save_timeout_s` / `load_timeout_s` | hard bounds for `POST restore` (default `8`), the background `POST save` (default `60`) and the warmup `GET` that triggers llama-swap's model load (default `180`; `0` skips the warmup). `flush_timeout_s` bounds a save flushed right before a model swap (default `10`) |
| `[slot_cache] max_files` / `max_bytes` | disk quota for `gw-*.bin` files (default `4` / `1500000000`): LRU eviction, never the just-saved file unless it alone exceeds the byte cap |
| `[slot_cache] state_file` / `slot` / `url_template` / `evict_command` / `cold_after_idle_s` / `estimated_bytes_per_token` | remote index file (default next to `models_cache`), target slot (`0`), slot endpoint template (`{backend_url}/upstream/{model}/slots/{slot}`), optional argv run to physically delete an evicted file in remote mode, idle age treated as unloaded (default `55`, align with llama-swap `unloadTimeout`), size estimate when `n_written` is missing |
| `[warmup] enabled` / `model` | **opt-in** post-wake warmup of a model (default `false`): one background `max_tokens: 1` completion right after `waking -> ready` when no user request targets another model. `model` empty falls back to `cascade.fast_model` (the resident daily-driver pack, Nemotron-E4B by default). Never blocks a wake or a request, never uses a queue slot. See *Post-wake warmup* below |
| `[warmup] timeout_s` | hard bound on the background warmup `POST /v1/chat/completions` (default `180`, minimum `1`); a timeout records `error` and is not retried until the next wake |
| `[speech] start_command` / `stop_command` | optional commands to start speech-to-speech on `/v1/realtime` and stop it on idle or before large models (`stop_for_models`) |
| `[realtime_lfm3] base_url` / `model` | optional dedicated Realtime WebSocket on `/v1/realtime-lfm3`; `clients = [...]` also routes those client names on `/v1/realtime` to LFM3 without an URL change — leaves the Conduit bridge for everyone else |
| `[wake] post_wake_check_command` | non-blocking check after wake (populates `post_wake_warning` / `bc250_gateway_uma_warning`) |
| `[shutdown] low_idle_timeout` / `night_idle_timeout` | shorter idle timeouts when only low-priority traffic ran or during `night_hours` |
| `[reasoning_defaults] chat_template_disable` | model IDs where the gateway injects `chat_template_kwargs.enable_thinking = false` |
| `[reasoning_defaults] reasoning_effort_disable` | model IDs where it injects `reasoning_effort = "disabled"` |
| `[reasoning_defaults] reasoning_effort_defaults` | table `model = "level"` (e.g. `{ "Muse-Glimmer-1.5-30B" = "low" }`) injecting that `reasoning_effort` for models whose chat template ignores `"disabled"`; empty by default. A model listed in both this table and `reasoning_effort_disable` gets `"disabled"`: the disable list wins |

Reasoning models put their draft in `reasoning_content` and the final answer in
`content`. With a small `max_tokens`, the draft can consume the whole budget and
leave `content` empty. The two `[reasoning_defaults]` lists, plus the
`reasoning_effort_defaults` table, let the gateway set the sensible default per
model, so clients do not have to know each model's template. For a model whose
chat template ignores `"disabled"` and `enable_thinking = false` (e.g.
Muse-Glimmer-1.5-30B, whose template defaults to `xhigh` = 512 reasoning
tokens), `reasoning_effort_defaults` injects a usable level such as `"low"`.
When both settings list the same model, `reasoning_effort_disable` wins and
`"disabled"` is injected. A field explicitly sent by a client is never
overwritten: it can
always ask for reasoning back. Only `/v1/chat/completions` is rewritten; other
endpoints and their bodies pass through untouched.

### Off-peak, opportunistic and batch low-priority work

Being admitted by the queue is not the same as being allowed to start. A client
marked `priority = "low"` also has to pass the schedule:

1. `[queue] low_allowed_hours` — local-time windows such as `["22:00-06:00"]`.
   Start is inclusive, end is exclusive, and a window whose start is later than
   its end wraps around midnight. Empty means always allowed, so an existing
   configuration keeps its behaviour.
2. `[queue] low_ha_url` + `low_ha_entity` — optional: a Home Assistant boolean
   entity (state in `low_ha_allowed_states`, default `["on"]`) replaces the
   hours. The answer is cached for `low_ha_cache_s`; when HA cannot be reached
   the gateway falls back to `low_allowed_hours`. A failed lookup is cached for
   the same delay, so an HA outage costs one timeout per cache period instead of
   one per request.
3. `[queue] low_allow_when_awake` (default `true`) — a node that is already
   `ready` takes low work immediately: it is paying its idle draw anyway, and
   nothing in flight is interrupted.
4. `[queue] low_batch_*` — inside off-peak, only open a slot for
   `low_batch_window_s` every `low_batch_interval_s`, starting
   `low_batch_delay_s` after off-peak began. With `low_batch_interval_s = 0`
   there is a single window per off-peak period.
5. **Live speech always wins.** From the moment a Realtime session
   (`/v1/realtime` or `/v1/realtime-lfm3`) is accepted — cold start, speech
   server warmup and the call itself — low-priority work is refused with
   reason `speech` and parked low tickets stay queued. When the card is
   already awake, the gateway also asks llama-swap `POST /api/models/unload`
   (unless a high-priority request is running or waiting) so a background
   generation sitting in the chat pack ends at once (HTTP 503) instead of
   delaying the call's audio group by up to ~260 s. Low work resumes as soon
   as the last session ends.

A deferred request is answered at once, without waking anything and without
parking in the queue:

```json
{"error": {"message": "low-priority deferred (outside_off_peak)",
           "type": "off_peak_deferred", "retry_after_s": 41}}
```

with `Retry-After: 41` and `X-BC250-State`. `/metrics` exposes
`bc250_gateway_low_deferred_rejects_total` and `bc250_gateway_off_peak`.
`POST /admin/off-peak {"active": true | false | null}` overrides the decision
(`null` returns to the schedule) and `POST /admin/low-batch/open
{"duration_s": 1800}` opens a batch slot now, returning the seconds it stays
open. A Realtime speech session refuses low work the same way with
`"reason": "speech"` (fixed `Retry-After: 30`, not part of the off-peak
schedule); `/admin/status` shows `speech_holds` and
`pending_speech_sessions`, and `/metrics` exposes
`bc250_gateway_speech_holds` and `bc250_gateway_pending_speech_sessions`.

### Maintenance mode

`POST /admin/maintenance` (high-priority key required) pauses inference for a
bounded window:

```json
{"enabled": true, "reason": "firmware upgrade", "ttl_seconds": 7200}
```

`reason` is optional free text; `ttl_seconds` defaults to 7200 (2 h) and is
capped at 86400 (24 h). Send `{"enabled": false}` to release the mode early.
While it is active **every** `/v1/...` request is refused, high priority and low
alike: `503`, `Retry-After: <remaining seconds>` and an error body with
`"type": "maintenance_deferred"`. This covers chat completions, `/v1/models`,
the Files/Batches API and the Realtime WebSockets (closed with code `1013`,
RFC 6455 "Try Again Later", reason text
`deferred by maintenance mode (retry in Ns)`, before any upstream connection).
No wake, scheduler ticket
or llama-server call happens. The pre-existing keep-awake value is forced on
for the window and restored on release or TTL expiry; the flag itself lives in
memory only and is lost if the gateway restarts. `/admin/*`, `/health` and
`/metrics` stay reachable, so CI can read `/admin/status` and lift the flag.

The state appears under `maintenance` in `GET /admin/status`; `/metrics`
exposes `bc250_gateway_maintenance` and
`bc250_gateway_maintenance_deferred_rejects_total`. Refusals are also counted
in `bc250_gateway_low_deferred_rejects_total` for low-priority requests only.

Every maintenance window and power action is also appended to a persistent
JSONL audit journal (`maintenance-audit.jsonl`, `[audit]` config, default on):
`maintenance_on`/`maintenance_off`/`maintenance_expired` carry actor, reason
and TTL; `wake` carries result and model; `plug_on`/`plug_off` carry result
and a reason (`wake`, `wake_cycle` or `sleep`). Timestamps are UTC and the
actor is a masked display name — never an API key or `Authorization` value.
Rotation bounds the file by bytes (default 1 MB) and lines (10000), keeping
2 archives. `GET /admin/events?limit=100` returns the newest records first
under the same authentication as `/admin/status`. See
`docs/issue-456-maintenance-audit.md`.

`active_requests` in `GET /admin/status` counts admitted work that has not
finished yet: a non-streaming call until the upstream answers, a streamed SSE
response until its last chunk or the client closing, a batch line while it is
replayed, and a low-priority request parked in the admission queue. It does
**not** count requests refused by maintenance: that gate sits before the
counter is incremented.

A request admitted **before** the pause is never cancelled. Low-priority
Hindsight generations typically run 100–260 s, so `active_requests` can stay at
1 or 2 longer than a CI drain loop's 180 s timeout. That is expected, not a
leak: deferred requests add nothing to the counter, and it returns to 0 when
the in-flight generation actually ends. A drain timeout should be treated as
a warning threshold, not as proof that the gateway is stuck.

`bc250-plug` is a small example power command for Home Assistant (webhook or REST
token), kept free of credentials: read them from the environment.

**Do not run a second idle detector on the machine itself.** Two actors fighting
over sleep end with a plug cut under a running OS. This gateway is the single
owner because it sees the real traffic.

### Per-model slots (opt-in)

llama-swap keeps one model in VRAM, so admission is global by default: a slot is
a slot, and a model never gets two requests at once. Some models are started
upstream with `--parallel N`, meaning the server itself can run `N` requests of
*that* model concurrently; for those, and only those, the gateway can hand out
`N` slots:

```toml
[queue]
backend_slots = 2
# Only qwen3-32b runs with --parallel 2 on the card (bc250-ansible):
# declare it here, and nowhere else.
model_slots = { "qwen3-32b" = 2 }
```

What it does, and does not:

- **nothing is parallel by default.** An empty table (the default) leaves the
  queue exactly as it was: a global slot count, one request per model at a time.
- **a model with no entry keeps one slot**, even when `backend_slots` is larger,
  so a wide global limit can never start two requests of a model that was not
  started with `--parallel`.
- **the slots of the model currently running drain first.** No other model is
  admitted while one holds slots: that drain is the swap, and paying it only
  once is what `model_affinity` is for.
- **`affinity_max_skips` still bounds it.** After that many grants the gateway
  stops refilling the busy model on purpose, lets it drain and serves the oldest
  request of the queue, so a model with a steady stream of requests cannot hold
  the slots forever.

#### Co-resident model groups (opt-in)

Some llama-swap entries keep several models loaded at once (`swap: false`), so
switching between them costs 0 ms, not a reload. Declare them as groups:

```toml
[queue]
backend_slots = 3
low_slots = 2
model_slots = { "NVIDIA-Nemotron-3.5-Bolt-E4B-UD-Q4_K_XL" = 2 }
co_resident_groups = [
  ["NVIDIA-Nemotron-3.5-Bolt-E4B-UD-Q4_K_XL", "bge-m3-q8_0"],
  ["stt-fr", "tts-fr"],
]
```

- **Members of one group never block each other.** They can hold slots at the
  same time (each within its own `model_cap`, global `slot_limit`/`low_slots`
  still apply), and switching from one member to another counts as an affine
  grant, never as a swap, without spending `affinity_max_skips`. Affinity is
  shared at group level: a `bge-m3` request is as affine as another Nemotron
  request while either is loaded.
- **A model outside the group drains the whole group.** Before a heavy model
  is loaded, every in-flight member of the currently loaded group (including
  co-resident peers) must release its slot. The swap is then counted once.
- **Empty default = previous behaviour.** With no `co_resident_groups` entry
  the queue is unchanged. Declaring a group turns per-model admission on (an
  undeclared model keeps one slot, exactly as with `model_slots`).

### Batch replay concurrency

The OpenAI batch worker still groups input lines by model (`_replay_plan`), but
inside one model group it keeps up to `min(sched.model_cap(model),
[queue] low_slots)` requests in flight (1 for a model not declared in
`model_slots`, so the default stays strictly sequential). That bound is a
semaphore shared per model across **all concurrent batches** of the manager
(resumed batches, API and adapter), so two batches of the same model can never
exceed `model_cap`/`low_slots` together. High-priority traffic or a live speech
session parks new lines immediately while in-flight lines finish; rows are
written atomically one JSONL line at a time (completion order for concurrent
lines) with a final `fsync`, and the upstream HTTP client reuses keep-alive
connections (no forced `Connection: close`).

### Auto slot-cache (opt-in)

llama-server is started with `--slot-save-path /var/lib/bc250/slot-cache` but
never calls `/slots/<id>?action=save|restore` on its own: the cache stays empty
and every llama-swap swap pays the full prefill again (measured on the card:
Qwen3.6 TTFT 14.50 s -> 1.89 s and Muse 63.23 s -> 3.08 s cold restore, 0.29 /
0.87 s hot). The gateway fills that gap:

```toml
[slot_cache]
enabled = true
slot_save_path = "/var/lib/bc250/slot-cache"   # same value as --slot-save-path
min_prompt_tokens = 2000
idle_delay_s = 15.0
max_files = 4
max_bytes = 1500000000
```

- **Stable fingerprint.** `sha256[:12]` of `(model, system/developer messages,
  tools)`, canonical JSON, never the user/assistant/tool content. File name is
  `gw-<sanitised model>-<hash>.bin`; only plain `gw-*.bin` basenames are ever
  sent to the backend or deleted.
- **Save.** After a successful `2xx` `/v1/chat/completions` whose
  `usage.prompt_tokens` (or chars/4 estimate when absent, e.g. a stream without
  usage) reaches `min_prompt_tokens`, a candidate is kept for `idle_delay_s`.
  The background save runs on its own short-timeout HTTP client, never on the
  request path. A pending candidate is also flushed, bounded by
  `flush_timeout_s`, just before a request for another model triggers the swap.
  Already-cached prefixes are not rewritten.
- **Restore.** A model is cold when it is not the last served model, when the
  backend epoch changed (`(wakes, ready_since)` -> wake/restart), or after
  `cold_after_idle_s` without traffic (llama-swap's idle unload). A cold request
  whose file is in the cache first `GET`s the model's `slots` list (this is the
  llama-swap upstream route that triggers the load; streaming clients keep
  receiving `: bc250-loading Ns` comments meanwhile), then `POST`s
  `?action=restore` with a short timeout, all **before** the completion is
  relayed. No entry -> normal request. A restore failure drops the stale entry
  and the request proceeds normally.
- **Fail-open, always.** Every slot HTTP call has a hard timeout (load, restore,
  save, flush), exceptions are logged and swallowed, and even a bug inside the
  manager cannot fail or park a request (the proxy wraps every call). Only
  `/v1/chat/completions` participates; `/v1/completions`, embeddings and all
  other paths pass through untouched.
- **Quotas & eviction.** At most `max_files` files and `max_bytes` cumulated;
  least-recently-used (last save or last successful restore) go first. When
  `slot_save_path` is a local directory (gateway co-located with llama-server,
  or the volume mounted) the directory is authoritative and eviction unlinks the
  file. **Remote mode** (gateway pod in k3s, cache on the card): the gateway
  cannot see the card's disk, so it keeps a persistent index fed by the save
  replies (`n_written`, or `estimated_bytes_per_token` when missing). Eviction
  removes the entry; the physical file is deleted only if `evict_command` is
  configured (argv with `{path}` / `{filename}` / `{cache_dir}`), otherwise it
  is left to the card's `systemd-tmpfiles` TTL (7 days). Configure
  `evict_command` if the 1.5 GB cap must hold on the card's NVMe.
- **Observability.** `/admin/status` exposes `slot_cache`: mode, warm model,
  entries with sizes and LRU timestamps, pending models, counters (`saves`,
  `save_failures`, `restores`, `restore_misses`, `restore_failures`,
  `warmup_failures`, `evictions`, `skipped_small`, `skipped_cached`) and
  `last_save` / `last_restore`.

Full design, configuration reference, quotas and the real-card TTFT measurement
protocol/limits live in [`docs/slot-cache.md`](docs/slot-cache.md).

### Cascade routing (opt-in, experimental)

When the permanent Nemotron-E4B pack is already loaded, most small tasks
do not need a 20-60 s llama-swap to Qwen3.6. Enable it with:

```toml
[cascade]
enabled = true
alias = "bc250-auto-fast"
fast_model = "NVIDIA-Nemotron-3.5-Bolt-E4B-UD-Q4_K_XL"
heavy_model = "Qwen3.6-35B-A3B-UD-IQ2_XXS"
min_avg_logprob = -0.75
```

- **Conditions.** The alias is accepted on `POST /v1/chat/completions` only.
  If `stream: true`, the prompt estimate exceeds `max_prompt_tokens` (8000),
  the request looks like complex code (large code fence or `max_tokens` > 2048),
  or the fast pack is not hot (`sched.loaded_model` or a cached llama-swap
  `/running` probe when the scheduler is still unknown), the request is
  rewritten to `heavy_model` **before** admission, wake and slot-cache.
  Disabled, the alias is simply an unknown model (404), as before.
- **Attempt and validation.** When hot and eligible, the fast model is called
  with `logprobs: true` forced even if the client sent `false`/`null`; the reply
  is rejected (and the original request replayed against the heavy model) on
  invalid JSON against `response_format` (raw JSON required there; the softer
  prompt JSON hint tolerates one fence) / JSON schema (`enum`/`const` are
  JSON-type strict, `NaN`/`Infinity` rejected), a tool call required by
  `tool_choice` (`required` or a named function) that is missing
  (`missing_tool_call`) or names the wrong tool, any malformed tool call,
  refusal or uncertainty wording, `avg_logprob` below `min_avg_logprob` (when at
  least 3 tokens carry logprobs), truncation or empty content. Every choice of
  `choices` is validated, including `n > 1`. `[reasoning_defaults]` of the fast
  or heavy model are applied per level on the payload actually sent. Fast HTTP
  errors, timeouts and transport errors escalate too; any router/parser
  exception falls back to the plain heavy path (fail-open). If the heavy call
  fails, the usual 502 applies.
- **Streaming** is not cascaded: `stream: true` on the alias goes straight to
  the heavy model (`x-bc250-cascade: direct:stream`). The auto slot-cache is
  skipped for a cascade plan (the served model is unknown before validation).
- **Observability.** Response header `x-bc250-cascade` (`fast`,
  `escalated:<reason>`, `direct:<reason>`), `/admin/status` block `cascade` and
  Prometheus series `bc250_gateway_cascade_*`. Enabled, the alias is appended
  to `/v1/models` (`virtual: true`) without being persisted in the disk cache.
- **Measured on the card** (2026-12-27, 30 FR tasks): 30/30 accepted at level 1
  (100 %, rubric 30/30, `avg_logprob` min -0.46 at threshold -0.75); alias
  subset 12/12 served fast, rubric parity 12/12 vs Qwen3.6 direct, one 23.6 s
  heavy swap avoided for the burst. Full protocol, continuous-batching bench
  (`-np 2/4/6`) and limits: [`docs/cascade-routing.md`](docs/cascade-routing.md).

### Post-wake warmup (opt-in)

llama-swap starts empty and loads a model lazily on the first request. On the
BC-250's M.2 PCIe 2.0 x2 link (~1 GB/s) that first load costs 10-25 s on top of
the wake itself. Enabled, the gateway hides it behind the boot:

```toml
[warmup]
enabled = true
model = "NVIDIA-Nemotron-3.5-Bolt-E4B-UD-Q4_K_XL"   # empty = cascade.fast_model
timeout_s = 180.0
```

- **Trigger.** Right after `ensure_ready()` moves the state machine from
  `waking` to `ready`, a background task sends one minimal
  `POST {backend_url}/v1/chat/completions` (`max_tokens: 1`, `stream: false`)
  for the warmup model. Disabled by default: with `enabled = false` (or no
  model resolvable) nothing is ever sent.
- **Which model.** `[warmup] model` when set; otherwise `cascade.fast_model`,
  the resident daily-driver pack (Nemotron-E4B by default). This repository has
  no separate `default_model` setting; cascade's fast pack is the equivalent
  already configured.
- **Only on an untargeted wake.** A wake claimed by a request that names a
  model (chat request, `POST /admin/wake?model=`, streamed request) never starts
  the warmup: that caller loads its own model. A wake from `/v1/models` or
  `POST /admin/wake` without a model is eligible, unless another model is
  already active or queued, speech is running, or maintenance is on.
- **Never in the way.** The warmup holds its own HTTP call: it takes no
  admission ticket, does not increment `active_requests` and does not move the
  idle clock. A failure, non-200 or timeout (`timeout_s`) is recorded as
  `error` and never affects the wake verdict (the caller still gets `200`).
- **Preemption, no retry loop, no reverse swap.** As soon as a high-priority
  request or any request for another model enters the proxy (or a batch line is
  replayed, or a Realtime session starts while a warmup is in flight), the
  warmup task is cancelled and its HTTP request dropped. Enabling maintenance
  or leaving `ready` for a shutdown (idle timeout, `POST /admin/sleep`, monitor
  `ready -> asleep`) also cancels it before the upstream pool is recycled; the
  gateway waits for the cancelled task to really finish unwinding its HTTP call
  before dropping the pool (sleep, backend error and shutdown alike). It is
  attempted once per wake, never retried; the only upstream call is a completion
  against the warmup model (no unload, no slot-cache save/restore), and a
  successful warmup is noted to the scheduler as the loaded model.
- **Interactions.** The warmup bypasses the auto slot-cache entirely (it saves
  or restores nothing). Batch replay passes each line's model to
  `ensure_ready(model)` and declares the line in `active_models`: a batch that
  wakes the card for another model never starts the default warmup, and a line
  arriving during a warmup cancels it immediately. A wake from `/v1/realtime`
  or `/v1/realtime-lfm3` (or a wake while a speech session is active) is
  explicitly non-warmable (`ensure_ready(warmup=False)`): the snapshot records
  `skipped` / `speech_active` without creating a task, so loading a chat model
  never fights the speech server for VRAM. On the very first boot after a
  gateway restart, `main()` sets `ready` directly when `/health` already
  answers: that is not a `waking -> ready` transition, so no warmup is sent.
- **Observability.** `/admin/status` exposes `warmup`: `enabled`, `model`,
  `state` (`idle` | `in_progress` | `done` | `skipped` | `cancelled` |
  `error`), `timeout_s`, `last_reason`, `last_error`, `last_duration_s`,
  `last_finished_at`, `stats` (`starts`, `done`, `skipped`, `cancelled`,
  `errors`) and `elapsed_s` while in progress. `/metrics` exposes
  `bc250_gateway_warmup_enabled`, `bc250_gateway_warmup_state{state=...}`,
  `bc250_gateway_warmup_starts_total`, `bc250_gateway_warmup_runs_total{outcome=...}`
  and `bc250_gateway_warmup_last_duration_seconds`.

## Endpoints

| Path | Purpose |
|---|---|
| `POST /v1/chat/completions`, `/v1/completions`, … | proxied, streaming preserved |
| `GET /v1/models` | served live when awake, from cache when asleep |
| `GET /health` | gateway liveness (not the backend's) |
| `GET /metrics` | Prometheus metrics (`state`, wakes, rejects, wake duration, queue, off-peak, `bc250_gateway_active_speech_sessions`, `bc250_gateway_speech_running`, UMA check) |
| `GET /admin/status` | state, wakes, sleeps, `wake_failures`, idle time, effective timeout, queue, off-peak decision, `slot_cache`, `cascade` and `warmup` snapshots |
| `GET /admin/events?limit=100` | newest-first audit records (`maintenance_on/off/expired`, `wake`, `plug_on`, `plug_off`) from the persistent JSONL journal; same auth gate as `/admin/status`, `limit` clamped to 1..1000 (see Audit journal) |
| `POST /admin/wake` / `POST /admin/sleep` | manual control. `POST /admin/wake?model=<id>` also prewarms the model, in the background by default; add `wait=1` (or `{"wait": true}` in the body) to wait for it. The `prewarm` field then reads `started`, `done`, `failed`, `skipped` (already loaded) or `unknown_model` |
| `POST /admin/keep-awake` `{"enabled": true}` | block the idle shutdown |
| `POST /admin/maintenance` | pause all inference for a bounded window; `{"enabled": false}` releases it early (see Maintenance mode) |
| `POST /admin/off-peak` `{"active": true \| false \| null}` | force low-priority work on/off, or `null` to return to the schedule |
| `POST /admin/low-batch/open` `{"duration_s": 1800}` | open a batch slot now, for `duration_s` seconds (default 1800) |
| `POST /v1/files`, `GET /v1/files/{id}`, `GET /v1/files/{id}/content` | upload, inspect and download a batch input file (`[batch] enabled` only) |
| `POST /v1/batches`, `GET /v1/batches`, `GET /v1/batches/{id}`, `POST /v1/batches/{id}/cancel` | OpenAI batch jobs; they go through the same queue, priority and off-peak rules as any other request |

Every gateway authentication refusal (an HTTP 401 on any route, or a Realtime
WebSocket closed with code 1008) logs one `auth_rejected method=... path=...
status=...` WARNING and increments `bc250_gateway_auth_rejects_total`; the
presented key is never logged.

Request headers supported on `/v1/*`:

- `X-BC250-No-Wake: 1` — return `503` immediately if the node is not `ready` (for cloud fallback).
- `X-BC250-Priority: low|high` — downgrade to `low`, or override `[queue] low_models` for an interactive client.
- Responses include `X-BC250-State` (`ready` | `woken`) and `X-BC250-Wake-Ms`.

## Deploying on Kubernetes

`deploy/kubernetes.yaml` is a starting point: a Deployment with one replica
(**never two** — each replica would decide on its own to sleep the machine), a
PVC for the model cache, and a ConfigMap. Create the credentials (SSH key, plug
token) as a Secret, or via External Secrets.

A private image needs a `docker-registry` pull secret in the namespace.

## Limits worth knowing before you deploy

- **Wake latency is the feature's price.** Measured on a 24 CU APU with a 12 GB
  model: 54-59 s to `/health`, 75-81 s to the first token (model load + prefill).
  Use `stream: true`, or set the client's read timeout above that.
- **Wake depends on whatever controls the socket.** A cloud integration means no
  internet, no wake. Prefer local control when you have the choice.
- **Auto slot-cache is best-effort by design.** It never blocks or fails a
  request, which also means a timeout or a full disk silently loses a cache
  entry (fail-open). In remote mode (cache directory not visible from the
  gateway) physical deletion of an evicted file needs `evict_command`; otherwise
  the index is capped but the card's files wait for its `systemd-tmpfiles` TTL.
  Restoring is only valid for the same model/quantisation/KV flags: changing
  those keeps the same model id, so invalidate `/var/lib/bc250/slot-cache` when
  the card's llama-server flags change.
- **Cascade routing is experimental and measured on a small corpus.**
  The deterministic escalation rules and fail-open path are unit/integration
  tested (37 tests), but the real-card 30-task run accepted every response at
  level 1: no real escalation cost was timed end to end, and the heavy-swap
  saving per accepted request is extrapolated from the measured one-burst swap.
  Quality parity was checked with deterministic rubrics on 12 tasks, not human
  grading. Continuous batching (`-np 2/4/6`) only brought ~+8 % aggregate
  throughput on the compute-bound E4B while hitting the edge temperature
  threshold (up to 91 °C vs 88 °C target): see `docs/cascade-routing.md` for
  measured vs estimated and for the thermal limits.
- **Post-wake warmup is best-effort and opt-in.** It fires once per untargeted
  `waking -> ready` wake and is abandoned on the first high-priority request or
  request for another model, but cancelling the gateway's HTTP call does not
  unload a model llama-swap has already begun loading: that user request then
  pays the normal swap. A warmup timeout/error is recorded in `/admin/status`
  and never fails the wake; nothing is retried until the next wake.
- **Anything that must always be available cannot live here** — including
  embeddings called on every turn: a sleeping box yields an empty answer, not an
  error.
- The gateway holds no credential of its own beyond what you put in the Secret.
  Prefer narrow capabilities (a webhook that toggles one socket) over broad ones
  (an API token that controls the whole home automation).

## License

MIT — see `LICENSE`.
