# Auto slot-cache manager (ticket #358)

`slot_cache.py` makes the gateway drive llama-server's slot save/restore
endpoints across llama-swap swaps. (Review follow-up: strict `n_saved` /
`n_restored` replies, SSE usage parsed per JSON line, in-flight guard on the
idle heuristic, debounce resumed after an aborted warm turn.) llama-server is started with
`--slot-save-path /var/lib/bc250/slot-cache` (ticket #284), but it never calls
`/slots/<id>?action=save|restore` on its own: the directory stays empty and
every swap pays the full prefill again. Prior measurement on the card (Chantier
C, not re-run here) showed disk restore brings TTFT from 14.50 s to 1.89 s on
Qwen3.6 and from 63.23 s to 3.08 s on Muse (0.29 s / 0.87 s hot).

> **Real-card measurement status.** The end-to-end gateway measurement after a
> `pack -> Muse -> pack -> Muse` swap was **not performed in the pass that
> delivered this code** (no card access, no service restart, no maintenance
> window). The protocol and limits are below so it can be run in a dedicated
> window; nothing in this document should be read as a gateway TTFT measurement.

## Design

### 1. Stable prefix fingerprint

For every `POST /v1/chat/completions`, `extract_prefix(model, payload)` builds:

```text
material  = { model, system: [{role, content} for system|developer messages], tools }
hash      = sha256(canonical_json(material))[:12]
filename  = "gw-" + sanitize(model) + "-" + hash + ".bin"
```

- User, assistant and tool-result messages are **never** part of the hash.
- Canonical JSON (`sort_keys=True`, tight separators) makes key order irrelevant.
- `sanitize(model)` keeps `[A-Za-z0-9._-]`, collapses dot runs, trims to 64
  chars; only `gw-*.bin` basenames without separators or `..` pass
  `_valid_cache_filename()` (what reaches the backend or a deletion).
- A request with neither system/developer messages nor non-empty `tools` has no
  stable prefix and is left alone.
- Only `v1/chat/completions` participates. `/v1/completions`, embeddings,
  models, admin and other paths pass through untouched.

### 2. Request lifecycle

```text
proxy.prepare(model, path, payload)            # cheap, no I/O; None if not eligible
   |
   v  (admission ticket held, wake done, model loaded/being loaded)
slot_cache.ensure_ready(model, ctx, epoch)     # BEFORE the upstream request
   |- warm?  -> cancel pending debounce timer for this model, return
   |- cold?  -> flush pending saves of OTHER models (bounded by flush_timeout_s)
   |            file in cache?
   |              no  -> restore_misses += 1, return (normal request path)
   |              yes -> GET  .../upstream/<model>/slots/<slot>   (warmup: triggers
   |                       |      llama-swap model load; bounded by load_timeout_s)
   |                       -> POST ...?action=restore {"filename": ...}  (restore_timeout_s)
   |                       -> 200 + n_restored > 0: warm, touch LRU, last_restore
   |                          else: restore_failures += 1, drop entry on 4xx/422/0-restored,
   |                                keep on timeout/5xx; never raise
   v
upstream request / stream relay
   v
slot_cache.after_response(model, ctx, prompt_tokens, ok)   # 2xx non-stream or finished stream
   |- in_flight released
   |- not ok -> nothing (abort() on 4xx/5xx/transport error/closed stream)
   |- tokens = usage.prompt_tokens | timings.prompt_n | chars/4 estimate
   |- tokens < min_prompt_tokens -> skipped_small
   |- prefix already in cache -> skipped_cached (no rewrite)
   |- else pending[model] = candidate, debounce timer (idle_delay_s)
   v
_save_candidate(model, pending)                # background or flush
   POST ...?action=save {"filename": ...}  (save_timeout_s, own HTTP client)
   200 + n_saved > 0 -> index entry (size = n_written or estimate), quota, persist
   else -> save_failures += 1, candidate dropped, never raise
```

**Cold detection.** A model is cold when:

1. it is not the last model a successful turn / restore marked warm
   (`model_change` / `cold_start`);
2. the backend epoch `(gateway.wakes, gateway.ready_since)` changed since it was
   marked warm (`backend_epoch`: node woke from sleep or gateway restarted);
3. more than `cold_after_idle_s` (default 55 s) passed since it was marked warm
   (`idle_unload`: llama-swap's `unloadTimeout` unloaded an idle model). This
   heuristic is ignored while at least one request/stream for that model is
   already in flight, and any warm activity refreshes the timestamp, so a long
   (>55 s) stream never makes a concurrent same-model request look cold.

**Streaming.** `_stream_upstream` accepts an optional `slot` context (default
`None` so all existing callers/tests are unchanged). When present, the restore /
warmup runs while `: bc250-loading Ns` SSE comments keep the socket warm
(`_loading_ticks`), and a bounded `StreamUsageTap` watches the relayed bytes for
`"prompt_tokens": N` without modifying them (streams stay byte-for-byte what the
backend sent). A stream that ends naturally feeds `after_response()`; a non-2xx
status, a transport error or a client closing the generator early feeds
`abort()`. `slot` is threaded through `_admit_then_stream` ->
`_stream_when_ready` -> `_stream_upstream` / `_wake_then_stream`.

**Why a warmup GET before restore.** llama-swap v273 routes
`/upstream/<model>/<path>` through its normal local dispatch, which loads the
model if needed (verified from the binary's embedded source and a read-only
`GET /upstream/NVIDIA-Nemotron-3.5-Bolt-E4B-UD-Q4_K_XL/slots` -> 200 in a prior
inspection pass). A restore-only call would also trigger the load but with the
short restore timeout it would time out before a 20-60 s load finishes. The
warmup GET uses `load_timeout_s` (default 180 s, 0 disables it); once it
returns 200 the model is loaded and the restore gets its short timeout
(default 8 s).

**Model-swap save.** When a request for model B arrives while model A is still
warm and has an unsaved candidate, `ensure_ready` flushes A's save before
restoring/relaying B (bounded by `flush_timeout_s`, default 10 s), so the KV is
captured while llama-swap still has A loaded. Otherwise the background debounce
timer saves after `idle_delay_s` (default 15 s) of inactivity on the warm model;
new activity on the same model resets the timer, since the completion will
reschedule it. If that next warm turn aborts or fails without a `2xx`,
`abort()` / `after_response(ok=False)` reschedule the pending candidate's
debounce as soon as nothing is in flight for the model, so an older successful
turn is never left waiting for the next swap or shutdown.

## Configuration

All keys live in `[slot_cache]` (`config.example.toml` carries a commented
example). Everything is opt-in and disabled by default.

| Key | Default | Meaning |
|---|---|---|
| `enabled` | `false` | Master switch. Must be `true` **and** `slot_save_path` non-empty to do anything. |
| `slot_save_path` | `""` when the key is absent from TOML | Same path llama-server got in `--slot-save-path`. Absent or empty disables the feature (warning logged if `enabled = true` without it). Alias accepted: `cache_dir`. If the path is an existing directory in the gateway process, local mode is used. |
| `state_file` | `slot-cache-index.json` next to `models_cache` | Persistent index (entries, sizes, LRU timestamps). |
| `min_prompt_tokens` | `2000` | Minimum `usage.prompt_tokens` (or estimate) to consider a save. |
| `idle_delay_s` | `15.0` | Debounce before the background save. |
| `flush_timeout_s` | `10.0` | Bound on flushing a pending save before a model swap. |
| `restore_timeout_s` | `8.0` | Bound on `POST ?action=restore` (after warmup). |
| `save_timeout_s` | `60.0` | Bound on the background `POST ?action=save`. |
| `load_timeout_s` | `180.0` | Bound on the warmup `GET slots` that triggers llama-swap loading (`0` skips warmup and posts restore directly). |
| `cold_after_idle_s` | `55.0` | Idle age after which the warm model is treated as unloaded; align slightly below llama-swap `unloadTimeout` (60 s). `0` disables this signal. |
| `max_files` | `4` | Quota: max `gw-*.bin` entries kept (`0` = keep nothing). |
| `max_bytes` | `1500000000` | Quota: cumulative size (`0` = no byte cap). |
| `slot` | `0` | llama-server slot index. |
| `url_template` | `{backend_url}/upstream/{model}/slots/{slot}` | Endpoint template (`{backend_url}`, `{model}`, `{slot}`). Use a direct llama-server URL such as `http://127.0.0.1:18115/slots/{slot}` only for a single-model deployment. |
| `evict_command` | `[]` | Optional argv template run (no shell) to physically delete an evicted file in remote mode. Placeholders: `{path}`, `{filename}`, `{cache_dir}`. |
| `estimated_bytes_per_token` | `65536` | Size estimate when a save reply has no `n_written`. |

Config parsing was verified by `tests/test_slot_cache.py`: defaults disabled,
`enabled = true` without `slot_save_path` disabled, every key round-tripped.

## Quotas and eviction

- After each successful save the index is checked against `max_files` and
  `max_bytes`; least-recently-used entries (key: `last_used_at`, refreshed on
  save and on successful restore) are evicted first. The just-saved entry is
  kept unless it alone exceeds `max_bytes` (or `max_files = 0`), in which case
  it is evicted too.
- **Local mode** (`slot_save_path` exists as a directory in the gateway):
  the directory is authoritative on every lookup/eviction/snapshot; eviction
  unlinks the file; foreign `gw-*.bin` files present on disk are adopted into
  the index with their `stat()` size/mtime.
- **Remote mode** (the production topology: gateway pod in k3s, cache on the
  BC-250): the directory is not visible. The index is fed by the llama-server
  save reply (`n_written`, else `estimated_bytes_per_token * prompt_tokens`)
  and persisted atomically. Restore lookups rely on the index; a restore that
  the backend rejects (file missing/corrupt) drops the entry. **Eviction removes
  the index entry; physical deletion requires `evict_command`.** Without it the
  gateway logs that the file is left to the card's `systemd-tmpfiles` rule
  (`bc250_slot_cache_max_age: 7d`), so the on-disk size can exceed
  `max_bytes` until that timer cleans it. Configuring `evict_command` (for
  example an `ssh ... sudo -n rm -f -- {path}` argv using the gateway's
  existing card key) makes the cap physical; that is a deployment decision and
  was not added to production in this ticket.

## Fail-open guarantees

- Every manager entry point called from `proxy.py` is wrapped
  (`prepare`, `ensure_ready`, `after_response`, `abort`); `ensure_ready` and
  `flush_pending` also catch everything internally. A test replaces the manager
  with an object raising on every method and asserts the proxied request still
  answers 200 and `/admin/status` still works.
- HTTP calls use a dedicated `httpx.AsyncClient` (small pool, keep-alive 10 s)
  and per-call hard bounds (`asyncio.wait_for(timeout + 0.5 s)` on top of the
  httpx timeout), so a hung backend cannot hold a request or a background task.
- Timing budgets on the request path: warm request = no HTTP and no sleep; cold
  hit = warmup (model load, while streaming clients receive
  `: bc250-loading`) + restore (<= `restore_timeout_s` + 0.5 s); cold miss =
  optional flush of another model's pending save (<= `flush_timeout_s`).
- Only `2xx` responses schedule saves; non-2xx, transport errors and closed
  streams call `abort()`. A save candidate is never persisted as a file name
  outside `gw-*.bin`.
- A `200` save reply without a positive `n_saved`, or a `200` restore reply
  without a positive `n_restored`, is a **failure** (`save_failures` /
  `restore_failures`, never a phantom index entry, never marked warm; a failed
  restore drops the entry). `n_written` stays optional (size falls back to the
  per-token estimate).
- `StreamUsageTap` only trusts complete SSE `data:` lines whose JSON root
  carries a `usage` or `timings` object (`usage.prompt_tokens` first, then
  `timings.prompt_n`); generated content or tool arguments that spell
  `"prompt_tokens"` inside `choices[].delta` are ignored.

## Observability

`GET /admin/status` now includes `slot_cache`:

```json
{
  "enabled": true, "mode": "remote",
  "slot_save_path": "/var/lib/bc250/slot-cache",
  "min_prompt_tokens": 2000, "idle_delay_s": 15.0,
  "max_files": 4, "max_bytes": 1500000000,
  "warm_model": "Muse-Glimmer-1.5-30B-12.4G-DMix-IQ3_M",
  "restoring": [], "pending": [],
  "entries": [{"filename": "gw-...-abc123def456.bin", "size_bytes": 123456, "last_used_at": 0.0}],
  "total_bytes": 123456,
  "stats": {"saves": 1, "save_failures": 0, "restores": 1, "restore_misses": 0,
            "restore_failures": 0, "warmup_failures": 0, "evictions": 0,
            "skipped_small": 0, "skipped_cached": 0, "candidates": 1},
  "last_save": {"model": "...", "filename": "...", "prompt_tokens": 8000, "n_written": 123456},
  "last_restore": {"model": "...", "filename": "...", "n_restored": 8000, "reason": "model_change"}
}
```

## TTFT measurement protocol (real card, pack -> Muse -> pack -> Muse)

Goal: show that the second visit to each model restores the saved Hermes prefix
instead of paying ~63 s of prefill on Muse (and ~14.5 s on Qwen3.6).

**Not run in this pass.** When run, it is a dedicated window with no interactive
traffic and one GPU job at a time:

1. **Prerequisites.** Admin key read from Bitwarden Secrets Manager on the
   controller (never stored here). Card SSH reachable. `llama-swap` healthy
   (`/health` 200, `GET /v1/models` shows one loaded model), slot cache
   directory exists and is writable by `bc250-llm` (currently empty), GPU edge
   temperature < 88 C and Tctl < 86 C, `MemAvailable` sufficient for the next
   model. No `/admin/wake`, no power cycle: the card stays up.
2. **Deploy the code in the gateway** with `[slot_cache] enabled = true` and
   `slot_save_path = "/var/lib/bc250/slot-cache"` (config change + rollout is
   its own change; not part of this repo-only ticket).
3. **Baseline (slot cache disabled or empty cache).** With the gateway
   configured without `[slot_cache]`, send a Hermes-shaped request (~8 k prompt
   tokens: real system prompt + tool definitions, `stream: true`) to the
   `pack` model (Nemotron E4B), then to Muse, back to pack, back to Muse.
   Record client TTFT = time to first real content chunk (ignore
   `: bc250-loading` comments), plus `usage.prompt_tokens` and
   `timings.prompt_n` from the final chunk. For a clean cold baseline of Muse
   after load, use the first Muse call.
4. **With slot cache enabled.** Same four requests (or start from whatever is
   loaded and cycle pack -> Muse -> pack -> Muse):
   - first pack turn: no file yet -> no restore; after `idle_delay_s`
     `gw-Nemotron-...bin` appears in `/var/lib/bc250/slot-cache` (or at the
     latest when Muse arrives, via the flush-before-swap path);
   - first Muse turn: swap/load + save of Muse after the turn (or when pack
     comes back);
   - back to pack: `ensure_ready` warmup GET + restore before the completion;
     expect TTFT near the 1-3 s restore cost instead of full prefill;
   - back to Muse: same, target < 4 s vs ~63 s.
   On the card verify the files via
   `sudo ls -la /var/lib/bc250/slot-cache`, the save/restore lines in gateway
   logs (`slot cache saved` / `slot cache restored`), and
   `/admin/status` -> `slot_cache.stats`.
5. **Optional maintenance path** only if llama-swap itself must be restarted to
   pick up flags/config: open `POST /admin/maintenance` (admin key, TTL <=
   7200 s), wait for `active_requests = 0`, stop/start the user unit as
   `bc250-llm`:
   `uid=$(id -u bc250-llm); sudo -n -u bc250-llm XDG_RUNTIME_DIR=/run/user/$uid DBUS_SESSION_BUS_ADDRESS=unix:path=/run/user/$uid/bus systemctl --user stop|start llama-swap.service`.
   This code does **not** require restarting llama-swap (it only uses HTTP).
6. **Restore before leaving**: lift maintenance
   (`POST /admin/maintenance {"enabled": false}`), verify `/health` 200 and the
   preflight, temps back to normal, and remove any files created only for the
   test if the operator wants a clean cache.

Recorded per run: model, request shape/hash, `usage.prompt_tokens`,
`timings.prompt_n`, client TTFT, gateway `slot_cache` counters, card
temperatures. Report medians over at least 2 cycles if time allows.

## Limits and known gaps

- **No gateway end-to-end TTFT measurement yet** (see above). The only numbers
  in this repo are the prior direct-llama-server results quoted at the top.
- **Remote-mode physical eviction** needs `evict_command`; without it the
  disk cap is logical and the card's 7-day tmpfiles rule reclaims files.
- **Same model id, different KV configuration**: the fingerprint does not include
  llama-server flags/quantisation. After changing `--ctx-size`, KV cache types,
  LoRA or the model file behind a same id, old slot files are invalid: they
  should fail to restore (llama-server validates) and be dropped, but clearing
  `/var/lib/bc250/slot-cache` at deploy time is the safe move.
- **Parallel slots / concurrent requests**: only slot `0` is saved/restored.
  With `--parallel 2` a concurrent second request lands on slot 1 without the
  prefix file; single-flight `_restoring` per model prevents duplicate restore
  calls. Requests are not serialised around the save.
- **Warmup path depends on llama-swap v273** routing `GET /upstream/<model>/slots`
  through normal dispatch (loads the model). On an older llama-swap without
  `/upstream/`, point `url_template` at the model's direct llama-server port
  and set `load_timeout_s = 0` (restore then races the chat request's own load;
  not the intended production path).
- **Idle unload heuristic**: `cold_after_idle_s` defaults to 55 s to match
  `unloadTimeout: 60`; adjust if llama-swap's setting changes. A `pack` group
  with `ttl: 0` stays loaded, so a pack request after > 55 s idle does a
  harmless warmup GET + restore from its file even though the model is still
  in VRAM.
- **Prompt-token estimate** is chars/4; streams without a `usage` chunk use it
  for the 2000-token threshold and, if `n_written` is missing, for the size
  estimate in the index.
- **Tests** (`tests/test_slot_cache.py`) cover the manager and proxy wiring
  against a fake HTTP backend and `RecordingUpstream` / `TestClient`; they are
  hermetic (no GPU, no network, no card).
