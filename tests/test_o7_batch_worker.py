"""O7: batch replay throughput (grouping by model) and priority deferral.

The worker replays `/v1/batches` input lines grouped by model under the shared
per-model concurrency bound (one call at a time by default). These
tests pin the two properties the throughput work was about: lines are replayed
grouped by model (one backend reload per group, never per line) while each
`custom_id` keeps its own reply, and a background batch always yields to a high
priority request, to a live speech session, and re-probes the moment the backend
becomes `ready` instead of sleeping the whole `retry-after`.
"""
from __future__ import annotations

import asyncio
import json
import time

from fastapi import FastAPI
from fastapi.testclient import TestClient

from batch_api import BatchManager, install


class _Response:
    status_code = 200

    def __init__(self, payload: dict) -> None:
        self._payload = payload

    def json(self) -> dict:
        return self._payload


class _Client:
    """Upstream stub: records the decoded body of every call, in order."""

    def __init__(self) -> None:
        self.calls: list[dict] = []

    async def post(self, url: str, headers: dict, content: bytes, timeout: object) -> _Response:
        body = json.loads(content)
        self.calls.append({"url": url, "body": body})
        # La reponse porte le marqueur de la ligne : une ligne recablee sur la
        # mauvaise reponse se voit dans la ligne de sortie.
        return _Response({"id": f"chatcmpl-{body.get('tag', '')}", "model": body.get("model")})


class _Scheduler:
    def __init__(self, waiting_high: int = 0, running_high: int = 0) -> None:
        self.enabled = True
        self.waiting_high = waiting_high
        self.running_high = running_high

    def snapshot(self) -> dict[str, int]:
        return {
            "slot_limit": 1,
            "low_slots": 1,
            "waiting_high": self.waiting_high,
            "waiting_low": 0,
            "running_high": self.running_high,
            "running_low": 0,
        }


class _Gateway:
    """Gateway stub: only what the worker reads, plus recordable counters."""

    def __init__(
        self,
        *,
        admitted: bool = True,
        waiting_high: int = 0,
        running_high: int = 0,
        retry_s: int = 60,
    ) -> None:
        self._client = _Client()
        self.sched = _Scheduler(waiting_high, running_high)
        self.state = "asleep"
        self.ready_since = 0.0
        self.active_requests = 0
        self.active_speech_sessions = 0
        self.speech_running = False
        self.admitted = admitted
        self.retry_s = retry_s
        self.probes = 0
        self.low_notes = 0
        self.low_deferred_rejects = 0
        self.last_low_request = 0.0
        self.speech_stops: list[str] = []

    async def check_low_admission(self) -> tuple[bool, int, str]:
        self.probes += 1
        if self.admitted:
            return True, 0, "opportunistic"
        return False, self.retry_s, "outside_off_peak"

    async def ensure_ready(self, model: str | None = None) -> bool:
        return True

    def note_request(self, priority: str) -> None:
        if priority == "low":
            self.low_notes += 1

    async def note_backend_error(self, exc: Exception, where: str) -> None:
        raise AssertionError(f"unexpected backend error: {exc}")

    async def stop_speech_if_running(self, reason: str) -> bool:
        self.speech_stops.append(reason)
        self.speech_running = False
        return True


class _Cfg:
    backend_url = "http://backend:8080"
    batch_adapter_wait_s = 0.01
    batch_adapter_max_group = 8
    batch_adapter_result_timeout_s = 30.0

    def __init__(self, stop_models: tuple[str, ...] = ()) -> None:
        self.speech_stop_for_models = set(stop_models)


def _manager(tmp_path, gw: _Gateway, cfg: _Cfg | None = None) -> BatchManager:
    return BatchManager(
        tmp_path / "batch",
        gw,
        cfg or _Cfg(),
        lambda request: object(),
        lambda config, path, body: False,
    )


def _line(custom_id: str, model: str) -> dict:
    return {
        "custom_id": custom_id,
        "method": "POST",
        "url": "/v1/chat/completions",
        "body": {
            "model": model,
            "tag": custom_id,
            "messages": [{"role": "user", "content": "x"}],
        },
    }


def _start(manager: BatchManager, batch_id: str, items: list[dict]) -> None:
    """Persist one batch whose input file holds `items`, as the API would."""
    content = ("\n".join(json.dumps(item) for item in items) + "\n").encode("utf-8")
    file_id = manager.create_file("in.jsonl", "batch", content)["id"]
    now = int(time.time())
    manager._save_batch(
        batch_id,
        {
            "id": batch_id,
            "object": "batch",
            "status": "in_progress",
            "endpoint": "/v1/chat/completions",
            "completion_window": "24h",
            "input_file_id": file_id,
            "output_file_id": None,
            "error_file_id": None,
            "created_at": now,
            "in_progress_at": now,
            "completed_at": None,
            "request_counts": {"total": len(items), "completed": 0, "failed": 0},
        },
    )


def _rows(manager: BatchManager, meta: dict) -> list[dict]:
    text = manager._file_path(meta["output_file_id"]).read_text(encoding="utf-8")
    return [json.loads(line) for line in text.splitlines() if line.strip()]


# -- (1) throughput: one backend reload per model group --------------------- #


def test_replay_groups_lines_by_model_and_preserves_every_custom_id(tmp_path) -> None:
    """An interleaved input file must reach the backend grouped, same replies."""
    gw = _Gateway()
    manager = _manager(tmp_path, gw)
    _start(
        manager,
        "batch_o7_group",
        [
            _line("a1", "alpha"),
            _line("b1", "beta"),
            _line("a2", "alpha"),
            _line("b2", "beta"),
            _line("a3", "alpha"),
            _line("g1", "gamma"),
        ],
    )

    asyncio.run(manager._run("batch_o7_group"))

    assert [call["body"]["model"] for call in gw._client.calls] == [
        "alpha",
        "alpha",
        "alpha",
        "beta",
        "beta",
        "gamma",
    ]
    meta = manager._load_batch("batch_o7_group")
    assert meta is not None
    assert meta["status"] == "completed"
    assert meta["request_counts"] == {"total": 6, "completed": 6, "failed": 0}
    rows = {row["custom_id"]: row for row in _rows(manager, meta)}
    assert set(rows) == {"a1", "a2", "a3", "b1", "b2", "g1"}
    # Regrouper ne recable pas les lignes : chaque custom_id garde sa reponse.
    assert {cid: rows[cid]["response"]["body"]["id"] for cid in rows} == {
        cid: f"chatcmpl-{cid}" for cid in rows
    }


def test_grouped_replay_still_skips_rows_already_written(tmp_path) -> None:
    """Resume keeps working: rows already in the output file are not replayed."""
    gw = _Gateway()
    manager = _manager(tmp_path, gw)
    _start(
        manager,
        "batch_o7_resume",
        [_line("a1", "alpha"), _line("b1", "beta"), _line("a2", "alpha")],
    )
    meta = manager._load_batch("batch_o7_resume")
    assert meta is not None
    meta["output_file_id"] = "file_batchout_o7"
    manager._save_batch("batch_o7_resume", meta)
    manager._file_path("file_batchout_o7").write_text(
        json.dumps(
            {
                "id": "batch_req_x",
                "custom_id": "b1",
                "response": {
                    "status_code": 200,
                    "request_id": "req_x",
                    "body": {"id": "chatcmpl-b1"},
                },
                "error": None,
            }
        )
        + "\n",
        encoding="utf-8",
    )

    asyncio.run(manager._run("batch_o7_resume"))

    assert [call["body"]["tag"] for call in gw._client.calls] == ["a1", "a2"]
    meta = manager._load_batch("batch_o7_resume")
    assert meta is not None
    assert meta["request_counts"] == {"total": 3, "completed": 3, "failed": 0}


# -- (2) priority: a batch yields to high traffic --------------------------- #


def test_admitted_yields_while_a_high_request_waits_for_a_slot(tmp_path) -> None:
    """An open low window is not enough: a waiting high request goes first."""
    gw = _Gateway(waiting_high=1)
    manager = _manager(tmp_path, gw)
    item = _line("h0", "m")

    async def scenario() -> tuple[bool, bool, int]:
        deferred = await manager._admitted(time.monotonic() + 0.6, item)
        probes_while_high = gw.probes
        gw.sched.waiting_high = 0
        admitted = await manager._admitted(time.monotonic() + 5.0, item)
        return deferred, admitted, probes_while_high

    deferred, admitted, probes_while_high = asyncio.run(scenario())
    assert deferred is False
    assert admitted is True
    # Aucun slot consomme tant que high attend : pas meme une sonde d'admission.
    assert probes_while_high == 0


def test_admitted_yields_while_a_high_request_is_active(tmp_path) -> None:
    """A request already holding the node also wins over a batch line."""
    gw = _Gateway(running_high=1)
    manager = _manager(tmp_path, gw)

    deferred = asyncio.run(manager._admitted(time.monotonic() + 0.4, _line("h1", "m")))

    assert deferred is False
    assert gw.probes == 0


def test_run_holds_the_line_until_high_traffic_clears(tmp_path) -> None:
    """End to end: nothing is sent upstream while high traffic holds the node."""
    gw = _Gateway(waiting_high=1)
    manager = _manager(tmp_path, gw)
    _start(manager, "batch_o7_high", [_line("c0", "m")])

    async def scenario() -> list[dict]:
        run = asyncio.create_task(manager._run("batch_o7_high"))
        await asyncio.sleep(0.5)
        sent_while_high = list(gw._client.calls)
        gw.sched.waiting_high = 0
        await run
        return sent_while_high

    assert asyncio.run(scenario()) == []
    meta = manager._load_batch("batch_o7_high")
    assert meta is not None
    assert meta["status"] == "completed"
    assert meta["request_counts"] == {"total": 1, "completed": 1, "failed": 0}


# -- (3) a `ready` backend is used at once, not after the retry-after ------- #


def test_admitted_wakes_as_soon_as_the_backend_is_ready(tmp_path) -> None:
    """The flip to `ready` cuts the admission sleep; the old code slept 60 s."""
    gw = _Gateway(admitted=False, retry_s=60)
    manager = _manager(tmp_path, gw)
    item = _line("r0", "m")

    async def scenario() -> tuple[bool, float]:
        async def flip_ready() -> None:
            await asyncio.sleep(0.3)
            gw.state = "ready"
            gw.ready_since = time.monotonic()
            gw.admitted = True

        flipper = asyncio.create_task(flip_ready())
        started = time.monotonic()
        admitted = await manager._admitted(time.monotonic() + 30.0, item)
        elapsed = time.monotonic() - started
        await flipper
        return admitted, elapsed

    admitted, elapsed = asyncio.run(scenario())
    assert admitted is True
    assert elapsed < 5.0


def test_admitted_gives_up_at_the_deadline_without_spinning(tmp_path) -> None:
    """Waiting without a state change stays asleep and honours the deadline."""
    gw = _Gateway(admitted=False, retry_s=60)
    manager = _manager(tmp_path, gw)

    started = time.monotonic()
    admitted = asyncio.run(manager._admitted(time.monotonic() + 0.4, _line("d0", "m")))
    elapsed = time.monotonic() - started

    assert admitted is False
    assert 0.3 <= elapsed < 3.0
    assert gw.probes == 1


# -- (4) speech_stop_for_models -------------------------------------------- #


def test_speech_models_defer_the_line_but_never_cut_a_session(tmp_path) -> None:
    """A batch waits for a live conversation, then releases the idle server."""
    gw = _Gateway()
    gw.active_speech_sessions = 1
    manager = _manager(tmp_path, gw, _Cfg(stop_models=("voice-model",)))
    item = _line("s0", "voice-model")

    async def scenario() -> tuple[bool, list[str], bool, list[str]]:
        blocked = await manager._admitted(time.monotonic() + 0.6, item)
        await manager._release_speech(item)  # session ouverte : le stop refuse
        while_live = list(gw.speech_stops)
        gw.active_speech_sessions = 0
        free = await manager._admitted(time.monotonic() + 5.0, item)
        await manager._release_speech(item)  # serveur idle : libere comme le proxy
        return blocked, while_live, free, list(gw.speech_stops)

    blocked, while_live, free, released = asyncio.run(scenario())
    assert blocked is False
    assert while_live == []
    assert free is True
    assert released == ["batch model voice-model"]


def test_models_outside_the_stop_list_ignore_live_speech(tmp_path) -> None:
    """Only the configured models are held back by a speech session."""
    gw = _Gateway()
    gw.active_speech_sessions = 1
    manager = _manager(tmp_path, gw, _Cfg(stop_models=("voice-model",)))

    async def scenario() -> tuple[bool, list[str]]:
        admitted = await manager._admitted(time.monotonic() + 5.0, _line("o0", "text-model"))
        await manager._release_speech(_line("o0", "text-model"))
        return admitted, list(gw.speech_stops)

    admitted, stops = asyncio.run(scenario())
    assert admitted is True
    assert stops == []


# -- (5) one copy of the body, no json round-trip --------------------------- #


def test_execute_one_takes_one_copy_and_keeps_non_string_keys(tmp_path) -> None:
    """reasoning_fn mutates a copy; the line's own body stays untouched."""
    gw = _Gateway()
    manager = _manager(tmp_path, gw)
    seen_keys: list[object] = []

    def reasoning(config: object, path: str, body: dict) -> bool:
        seen_keys.append(next(iter(body["logit_bias"])))
        body["reasoning"] = {"effort": "low"}
        return True

    manager.reasoning_fn = reasoning
    item = {
        "custom_id": "d0",
        "method": "POST",
        "url": "/v1/chat/completions",
        "body": {
            "model": "m",
            "logit_bias": {5: 1.0, 7: -1.0},
            "messages": [{"role": "user", "content": "hi"}],
        },
    }
    before = json.dumps(item["body"], sort_keys=True)

    status, payload = asyncio.run(manager._execute_one(item))

    assert status == 200
    # Une cle entiere survit : le corps n'a pas fait l'aller-retour json.
    assert seen_keys == [5]
    assert gw._client.calls[-1]["body"]["reasoning"] == {"effort": "low"}
    assert json.dumps(item["body"], sort_keys=True) == before
    assert payload["model"] == "m"


# -- (6) the batched chat path counts the rejects it defers ---------------- #


def test_batched_chat_counts_the_requests_it_defers(tmp_path) -> None:
    """A batch chat refused outside the low window must reach the counter.

    proxy.py already increments `low_deferred_rejects` on the same refusal; the
    batched path stayed silent, so /admin/status and /metrics under-counted it.
    """
    gw = _Gateway(admitted=False, retry_s=3600)
    manager = _manager(tmp_path, gw)
    app = FastAPI()
    install(app, manager)
    body = {"model": "m", "messages": [{"role": "user", "content": "x"}]}

    with TestClient(app) as client:
        first = client.post("/batch/v1/chat/completions", json=body)
        second = client.post("/batch/v1/chat/completions", json=body)

    assert first.status_code == 503
    assert first.headers["retry-after"] == "3600"
    assert first.json()["error"]["type"] == "off_peak_deferred"
    assert second.status_code == 503
    assert gw.low_deferred_rejects == 2
    # Le refus reste une reponse, pas un appel upstream.
    assert gw._client.calls == []
