"""Ticket #369: real gateway concurrency (co-resident groups, batch, speech poll).

Covers the three verified bottlenecks end to end in-process:

* `Scheduler` co-resident model groups: members share VRAM without blocking
  each other, count as affine grants (never swaps), keep their own
  `model_cap`/global/`low_slots` limits, and a heavy model outside the group
  drains every in-flight member before loading;
* the batch worker runs up to `min(model_cap, low_slots)` lines of one model
  group in flight (1 by default), yields immediately to high pressure and live
  speech, writes atomic ordered JSONL rows with a final fsync, releases active
  slots on cancellation and resends nothing already written;
* `_wait_for_speech` polls every 0.25 s with a bounded backoff after 10 s.
"""
from __future__ import annotations

import asyncio
import json
import os
import sys
import time
from pathlib import Path
from typing import Any

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import batch.worker as batch_worker
import config
import scheduler
import speech
from batch.worker import BATCH_WINDOW_S
from batch_api import BatchManager
from speech import _speech_poll_delay, _wait_for_speech

ROOT = Path(__file__).resolve().parent.parent


async def _settle() -> None:
    for _ in range(8):
        await asyncio.sleep(0)


# --------------------------------------------------------------------------- #
# [queue] co_resident_groups: config parsing
# --------------------------------------------------------------------------- #
def test_co_resident_groups_is_empty_by_default() -> None:
    defaults = config.Config()
    assert defaults.co_resident_groups == []
    example = config.Config.load(str(ROOT / "config.example.toml"))
    assert example.co_resident_groups == []
    assert scheduler.Scheduler.from_config(example).per_model_slots is False


def test_co_resident_groups_is_parsed_and_from_config_carries_it(tmp_path: Path) -> None:
    path = tmp_path / "config.toml"
    path.write_text(
        "[queue]\n"
        "backend_slots = 4\n"
        'co_resident_groups = [["N", "bge-m3-q8_0"], ["stt-fr", "tts-fr"], '
        '["lonely"], ["N", "x"], "oops", ["a", 3, "b"]]\n',
        encoding="utf-8",
    )
    cfg = config.Config.load(str(path))
    assert cfg.co_resident_groups == [["N", "bge-m3-q8_0"], ["stt-fr", "tts-fr"], ["a", "b"]]
    built = scheduler.Scheduler.from_config(cfg)
    assert built.co_resident_groups == cfg.co_resident_groups
    assert built.per_model_slots is True
    assert built.model_cap("N") == 1


def test_co_resident_groups_ignores_a_value_that_is_not_a_list(tmp_path: Path) -> None:
    path = tmp_path / "config.toml"
    path.write_text('[queue]\nbackend_slots = 2\nco_resident_groups = "A,B"\n',
                    encoding="utf-8")
    assert config.Config.load(str(path)).co_resident_groups == []


# --------------------------------------------------------------------------- #
# Scheduler: co-resident groups
# --------------------------------------------------------------------------- #
async def test_co_resident_models_run_together_without_swap_or_skip() -> None:
    sched = scheduler.Scheduler(
        slot_limit=3, low_slots=2, park_timeout=0.0,
        model_slots={"N": 2}, co_resident_groups=[["N", "B"]],
        affinity_max_skips=1,
    )
    first = await sched.acquire("high", model="N")
    second = await sched.acquire("high", model="B")
    third = await sched.acquire("high", model="N")
    try:
        assert sched.running == {"high": 3, "low": 0}
        assert sched.running_by_model() == {"N": 2, "B": 1}
        stats = sched.affinity_stats()
        assert stats["swap_grants"] == 0
        assert stats["affine_grants"] == 3
        assert stats["skips_high"] == 0

        # Global slot_limit still applies across the whole group.
        fourth = asyncio.create_task(sched.acquire("high", model="B"))
        await _settle()
        assert not fourth.done()
        second.release()
        await _settle()
        admitted = await asyncio.wait_for(fourth, 1.0)
        assert admitted.model == "B"
        assert sched.running_by_model() == {"N": 2, "B": 1}
        admitted.release()
    finally:
        first.release()
        second.release()
        third.release()
        await _settle()
    assert sched.running == {"high": 0, "low": 0}
    assert sched.running_by_model() == {}


async def test_co_resident_group_respects_model_cap() -> None:
    sched = scheduler.Scheduler(
        slot_limit=4, low_slots=1, park_timeout=0.0,
        model_slots={"N": 2}, co_resident_groups=[["N", "B"]],
    )
    first = await sched.acquire("high", model="N")
    second = await sched.acquire("high", model="N")
    third = asyncio.create_task(sched.acquire("high", model="N"))
    await _settle()
    peer = None
    try:
        assert sched.running_by_model() == {"N": 2}
        assert not third.done(), "N is capped at model_cap(N) = 2"
        # A co-resident peer with its own free place is not blocked by N's cap.
        peer = await sched.acquire("high", model="B")
        assert sched.running_by_model() == {"N": 2, "B": 1}
        assert not third.done()
        first.release()
        await _settle()
        assert third.done(), "releasing one N slot admits the next N ticket"
        third_ticket = await asyncio.wait_for(third, 1.0)
        assert sched.running_by_model() == {"N": 2, "B": 1}
        third_ticket.release()
    finally:
        first.release()
        second.release()
        if peer is not None:
            peer.release()
        await _settle()
        if not third.done():
            third.cancel()
            with pytest.raises(asyncio.CancelledError):
                await third
        elif not third.cancelled():
            third.result().release()
        await _settle()
    assert sched.running == {"high": 0, "low": 0}


async def test_co_resident_group_low_slots_still_cap_across_members() -> None:
    sched = scheduler.Scheduler(
        slot_limit=4, low_slots=1, park_timeout=0.0,
        model_slots={"N": 2, "B": 2}, co_resident_groups=[["N", "B"]],
    )
    low_n = await sched.acquire("low", model="N")
    low_b = asyncio.create_task(sched.acquire("low", model="B"))
    await _settle()
    try:
        assert not low_b.done(), "low_slots = 1 caps low across the group"
        low_n.release()
        await _settle()
        admitted = await asyncio.wait_for(low_b, 1.0)
        assert admitted.model == "B"
        admitted.release()
    finally:
        low_n.release()
        if not low_b.done():
            low_b.cancel()
            with pytest.raises(asyncio.CancelledError):
                await low_b
        await _settle()
    assert sched.running == {"high": 0, "low": 0}


async def test_co_resident_group_affinity_is_shared_and_never_spends_skips() -> None:
    sched = scheduler.Scheduler(
        slot_limit=1, low_slots=1, park_timeout=0.0,
        model_slots={"N": 2, "B": 2}, co_resident_groups=[["N", "B"]],
        affinity_max_skips=1,
    )
    held = await sched.acquire("high", model="N")
    b_task = asyncio.create_task(sched.acquire("high", model="B"))
    await _settle()
    n_task = asyncio.create_task(sched.acquire("high", model="N"))
    await _settle()
    try:
        assert not b_task.done() and not n_task.done()
        held.release()
        await _settle()
        # FIFO head is B (co-resident with loaded N): no reorder, no skip spent.
        assert b_task.done(), "co-resident B follows loaded N without waiting"
        b_ticket = await asyncio.wait_for(b_task, 1.0)
        stats = sched.affinity_stats()
        assert stats["swap_grants"] == 0
        assert stats["affine_grants"] == 2
        assert stats["skips_high"] == 0
        b_ticket.release()
        await _settle()
        assert n_task.done()
        n_ticket = await asyncio.wait_for(n_task, 1.0)
        stats = sched.affinity_stats()
        assert stats["swap_grants"] == 0
        assert stats["affine_grants"] == 3
        assert stats["skips_high"] == 0
        n_ticket.release()
    finally:
        for ticket in (held,):
            ticket.release()
        for task in (b_task, n_task):
            if not task.done():
                task.cancel()
        await _settle()
    assert sched.running == {"high": 0, "low": 0}


async def test_heavy_model_outside_group_drains_every_co_resident_member() -> None:
    sched = scheduler.Scheduler(
        slot_limit=4, low_slots=1, park_timeout=0.0,
        model_slots={"N": 2, "B": 2}, co_resident_groups=[["N", "B"]],
    )
    n1 = await sched.acquire("high", model="N")
    n2 = await sched.acquire("high", model="N")
    b1 = await sched.acquire("high", model="B")
    heavy = asyncio.create_task(sched.acquire("high", model="H"))
    await _settle()
    try:
        assert sched.running_by_model() == {"N": 2, "B": 1}
        assert not heavy.done(), "heavy waits while any group member holds a slot"

        n1.release()
        await _settle()
        assert sched.running_by_model() == {"N": 1, "B": 1}
        assert not heavy.done()

        b1.release()
        await _settle()
        assert sched.running_by_model() == {"N": 1}
        assert not heavy.done(), "the co-resident peer still has to drain"

        n2.release()
        await _settle()
        assert heavy.done(), "the whole group drained: heavy is admitted"
        ticket = await asyncio.wait_for(heavy, 1.0)
        assert ticket.model == "H"
        assert sched.running_by_model() == {"H": 1}
        assert sched.affinity_stats()["swap_grants"] == 1
        ticket.release()
    finally:
        for ticket in (n1, n2, b1):
            ticket.release()
        if not heavy.done():
            heavy.cancel()
        await _settle()
    assert sched.running == {"high": 0, "low": 0}


async def test_empty_co_resident_groups_keep_the_one_model_drain() -> None:
    sched = scheduler.Scheduler(
        slot_limit=2, low_slots=1, park_timeout=0.0,
        model_slots={"A": 2}, co_resident_groups=[],
    )
    first = await sched.acquire("high", model="A")
    other = asyncio.create_task(sched.acquire("high", model="B"))
    await _settle()
    try:
        assert not other.done(), "without a group, B still drains A first"
        first.release()
        await _settle()
        assert other.done()
        ticket = await asyncio.wait_for(other, 1.0)
        assert ticket.model == "B"
        ticket.release()
    finally:
        first.release()
        if not other.done():
            other.cancel()
        await _settle()
    assert sched.running == {"high": 0, "low": 0}


# --------------------------------------------------------------------------- #
# Batch worker: bounded real parallelism, preemption, atomic JSONL, errors
# --------------------------------------------------------------------------- #
class _Resp:
    status_code = 200

    def __init__(self, payload: dict[str, Any]) -> None:
        self._payload = payload

    def json(self) -> dict[str, Any]:
        return self._payload


class _BarrierClient:
    """Upstream stub that records true in-flight concurrency via a barrier."""

    def __init__(self, target: int, *, delay: float = 0.0,
                 fail_tags: dict[str, BaseException] | None = None) -> None:
        self.target = max(1, target)
        self.delay = delay
        self.fail_tags = fail_tags or {}
        self.calls: list[dict[str, Any]] = []
        self.headers_seen: list[dict[str, str]] = []
        self.active = 0
        self.max_active = 0
        self.ready = asyncio.Event()

    async def post(self, url: str, headers: dict[str, str], content: bytes,
                   timeout: object) -> _Resp:
        body = json.loads(content)
        self.headers_seen.append(dict(headers))
        self.calls.append(body)
        self.active += 1
        self.max_active = max(self.max_active, self.active)
        if self.active >= self.target:
            self.ready.set()
        try:
            await asyncio.wait_for(self.ready.wait(), timeout=2.0)
            if self.delay:
                await asyncio.sleep(self.delay)
            failure = self.fail_tags.get(str(body.get("tag", "")))
            if failure is not None:
                raise failure
            return _Resp({"id": f"chatcmpl-{body.get('tag', '')}", "model": body.get("model")})
        finally:
            self.active -= 1


class _Sched:
    def __init__(self, caps: dict[str, int] | None = None) -> None:
        self.caps = dict(caps or {})
        self.enabled = True
        self.waiting_high = 0
        self.running_high = 0

    def model_cap(self, model: str | None) -> int:
        return max(1, int(self.caps.get(model or "", 1)))

    def snapshot(self) -> dict[str, int]:
        return {
            "slot_limit": 8,
            "low_slots": 4,
            "waiting_high": self.waiting_high,
            "waiting_low": 0,
            "running_high": self.running_high,
            "running_low": 0,
        }


class _Gateway:
    def __init__(self, client: Any, sched: _Sched) -> None:
        self._client = client
        self.sched = sched
        self.state = "ready"
        self.ready_since = 0.0
        self.active_requests = 0
        self.active_speech_sessions = 0
        self.speech_running = False
        self.requests = 0
        self.errors: list[tuple[str, str]] = []
        self.last_low_request = 0.0
        self.low_deferred_rejects = 0

    async def check_low_admission(self) -> tuple[bool, int, str]:
        return True, 0, "opportunistic"

    async def ensure_ready(self, model: str | None = None) -> bool:
        return True

    def note_request(self, priority: str) -> None:
        if priority == "low":
            self.requests += 1

    async def note_backend_error(self, exc: Exception, where: str) -> None:
        self.errors.append((where, str(exc)))

    async def stop_speech_if_running(self, reason: str) -> bool:
        self.speech_running = False
        return True


class _CountGateway(_Gateway):
    def __init__(self, client: Any, sched: _Sched) -> None:
        super().__init__(client, sched)
        self.admissions = 0

    async def check_low_admission(self) -> tuple[bool, int, str]:
        self.admissions += 1
        return True, 0, "opportunistic"


class _Cfg:
    def __init__(self, low_slots: int = 1, stop_models: tuple[str, ...] = ()) -> None:
        self.backend_url = "http://backend:8080"
        self.low_slots = low_slots
        self.batch_adapter_wait_s = 0.01
        self.batch_adapter_max_group = 8
        self.batch_adapter_result_timeout_s = 30.0
        self.speech_stop_for_models = set(stop_models)


def _line(custom_id: str, model: str) -> dict[str, Any]:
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


def _start(manager: BatchManager, batch_id: str, items: list[dict[str, Any]]) -> None:
    content = ("\n".join(json.dumps(item) for item in items) + "\n").encode("utf-8")
    file_id = manager.create_file("in.jsonl", "batch", content)["id"]
    import time
    now = int(time.time())
    manager._save_batch(batch_id, {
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
    })


def _rows(manager: BatchManager, meta: dict[str, Any]) -> list[dict[str, Any]]:
    text = manager._file_path(meta["output_file_id"]).read_text(encoding="utf-8")
    return [json.loads(line) for line in text.splitlines() if line.strip()]


def _manager(tmp_path: Path, gw: Any, cfg: _Cfg) -> BatchManager:
    return BatchManager(
        tmp_path / "batch",
        gw,
        cfg,
        lambda request: object(),
        lambda config, path, body: False,
    )


async def _run_case(tmp_path: Path, name: str, caps: dict[str, int], low_slots: int,
                    expected_cap: int, total: int) -> None:
    client = _BarrierClient(expected_cap)
    gw = _Gateway(client, _Sched(caps))
    manager = _manager(tmp_path / name, gw, _Cfg(low_slots=low_slots))
    bid = f"batch_{name}"
    _start(manager, bid, [_line(f"c{i}", "m") for i in range(total)])
    await asyncio.wait_for(manager._run(bid), timeout=10.0)
    meta = manager._load_batch(bid)
    assert meta is not None
    assert meta["status"] == "completed"
    assert meta["request_counts"] == {"total": total, "completed": total, "failed": 0}
    rows = _rows(manager, meta)
    assert sorted(row["custom_id"] for row in rows) == [f"c{i}" for i in range(total)]
    assert len(rows) == total
    assert client.max_active == expected_cap
    assert gw.active_requests == 0


async def test_batch_replays_model_group_with_true_bounded_concurrency(tmp_path: Path) -> None:
    await _run_case(tmp_path, "cap2", {"m": 2}, 2, 2, 6)
    await _run_case(tmp_path, "cap4", {"m": 4}, 4, 4, 10)
    # min(model_cap, low_slots) is enforced in both directions.
    await _run_case(tmp_path, "low2", {"m": 4}, 2, 2, 6)
    # Undeclared model keeps the retro-compatible serial replay.
    await _run_case(tmp_path, "undeclared", {}, 4, 1, 4)


async def test_concurrent_batches_share_the_per_model_bound(tmp_path: Path) -> None:
    """Two batches of the same model must not each add their own cap."""
    cases = [
        ("two_undeclared", {}, 4, 1),
        ("two_cap2", {"m": 2}, 2, 2),
        ("two_low2", {"m": 4}, 2, 2),
        ("two_cap4", {"m": 4}, 4, 4),
    ]
    for name, caps, low_slots, expected in cases:
        client = _BarrierClient(expected, delay=0.01)
        gw = _Gateway(client, _Sched(caps))
        manager = _manager(tmp_path / name, gw, _Cfg(low_slots=low_slots))
        bids = [f"batch_{name}_a", f"batch_{name}_b"]
        for bid in bids:
            _start(manager, bid, [_line(f"{bid}-c{i}", "m") for i in range(6)])
        await asyncio.wait_for(
            asyncio.gather(*(manager._run(bid) for bid in bids)), timeout=15.0)
        assert client.max_active <= expected, (
            f"{name}: {client.max_active} in flight > shared cap {expected}")
        assert client.max_active == expected, (
            f"{name}: shared bound {expected} was not used")
        for bid in bids:
            meta = manager._load_batch(bid)
            assert meta is not None
            assert meta["status"] == "completed"
            assert meta["request_counts"] == {"total": 6, "completed": 6, "failed": 0}
            rows = _rows(manager, meta)
            assert sorted(row["custom_id"] for row in rows) == [
                f"{bid}-c{i}" for i in range(6)]
        assert gw.active_requests == 0


class _ControlledClient:
    """Upstream whose calls are released one by one by the test."""

    def __init__(self) -> None:
        self.started: list[str] = []
        self.finished: list[str] = []
        self.active = 0
        self.auto = False
        self._events: list[asyncio.Event] = []

    async def post(self, url: str, headers: dict[str, str], content: bytes,
                   timeout: object) -> _Resp:
        body = json.loads(content)
        tag = str(body.get("tag", ""))
        self.started.append(tag)
        self.active += 1
        event = asyncio.Event()
        self._events.append(event)
        try:
            if not self.auto:
                await event.wait()
            return _Resp({"id": f"chatcmpl-{tag}", "model": body.get("model")})
        finally:
            self.active -= 1
            self.finished.append(tag)

    def release_one(self) -> None:
        for event in self._events:
            if not event.is_set():
                event.set()
                return

    def release_all(self) -> None:
        self.auto = True
        for event in self._events:
            event.set()


async def _wait_until(predicate: Any, timeout: float = 2.0) -> None:
    deadline = asyncio.get_running_loop().time() + timeout
    while not predicate():
        if asyncio.get_running_loop().time() >= deadline:
            raise AssertionError("condition not reached before timeout")
        await asyncio.sleep(0.005)


async def test_batch_high_pressure_stops_new_lines_without_breaking_inflight(
        tmp_path: Path) -> None:
    client = _ControlledClient()
    gw = _Gateway(client, _Sched({"m": 2}))
    manager = _manager(tmp_path, gw, _Cfg(low_slots=2))
    bid = "batch_high_pressure"
    _start(manager, bid, [_line(f"c{i}", "m") for i in range(4)])
    run = asyncio.create_task(manager._run(bid))
    try:
        await _wait_until(lambda: client.active == 2)
        gw.sched.waiting_high = 1

        client.release_one()
        await _wait_until(lambda: len(client.finished) == 1)
        await asyncio.sleep(0.35)   # longer than YIELD_S: a new line would have started
        assert client.started == ["c0", "c1"], "high pressure must stop new submissions"
        assert client.active == 1, "in-flight line stays alive"
        meta = manager._load_batch(bid)
        assert meta is not None
        assert len(_rows(manager, meta)) == 1, "finished in-flight result is written"

        client.release_one()
        await _wait_until(lambda: len(client.finished) == 2)
        await asyncio.sleep(0.30)
        assert client.started == ["c0", "c1"], "no new line while pressure remains"
        meta = manager._load_batch(bid)
        assert len(_rows(manager, meta)) == 2

        gw.sched.waiting_high = 0
        client.release_all()
        await asyncio.wait_for(run, timeout=5.0)
    finally:
        gw.sched.waiting_high = 0
        client.release_all()
        if not run.done():
            run.cancel()
        await asyncio.gather(run, return_exceptions=True)
    meta = manager._load_batch(bid)
    assert meta is not None
    assert meta["status"] == "completed"
    assert meta["request_counts"] == {"total": 4, "completed": 4, "failed": 0}
    rows = _rows(manager, meta)
    assert sorted(row["custom_id"] for row in rows) == ["c0", "c1", "c2", "c3"]
    assert len(rows) == 4
    assert gw.active_requests == 0


async def _pressure_during_semaphore_wait(tmp_path: Path, kind: str) -> None:
    """A line admitted before a shared-place wait re-checks pressure on entry."""
    client = _ControlledClient()
    gw = _CountGateway(client, _Sched({"m": 1}))
    stop_models = ("m",) if kind == "speech" else ()
    manager = _manager(tmp_path / kind, gw, _Cfg(low_slots=1, stop_models=stop_models))
    bid_a, bid_b = f"batch_{kind}_a", f"batch_{kind}_b"
    _start(manager, bid_a, [_line("a0", "m")])
    _start(manager, bid_b, [_line("b0", "m")])
    run_a = asyncio.create_task(manager._run(bid_a))
    await _wait_until(lambda: client.active == 1 and client.started == ["a0"])
    run_b = asyncio.create_task(manager._run(bid_b))
    # B has passed _admitted (outside the semaphore) and waits for A's place.
    await _wait_until(lambda: gw.admissions >= 1)
    assert client.started == ["a0"], "B is parked on the shared semaphore"

    if kind == "speech":
        gw.active_speech_sessions = 1
    else:
        gw.sched.waiting_high = 1
    client.auto = True
    client.release_one()   # A finishes and frees the shared place
    await asyncio.sleep(0.4)
    assert client.started == ["a0"], (
        f"{kind} appeared while B waited for the semaphore: B must be re-parked")
    assert manager._load_batch(bid_b)["status"] == "in_progress"
    assert client.active == 0

    if kind == "speech":
        gw.active_speech_sessions = 0
    else:
        gw.sched.waiting_high = 0
    await asyncio.wait_for(asyncio.gather(run_a, run_b), timeout=5.0)
    assert client.started == ["a0", "b0"]
    for bid in (bid_a, bid_b):
        meta = manager._load_batch(bid)
        assert meta is not None
        assert meta["status"] == "completed"
        assert meta["request_counts"] == {"total": 1, "completed": 1, "failed": 0}
        assert len(_rows(manager, meta)) == 1
    assert gw.active_requests == 0


async def test_high_pressure_during_semaphore_wait_reparks_the_line(tmp_path: Path) -> None:
    await _pressure_during_semaphore_wait(tmp_path, "high")


async def test_live_speech_during_semaphore_wait_reparks_the_line(tmp_path: Path) -> None:
    await _pressure_during_semaphore_wait(tmp_path, "speech")


async def test_deadline_expired_during_semaphore_wait_writes_failure_row(
        tmp_path: Path) -> None:
    client = _ControlledClient()
    gw = _CountGateway(client, _Sched({"m": 1}))
    manager = _manager(tmp_path, gw, _Cfg(low_slots=1))
    bid_a, bid_b = "batch_deadline_a", "batch_deadline_b"
    _start(manager, bid_a, [_line("a0", "m")])
    _start(manager, bid_b, [_line("b0", "m")])
    meta_b = manager._load_batch(bid_b)
    assert meta_b is not None
    meta_b["created_at"] = time.time() - BATCH_WINDOW_S + 0.4
    manager._save_batch(bid_b, meta_b)

    run_a = asyncio.create_task(manager._run(bid_a))
    await _wait_until(lambda: client.active == 1 and client.started == ["a0"])
    run_b = asyncio.create_task(manager._run(bid_b))
    await _wait_until(lambda: gw.admissions >= 1)
    assert client.started == ["a0"]
    await asyncio.sleep(0.55)  # B's deadline expires while it waits for the place
    client.auto = True
    client.release_one()
    await asyncio.wait_for(asyncio.gather(run_a, run_b), timeout=5.0)

    assert client.started == ["a0"], "the expired line must not call upstream"
    meta = manager._load_batch(bid_b)
    assert meta is not None
    assert meta["status"] == "completed"
    assert meta["request_counts"] == {"total": 1, "completed": 0, "failed": 1}
    rows = _rows(manager, meta)
    assert len(rows) == 1
    assert rows[0]["response"]["status_code"] == 500
    assert "deadline" in json.dumps(rows[0])
    assert manager._load_batch(bid_a)["status"] == "completed"
    assert gw.active_requests == 0


async def test_batch_live_speech_blocks_new_speech_model_lines(tmp_path: Path) -> None:
    client = _ControlledClient()
    gw = _Gateway(client, _Sched({"voice": 2}))
    gw.active_speech_sessions = 1
    manager = _manager(tmp_path, gw, _Cfg(low_slots=2, stop_models=("voice",)))
    bid = "batch_speech"
    _start(manager, bid, [_line(f"v{i}", "voice") for i in range(3)])
    run = asyncio.create_task(manager._run(bid))
    try:
        await asyncio.sleep(0.4)
        assert client.started == [], "no batch line may load a speech model while live"
        gw.active_speech_sessions = 0
        client.release_all()
        await asyncio.wait_for(run, timeout=5.0)
    finally:
        gw.active_speech_sessions = 0
        client.release_all()
        if not run.done():
            run.cancel()
        await asyncio.gather(run, return_exceptions=True)
    meta = manager._load_batch(bid)
    assert meta is not None
    assert meta["status"] == "completed"
    assert meta["request_counts"] == {"total": 3, "completed": 3, "failed": 0}
    assert gw.active_requests == 0


async def test_batch_parallel_errors_and_timeouts_produce_exactly_one_row_each(
        tmp_path: Path) -> None:
    failures = {
        "c1": TimeoutError("upstream timeout"),
        "c3": RuntimeError("upstream exploded"),
    }
    client = _BarrierClient(2, fail_tags=failures)
    gw = _Gateway(client, _Sched({"m": 2}))
    manager = _manager(tmp_path, gw, _Cfg(low_slots=2))
    bid = "batch_errors"
    total = 5
    _start(manager, bid, [_line(f"c{i}", "m") for i in range(total)])
    await asyncio.wait_for(manager._run(bid), timeout=10.0)

    meta = manager._load_batch(bid)
    assert meta is not None
    assert meta["status"] == "completed"
    assert meta["request_counts"] == {"total": total, "completed": 3, "failed": 2}
    rows = _rows(manager, meta)
    assert len(rows) == total, "no row lost and none duplicated"
    by_id = {row["custom_id"]: row for row in rows}
    assert set(by_id) == {f"c{i}" for i in range(total)}
    assert by_id["c1"]["response"]["status_code"] == 502
    assert "upstream timeout" in json.dumps(by_id["c1"])
    assert by_id["c3"]["response"]["status_code"] == 502
    assert "upstream exploded" in json.dumps(by_id["c3"])
    for cid in ("c0", "c2", "c4"):
        assert by_id[cid]["response"]["status_code"] == 200
        assert by_id[cid]["response"]["body"]["id"] == f"chatcmpl-{cid}"
    assert len(gw.errors) == 2
    assert gw.active_requests == 0


async def test_batch_cancel_releases_inflight_and_resume_never_duplicates(
        tmp_path: Path) -> None:
    client = _ControlledClient()
    gw = _Gateway(client, _Sched({"m": 2}))
    manager = _manager(tmp_path, gw, _Cfg(low_slots=2))
    bid = "batch_cancel"
    _start(manager, bid, [_line(f"c{i}", "m") for i in range(4)])
    run = asyncio.create_task(manager._run(bid))
    await _wait_until(lambda: client.active == 2)
    client.release_one()
    await _wait_until(lambda: len(client.finished) == 1 and client.active == 2)
    assert client.started == ["c0", "c1", "c2"]

    run.cancel()
    with pytest.raises(asyncio.CancelledError):
        await run
    assert gw.active_requests == 0, "cancelled in-flight lines release active_requests"
    meta = manager._load_batch(bid)
    assert meta is not None
    assert meta["status"] == "cancelled"
    rows_before = _rows(manager, meta)
    assert [row["custom_id"] for row in rows_before] == ["c0"]

    # Simulate resuming the interrupted batch after a restart.
    meta["status"] = "in_progress"
    manager._save_batch(bid, meta)
    calls_before = len(client.started)
    client.release_all()
    await asyncio.wait_for(manager._run(bid), timeout=10.0)
    assert len(client.started) - calls_before == 3, "only unfinished lines are replayed"
    meta = manager._load_batch(bid)
    assert meta is not None
    assert meta["status"] == "completed"
    assert meta["request_counts"] == {"total": 4, "completed": 4, "failed": 0}
    rows = _rows(manager, meta)
    assert [row["custom_id"] for row in rows] == ["c0", "c1", "c2", "c3"]
    assert len({row["custom_id"] for row in rows}) == 4
    assert gw.active_requests == 0


async def test_batch_jsonl_rows_are_atomic_complete_and_finally_fsynced(
        tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    fsync_calls: list[int] = []
    real_fsync = os.fsync

    def spy_fsync(fd: int) -> None:
        fsync_calls.append(fd)
        real_fsync(fd)

    monkeypatch.setattr(batch_worker.os, "fsync", spy_fsync)
    client = _BarrierClient(2, delay=0.01)
    gw = _Gateway(client, _Sched({"m": 2}))
    manager = _manager(tmp_path, gw, _Cfg(low_slots=2))
    bid = "batch_atomic"
    total = 6
    _start(manager, bid, [_line(f"c{i}", "m") for i in range(total)])
    await asyncio.wait_for(manager._run(bid), timeout=10.0)

    meta = manager._load_batch(bid)
    assert meta is not None
    raw = manager._file_path(meta["output_file_id"]).read_text(encoding="utf-8")
    lines = raw.splitlines()
    assert len(lines) == total
    parsed = [json.loads(line) for line in lines]
    assert sorted(row["custom_id"] for row in parsed) == [f"c{i}" for i in range(total)]
    assert all(row["response"]["status_code"] == 200 for row in parsed)
    assert fsync_calls, "the output file must be fsynced before the batch is completed"


async def test_batch_execute_one_reuses_keepalive_without_connection_close(
        tmp_path: Path) -> None:
    client = _BarrierClient(1)
    gw = _Gateway(client, _Sched())
    manager = _manager(tmp_path, gw, _Cfg())
    status, payload = await manager._execute_one(_line("k0", "m"))
    assert status == 200
    assert payload["id"] == "chatcmpl-k0"
    headers = client.headers_seen[0]
    assert headers.get("Content-Type") == "application/json"
    assert not any(key.lower() == "connection" for key in headers), (
        f"Connection: close must not be forced: {headers!r}"
    )


# --------------------------------------------------------------------------- #
# Speech readiness poll
# --------------------------------------------------------------------------- #
class _Writer:
    def __init__(self) -> None:
        self.closed = False
        self.waited_closed = False

    def close(self) -> None:
        self.closed = True

    async def wait_closed(self) -> None:
        self.waited_closed = True


def test_speech_poll_delay_is_quarter_second_then_bounded_backoff() -> None:
    assert _speech_poll_delay(0.0) == 0.25
    assert _speech_poll_delay(9.99) == 0.25
    assert _speech_poll_delay(10.0) == 0.5
    assert _speech_poll_delay(19.9) == 0.5
    assert _speech_poll_delay(20.0) == 1.0
    assert _speech_poll_delay(10_000.0) == 1.0


async def test_wait_for_speech_fakes_clock_polls_quarter_second_and_backs_off(
        monkeypatch: pytest.MonkeyPatch) -> None:
    now = [100.0]
    start = now[0]
    sleeps: list[tuple[float, float]] = []

    async def fake_open_connection(host: str, port: int, **kwargs: object) -> Any:
        raise OSError("not listening")

    async def fake_sleep(delay: float) -> None:
        sleeps.append((now[0] - start, delay))
        now[0] += delay

    monkeypatch.setattr(speech.time, "monotonic", lambda: now[0])
    monkeypatch.setattr(speech.asyncio, "sleep", fake_sleep)
    monkeypatch.setattr(speech.asyncio, "open_connection", fake_open_connection)

    assert await _wait_for_speech(None, "ws://speech.invalid:443", 12.0) is False
    assert sleeps, "the poll must have attempted several probes without real waiting"
    assert all(delay == 0.25 for elapsed, delay in sleeps if elapsed < 10.0)
    assert sleeps[0][1] == 0.25
    late = [delay for elapsed, delay in sleeps if elapsed >= 10.0]
    assert late, "timeout should reach the backoff phase"
    assert all(0.25 < delay <= 1.0 for delay in late)
    assert max(delay for _, delay in sleeps) <= 1.0
    # 40 probes in the first 10 s instead of the old one every 2 s (5 probes).
    assert sum(1 for elapsed, _ in sleeps if elapsed < 10.0) == 40
    assert now[0] >= start + 12.0


async def test_wait_for_speech_returns_quickly_when_listener_comes_up(
        monkeypatch: pytest.MonkeyPatch) -> None:
    now = [50.0]
    sleeps: list[float] = []
    attempts = {"n": 0}
    writer = _Writer()

    async def fake_open_connection(host: str, port: int, **kwargs: object) -> Any:
        attempts["n"] += 1
        if attempts["n"] < 3:
            raise OSError("not yet")
        return object(), writer

    async def fake_sleep(delay: float) -> None:
        sleeps.append(delay)
        now[0] += delay

    monkeypatch.setattr(speech.time, "monotonic", lambda: now[0])
    monkeypatch.setattr(speech.asyncio, "sleep", fake_sleep)
    monkeypatch.setattr(speech.asyncio, "open_connection", fake_open_connection)

    assert await _wait_for_speech(None, "ws://speech.invalid:443", 5.0) is True
    assert attempts["n"] == 3
    assert sleeps == [0.25, 0.25]
    assert writer.closed is True and writer.waited_closed is True
