"""Item O2: contention and races in the wake/sleep cycle.

Every check pins one guarantee the state machine used to give away:

1. ``sleep_backend()`` re-reads the idle verdict and ``active_requests`` under
   the state lock, so a request that parks while the monitor decides wins;
2. the pre-poweroff wait is cancellable: an incoming high-priority request
   aborts the shutdown before the plug is cut;
3. ``monitor_loop()`` and ``note_backend_error()`` serialize their ``state``
   writes and never reap a shutdown that owns the machine;
4. ``keep_awake()`` answers from the mtime cache instead of reading the flag;
5. wake polling starts at 0.5 s and backs off to ``poll_interval``.

No pytest plugin and no sockets: ``healthy()`` is scripted per test and the
plug-off command writes a marker file, so "the plug was cut" is observable.
"""
from __future__ import annotations

import asyncio
import contextlib
import os
import pathlib
import sys
import time
from unittest.mock import patch

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent.parent))

import power
from gateway import Config, Gateway


def make_gateway(tmp_path: pathlib.Path, **overrides: object) -> Gateway:
    """An idle, ready gateway: both clocks are an hour old."""
    cfg = Config(
        models_cache=str(tmp_path / "models.json"),
        keepawake_file=str(tmp_path / "keep-awake"),
        backend_url="http://127.0.0.1:1",
        health_timeout=0.05,
        monitor_interval=0.02,
        poll_interval=2.0,
        idle_timeout=1.0,
        min_uptime=0.0,
        down_timeout=5.0,
        plug_off_grace=5.0,
        shutdown_enabled=True,
    )
    for key, value in overrides.items():
        setattr(cfg, key, value)
    gw = Gateway(cfg)
    gw.state = "ready"
    gw.ready_since = time.monotonic() - 3600.0
    gw.last_real_request = time.monotonic() - 3600.0
    return gw


def stub_health(gw: Gateway, *answers: bool) -> None:
    """Script the health probe; the last value repeats."""
    seq = list(answers)

    async def _healthy() -> bool:
        return seq.pop(0) if len(seq) > 1 else seq[0]

    gw.healthy = _healthy  # type: ignore[method-assign]


def marker_command(path: pathlib.Path) -> list[str]:
    """A plug-off command that only records that it ran."""
    return [sys.executable, "-c",
            f"import pathlib; pathlib.Path({str(path)!r}).write_text('cut')"]


async def stop(task: asyncio.Task) -> None:
    task.cancel()
    with contextlib.suppress(asyncio.CancelledError):
        await task


# --------------------------------------------------------------------------- #
# 1. the idle verdict is re-read under the lock
# --------------------------------------------------------------------------- #
async def test_sleep_rechecks_idle_under_the_lock(tmp_path: pathlib.Path) -> None:
    """A request parked between the monitor's verdict and the lock wins."""
    marker = tmp_path / "plug-off"
    gw = make_gateway(tmp_path, plug_off_command=marker_command(marker))
    stub_health(gw, False)
    try:
        assert gw._idle_expired() is True
        gw.active_requests = 1          # parked just after the verdict
        assert await gw.sleep_backend() is False
        assert gw.state == "ready"
        assert not marker.exists(), "the plug was cut with a request parked"
    finally:
        await gw._client.aclose()


async def test_sleep_still_runs_when_nothing_changed(tmp_path: pathlib.Path) -> None:
    """The re-check must not veto a genuinely idle shutdown."""
    marker = tmp_path / "plug-off"
    gw = make_gateway(tmp_path, plug_off_command=marker_command(marker))
    stub_health(gw, False)              # node is gone for good
    try:
        assert await gw.sleep_backend() is True
        assert gw.state == "asleep"
        assert gw.sleeps == 1
        assert marker.exists(), "the plug was never cut"
    finally:
        await gw._client.aclose()


# --------------------------------------------------------------------------- #
# 2. the pre-poweroff wait is cancellable
# --------------------------------------------------------------------------- #
async def test_high_request_cancels_the_plug_off_grace(tmp_path: pathlib.Path) -> None:
    marker = tmp_path / "plug-off"
    gw = make_gateway(tmp_path, plug_off_command=marker_command(marker),
                      plug_off_grace=30.0)
    stub_health(gw, False)              # the node is down: grace is running
    try:
        task = asyncio.create_task(gw.sleep_backend())
        await asyncio.sleep(0.4)
        assert gw.state == "sleeping"
        gw.note_request("high")         # a client wants the node back
        assert await asyncio.wait_for(task, 5.0) is False
        assert gw.state == "ready"
        assert not marker.exists(), "the plug was cut despite a high request"
        assert gw.sleeps == 0
    finally:
        await gw._client.aclose()


async def test_high_request_cancels_the_down_wait(tmp_path: pathlib.Path) -> None:
    marker = tmp_path / "plug-off"
    gw = make_gateway(tmp_path, plug_off_command=marker_command(marker),
                      down_timeout=30.0)
    stub_health(gw, True)               # still answering: the shutdown waits
    try:
        task = asyncio.create_task(gw.sleep_backend())
        await asyncio.sleep(0.4)
        assert gw.state == "sleeping"
        gw.note_request("high")
        assert await asyncio.wait_for(task, 5.0) is False
        assert gw.state == "ready"
        assert not marker.exists(), "the plug was cut despite a high request"
    finally:
        await gw._client.aclose()


async def test_plug_off_refused_when_a_request_arrived(tmp_path: pathlib.Path) -> None:
    """The last gate before the plug: serialized with the wake, and it says no."""
    gw = make_gateway(tmp_path)
    stub_health(gw, False)
    try:
        started = time.monotonic()
        gw.state = "sleeping"
        gw._sleep_started_at = started
        gw.active_requests = 2
        assert await gw._may_cut_plug(started) is False
        assert gw.state == "ready", "the sleep kept ownership after a request"
    finally:
        await gw._client.aclose()


async def test_sleep_never_overwrites_a_wake(tmp_path: pathlib.Path) -> None:
    """A wake that claimed the machine keeps it: no state write of ours lands."""
    gw = make_gateway(tmp_path)
    stub_health(gw, False)
    try:
        started = time.monotonic()
        gw.state = "sleeping"
        gw._sleep_started_at = started
        gw.state = "waking"             # ensure_ready() got there first
        assert await gw._may_cut_plug(started) is False
        assert await gw._end_sleep(started, "ready") is False
        assert await gw._end_sleep(started, "asleep") is False
        assert gw.state == "waking"
        # A claim left over from an older shutdown is stale, not authoritative.
        assert await gw._end_sleep(started + 1.0, "asleep") is False
    finally:
        await gw._client.aclose()


async def test_pre_sleep_guard_still_defers(tmp_path: pathlib.Path) -> None:
    """Preserved behaviour: the guard command can refuse the shutdown."""
    marker = tmp_path / "plug-off"
    gw = make_gateway(tmp_path,
                      pre_sleep_command=[sys.executable, "-c", "raise SystemExit(1)"],
                      pre_sleep_timeout=10.0,
                      plug_off_command=marker_command(marker))
    stub_health(gw, False)
    try:
        assert await gw.sleep_backend() is False
        assert gw.state == "ready"
        assert not marker.exists()
        assert time.monotonic() - gw.last_real_request < 2.0
    finally:
        await gw._client.aclose()


# --------------------------------------------------------------------------- #
# 3. monitor_loop()/note_backend_error() serialize their state writes
# --------------------------------------------------------------------------- #
async def test_monitor_leaves_a_shutdown_alone(tmp_path: pathlib.Path) -> None:
    """The loop used to normalise 'sleeping' to 'asleep' mid-sequence."""
    gw = make_gateway(tmp_path)
    stub_health(gw, False)
    try:
        gw.state = "sleeping"
        gw._sleep_started_at = time.monotonic()
        task = asyncio.create_task(gw.monitor_loop())
        await asyncio.sleep(0.2)        # many monitor ticks
        await stop(task)
        assert gw.state == "sleeping"
        assert gw.asleep_ticks == 0
    finally:
        await gw._client.aclose()


async def test_monitor_reaps_a_stalled_shutdown(tmp_path: pathlib.Path) -> None:
    """A shutdown that never finished is not allowed to wedge the loop."""
    gw = make_gateway(tmp_path, down_timeout=0.0, plug_off_grace=0.0)
    stub_health(gw, False)
    try:
        gw.state = "sleeping"
        gw._sleep_started_at = time.monotonic() - 600.0
        task = asyncio.create_task(gw.monitor_loop())
        await asyncio.sleep(0.15)
        await stop(task)
        assert gw.state == "asleep"
    finally:
        await gw._client.aclose()


async def test_monitor_still_reconciles_an_asleep_node(tmp_path: pathlib.Path) -> None:
    """Preserved behaviour: a node that answers is brought back to 'ready'."""
    gw = make_gateway(tmp_path)
    stub_health(gw, True)
    try:
        gw.state = "asleep"
        gw.asleep_ticks = 3             # the next tick probes health
        task = asyncio.create_task(gw.monitor_loop())
        for _ in range(100):
            await asyncio.sleep(0.01)
            if gw.state == "ready":
                break
        await stop(task)
        assert gw.state == "ready"
        assert gw.asleep_ticks == 0
    finally:
        await gw._client.aclose()


async def test_note_backend_error_takes_the_state_lock(tmp_path: pathlib.Path) -> None:
    gw = make_gateway(tmp_path)
    stub_health(gw, False)
    try:
        await gw._lock.acquire()
        try:
            task = asyncio.create_task(
                gw.note_backend_error(RuntimeError("boom"), "proxy"))
            await asyncio.sleep(0.05)
            assert not task.done(), "state was written without the state lock"
        finally:
            gw._lock.release()
        await asyncio.wait_for(task, 5.0)
        assert gw.state == "asleep"
    finally:
        await gw._client.aclose()


# --------------------------------------------------------------------------- #
# 4. keep_awake() does not read the flag on every call
# --------------------------------------------------------------------------- #
async def test_keep_awake_answers_from_the_mtime_cache(tmp_path: pathlib.Path) -> None:
    gw = make_gateway(tmp_path)
    flag = pathlib.Path(gw.cfg.keepawake_file)
    flag.parent.mkdir(parents=True, exist_ok=True)
    flag.write_text("1\n")
    try:
        assert gw.keep_awake() is True                  # fills the cache
        with patch.object(power.Path, "read_text",
                          side_effect=AssertionError("flag re-read")):
            assert gw.keep_awake() is True              # cached, no read
        # A changed flag still wins; utime makes the stat move on any filesystem,
        # including one whose timestamps are coarser than the two writes.
        flag.write_text("0\n")
        past = time.time() - 30.0
        os.utime(flag, (past, past))
        assert gw.keep_awake() is False
        assert gw.set_keep_awake(True) is True          # write refreshes the cache
        gw.keep_awake_mem = False
        with patch.object(power.Path, "read_text",
                          side_effect=AssertionError("flag re-read")):
            assert gw.keep_awake() is True
    finally:
        await gw._client.aclose()


async def test_keep_awake_cache_ages_out(tmp_path: pathlib.Path) -> None:
    """A rewrite that does not move the stat is still picked up eventually."""
    gw = make_gateway(tmp_path)
    flag = pathlib.Path(gw.cfg.keepawake_file)
    flag.write_text("1\n")
    try:
        assert gw.keep_awake() is True
        flag.write_text("0\n")                          # same size, stat may match
        key, _value, _read_at = gw._keep_awake_file_cache
        gw._keep_awake_file_cache = (key, True, time.monotonic()
                                     - power.KEEP_AWAKE_CACHE_MAX_AGE_S - 1.0)
        assert gw.keep_awake() is False
    finally:
        await gw._client.aclose()


async def test_keep_awake_without_a_flag_file(tmp_path: pathlib.Path) -> None:
    gw = make_gateway(tmp_path, keepawake_file=str(tmp_path / "nested" / "absent"))
    try:
        assert gw.keep_awake() is False
    finally:
        await gw._client.aclose()


# --------------------------------------------------------------------------- #
# 5. adaptive wake polling
# --------------------------------------------------------------------------- #
async def test_wake_poll_starts_tight_then_backs_off(tmp_path: pathlib.Path) -> None:
    assert power.WAKE_POLL_START_S == 0.5
    gw = make_gateway(tmp_path, poll_interval=2.0)
    probes: list[float] = []

    async def _healthy() -> bool:
        probes.append(time.monotonic())
        return False

    gw.healthy = _healthy  # type: ignore[method-assign]
    try:
        started = time.monotonic()
        assert await gw._poll_until_healthy(started + 1.7) is False
    finally:
        await gw._client.aclose()

    assert len(probes) >= 3, probes      # a fixed 2 s poll would probe once
    gaps = [probes[i + 1] - probes[i] for i in range(len(probes) - 1)]
    assert gaps[0] < 0.9, gaps           # first retry is the tight 0.5 s one
    assert gaps == sorted(gaps), gaps    # and it only ever widens
    assert max(gaps) <= 2.05, gaps       # capped at poll_interval


async def test_wake_poll_notices_an_early_answer(tmp_path: pathlib.Path) -> None:
    gw = make_gateway(tmp_path, poll_interval=2.0)
    answers = [False, True]

    async def _healthy() -> bool:
        return answers.pop(0) if answers else True

    gw.healthy = _healthy  # type: ignore[method-assign]
    try:
        started = time.monotonic()
        assert await gw._poll_until_healthy(started + 5.0) is True
        assert time.monotonic() - started < 1.5
    finally:
        await gw._client.aclose()
