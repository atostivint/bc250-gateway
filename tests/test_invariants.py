#!/usr/bin/env python3
"""Deterministic invariant tests for bc250-gateway 0.1.15 scheduling.

Every property below runs against injected datetimes, injected monotonic clocks
and a seeded RNG: no wall clock, no network, no flakiness. A failing seed is
printed with the assertion so the case is reproducible.
"""
from __future__ import annotations

import asyncio
import copy
import math
import pathlib
import random
import sys
import tempfile
import unittest
from datetime import datetime, timedelta, timezone

import httpx
from fastapi.testclient import TestClient

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
import gateway  # noqa: E402

ROOT = pathlib.Path(__file__).resolve().parents[1]
UTC = timezone.utc


def _dt(minute_of_day: int, second: int = 0, micro: int = 0) -> datetime:
    base = datetime(2026, 12, 2, tzinfo=UTC)
    return base + timedelta(minutes=minute_of_day, seconds=second, microseconds=micro)


def _hhmm(minute_of_day: int) -> str:
    return f"{minute_of_day // 60:02d}:{minute_of_day % 60:02d}"


async def _settle(rounds: int = 25) -> None:
    for _ in range(rounds):
        await asyncio.sleep(0)


def _reference_seconds(now: datetime, windows: list[tuple[int, int]]) -> int:
    """Independent reference: walk to the real next opening with datetimes."""
    best: float | None = None
    midnight = now.replace(hour=0, minute=0, second=0, microsecond=0)
    for start, end in windows:
        if start == end:
            continue
        target = midnight + timedelta(minutes=start)
        while target <= now:
            target += timedelta(days=1)
        delta = (target - now).total_seconds()
        if best is None or delta < best:
            best = delta
    if best is None:
        return 60
    return max(1, math.ceil(best))


class TimeWindowInvariantsTest(unittest.TestCase):
    def test_parse_valid_entries(self) -> None:
        self.assertEqual(gateway._parse_time_windows(["22:00-06:00"]), [(1320, 360)])
        self.assertEqual(gateway._parse_time_windows(["00:00-23:59"]), [(0, 1439)])
        self.assertEqual(gateway._parse_time_windows([" 06:30 - 07:15 "]), [(390, 435)])
        self.assertEqual(
            gateway._parse_time_windows(["06:00-07:00", "22:00-06:00"]),
            [(360, 420), (1320, 360)],
        )

    def test_parse_ignores_garbage(self) -> None:
        garbage = [
            "24:00-06:00", "06:00-24:00", "06:60-07:00", "1200-1300", "",
            "22:00", "22:00-06:00-07:00", "aa:bb-cc:dd", "-06:00", "06:00-",
            "6:0-7:0", "06:00:00-07:00", 12, None, ["06:00-07:00"],
        ]
        self.assertEqual(gateway._parse_time_windows(garbage), [])
        self.assertEqual(gateway._parse_time_windows(None), [])
        self.assertEqual(gateway._parse_time_windows("06:00-07:00"), [])
        self.assertEqual(
            gateway._parse_time_windows(["06:00-07:00", "bad", "22:00-06:00"]),
            [(360, 420), (1320, 360)],
        )

    def test_parse_every_minute_of_day(self) -> None:
        for minute in range(1440):
            text = _hhmm(minute)
            self.assertEqual(gateway._parse_time_windows([f"{text}-{text}"]),
                             [(minute, minute)], text)

    def test_parse_roundtrip_every_pair(self) -> None:
        rng = random.Random(20261202)
        for _ in range(300):
            start = rng.randrange(1440)
            end = rng.randrange(1440)
            text = f"{_hhmm(start)}-{_hhmm(end)}"
            self.assertEqual(gateway._parse_time_windows([text]), [(start, end)], text)

    def test_membership_exhaustive_against_painted_arcs(self) -> None:
        rng = random.Random(777)
        for case in range(40):
            windows = [(rng.randrange(1440), rng.randrange(1440))
                       for _ in range(rng.randint(1, 4))]
            painted: set[int] = set()
            for start, end in windows:
                length = (end - start) % 1440
                painted.update((start + i) % 1440 for i in range(length))
            mismatches = [
                minute for minute in range(1440)
                if gateway.is_in_time_windows(minute, windows) != (minute in painted)
            ]
            self.assertEqual(mismatches, [], f"case {case} windows={windows}")

    def test_membership_boundaries(self) -> None:
        night = [(1320, 360)]  # 22:00-06:00
        for minute in (0, 1, 359):
            self.assertTrue(gateway.is_in_time_windows(minute, night), minute)
        for minute in (360, 361, 1319):
            self.assertFalse(gateway.is_in_time_windows(minute, night), minute)
        self.assertFalse(gateway.is_in_time_windows(1319, night))
        self.assertTrue(gateway.is_in_time_windows(1320, night))

        morning = [(360, 420)]  # 06:00-07:00
        self.assertFalse(gateway.is_in_time_windows(359, morning))
        self.assertTrue(gateway.is_in_time_windows(360, morning))
        self.assertTrue(gateway.is_in_time_windows(419, morning))
        self.assertFalse(gateway.is_in_time_windows(420, morning))

    def test_empty_list_is_never_inside(self) -> None:
        self.assertFalse(any(gateway.is_in_time_windows(m, []) for m in range(1440)))

    def test_zero_length_window_is_empty(self) -> None:
        for minutes in range(0, 1440, 37):
            self.assertFalse(gateway.is_in_time_windows(minutes, [(600, 600)]))
        self.assertEqual(gateway.seconds_until_next_window(_dt(600), [(600, 600)]), 60)

    def test_seconds_until_next_window_exhaustive(self) -> None:
        window_sets = [
            [(1320, 360)],
            [(360, 420)],
            [(0, 60), (1320, 360)],
            [(720, 720)],
            [],
        ]
        for windows in window_sets:
            starts = {s for s, e in windows if s != e}
            for minute in range(1440):
                for second in (0, 30, 59):
                    now = _dt(minute, second)
                    got = gateway.seconds_until_next_window(now, windows)
                    msg = f"windows={windows} now={now.isoformat()}"
                    self.assertIsInstance(got, int, msg)
                    self.assertGreaterEqual(got, 1, msg)
                    self.assertLessEqual(got, 86400, msg)
                    self.assertEqual(got, _reference_seconds(now, windows), msg)
                    if starts and not gateway.is_in_time_windows(minute, windows):
                        arrival = now + timedelta(seconds=got)
                        arrival_minute = arrival.hour * 60 + arrival.minute
                        self.assertIn(arrival_minute, starts, msg)
                        self.assertTrue(
                            gateway.is_in_time_windows(arrival_minute, windows), msg)


class SchedulerInvariantsTest(unittest.TestCase):
    def test_randomized_concurrent_workloads(self) -> None:
        for seed in range(1, 9):
            with self.subTest(seed=seed):
                asyncio.run(asyncio.wait_for(self._workload(seed), 30.0))

    async def _workload(self, seed: int) -> None:
        rng = random.Random(seed)
        slots = rng.randint(1, 4)
        low_slots = rng.randint(1, slots)
        park_timeout = rng.choice([0.0, 0.02, 0.05])
        sched = gateway.Scheduler(slots, low_slots, park_timeout)
        violations: list[str] = []

        original_dispatch = sched.dispatch

        def checked_dispatch() -> None:
            low_before = sched.running["low"]
            original_dispatch()
            total = sched.running["high"] + sched.running["low"]
            if total > sched.slot_limit:
                violations.append(f"slot overflow {total}>{sched.slot_limit}")
            if sched.running["low"] > sched.low_slots:
                violations.append(
                    f"low overflow {sched.running['low']}>{sched.low_slots}")
            if sched.running["high"] > sched.slot_limit:
                violations.append(f"high overflow {sched.running['high']}")
            if sched.running["low"] < 0 or sched.running["high"] < 0:
                violations.append("negative running count")
            if sched.running["low"] > low_before and sched.waiting["high"]:
                violations.append("low admitted while a high request waits")

        sched.dispatch = checked_dispatch  # type: ignore[method-assign]

        async def worker(priority: str, hold: float) -> str:
            try:
                ticket = await sched.acquire(priority)
            except gateway.QueueTimeout:
                return "timeout"
            except asyncio.CancelledError:
                return "cancelled"
            try:
                await asyncio.sleep(hold)
                return "done"
            finally:
                ticket.release()

        tasks = []
        for _ in range(48):
            priority = "low" if rng.random() < 0.6 else "high"
            task = asyncio.create_task(worker(priority, rng.uniform(0.0, 0.004)))
            tasks.append(task)
            if rng.random() < 0.12:
                await asyncio.sleep(rng.uniform(0.0, 0.001))
                task.cancel()
        results = await asyncio.gather(*tasks, return_exceptions=True)
        for result in results:
            if isinstance(result, BaseException) and not isinstance(
                    result, asyncio.CancelledError):
                raise AssertionError(f"seed {seed}: unexpected {result!r}")

        self.assertEqual(violations, [], f"seed {seed}")
        self.assertEqual(sched.running, {"high": 0, "low": 0},
                         f"seed {seed}: leaked slot")
        self.assertEqual(len(sched.waiting["high"]), 0, f"seed {seed}")
        self.assertEqual(len(sched.waiting["low"]), 0, f"seed {seed}")

    def test_strict_priority_under_contention(self) -> None:
        asyncio.run(asyncio.wait_for(self._priority_scenario(), 20.0))

    async def _priority_scenario(self) -> None:
        sched = gateway.Scheduler(2, 2, 0.0)
        order: list[str] = []
        low1 = await sched.acquire("low")
        low2 = await sched.acquire("low")
        self.assertEqual(sched.running, {"high": 0, "low": 2})

        async def take(priority: str) -> gateway.Ticket:
            ticket = await sched.acquire(priority)
            order.append(priority)
            return ticket

        high_tasks = [asyncio.create_task(take("high")) for _ in range(3)]
        low_tasks = [asyncio.create_task(take("low")) for _ in range(2)]
        await _settle()
        self.assertEqual(order, [])
        self.assertEqual(len(sched.waiting["high"]), 3)
        self.assertEqual(len(sched.waiting["low"]), 2)

        low1.release()
        await _settle()
        self.assertEqual(order, ["high"])
        low2.release()
        await _settle()
        self.assertEqual(order, ["high", "high"])
        self.assertEqual(sched.running, {"high": 2, "low": 0})
        self.assertEqual(len(sched.waiting["low"]), 2)

        first_high = high_tasks[0].result()
        first_high.release()
        await _settle()
        self.assertEqual(order, ["high", "high", "high"])
        second_high = high_tasks[1].result()
        second_high.release()
        await _settle()
        self.assertEqual(order, ["high", "high", "high", "low"])
        self.assertEqual(sched.running, {"high": 1, "low": 1})

        third_high = high_tasks[2].result()
        third_high.release()
        await _settle()
        self.assertEqual(order, ["high", "high", "high", "low", "low"])
        self.assertEqual(sched.running, {"high": 0, "low": 2})

        low_tasks[0].result().release()
        low_tasks[1].result().release()
        await _settle()
        self.assertEqual(sched.running, {"high": 0, "low": 0})
        self.assertEqual(len(sched.waiting["high"]), 0)
        self.assertEqual(len(sched.waiting["low"]), 0)

    def test_cancelled_waiter_never_leaks_a_slot(self) -> None:
        asyncio.run(asyncio.wait_for(self._cancel_waiter(), 20.0))

    async def _cancel_waiter(self) -> None:
        sched = gateway.Scheduler(1, 1, 0.0)
        held = await sched.acquire("high")
        parker = asyncio.create_task(sched.acquire("low"))
        await _settle()
        self.assertEqual(sched.snapshot()["waiting_low"], 1)
        parker.cancel()
        with self.assertRaises(asyncio.CancelledError):
            await parker
        self.assertEqual(sched.snapshot()["waiting_low"], 0)
        self.assertEqual(sched.running, {"high": 1, "low": 0})
        held.release()
        await _settle()
        self.assertEqual(sched.running, {"high": 0, "low": 0})
        self.assertEqual(len(sched.waiting["high"]), 0)
        self.assertEqual(len(sched.waiting["low"]), 0)

    def test_park_timeout_never_leaks_a_slot(self) -> None:
        asyncio.run(asyncio.wait_for(self._park_timeout(), 20.0))

    async def _park_timeout(self) -> None:
        sched = gateway.Scheduler(1, 1, 0.02)
        held = await sched.acquire("high")
        with self.assertRaises(gateway.QueueTimeout):
            await sched.acquire("low")
        self.assertEqual(sched.snapshot()["waiting_low"], 0)
        self.assertEqual(sched.running, {"high": 1, "low": 0})
        held.release()
        ticket = await sched.acquire("low")
        self.assertTrue(ticket.granted)
        ticket.release()
        self.assertEqual(sched.running, {"high": 0, "low": 0})
        self.assertEqual(len(sched.waiting["low"]), 0)

def _reference_admission(cfg, state, override, entered_before, forced_until,
                         now_dt, now_mono):
    """Independent model of the documented precedence; used as a differential."""
    if state == "ready" and cfg.low_allow_when_awake:
        return True, 0, "opportunistic"
    if override is not None:
        off_peak = override
    elif cfg.low_allowed_hours:
        off_peak = gateway.is_in_time_windows(
            now_dt.hour * 60 + now_dt.minute, cfg.low_allowed_hours)
    else:
        off_peak = True
    if not off_peak:
        retry = (gateway.seconds_until_next_window(now_dt, cfg.low_allowed_hours)
                 if cfg.low_allowed_hours else 60)
        return False, max(1, retry), "outside_off_peak"
    delay = cfg.low_batch_delay_s
    window = cfg.low_batch_window_s
    interval = cfg.low_batch_interval_s
    if delay > 0 or window > 0:
        if now_mono < forced_until:
            return True, 0, "batch_forced"
        elapsed = max(0.0, now_mono - (now_mono if entered_before is None
                                       else entered_before))
        if interval > 0:
            pos = elapsed % interval
            if delay <= pos < delay + window:
                return True, 0, "batch_open"
            wait = delay - pos if pos < delay else interval - pos + delay
        else:
            if delay <= elapsed < delay + window:
                return True, 0, "batch_open"
            wait = delay - elapsed if elapsed < delay else 60.0
        return False, max(1, math.ceil(wait)), "batch_waiting"
    return True, 0, "off_peak"


class LowAdmissionStateMachineTest(unittest.TestCase):
    def test_randomized_states_match_reference(self) -> None:
        asyncio.run(asyncio.wait_for(self._state_machine(), 60.0))

    async def _state_machine(self) -> None:
        rng = random.Random(20261202)
        gw = gateway.Gateway(gateway.Config())
        valid = {"opportunistic", "override", "outside_off_peak", "batch_forced",
                 "batch_open", "batch_waiting", "off_peak"}
        try:
            for case in range(600):
                windows = []
                if rng.random() < 0.65:
                    for _ in range(rng.randint(0, 3)):
                        windows.append((rng.randrange(1440), rng.randrange(1440)))
                batching = rng.random() < 0.55
                delay = rng.choice([0.0, 1.0, 30.0, 120.0]) if batching else 0.0
                window = rng.choice([0.0, 5.0, 60.0, 300.0]) if batching else 0.0
                interval = rng.choice([0.0, 0.0, 600.0, 3600.0]) if batching else 0.0
                cfg = gateway.Config(
                    low_allowed_hours=windows,
                    low_allow_when_awake=rng.random() < 0.5,
                    low_batch_delay_s=delay,
                    low_batch_window_s=window,
                    low_batch_interval_s=interval,
                )
                gw.cfg = cfg
                state = rng.choice(["ready", "asleep", "waking", "sleeping"])
                gw.state = state
                now_mono = rng.uniform(1000.0, 9000.0)
                now_dt = _dt(rng.randrange(1440), second=rng.randrange(60))
                override = rng.choice([None, None, True, False])
                gw.off_peak_override = override
                gw.low_batch_forced_until = (
                    now_mono + rng.uniform(0.5, 600.0) if rng.random() < 0.25
                    else now_mono - rng.uniform(0.0, 600.0)
                )
                gw.off_peak_entered_at = (
                    None if rng.random() < 0.5
                    else now_mono - rng.uniform(0.0, 7200.0)
                )
                entered_before = gw.off_peak_entered_at
                forced_before = gw.low_batch_forced_until
                msg = (f"case {case} state={state} override={override} "
                       f"windows={windows} delay={delay} window={window} "
                       f"interval={interval} entered={entered_before} "
                       f"now={now_mono:.3f}/{now_dt.isoformat()}")

                got = await gw.check_low_admission(now_dt, now_mono)
                self.assertEqual(
                    got,
                    _reference_admission(cfg, state, override, entered_before,
                                         forced_before, now_dt, now_mono),
                    msg,
                )
                allowed, retry, reason = got
                self.assertIn(reason, valid, msg)
                self.assertIsInstance(allowed, bool, msg)
                self.assertIsInstance(retry, int, msg)
                self.assertEqual(retry == 0, allowed, msg)
                if not allowed:
                    self.assertGreaterEqual(retry, 1, msg)

                if state == "ready" and cfg.low_allow_when_awake:
                    self.assertEqual(gw.off_peak_entered_at, entered_before, msg)
                elif reason == "outside_off_peak":
                    self.assertIsNone(gw.off_peak_entered_at, msg)
                else:
                    self.assertEqual(
                        gw.off_peak_entered_at,
                        now_mono if entered_before is None else entered_before,
                        msg,
                    )

                again = await gw.check_low_admission(now_dt, now_mono)
                self.assertEqual(again, got, msg + " (not deterministic)")
        finally:
            await gw._client.aclose()

    def test_precedence_and_transitions(self) -> None:
        asyncio.run(asyncio.wait_for(self._precedence(), 20.0))

    async def _precedence(self) -> None:
        gw = gateway.Gateway(gateway.Config(
            low_allowed_hours=[(1320, 360)],
            low_allow_when_awake=False,
        ))
        try:
            self.assertEqual(await gw.check_low_admission(_dt(720), 100.0),
                             (False, 36000, "outside_off_peak"))
            self.assertIsNone(gw.off_peak_entered_at)

            self.assertEqual(await gw.check_low_admission(_dt(1380), 200.0),
                             (True, 0, "off_peak"))
            self.assertEqual(gw.off_peak_entered_at, 200.0)
            await gw.check_low_admission(_dt(1380), 260.0)
            self.assertEqual(gw.off_peak_entered_at, 200.0)

            gw.off_peak_override = True
            self.assertEqual(await gw.check_low_admission(_dt(720), 300.0),
                             (True, 0, "off_peak"))
            self.assertEqual(gw.off_peak_entered_at, 200.0)

            gw.off_peak_override = False
            self.assertEqual(await gw.check_low_admission(_dt(1380), 400.0),
                             (False, 82800, "outside_off_peak"))
            self.assertIsNone(gw.off_peak_entered_at)

            gw.off_peak_override = None
            self.assertEqual(await gw.check_low_admission(_dt(1380), 500.0),
                             (True, 0, "off_peak"))
            self.assertEqual(gw.off_peak_entered_at, 500.0)

            gw.state = "ready"
            gw.cfg.low_allow_when_awake = True
            self.assertEqual(await gw.check_low_admission(_dt(720), 600.0),
                             (True, 0, "opportunistic"))
            self.assertEqual(gw.off_peak_entered_at, 500.0)
        finally:
            await gw._client.aclose()

    def test_batch_windows(self) -> None:
        asyncio.run(asyncio.wait_for(self._batch(), 20.0))

    async def _batch(self) -> None:
        single = gateway.Gateway(gateway.Config(
            low_allow_when_awake=False,
            low_batch_delay_s=60.0,
            low_batch_window_s=30.0,
            low_batch_interval_s=0.0,
        ))
        single.off_peak_entered_at = 1000.0
        repeating = gateway.Gateway(gateway.Config(
            low_allow_when_awake=False,
            low_batch_delay_s=10.0,
            low_batch_window_s=5.0,
            low_batch_interval_s=100.0,
        ))
        repeating.off_peak_entered_at = 0.0
        try:
            self.assertEqual(await single.check_low_admission(_dt(720), 1020.0),
                             (False, 40, "batch_waiting"))
            self.assertEqual(await single.check_low_admission(_dt(720), 1060.0),
                             (True, 0, "batch_open"))
            self.assertEqual(await single.check_low_admission(_dt(720), 1089.0),
                             (True, 0, "batch_open"))
            self.assertEqual(await single.check_low_admission(_dt(720), 1090.0),
                             (False, 60, "batch_waiting"))
            single.low_batch_forced_until = 1200.0
            self.assertEqual(await single.check_low_admission(_dt(720), 1100.0),
                             (True, 0, "batch_forced"))

            self.assertEqual(await repeating.check_low_admission(_dt(720), 5.0),
                             (False, 5, "batch_waiting"))
            self.assertEqual(await repeating.check_low_admission(_dt(720), 12.0),
                             (True, 0, "batch_open"))
            self.assertEqual(await repeating.check_low_admission(_dt(720), 20.0),
                             (False, 90, "batch_waiting"))
            self.assertEqual(await repeating.check_low_admission(_dt(720), 110.0),
                             (True, 0, "batch_open"))
        finally:
            await single._client.aclose()
            await repeating._client.aclose()

def _reference_apply(cfg, path, payload):
    """Independent model of apply_reasoning_defaults, used as a differential."""
    if path != "v1/chat/completions" or not isinstance(payload, dict):
        return False
    model = payload.get("model")
    if not isinstance(model, str):
        return False
    changed = False
    if model in cfg.reasoning_chat_template_disable:
        ctk = payload.get("chat_template_kwargs")
        if ctk is None:
            payload["chat_template_kwargs"] = {"enable_thinking": False}
            changed = True
        elif isinstance(ctk, dict) and "enable_thinking" not in ctk:
            ctk["enable_thinking"] = False
            changed = True
    if model in cfg.reasoning_effort_disable and "reasoning_effort" not in payload:
        payload["reasoning_effort"] = "disabled"
        changed = True
    return changed


class ReasoningDefaultsInvariantsTest(unittest.TestCase):
    def test_randomized_differential(self) -> None:
        rng = random.Random(4242)
        cfg = gateway.Config(
            reasoning_chat_template_disable={"m-think", "m-both"},
            reasoning_effort_disable={"m-effort", "m-both"},
        )
        models = ["m-think", "m-effort", "m-both", "m-plain", ""]
        ctk_choices = [
            {"enable_thinking": True},
            {"enable_thinking": False},
            {"other": 1},
            {},
            None,
            ["not", "a", "dict"],
            "nope",
        ]
        for case in range(500):
            payload: dict = {}
            if rng.random() < 0.9:
                payload["model"] = rng.choice(models)
            if rng.random() < 0.55:
                payload["chat_template_kwargs"] = copy.deepcopy(rng.choice(ctk_choices))
            if rng.random() < 0.5:
                payload["reasoning_effort"] = rng.choice(
                    ["low", "high", None, "disabled"])
            path = rng.choice(["v1/chat/completions", "v1/completions", "health"])
            body = copy.deepcopy(payload)
            reference_body = copy.deepcopy(payload)
            got = gateway.apply_reasoning_defaults(cfg, path, body)
            expected = _reference_apply(cfg, path, reference_body)
            msg = f"case {case} path={path} payload={payload!r}"
            self.assertEqual(got, expected, msg)
            self.assertEqual(body, reference_body, msg)
            self.assertEqual(got, body != payload, msg)
            self.assertIsInstance(got, bool, msg)

    def test_explicit_fields_are_never_overwritten(self) -> None:
        cfg = gateway.Config(
            reasoning_chat_template_disable={"m"},
            reasoning_effort_disable={"m"},
        )
        payload = {
            "model": "m",
            "chat_template_kwargs": {"enable_thinking": True},
            "reasoning_effort": "low",
        }
        self.assertFalse(gateway.apply_reasoning_defaults(cfg, "v1/chat/completions", payload))
        self.assertEqual(payload["chat_template_kwargs"], {"enable_thinking": True})
        self.assertEqual(payload["reasoning_effort"], "low")

    def test_non_dict_and_missing_model_are_untouched(self) -> None:
        cfg = gateway.Config(
            reasoning_chat_template_disable={"m"},
            reasoning_effort_disable={"m"},
        )
        for payload in (None, [], ["m"], "m", 3, {"messages": []}, {"model": 3},
                        {"model": None}):
            before = copy.deepcopy(payload)
            self.assertFalse(
                gateway.apply_reasoning_defaults(cfg, "v1/chat/completions", payload),
                repr(payload),
            )
            self.assertEqual(payload, before, repr(payload))

    def test_idempotent(self) -> None:
        cfg = gateway.Config(
            reasoning_chat_template_disable={"m"},
            reasoning_effort_disable={"m"},
        )
        payload: dict = {"model": "m"}
        self.assertTrue(gateway.apply_reasoning_defaults(cfg, "v1/chat/completions", payload))
        self.assertEqual(payload["chat_template_kwargs"], {"enable_thinking": False})
        self.assertEqual(payload["reasoning_effort"], "disabled")
        self.assertFalse(gateway.apply_reasoning_defaults(cfg, "v1/chat/completions", payload))
        self.assertEqual(payload["chat_template_kwargs"], {"enable_thinking": False})
        self.assertEqual(payload["reasoning_effort"], "disabled")


def _reference_idle_timeout(cfg, gw, hour):
    timeout = cfg.idle_timeout
    if (cfg.low_idle_timeout > 0
            and gw.last_low_request >= gw.ready_since
            and gw.last_high_request < gw.ready_since):
        timeout = cfg.low_idle_timeout
    if cfg.night_idle_timeout > 0 and cfg.night_hours is not None:
        start, end = cfg.night_hours
        in_night = (start <= hour < end) if start <= end else (
            hour >= start or hour < end)
        if in_night:
            timeout = min(timeout, cfg.night_idle_timeout)
    return timeout


class EffectiveIdleTimeoutInvariantsTest(unittest.TestCase):
    def test_randomized_against_reference(self) -> None:
        rng = random.Random(31337)
        gw = gateway.Gateway(gateway.Config())
        for case in range(300):
            cfg = gateway.Config(
                idle_timeout=rng.choice([60.0, 900.0, 1800.0]),
                low_idle_timeout=rng.choice([0.0, 120.0, 600.0]),
                night_idle_timeout=rng.choice([0.0, 300.0, 1800.0]),
                night_hours=rng.choice([
                    None, (0, 7), (23, 7), (22, 6), (8, 8), (12, 14),
                ]),
            )
            gw.cfg = cfg
            gw.ready_since = rng.choice([0.0, 100.0, 1000.0])
            gw.last_low_request = gw.ready_since + rng.choice([-50.0, 0.0, 10.0])
            gw.last_high_request = gw.ready_since + rng.choice([-50.0, -1.0, 10.0])
            values = [gw.effective_idle_timeout(local_hour=hour)
                      for hour in range(24)]
            for hour, value in enumerate(values):
                msg = (f"case {case} hour={hour} idle={cfg.idle_timeout} "
                       f"low={cfg.low_idle_timeout} night={cfg.night_idle_timeout} "
                       f"hours={cfg.night_hours}")
                self.assertEqual(value, _reference_idle_timeout(cfg, gw, hour), msg)
                self.assertLessEqual(
                    value, max(cfg.idle_timeout, cfg.low_idle_timeout), msg)
                self.assertGreater(value, 0.0, msg)
            if cfg.night_hours is None:
                self.assertEqual(len(set(values)), 1,
                                 f"case {case}: night_hours None changed the timeout")
        asyncio.run(gw._client.aclose())

    def test_low_traffic_and_night_windows(self) -> None:
        cfg = gateway.Config(
            idle_timeout=900.0,
            low_idle_timeout=180.0,
            night_idle_timeout=300.0,
            night_hours=(23, 7),
        )
        gw = gateway.Gateway(cfg)
        gw.ready_since = 100.0
        gw.last_high_request = 50.0
        gw.last_low_request = 120.0
        self.assertEqual(gw.effective_idle_timeout(local_hour=14), 180.0)
        self.assertEqual(gw.effective_idle_timeout(local_hour=2), 180.0)

        gw.last_high_request = 130.0
        self.assertEqual(gw.effective_idle_timeout(local_hour=14), 900.0)
        self.assertEqual(gw.effective_idle_timeout(local_hour=23), 300.0)
        self.assertEqual(gw.effective_idle_timeout(local_hour=0), 300.0)
        self.assertEqual(gw.effective_idle_timeout(local_hour=6), 300.0)
        self.assertEqual(gw.effective_idle_timeout(local_hour=7), 900.0)
        self.assertEqual(gw.effective_idle_timeout(local_hour=22), 900.0)

    def test_non_wrapping_window(self) -> None:
        cfg = gateway.Config(night_idle_timeout=120.0, night_hours=(12, 14))
        gw = gateway.Gateway(cfg)
        self.assertEqual(gw.effective_idle_timeout(local_hour=11), cfg.idle_timeout)
        self.assertEqual(gw.effective_idle_timeout(local_hour=12), 120.0)
        self.assertEqual(gw.effective_idle_timeout(local_hour=13), 120.0)
        self.assertEqual(gw.effective_idle_timeout(local_hour=14), cfg.idle_timeout)


class ConfigLoadTest(unittest.TestCase):
    def test_defaults_keep_the_old_behaviour(self) -> None:
        cfg = gateway.Config()
        self.assertEqual(cfg.low_allowed_hours, [])
        self.assertTrue(cfg.low_allow_when_awake)
        self.assertEqual(cfg.low_ha_allowed_states, {"on"})
        self.assertEqual(cfg.low_ha_cache_s, 60.0)
        self.assertEqual(
            (cfg.low_batch_delay_s, cfg.low_batch_window_s, cfg.low_batch_interval_s),
            (0.0, 0.0, 0.0),
        )

    def test_queue_section_is_parsed(self) -> None:
        toml_text = (
            "[queue]\n"
            "low_allowed_hours = [\"22:00-06:00\", \"bogus\"]\n"
            "low_allow_when_awake = false\n"
            "low_ha_url = \"http://ha.local:8123/\"\n"
            "low_ha_entity = \"input_boolean.off_peak\"\n"
            "low_ha_token_env = \"MY_TOKEN\"\n"
            "low_ha_allowed_states = [\"ON\", \"true\"]\n"
            "low_ha_cache_s = 12.5\n"
            "low_batch_delay_s = 30\n"
            "low_batch_window_s = 10\n"
            "low_batch_interval_s = 3600\n"
        )
        with tempfile.TemporaryDirectory() as tmp:
            path = pathlib.Path(tmp) / "config.toml"
            path.write_text(toml_text, encoding="utf-8")
            cfg = gateway.Config.load(str(path))
        self.assertEqual(cfg.low_allowed_hours, [(1320, 360)])
        self.assertFalse(cfg.low_allow_when_awake)
        self.assertEqual(cfg.low_ha_url, "http://ha.local:8123")
        self.assertEqual(cfg.low_ha_entity, "input_boolean.off_peak")
        self.assertEqual(cfg.low_ha_token_env, "MY_TOKEN")
        self.assertEqual(cfg.low_ha_allowed_states, {"on", "true"})
        self.assertEqual(cfg.low_ha_cache_s, 12.5)
        self.assertEqual(cfg.low_batch_delay_s, 30.0)
        self.assertEqual(cfg.low_batch_window_s, 10.0)
        self.assertEqual(cfg.low_batch_interval_s, 3600.0)

    def test_example_config_loads(self) -> None:
        cfg = gateway.Config.load(str(ROOT / "config.example.toml"))
        self.assertEqual(cfg.low_allowed_hours, [])
        self.assertTrue(cfg.low_allow_when_awake)
        self.assertEqual(cfg.low_ha_allowed_states, {"on"})
        self.assertEqual(
            (cfg.low_batch_delay_s, cfg.low_batch_window_s, cfg.low_batch_interval_s),
            (0.0, 0.0, 0.0),
        )


class SchedulingWiringTest(unittest.TestCase):
    """The HTTP contract of the off-peak gate, driven through the real app."""

    def test_low_deferred_then_admitted(self) -> None:
        seen: list[str] = []

        async def handler(request: httpx.Request) -> httpx.Response:
            seen.append(request.url.path)
            if request.url.path == "/health":
                return httpx.Response(200, json={"status": "ok"})
            return httpx.Response(200, json={"id": "ok", "choices": []})

        cfg = gateway.Config(low_allow_when_awake=False)
        gw = gateway.Gateway(cfg)
        gw.state = "ready"
        gw._models_cache = {"data": [{"id": "m"}]}
        gw._client = httpx.AsyncClient(transport=httpx.MockTransport(handler))
        app = gateway.build_app(gw)

        with TestClient(app) as client:
            self.assertEqual(
                client.post("/admin/off-peak", json={"active": False}).json(),
                {"off_peak_override": False},
            )
            deferred = client.post(
                "/v1/chat/completions",
                headers={"X-BC250-Priority": "low"},
                json={"model": "m", "messages": []},
            )
            self.assertEqual(deferred.status_code, 503)
            error = deferred.json()["error"]
            self.assertEqual(error["type"], "off_peak_deferred")
            self.assertIn("outside_off_peak", error["message"])
            self.assertGreaterEqual(error["retry_after_s"], 1)
            self.assertEqual(deferred.headers["retry-after"],
                             str(error["retry_after_s"]))
            self.assertEqual(deferred.headers["x-bc250-state"], "ready")
            self.assertEqual(gw.low_deferred_rejects, 1)
            self.assertEqual(gw.requests_by_priority["low"], 0)
            self.assertNotIn("/v1/chat/completions", seen)

            high = client.post("/v1/chat/completions",
                               json={"model": "m", "messages": []})
            self.assertEqual(high.status_code, 200)
            self.assertEqual(gw.requests_by_priority["high"], 1)

            status = client.get("/admin/status").json()
            for key in ("off_peak", "off_peak_source", "off_peak_override",
                        "low_batch_open", "low_retry_after_s",
                        "low_deferred_rejects"):
                self.assertIn(key, status)
            self.assertEqual(status["off_peak_source"], "override")
            self.assertEqual(status["off_peak_override"], False)
            self.assertEqual(status["low_deferred_rejects"], 1)
            self.assertGreaterEqual(status["low_retry_after_s"], 1)

            self.assertEqual(
                client.post("/admin/off-peak", json={"active": True}).json(),
                {"off_peak_override": True},
            )
            admitted = client.post(
                "/v1/chat/completions",
                headers={"X-BC250-Priority": "low"},
                json={"model": "m", "messages": []},
            )
            self.assertEqual(admitted.status_code, 200)
            self.assertEqual(gw.requests_by_priority["low"], 1)
            self.assertIn("/v1/chat/completions", seen)

            forced = client.post("/admin/low-batch/open",
                                 json={"duration_s": 30}).json()
            self.assertGreater(forced["low_batch_forced_until_s"], 0)
            self.assertLessEqual(forced["low_batch_forced_until_s"], 30)
            self.assertTrue(client.get("/admin/status").json()["low_batch_open"])

            metrics = client.get("/metrics").text
            self.assertIn("bc250_gateway_low_deferred_rejects_total 1", metrics)
            self.assertIn("bc250_gateway_off_peak 1", metrics)

            self.assertEqual(
                client.post("/admin/off-peak", json={"active": None}).json(),
                {"off_peak_override": None},
            )
            self.assertIsNone(client.get("/admin/status").json()["off_peak_override"])

        asyncio.run(gw._client.aclose())

    def test_admin_endpoints_require_a_high_key(self) -> None:
        async def handler(request: httpx.Request) -> httpx.Response:
            return httpx.Response(404)

        cfg = gateway.Config(clients=[
            gateway.Client(name="hi", key="k-hi", priority="high"),
            gateway.Client(name="lo", key="k-lo", priority="low"),
        ])
        gw = gateway.Gateway(cfg)
        gw._client = httpx.AsyncClient(transport=httpx.MockTransport(handler))
        app = gateway.build_app(gw)
        paths = ("/admin/off-peak", "/admin/low-batch/open")
        with TestClient(app) as client:
            for path in paths:
                self.assertEqual(
                    client.post(path, json={"active": True}).status_code, 401, path)
                self.assertEqual(
                    client.post(path, json={"active": True},
                                headers={"Authorization": "Bearer nope"}).status_code,
                    401, path)
                self.assertEqual(
                    client.post(path, json={"active": True},
                                headers={"Authorization": "Bearer k-lo"}).status_code,
                    403, path)
                self.assertEqual(
                    client.post(path, json={"active": True},
                                headers={"Authorization": "Bearer k-hi"}).status_code,
                    200, path)
            payload = client.get("/admin/status",
                                 headers={"Authorization": "Bearer k-hi"}).text
            self.assertNotIn("k-hi", payload)
            self.assertNotIn("k-lo", payload)
        asyncio.run(gw._client.aclose())

    def test_off_peak_admin_accepts_null_and_strings(self) -> None:
        async def handler(request: httpx.Request) -> httpx.Response:
            return httpx.Response(404)

        gw = gateway.Gateway(gateway.Config())
        gw._client = httpx.AsyncClient(transport=httpx.MockTransport(handler))
        app = gateway.build_app(gw)
        with TestClient(app) as client:
            for value, expected in ((True, True), ("false", False),
                                    ("auto", None), (None, None)):
                response = client.post("/admin/off-peak", json={"active": value})
                self.assertEqual(response.status_code, 200, value)
                self.assertEqual(response.json(), {"off_peak_override": expected})
                self.assertEqual(gw.off_peak_override, expected)
                if expected:
                    self.assertIsNotNone(gw.off_peak_entered_at)
                else:
                    self.assertIsNone(gw.off_peak_entered_at)
            self.assertEqual(
                client.post("/admin/off-peak", json={"active": "maybe"}).status_code,
                400,
            )
            self.assertEqual(
                client.post("/admin/low-batch/open",
                            json={"duration_s": "long"}).status_code,
                400,
            )
        asyncio.run(gw._client.aclose())


class LowWakeAndParkTimeoutTest(unittest.TestCase):
    """Régressions de la revue du 2026-12-05 : réveil inutile, park_timeout infini."""

    def test_low_queue_timeout_never_wakes_the_backend(self) -> None:
        asyncio.run(asyncio.wait_for(self._low_queue_timeout_never_wakes(), 20.0))

    async def _low_queue_timeout_never_wakes(self) -> None:
        cfg = gateway.Config(backend_slots=1, low_slots=1, park_timeout=0.05)
        gw = gateway.Gateway(cfg)
        gw._models_cache = {"data": [{"id": "m"}]}
        gw.state = "asleep"
        wake_calls: list[int] = []

        async def fake_ensure_ready() -> bool:
            wake_calls.append(1)
            return True

        gw.ensure_ready = fake_ensure_ready  # type: ignore[method-assign]

        async def handler(request: httpx.Request) -> httpx.Response:
            return httpx.Response(200, json={"id": "ok", "choices": []})

        gw._client = httpx.AsyncClient(transport=httpx.MockTransport(handler))
        app = gateway.build_app(gw)
        held = await gw.sched.acquire("high")   # le seul créneau est occupé
        try:
            async with httpx.AsyncClient(
                transport=httpx.ASGITransport(app=app),
                base_url="http://gateway",
            ) as client:
                response = await client.post(
                    "/v1/chat/completions",
                    headers={"X-BC250-Priority": "low"},
                    json={"model": "m", "messages": []},
                )
        finally:
            held.release()
            await gw._client.aclose()
        self.assertEqual(response.status_code, 429, response.text)
        self.assertEqual(response.json()["error"]["type"], "queue_timeout")
        self.assertEqual(wake_calls, [],
                         "un low qui expire dans la file ne doit pas réveiller")
        self.assertEqual(gw.wakes, 0)
        self.assertEqual(gw.sched.snapshot()["waiting_low"], 0)
        self.assertEqual(gw.sched.snapshot()["running_low"], 0)

    def test_zero_park_timeout_is_clamped_when_a_low_client_exists(self) -> None:
        toml_text = (
            "[gateway]\n"
            "[[gateway.clients]]\n"
            'name = "insight"\n'
            'key = "sk-low"\n'
            'priority = "low"\n'
            "[queue]\n"
            "backend_slots = 1\n"
            "park_timeout = 0\n"
        )
        with tempfile.TemporaryDirectory() as tmp:
            path = pathlib.Path(tmp) / "config.toml"
            path.write_text(toml_text, encoding="utf-8")
            cfg = gateway.Config.load(str(path))
        self.assertEqual(cfg.park_timeout, gateway.MIN_LOW_PARK_TIMEOUT_S)
        clamped = gateway.Gateway(cfg)
        high_only = gateway.Gateway(gateway.Config(backend_slots=1, park_timeout=0.0))
        queue_off = gateway.Gateway(gateway.Config(park_timeout=0.0))
        try:
            self.assertEqual(clamped.sched.park_timeout, gateway.MIN_LOW_PARK_TIMEOUT_S)
            # Aucun client low : 0 garde son sens historique (attente illimitée).
            self.assertEqual(high_only.sched.park_timeout, 0.0)
            # File désactivée : la valeur reste intacte, elle ne sert à rien.
            self.assertEqual(queue_off.sched.park_timeout, 0.0)
            high_client_only = gateway.Config(
                backend_slots=1, park_timeout=0.0,
                clients=[gateway.Client(name="elekt", key="k-hi")])
            self.assertEqual(high_client_only.resolved_park_timeout(), 0.0)
        finally:
            for instance in (clamped, high_only, queue_off):
                asyncio.run(instance._client.aclose())

    def test_low_batch_window_is_bounded_by_its_interval(self) -> None:
        toml_text = (
            "[queue]\n"
            "low_batch_window_s = 900\n"
            "low_batch_interval_s = 600\n"
            "park_timeout = 0\n"
        )
        with tempfile.TemporaryDirectory() as tmp:
            path = pathlib.Path(tmp) / "config.toml"
            path.write_text(toml_text, encoding="utf-8")
            cfg = gateway.Config.load(str(path))
        self.assertEqual(cfg.low_batch_window_s, 600.0)
        self.assertEqual(cfg.low_batch_interval_s, 600.0)
        self.assertEqual(cfg.park_timeout, 0.0)


if __name__ == "__main__":
    unittest.main(verbosity=2)
