"""O9: opt-in per-model slots, plus the production wiring of the O5 affinity.

Two things are checked here:

* `[queue] model_slots` lets a model declared by the operator (one the backend
  really serves with `--parallel N`) hold `N` slots at once, while every other
  model keeps one and the slots of the previous model drain before the next
  model is admitted. With no entry, admission stays exactly what it was: a
  global `backend_slots` count, never a guess at parallelism.
* the O5 affinity is actually wired in production: the gateway builds its
  scheduler through `Scheduler.from_config()`, the proxy hands the requested
  model to `acquire()`, and a served request records the model the backend now
  holds in VRAM.

pytest collects these directly (tests/conftest.py runs bare coroutine tests).
"""

from __future__ import annotations

import asyncio
import sys
from pathlib import Path

import httpx

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import config
import gateway
import proxy
import scheduler

ROOT = Path(__file__).resolve().parent.parent


async def _settle() -> None:
    for _ in range(8):
        await asyncio.sleep(0)


def _park(sched: scheduler.Scheduler, model: str | None, priority: str = "high") -> scheduler.Ticket:
    """A parked ticket, as `acquire()` would have left it in the queue."""
    ticket = scheduler.Ticket(sched, priority, model)
    ticket.future = asyncio.get_running_loop().create_future()
    sched._enqueue(ticket)
    return ticket


def _make_gateway(slot_limit: int = 0, model_slots: dict[str, int] | None = None,
                  **kwargs) -> gateway.Gateway:
    gw = gateway.Gateway(gateway.Config(backend_slots=slot_limit,
                                        model_slots=model_slots or {}, **kwargs))
    gw.state = "ready"
    return gw


def _sse_handler(body: bytes = b'data: {"ok":1}\n\ndata: [DONE]\n\n'):
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, headers={"content-type": "text/event-stream"},
                              stream=httpx.ByteStream(body))

    return handler


# --------------------------------------------------------------------------- #
# configuration
# --------------------------------------------------------------------------- #
def test_model_slots_is_empty_by_default() -> None:
    """No model is put in parallel unless the operator declares it."""
    defaults = config.Config()
    assert defaults.model_slots == {}

    example = config.Config.load(str(ROOT / "config.example.toml"))
    assert example.model_slots == {}, "the shipped example must stay opt-in"
    assert scheduler.Scheduler.from_config(example).per_model_slots is False


def test_model_slots_is_parsed_and_only_where_it_widens(tmp_path: Path) -> None:
    path = tmp_path / "config.toml"
    path.write_text(
        "[queue]\n"
        "backend_slots = 4\n"
        'model_slots = { "qwen3-32b" = 2, "not-a-number" = "x", "one" = 1 }\n',
        encoding="utf-8",
    )
    cfg = config.Config.load(str(path))
    # A value below 2 widens nothing (one slot is the default of every model) and
    # a non-number is a typo: neither may switch the queue into per-model mode.
    assert cfg.model_slots == {"qwen3-32b": 2}


def test_model_slots_ignores_a_value_that_is_not_a_table(tmp_path: Path) -> None:
    path = tmp_path / "config.toml"
    path.write_text('[queue]\nbackend_slots = 2\nmodel_slots = "qwen3-32b"\n',
                    encoding="utf-8")
    cfg = config.Config.load(str(path))
    assert cfg.model_slots == {}


def test_from_config_carries_model_slots_and_affinity(tmp_path: Path) -> None:
    path = tmp_path / "config.toml"
    path.write_text("[queue]\nbackend_slots = 2\nmodel_affinity = false\n"
                    "affinity_max_skips = 1\n"
                    'model_slots = { "qwen3-32b" = 2 }\n', encoding="utf-8")
    cfg = config.Config.load(str(path))
    built = scheduler.Scheduler.from_config(cfg)
    assert built.model_slots == {"qwen3-32b": 2}
    assert built.model_cap("qwen3-32b") == 2
    assert built.model_cap("some-other-model") == 1
    assert built.model_affinity is False
    assert built.affinity_max_skips == 1
    assert built.per_model_slots is True


async def test_gateway_builds_its_scheduler_from_config() -> None:
    """The O5 knobs must reach the live scheduler, not just the dataclass."""
    gw = _make_gateway(slot_limit=2, model_slots={"qwen3-32b": 2},
                       model_affinity=False, affinity_max_skips=1)
    try:
        assert gw.sched.model_affinity is False
        assert gw.sched.affinity_max_skips == 1
        assert gw.sched.model_slots == {"qwen3-32b": 2}
        assert gw.sched.per_model_slots is True
    finally:
        await gw._client.aclose()


# --------------------------------------------------------------------------- #
# admission
# --------------------------------------------------------------------------- #
async def test_without_model_slots_two_models_still_share_the_slots() -> None:
    """Opt-out default: the global count keeps deciding, model or not."""
    sched = scheduler.Scheduler(slot_limit=2, low_slots=1, park_timeout=0.0)
    first = await sched.acquire("high", model="A")
    second = await sched.acquire("high", model="B")
    try:
        assert sched.per_model_slots is False
        assert sched.running == {"high": 2, "low": 0}
        assert sched.running_by_model() == {"A": 1, "B": 1}
    finally:
        first.release()
        second.release()
        await _settle()
    assert sched.running_by_model() == {}


async def test_a_declared_model_holds_two_slots_at_once() -> None:
    sched = scheduler.Scheduler(slot_limit=2, low_slots=1, park_timeout=0.0,
                                model_slots={"qwen3-32b": 2})
    first = await sched.acquire("high", model="qwen3-32b")
    second = await sched.acquire("high", model="qwen3-32b")
    third = asyncio.create_task(sched.acquire("high", model="qwen3-32b"))
    await _settle()
    try:
        assert sched.running == {"high": 2, "low": 0}, sched.snapshot()
        assert sched.running_by_model() == {"qwen3-32b": 2}
        # The model's own cap is 2, the global limit too: the third request waits.
        assert not third.done()
        assert sched.snapshot()["waiting_high"] == 1
    finally:
        first.release()
        await _settle()
        admitted = await asyncio.wait_for(third, 1.0)
        admitted.release()
        second.release()
        await _settle()
    assert sched.running == {"high": 0, "low": 0}
    assert sched.running_by_model() == {}


async def test_an_undeclared_model_keeps_a_single_slot() -> None:
    """A wide global limit must not start two requests of a plain model."""
    sched = scheduler.Scheduler(slot_limit=2, low_slots=1, park_timeout=0.0,
                                model_slots={"qwen3-32b": 2})
    first = await sched.acquire("high", model="other")
    second = asyncio.create_task(sched.acquire("high", model="other"))
    await _settle()
    try:
        assert sched.running == {"high": 1, "low": 0}
        assert not second.done(), "the second slot is free, but not for this model"
    finally:
        first.release()
        admitted = await asyncio.wait_for(second, 1.0)
        admitted.release()
        await _settle()


async def test_the_previous_model_drains_before_the_next_is_admitted() -> None:
    """llama-swap holds one model: a swap pays the drain, and only once."""
    sched = scheduler.Scheduler(slot_limit=2, low_slots=1, park_timeout=0.0,
                                model_slots={"A": 2})
    first = await sched.acquire("high", model="A")
    second = await sched.acquire("high", model="A")
    swap = asyncio.create_task(sched.acquire("high", model="B"))
    await _settle()
    try:
        assert sched.running_by_model() == {"A": 2}
        assert not swap.done(), "A still holds both slots"

        first.release()
        await _settle()
        assert sched.running_by_model() == {"A": 1}
        assert not swap.done(), "one A request is still in flight"

        second.release()
        await _settle()
        assert swap.done(), "A drained: the swap is admitted"
        ticket = await asyncio.wait_for(swap, 1.0)
        assert ticket.model == "B"
        assert sched.running_by_model() == {"B": 1}
        ticket.release()
    finally:
        for ticket in (first, second):
            ticket.release()
        await _settle()
    assert sched.running == {"high": 0, "low": 0}
    assert sched.running_by_model() == {}


async def test_aging_stops_refilling_a_busy_model() -> None:
    """A model with a steady stream of requests cannot hold the slots forever."""
    sched = scheduler.Scheduler(slot_limit=2, low_slots=1, park_timeout=0.0,
                                model_slots={"A": 2}, affinity_max_skips=1)
    sched.note_loaded_model("A")
    held = await sched.acquire("high", model="A")
    swap = asyncio.create_task(sched.acquire("high", model="B"))
    await _settle()
    refill_one = asyncio.create_task(sched.acquire("high", model="A"))
    await _settle()
    try:
        assert refill_one.done(), "one refill of the loaded model is still allowed"
        granted = await asyncio.wait_for(refill_one, 1.0)
        # A second request for the busy model, while B is still waiting.
        refill_two = asyncio.create_task(sched.acquire("high", model="A"))
        await _settle()

        held.release()
        await _settle()
        # The aging budget is spent: the queue declines to refill A again, even
        # though A has a free slot, because draining it is what pays B's swap.
        assert not refill_two.done(), "the busy model must drain before B goes"
        assert not swap.done()

        granted.release()
        await _settle()
        assert swap.done(), "A drained, the swap goes next whatever it costs"
        admitted = await asyncio.wait_for(swap, 1.0)
        assert not refill_two.done(), "B holds the only free slot now"
        admitted.release()
        await _settle()
        last = await asyncio.wait_for(refill_two, 1.0)
        last.release()
    finally:
        held.release()
        await _settle()
    assert sched.running == {"high": 0, "low": 0}
    assert sched.running_by_model() == {}


async def test_per_model_caps_do_not_promote_low_over_high() -> None:
    sched = scheduler.Scheduler(slot_limit=2, low_slots=1, park_timeout=0.0,
                                model_slots={"A": 2})
    held = await sched.acquire("high", model="A")
    low_first = await sched.acquire("low", model="A")
    high = asyncio.create_task(sched.acquire("high", model="A"))
    await _settle()
    low_second = asyncio.create_task(sched.acquire("low", model="A"))
    await _settle()
    try:
        assert not high.done() and not low_second.done()
        low_first.release()
        await _settle()
        assert high.done(), "the parked high request goes before any low one"
        granted = await asyncio.wait_for(high, 1.0)
        assert not low_second.done(), "low is still behind"
        granted.release()
        held.release()
        await _settle()
        last = await asyncio.wait_for(low_second, 1.0)
        last.release()
    finally:
        held.release()
        low_first.release()
        await _settle()
    assert sched.running == {"high": 0, "low": 0}


async def test_a_request_without_a_model_keeps_one_slot_in_per_model_mode() -> None:
    """Unknown target: one slot, so nothing is run in parallel on a guess."""
    sched = scheduler.Scheduler(slot_limit=2, low_slots=1, park_timeout=0.0,
                                model_slots={"A": 2})
    first = await sched.acquire("high")
    second = asyncio.create_task(sched.acquire("high"))
    await _settle()
    try:
        assert sched.running_by_model() == {None: 1}
        assert not second.done()
    finally:
        first.release()
        admitted = await asyncio.wait_for(second, 1.0)
        admitted.release()
        await _settle()
    assert sched.running_by_model() == {}


# --------------------------------------------------------------------------- #
# production wiring (proxy -> scheduler)
# --------------------------------------------------------------------------- #
async def test_stream_admission_passes_the_requested_model() -> None:
    gw = _make_gateway(slot_limit=2, model_slots={"A": 2})
    seen: list[str | None] = []
    real = gw.sched.acquire

    async def spy(priority: str, model: str | None = None) -> scheduler.Ticket:
        seen.append(model)
        return await real(priority, model=model)

    gw.sched.acquire = spy                      # type: ignore[method-assign]
    gw._client = httpx.AsyncClient(transport=httpx.MockTransport(_sse_handler()))
    try:
        async for _chunk in proxy._admit_then_stream(
                gw, "high", "POST", "http://backend/v1/chat/completions", {}, b"{}",
                model="A"):
            pass
    finally:
        await gw._client.aclose()
    assert seen == ["A"]
    # The backend answered, so it holds "A": the affinity can aim the next grant.
    assert gw.sched.loaded_model == "A"
    assert gw.sched.running_by_model() == {}


async def test_plain_request_passes_the_model_and_records_it() -> None:
    gw = _make_gateway(slot_limit=2, model_slots={"A": 2})
    seen: list[str | None] = []
    noted: list[str | None] = []
    real = gw.sched.acquire
    real_note = gw.sched.note_loaded_model

    async def spy(priority: str, model: str | None = None) -> scheduler.Ticket:
        seen.append(model)
        return await real(priority, model=model)

    def note_spy(model: str | None) -> None:
        noted.append(model)
        real_note(model)

    gw.sched.acquire = spy                      # type: ignore[method-assign]
    gw.sched.note_loaded_model = note_spy       # type: ignore[method-assign]

    async def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, json={"id": "ok", "choices": []})

    gw._client = httpx.AsyncClient(transport=httpx.MockTransport(handler))
    app = gateway.build_app(gw)
    try:
        async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app),
                                     base_url="http://gateway") as client:
            response = await client.post("/v1/chat/completions",
                                         json={"model": "A", "messages": []})
    finally:
        await gw._client.aclose()
    assert response.status_code == 200, response.text
    assert seen == ["A"]
    assert noted == ["A"], "the backend confirmed the model: the queue must know"
    assert gw.sched.loaded_model == "A"
    assert gw.sched.running_by_model() == {}


async def test_a_failed_request_does_not_confirm_the_loaded_model() -> None:
    gw = _make_gateway(slot_limit=2, model_slots={"A": 2})
    noted: list[str | None] = []
    real_note = gw.sched.note_loaded_model

    def note_spy(model: str | None) -> None:
        noted.append(model)
        real_note(model)

    gw.sched.note_loaded_model = note_spy       # type: ignore[method-assign]

    async def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(500, json={"error": "boom"})

    gw._client = httpx.AsyncClient(transport=httpx.MockTransport(handler))
    app = gateway.build_app(gw)
    try:
        async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app),
                                     base_url="http://gateway") as client:
            response = await client.post("/v1/chat/completions",
                                         json={"model": "A", "messages": []})
    finally:
        await gw._client.aclose()
    assert response.status_code == 500, response.text
    assert noted == [], "a failed request proves nothing about the loaded model"
    assert gw.sched.running_by_model() == {}
