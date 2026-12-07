"""O5: model-aware admission (anti-thrashing llama-swap), aging, O(1) drop.

The scheduler reorders requests *inside one priority class* so that a request
targeting the model already loaded in VRAM is served before a request that would
cost a 20-60 s reload. `high` stays strictly ahead of `low`, the reordering is
bounded (anti-famine), `drop()` stays O(1) and every ticket measures its own
queue wait.

pytest collects these directly (tests/conftest.py runs bare coroutine tests).
"""

from __future__ import annotations

import asyncio
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import config
import scheduler

ROOT = Path(__file__).resolve().parent.parent


async def _settle() -> None:
    for _ in range(8):
        await asyncio.sleep(0)


def _recorder(sched: scheduler.Scheduler, order: list[str]):
    async def take(name: str, model: str | None = None) -> scheduler.Ticket:
        ticket = await sched.acquire("high", model=model)
        order.append(name)
        return ticket

    return take


def _low_recorder(sched: scheduler.Scheduler, order: list[str]):
    async def take(name: str, model: str | None = None) -> scheduler.Ticket:
        ticket = await sched.acquire("low", model=model)
        order.append(name)
        return ticket

    return take


def _park(sched: scheduler.Scheduler, model: str | None = None) -> scheduler.Ticket:
    """A parked ticket, as `acquire()` would have left it in the queue."""
    ticket = scheduler.Ticket(sched, "high", model)
    ticket.future = asyncio.get_running_loop().create_future()
    sched._enqueue(ticket)
    return ticket


# --------------------------------------------------------------------------- #
# affinité modèle
# --------------------------------------------------------------------------- #
async def test_affine_request_is_served_before_the_swap() -> None:
    sched = scheduler.Scheduler(slot_limit=1, low_slots=1, park_timeout=0.0)
    sched.note_loaded_model("A")
    held = await sched.acquire("high", model="A")
    order: list[str] = []
    take = _recorder(sched, order)

    swap = asyncio.create_task(take("swap", "B"))
    await _settle()
    affine = asyncio.create_task(take("affine", "A"))
    await _settle()
    assert len(sched.waiting["high"]) == 2

    held.release()
    await _settle()
    assert order == ["affine"], order

    affine.result().release()
    await _settle()
    # Nothing affine is left: the swap is paid once, not twice.
    assert order == ["affine", "swap"], order

    swap.result().release()
    await _settle()
    assert sched.running == {"high": 0, "low": 0}
    assert len(sched.waiting["high"]) == 0

    stats = sched.affinity_stats()
    assert stats["loaded_model"] == "B"
    # grants: held (A), affine (A), then the swap (A -> B).
    assert stats["affine_grants"] == 2
    assert stats["swap_grants"] == 1


async def test_affinity_off_restores_plain_fifo() -> None:
    sched = scheduler.Scheduler(slot_limit=1, low_slots=1, park_timeout=0.0,
                                model_affinity=False)
    sched.note_loaded_model("A")
    held = await sched.acquire("high", model="A")
    order: list[str] = []
    take = _recorder(sched, order)

    first = asyncio.create_task(take("swap", "B"))
    await _settle()
    second = asyncio.create_task(take("affine", "A"))
    await _settle()

    held.release()
    await _settle()
    first.result().release()
    await _settle()
    second.result().release()
    await _settle()
    assert order == ["swap", "affine"], order
    assert sched.running == {"high": 0, "low": 0}


async def test_high_priority_still_beats_an_affine_low() -> None:
    sched = scheduler.Scheduler(slot_limit=1, low_slots=1, park_timeout=0.0)
    sched.note_loaded_model("A")
    held = await sched.acquire("high", model="A")
    order: list[str] = []

    low = asyncio.create_task(_low_recorder(sched, order)("low-affine", "A"))
    await _settle()
    high = asyncio.create_task(_recorder(sched, order)("high-swap", "B"))
    await _settle()

    held.release()
    await _settle()
    assert order == ["high-swap"], order   # the class, not the model, decides
    high.result().release()
    await _settle()
    assert order == ["high-swap", "low-affine"], order
    low.result().release()
    await _settle()
    assert sched.running == {"high": 0, "low": 0}


async def test_unknown_model_keeps_its_turn() -> None:
    # A caller that does not name a model must not be reordered on a guess.
    sched = scheduler.Scheduler(slot_limit=1, low_slots=1, park_timeout=0.0)
    sched.note_loaded_model("A")
    held = await sched.acquire("high", model="A")
    order: list[str] = []
    take = _recorder(sched, order)

    unknown = asyncio.create_task(take("unknown"))
    await _settle()
    affine = asyncio.create_task(take("affine", "A"))
    await _settle()

    held.release()
    await _settle()
    assert order == ["unknown"], order
    unknown.result().release()
    await _settle()
    assert order == ["unknown", "affine"], order
    affine.result().release()
    await _settle()


# --------------------------------------------------------------------------- #
# anti-famine / aging
# --------------------------------------------------------------------------- #
async def test_aging_bounds_how_long_a_swap_waits() -> None:
    sched = scheduler.Scheduler(slot_limit=1, low_slots=1, park_timeout=0.0,
                                affinity_max_skips=2)
    sched.note_loaded_model("A")
    held = await sched.acquire("high", model="A")
    order: list[str] = []
    take = _recorder(sched, order)

    swap = asyncio.create_task(take("swap", "B"))     # oldest, needs a reload
    await _settle()
    affine = []
    for index in range(4):                            # affine arrivals, all newer
        affine.append(asyncio.create_task(take(f"affine-{index}", "A")))
        await _settle()
    assert len(sched.waiting["high"]) == 5

    tasks = [swap, *affine]
    released: list[asyncio.Task] = []
    held.release()
    for _ in range(5):
        await _settle()
        ready = [task for task in tasks if task.done() and task not in released]
        assert ready, f"no grant after {order}"
        released.append(ready[0])
        ready[0].result().release()
    await _settle()

    # Two affine admissions, then the aging budget is spent and the swap runs.
    assert order == ["affine-0", "affine-1", "swap", "affine-2", "affine-3"], order
    assert sched.running == {"high": 0, "low": 0}
    assert len(sched.waiting["high"]) == 0
    stats = sched.affinity_stats()
    assert stats["swap_grants"] == 2          # A -> B for the swap, B -> A after
    assert stats["skips_high"] == 0           # budget spent, then cleared


async def test_aging_never_lets_a_request_starve() -> None:
    # One non-affine request versus a stream of affine arrivals: it still runs,
    # and within affinity_max_skips admissions of arriving.
    max_skips = 2
    sched = scheduler.Scheduler(slot_limit=1, low_slots=1, park_timeout=0.0,
                                affinity_max_skips=max_skips)
    sched.note_loaded_model("A")
    held = await sched.acquire("high", model="A")
    order: list[str] = []
    take = _recorder(sched, order)

    swap = asyncio.create_task(take("swap", "B"))
    await _settle()
    affine = [asyncio.create_task(take(f"affine-{index}", "A")) for index in range(3)]
    await _settle()

    tasks = [swap, *affine]
    released: list[asyncio.Task] = []
    held.release()
    for _ in range(4):
        await _settle()
        ready = [task for task in tasks if task.done() and task not in released]
        assert ready, f"no grant after {order}"
        released.append(ready[0])
        ready[0].result().release()
    await _settle()

    assert "swap" in order, order
    assert order.index("swap") <= max_skips, order
    assert sched.running == {"high": 0, "low": 0}


# --------------------------------------------------------------------------- #
# drop() O(1) et mesure du temps d'attente
# --------------------------------------------------------------------------- #
async def _median_middle_drop(depth: int, repeats: int = 3) -> float:
    """Median cost of dropping a ticket parked in the middle of `depth` tickets."""
    costs: list[float] = []
    for _ in range(repeats):
        sched = scheduler.Scheduler(slot_limit=1, low_slots=1, park_timeout=0.0)
        held = await sched.acquire("high")      # sole slot held: nothing grants
        tickets = [_park(sched, "A") for _ in range(depth)]
        assert len(sched.waiting["high"]) == depth
        started = time.perf_counter()
        sched.drop(tickets[depth // 2])
        costs.append(time.perf_counter() - started)
        assert len(sched.waiting["high"]) == depth - 1
        assert sched.running == {"high": 1, "low": 0}   # the held slot, no grant
        held.release()
    costs.sort()
    return costs[len(costs) // 2]


async def test_drop_is_constant_time_wherever_the_ticket_sits() -> None:
    # `drop()` runs for every cancelled request and every park timeout. A deque
    # scans to the ticket (O(n) in the queue depth); the ordered dict does not,
    # so the cost must not follow the depth.
    shallow = await _median_middle_drop(10_000)
    deep = await _median_middle_drop(40_000)
    assert deep <= 2.5 * shallow + 25e-6, f"10k: {shallow:.6f}s 40k: {deep:.6f}s"


async def test_cancelled_waiter_leaves_the_model_index() -> None:
    sched = scheduler.Scheduler(slot_limit=1, low_slots=1, park_timeout=0.0)
    sched.note_loaded_model("A")
    held = await sched.acquire("high", model="A")
    order: list[str] = []
    take = _recorder(sched, order)

    affine = asyncio.create_task(take("affine", "A"))
    await _settle()
    swap = asyncio.create_task(take("swap", "B"))
    await _settle()

    affine.cancel()
    try:
        await affine
    except asyncio.CancelledError:
        pass
    await _settle()
    assert len(sched.waiting["high"]) == 1
    assert sched.waiting["high"].peek().model == "B"

    held.release()
    await _settle()
    # The cancelled affine ticket is gone from the model index too: it can never
    # be handed out again.
    assert order == ["swap"], order
    swap.result().release()
    await _settle()
    assert sched.running == {"high": 0, "low": 0}


async def test_queue_wait_s_is_measured_per_ticket() -> None:
    sched = scheduler.Scheduler(slot_limit=1, low_slots=1, park_timeout=0.0)
    held = await sched.acquire("high", model="A")
    assert held.queue_wait_s < 0.01            # admitted at once, never parked

    waiter = asyncio.create_task(sched.acquire("high", model="A"))
    await asyncio.sleep(0.05)
    held.release()
    ticket = await asyncio.wait_for(waiter, 1.0)
    assert 0.03 <= ticket.queue_wait_s < 5.0, ticket.queue_wait_s
    stats = sched.affinity_stats()
    assert 0.03 <= stats["queue_wait_max_s"] < 5.0
    assert stats["queue_wait_total_s"] >= stats["queue_wait_max_s"] - 1e-6
    ticket.release()
    await _settle()

    idle = scheduler.Scheduler(slot_limit=0, low_slots=1, park_timeout=0.0)
    immediate = await idle.acquire("low", model="A")
    assert immediate.queue_wait_s == 0.0


async def test_park_timeout_ticket_reports_no_wait() -> None:
    sched = scheduler.Scheduler(slot_limit=1, low_slots=1, park_timeout=0.02)
    held = await sched.acquire("high", model="A")
    try:
        await sched.acquire("low", model="B")
    except scheduler.QueueTimeout:
        pass
    else:
        raise AssertionError("a parked low request must time out")
    assert len(sched.waiting["low"]) == 0
    assert sched.running == {"high": 1, "low": 0}
    held.release()
    await _settle()


# --------------------------------------------------------------------------- #
# configuration
# --------------------------------------------------------------------------- #
def test_config_exposes_the_affinity_knobs(tmp_path: Path) -> None:
    defaults = config.Config()
    assert defaults.model_affinity is True
    assert defaults.affinity_max_skips == 3

    example = config.Config.load(str(ROOT / "config.example.toml"))
    assert example.model_affinity is True
    assert example.affinity_max_skips == 3

    path = tmp_path / "config.toml"
    path.write_text("[queue]\nbackend_slots = 2\nmodel_affinity = false\n"
                    "affinity_max_skips = 1\n", encoding="utf-8")
    cfg = config.Config.load(str(path))
    assert cfg.model_affinity is False
    assert cfg.affinity_max_skips == 1

    built = scheduler.Scheduler.from_config(cfg)
    assert built.slot_limit == 2
    assert built.model_affinity is False
    assert built.affinity_max_skips == 1


def test_affinity_max_skips_is_floored_to_one(tmp_path: Path) -> None:
    path = tmp_path / "config.toml"
    path.write_text("[queue]\nbackend_slots = 1\naffinity_max_skips = 0\n",
                    encoding="utf-8")
    cfg = config.Config.load(str(path))
    assert cfg.affinity_max_skips == 1
    assert scheduler.Scheduler.from_config(cfg).affinity_max_skips == 1
