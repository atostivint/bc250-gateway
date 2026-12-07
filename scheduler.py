"""Gateway-owned priority admission queue."""

from __future__ import annotations

import asyncio
import time
from collections.abc import Callable, Iterator

PRIORITIES = ("high", "low")


class QueueTimeout(RuntimeError):
    """A low-priority request waited longer than queue.park_timeout."""


class _WaitQueue:
    """Tickets in arrival order, with O(1) append, pop-head and removal.

    A deque drops an arbitrary element in O(n), and `drop()` runs for every
    cancelled request and every park timeout: over a few thousand parked
    requests that scan is pure waste. Arrival order therefore lives in a dict
    (insertion-ordered, `del` in O(1)) keyed by a monotonic sequence number.
    """

    __slots__ = ("_items", "_next_seq", "_seq")

    def __init__(self) -> None:
        self._items: dict[int, Ticket] = {}
        self._seq: dict[Ticket, int] = {}
        self._next_seq = 0

    def __len__(self) -> int:
        return len(self._items)

    def __bool__(self) -> bool:
        return bool(self._items)

    def __iter__(self) -> Iterator[Ticket]:
        return iter(self._items.values())

    def append(self, ticket: Ticket) -> None:
        seq = self._next_seq
        self._next_seq += 1
        self._items[seq] = ticket
        self._seq[ticket] = seq

    def peek(self) -> Ticket | None:
        return next(iter(self._items.values()), None)

    def popleft(self) -> Ticket | None:
        ticket = next(iter(self._items.values()), None)
        if ticket is not None:
            self.remove(ticket)
        return ticket

    def remove(self, ticket: Ticket) -> bool:
        """Forget `ticket` in O(1), whatever its position. False when absent."""
        seq = self._seq.pop(ticket, None)
        if seq is None:
            return False
        self._items.pop(seq, None)
        return True


class Ticket:
    """One admission. `release()` is idempotent and must be called exactly once."""

    __slots__ = ("_released", "enqueued_at", "future", "granted", "granted_at",
                 "model", "priority", "scheduler", "slot")

    def __init__(self, scheduler: Scheduler, priority: str,
                 model: str | None = None) -> None:
        self.scheduler = scheduler
        self.priority = priority
        self.model = model
        self.future: asyncio.Future[bool] | None = None
        self.granted = False
        self.slot = False
        self.enqueued_at = scheduler.now()
        self.granted_at: float | None = None
        self._released = False

    @property
    def queue_wait_s(self) -> float:
        """Seconds this request spent parked before admission (0 if never parked)."""
        if self.granted_at is None:
            return 0.0
        return max(0.0, self.granted_at - self.enqueued_at)

    def release(self) -> None:
        if self._released:
            return
        self._released = True
        if not self.slot:
            return
        sched = self.scheduler
        sched.running[self.priority] = max(0, sched.running[self.priority] - 1)
        sched.dispatch()


class Scheduler:
    """Gateway-owned admission queue: strict priority, FIFO inside a class.

    Model affinity only reorders requests *inside* one priority class: llama-swap
    keeps a single model in VRAM, so a request that targets the model already
    loaded is served before a request that would pay a 20-60 s reload from disk.
    `high` still runs strictly before `low`. `affinity_max_skips` bounds the
    reordering: after that many grants that passed over the oldest waiting
    request of the class, that request is served next whatever the swap costs,
    so a non-affine request can never starve. Pass `model` to `acquire()` for the
    affinity to have anything to compare; without it the queue stays plain FIFO.
    """

    def __init__(self, slot_limit: int, low_slots: int, park_timeout: float, *,
                 model_affinity: bool = True, affinity_max_skips: int = 3,
                 clock: Callable[[], float] | None = None) -> None:
        self.slot_limit = max(0, slot_limit)
        self.low_slots = max(1, low_slots)
        self.park_timeout = max(0.0, park_timeout)
        self.model_affinity = bool(model_affinity)
        self.affinity_max_skips = max(1, affinity_max_skips)
        self.waiting: dict[str, _WaitQueue] = {p: _WaitQueue() for p in PRIORITIES}
        self.running: dict[str, int] = {"high": 0, "low": 0}
        self._lock = asyncio.Lock()
        self._clock = clock or time.monotonic
        # Per class, the parked tickets of one model, so picking an affine ticket
        # never scans the queue.
        self._by_model: dict[str, dict[str, _WaitQueue]] = {p: {} for p in PRIORITIES}
        self._loaded_model: str | None = None
        self._skips: dict[str, int] = {"high": 0, "low": 0}
        self._affine_grants = 0
        self._swap_grants = 0
        self._queue_wait_total_s = 0.0
        self._queue_wait_max_s = 0.0

    @classmethod
    def from_config(cls, cfg: object) -> Scheduler:
        """Build the queue from a `config.Config` ([queue] section)."""
        resolved = getattr(cfg, "resolved_park_timeout", None)
        return cls(
            getattr(cfg, "backend_slots", 0),
            getattr(cfg, "low_slots", 1),
            float(resolved()) if callable(resolved) else 0.0,
            model_affinity=getattr(cfg, "model_affinity", True),
            affinity_max_skips=getattr(cfg, "affinity_max_skips", 3),
        )

    def now(self) -> float:
        """Monotonic clock used for per-request queue waits (injectable in tests)."""
        return self._clock()

    @property
    def enabled(self) -> bool:
        return self.slot_limit > 0

    @property
    def loaded_model(self) -> str | None:
        """Model the backend currently holds in VRAM, as far as the queue knows."""
        return self._loaded_model

    def note_loaded_model(self, model: str | None) -> None:
        """Record the model actually loaded, e.g. from the backend's own view."""
        self._loaded_model = model or None

    def snapshot(self) -> dict[str, int]:
        return {
            "slot_limit": self.slot_limit,
            "low_slots": self.low_slots,
            "waiting_high": len(self.waiting["high"]),
            "waiting_low": len(self.waiting["low"]),
            "running_high": self.running["high"],
            "running_low": self.running["low"],
        }

    def affinity_stats(self) -> dict[str, object]:
        """Affinity and queue-wait counters, kept out of `snapshot()` on purpose."""
        return {
            "model_affinity": self.model_affinity,
            "loaded_model": self._loaded_model,
            "affinity_max_skips": self.affinity_max_skips,
            "affine_grants": self._affine_grants,
            "swap_grants": self._swap_grants,
            "skips_high": self._skips["high"],
            "skips_low": self._skips["low"],
            "queue_wait_total_s": round(self._queue_wait_total_s, 6),
            "queue_wait_max_s": round(self._queue_wait_max_s, 6),
        }

    async def acquire(self, priority: str, model: str | None = None) -> Ticket:
        """Wait for a slot. Raises QueueTimeout (low only) or CancelledError.

        `model` names the model the request targets, when the caller knows it.
        It only drives affinity inside the priority class: it never promotes a
        request over `high`.
        """
        if not self.enabled:
            ticket = Ticket(self, priority, model)
            ticket.granted = True
            ticket.granted_at = ticket.enqueued_at
            return ticket

        ticket = Ticket(self, priority, model)
        ticket.future = asyncio.get_running_loop().create_future()
        async with self._lock:
            self._enqueue(ticket)
            self.dispatch()
        try:
            if priority == "low" and self.park_timeout > 0:
                await asyncio.wait_for(ticket.future, self.park_timeout)
            else:
                await ticket.future
        except TimeoutError:
            self.drop(ticket)
            raise QueueTimeout(
                f"no backend slot within {self.park_timeout:g}s for a {priority}-priority request"
            ) from None
        except BaseException:
            self.drop(ticket)
            raise
        return ticket

    def drop(self, ticket: Ticket) -> None:
        """Forget a ticket that will never be used, so it can never be granted.

        O(1) in the number of parked requests, position included: the FIFO and
        the model index are ordered dicts, so removal never scans them.
        """
        if ticket.granted:
            ticket.release()
            return
        if not self._forget(ticket):
            return
        self.dispatch()

    def _admissible(self, priority: str) -> bool:
        if self.running["high"] + self.running["low"] >= self.slot_limit:
            return False
        if priority == "low":
            return not self.waiting["high"] and self.running["low"] < self.low_slots
        return True

    def _enqueue(self, ticket: Ticket) -> None:
        ticket.enqueued_at = self.now()
        self.waiting[ticket.priority].append(ticket)
        if ticket.model is not None:
            per_model = self._by_model[ticket.priority].setdefault(ticket.model, _WaitQueue())
            per_model.append(ticket)

    def _forget(self, ticket: Ticket) -> bool:
        """Detach a parked ticket from the FIFO and its model index."""
        removed = self.waiting[ticket.priority].remove(ticket)
        model = ticket.model
        if model is not None:
            per_model = self._by_model[ticket.priority].get(model)
            if per_model is not None:
                per_model.remove(ticket)
                if not per_model:
                    del self._by_model[ticket.priority][model]
        return removed

    def _affine_head(self, priority: str) -> Ticket | None:
        if not self.model_affinity or self._loaded_model is None:
            return None
        per_model = self._by_model[priority].get(self._loaded_model)
        return per_model.peek() if per_model is not None else None

    def _pick(self, priority: str) -> Ticket | None:
        """Choose the next ticket of one class: affine first, FIFO otherwise."""
        queue = self.waiting[priority]
        head = queue.peek()
        if head is None:
            return None
        if head.model is None:
            # Unknown target model: nothing says this request needs a swap, so it
            # keeps its turn instead of paying for a guess.
            self._skips[priority] = 0
            return head
        affine = self._affine_head(priority)
        if affine is None or affine is head:
            # Nothing to reorder: serve arrival order and clear the budget.
            self._skips[priority] = 0
            return head
        if self._skips[priority] >= self.affinity_max_skips:
            # Aging: the oldest request of the class has been passed over enough
            # times; pay the swap now so it cannot starve.
            self._skips[priority] = 0
            return head
        self._skips[priority] += 1
        return affine

    def _grant(self, priority: str, ticket: Ticket) -> None:
        ticket.granted = True
        ticket.granted_at = self.now()
        wait = ticket.queue_wait_s
        self._queue_wait_total_s += wait
        self._queue_wait_max_s = max(self._queue_wait_max_s, wait)
        self.running[priority] += 1
        ticket.slot = True
        if ticket.model is not None:
            if self._loaded_model is not None and ticket.model != self._loaded_model:
                self._swap_grants += 1
            else:
                self._affine_grants += 1
            # Serving this request loads its model: llama-swap holds one at a time.
            self._loaded_model = ticket.model
        if ticket.future is not None:
            ticket.future.set_result(True)

    def dispatch(self) -> None:
        """Grant every slot that can be granted right now."""
        while True:
            for priority in PRIORITIES:
                if not self.waiting[priority] or not self._admissible(priority):
                    continue
                ticket = self._pick(priority)
                if ticket is None:
                    continue
                if not self._forget(ticket):
                    continue
                if ticket.future is not None and ticket.future.done():
                    break
                self._grant(priority, ticket)
                break
            else:
                return
