"""Gateway-owned priority admission queue."""

from __future__ import annotations

import asyncio
import time
from collections.abc import Callable, Iterator

from telemetry import observe_queue_wait, record_model_switch, record_queue_timeout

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
        sched._release_model(self.model)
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

    `model_slots` is the opt-in half: `{"qwen3-32b": 2}` means the backend
    serves *that* model with `--parallel 2`, so the queue may hand it two slots
    at once while every other model keeps one. Between two models nothing is
    shared: the slots of the model currently running must drain before the next
    model is admitted, because llama-swap still holds a single model in VRAM.
    With no entry there, admission stays global (`backend_slots`) and no model
    is ever run in parallel on the strength of a guess.
    """

    def __init__(self, slot_limit: int, low_slots: int, park_timeout: float, *,
                 model_affinity: bool = True, affinity_max_skips: int = 3,
                 model_slots: dict[str, int] | None = None,
                 co_resident_groups: list[list[str]] | None = None,
                 clock: Callable[[], float] | None = None) -> None:
        self.slot_limit = max(0, slot_limit)
        self.low_slots = max(1, low_slots)
        self.park_timeout = max(0.0, park_timeout)
        self.model_affinity = bool(model_affinity)
        self.affinity_max_skips = max(1, affinity_max_skips)
        # Places par modele (opt-in). Vide = la file reste globale, comme avant.
        self.model_slots: dict[str, int] = {
            str(model): max(1, int(places))
            for model, places in (model_slots or {}).items()
        }
        # Groupes de modeles co-residents (opt-in) : deux modeles du meme groupe
        # peuvent tenir des places en meme temps sans drain ni swap ; un modele
        # hors groupe doit attendre que TOUT le groupe en vol se vide.
        self.co_resident_groups: list[list[str]] = []
        self._group_of: dict[str, int] = {}
        for raw_group in co_resident_groups or ():
            if isinstance(raw_group, str):
                continue
            members: list[str] = []
            for raw_model in raw_group:
                name = str(raw_model).strip()
                if not name or name in self._group_of or name in members:
                    continue
                members.append(name)
            if len(members) < 2:
                continue
            index = len(self.co_resident_groups)
            self.co_resident_groups.append(members)
            for name in members:
                self._group_of[name] = index
        self.waiting: dict[str, _WaitQueue] = {p: _WaitQueue() for p in PRIORITIES}
        self.running: dict[str, int] = {"high": 0, "low": 0}
        # Optional predicate: while it answers True, low-priority tickets are
        # not admitted (a Realtime speech session is using the card). Parked
        # low tickets stay queued; `dispatch()` picks them up once it clears.
        self.low_hold: Callable[[], bool] | None = None
        self._lock = asyncio.Lock()
        self._clock = clock or time.monotonic
        # Per class, the parked tickets of one model, so picking an affine ticket
        # never scans the queue. `None` keys the requests that named no model, so
        # the per-model caps can account for them too.
        self._by_model: dict[str, dict[str | None, _WaitQueue]] = {p: {} for p in PRIORITIES}
        self._loaded_model: str | None = None
        # Slots actually held, per model: the drain rule reads this, and a model
        # is only admitted while its own count stays below its cap.
        self._running_by_model: dict[str | None, int] = {}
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
            model_slots=getattr(cfg, "model_slots", None),
            co_resident_groups=getattr(cfg, "co_resident_groups", None),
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
        previous = self._loaded_model
        self._loaded_model = model or None
        if self._loaded_model is not None and self._loaded_model != previous:
            record_model_switch(self._loaded_model)

    @property
    def per_model_slots(self) -> bool:
        """True when admission is per-model (opt-in via model_slots/groups).

        Opt-in: until the operator declares a model in `[queue] model_slots`
        or a group in `[queue] co_resident_groups`, admission stays exactly
        what it was — a global slot count — and nothing is ever run in parallel
        per model.
        """
        return (bool(self.model_slots) or bool(self.co_resident_groups)) and self.slot_limit > 0

    def _group_members(self, model: str) -> tuple[str, ...]:
        """Models sharing VRAM with `model`, `model` included."""
        index = self._group_of.get(model)
        if index is None:
            return (model,)
        return tuple(self.co_resident_groups[index])

    def _residency(self, model: str | None) -> tuple[str, object]:
        """Identity of the VRAM residency a model lives in.

        Models declared in the same `co_resident_groups` entry share one
        residency; every other model (and `None`) is alone.
        """
        if model is not None and model in self._group_of:
            return ("group", self._group_of[model])
        return ("model", model)

    def _same_residency(self, first: str | None, second: str | None) -> bool:
        return self._residency(first) == self._residency(second)

    def model_cap(self, model: str | None) -> int:
        """How many slots `model` may hold at once, in per-model mode.

        A model without an entry keeps one place: the backend was started
        without `--parallel` for it, so a second concurrent request would only
        queue inside llama-swap, holding a gateway slot for nothing.
        """
        if model is None:
            return 1
        return max(1, self.model_slots.get(model, 1))

    def running_by_model(self) -> dict[str | None, int]:
        """Slots currently held, per model (diagnostics and tests)."""
        return dict(self._running_by_model)

    def _release_model(self, model: str | None) -> None:
        count = self._running_by_model.get(model, 0) - 1
        if count > 0:
            self._running_by_model[model] = count
        else:
            self._running_by_model.pop(model, None)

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
            record_queue_timeout(priority=priority)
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
            if self.low_hold is not None:
                try:
                    if self.low_hold():
                        return False
                except Exception:  # noqa: BLE001 - fail closed for background work
                    return False
            return not self.waiting["high"] and self.running["low"] < self.low_slots
        return True

    def _enqueue(self, ticket: Ticket) -> None:
        ticket.enqueued_at = self.now()
        self.waiting[ticket.priority].append(ticket)
        per_model = self._by_model[ticket.priority].setdefault(ticket.model, _WaitQueue())
        per_model.append(ticket)

    def _forget(self, ticket: Ticket) -> bool:
        """Detach a parked ticket from the FIFO and its model index."""
        removed = self.waiting[ticket.priority].remove(ticket)
        per_model = self._by_model[ticket.priority].get(ticket.model)
        if per_model is not None:
            per_model.remove(ticket)
            if not per_model:
                del self._by_model[ticket.priority][ticket.model]
        return removed

    def _model_admissible(self, ticket: Ticket) -> bool:
        """May this ticket take a slot without a per-model cap or a drain block?

        Inert outside per-model mode, where admission stays a global count. In
        per-model mode a ticket only enters while no model of *another*
        residency holds a slot: a model outside the loaded group has to wait
        until the whole co-resident group (every in-flight member included)
        has drained, while members of the same group never block each other.
        The ticket's own model must also stay below its cap.
        """
        if not self.per_model_slots:
            return True
        model = ticket.model
        residency = self._residency(model)
        for running_model, count in self._running_by_model.items():
            if count > 0 and self._residency(running_model) != residency:
                return False
        return self._running_by_model.get(model, 0) < self.model_cap(model)

    def _oldest_admissible(self, priority: str) -> Ticket | None:
        """Oldest parked ticket of the class that may take a slot right now.

        O(distinct models), never O(parked requests): the per-model index hands
        out the head of each model's sub-queue directly, which is exactly what a
        capped or draining model needs (its own free places stay fillable while
        another model drains, without scanning past it).
        """
        best: Ticket | None = None
        for per_model in self._by_model[priority].values():
            head = per_model.peek()
            if head is None or not self._model_admissible(head):
                continue
            if best is None or head.enqueued_at < best.enqueued_at:
                best = head
        return best

    def _pick_admissible(self, priority: str) -> Ticket | None:
        """Choose the next ticket of one class, per-model caps included.

        Outside per-model mode this is the plain affinity pick. Once a model is
        declared in `model_slots`, the model in VRAM keeps its turn while it
        still has a free place — for at most `affinity_max_skips` grants. After
        that the queue stops refilling it on purpose: the model has to drain
        before the next one is admitted, and the oldest request of the class
        goes first, so a model that keeps its slots busy can never starve the
        other models' requests.
        """
        if not self.per_model_slots:
            return self._pick(priority)
        head = self.waiting[priority].peek()
        if head is None:
            return None
        affine = self._affine_head(priority)
        if (affine is not None and head.model is not None
                and self._loaded_model is not None
                and self._same_residency(head.model, self._loaded_model)):
            # The oldest ticket already targets the loaded residency: serving
            # it pays no swap, so it must not look like a reorder or spend the
            # anti-famine budget on a co-resident peer.
            affine = head
        swap_wanted = affine is not None and affine is not head
        if swap_wanted and self._skips[priority] >= self.affinity_max_skips:
            # Aging under per-model caps: refilling the loaded model would hold
            # the next model off forever, so the drain is what pays the swap. The
            # budget stays spent until the oldest ticket is actually served,
            # otherwise the very next dispatch would refill the busy model again.
            return head if self._model_admissible(head) else None
        if swap_wanted and self._model_admissible(affine):
            self._skips[priority] += 1
            return affine
        if self._model_admissible(head):
            self._skips[priority] = 0
            return head
        return self._oldest_admissible(priority)

    def _affine_head(self, priority: str) -> Ticket | None:
        if not self.model_affinity or self._loaded_model is None:
            return None
        # Affinity is shared by the whole co-resident group: a bge-m3 ticket
        # behind a loaded Nemotron is as affine as another Nemotron ticket.
        best: Ticket | None = None
        members = self._group_members(self._loaded_model)
        ordered = (self._loaded_model, *(
            member for member in members if member != self._loaded_model))
        for member in ordered:
            per_model = self._by_model[priority].get(member)
            if per_model is None:
                continue
            head = per_model.peek()
            if head is not None and (best is None or head.enqueued_at < best.enqueued_at):
                best = head
        return best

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
        if (affine is not None and head.model is not None
                and self._loaded_model is not None
                and self._same_residency(head.model, self._loaded_model)):
            affine = head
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
        observe_queue_wait(wait, priority=priority)
        self._queue_wait_total_s += wait
        self._queue_wait_max_s = max(self._queue_wait_max_s, wait)
        self.running[priority] += 1
        ticket.slot = True
        self._running_by_model[ticket.model] = self._running_by_model.get(ticket.model, 0) + 1
        if ticket.model is not None:
            if (self._loaded_model is not None
                    and not self._same_residency(ticket.model, self._loaded_model)):
                self._swap_grants += 1
            else:
                # Same VRAM residency (same model or co-resident group): no
                # llama-swap reload, so this is an affine grant, not a swap.
                self._affine_grants += 1
            # Serving this request makes its residency the loaded one. Inside a
            # co-resident group the loaded model is still the residency, so the
            # next peer request remains affine and never pays swap_grants.
            self._loaded_model = ticket.model
        if ticket.future is not None:
            ticket.future.set_result(True)

    def dispatch(self) -> None:
        """Grant every slot that can be granted right now."""
        while True:
            for priority in PRIORITIES:
                if not self.waiting[priority] or not self._admissible(priority):
                    continue
                ticket = self._pick_admissible(priority)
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
