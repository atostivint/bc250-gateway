"""Gateway-owned priority admission queue."""

from __future__ import annotations

import asyncio
from collections import deque


class QueueTimeout(RuntimeError):
    """A low-priority request waited longer than queue.park_timeout."""


class Ticket:
    """One admission. `release()` is idempotent and must be called exactly once."""

    __slots__ = ("scheduler", "priority", "future", "granted", "slot", "_released")

    def __init__(self, scheduler: Scheduler, priority: str) -> None:
        self.scheduler = scheduler
        self.priority = priority
        self.future: asyncio.Future[bool] | None = None
        self.granted = False
        self.slot = False
        self._released = False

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
    """Gateway-owned admission queue: strict priority, FIFO inside a class."""

    def __init__(self, slot_limit: int, low_slots: int, park_timeout: float) -> None:
        self.slot_limit = max(0, slot_limit)
        self.low_slots = max(1, low_slots)
        self.park_timeout = max(0.0, park_timeout)
        self.waiting: dict[str, deque[Ticket]] = {"high": deque(), "low": deque()}
        self.running: dict[str, int] = {"high": 0, "low": 0}
        self._lock = asyncio.Lock()

    @property
    def enabled(self) -> bool:
        return self.slot_limit > 0

    def snapshot(self) -> dict[str, int]:
        return {
            "slot_limit": self.slot_limit,
            "low_slots": self.low_slots,
            "waiting_high": len(self.waiting["high"]),
            "waiting_low": len(self.waiting["low"]),
            "running_high": self.running["high"],
            "running_low": self.running["low"],
        }

    async def acquire(self, priority: str) -> Ticket:
        """Wait for a slot. Raises QueueTimeout (low only) or CancelledError."""
        if not self.enabled:
            ticket = Ticket(self, priority)
            ticket.granted = True
            return ticket

        ticket = Ticket(self, priority)
        ticket.future = asyncio.get_running_loop().create_future()
        async with self._lock:
            self.waiting[priority].append(ticket)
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
        """Forget a ticket that will never be used, so it can never be granted."""
        if ticket.granted:
            ticket.release()
            return
        try:
            self.waiting[ticket.priority].remove(ticket)
        except ValueError:
            return
        self.dispatch()

    def _admissible(self, priority: str) -> bool:
        if self.running["high"] + self.running["low"] >= self.slot_limit:
            return False
        if priority == "low":
            return not self.waiting["high"] and self.running["low"] < self.low_slots
        return True

    def dispatch(self) -> None:
        """Grant every slot that can be granted right now."""
        while True:
            for priority in ("high", "low"):
                if not self.waiting[priority] or not self._admissible(priority):
                    continue
                ticket = self.waiting[priority].popleft()
                if ticket.future is not None and ticket.future.done():
                    break
                ticket.granted = True
                self.running[priority] += 1
                ticket.slot = True
                if ticket.future is not None:
                    ticket.future.set_result(True)
                break
            else:
                return
