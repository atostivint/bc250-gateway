"""Batch adapter: groups short chat calls into one gateway batch."""
from __future__ import annotations

import asyncio
import json
import logging
from typing import Any

LOG = logging.getLogger("bc250-gateway.batch")


class BatchAdapterMixin:
    """Turns bursts of /batch/v1/chat/completions into one replayed batch."""

    async def chat_via_batch(self, body: dict[str, Any]) -> tuple[int, dict[str, Any], dict[str, str]]:
        """Queue one chat request and return its individual response."""
        loop = asyncio.get_running_loop()
        fut: asyncio.Future[Any] = loop.create_future()
        async with self._pending_lock:
            self.pending.append((body, fut))
            if len(self.pending) >= self.max_group:
                # Le groupe est extrait ici, sous le verrou de la file, puis
                # remis a une tache dediee : on n'annule donc jamais un flush
                # qui a deja pris ses requetes.
                group = self.pending[:self.max_group]
                self.pending = self.pending[self.max_group:]
                self._cancel_delay()
                self._start_flush(group)
            elif self._flush_task is None or self._flush_task.done():
                self._flush_task = asyncio.create_task(self._flush_after_delay())
        try:
            # Sans borne, une future orpheline bloquait la requete cliente
            # indefiniment (worker annule, lot perdu).
            return await asyncio.wait_for(fut, timeout=self.group_timeout_s)
        except TimeoutError:
            if not fut.done():
                fut.cancel()
            return 502, {"error": {"message": "batch adapter timeout"}}, {}
        finally:
            if not fut.done():
                fut.cancel()

    def _cancel_delay(self) -> None:
        """Cancel the pending wait_s timer; never a flush that took its group."""
        task = self._flush_task
        if task is not None and not task.done():
            task.cancel()
        self._flush_task = None

    def _start_flush(self, group: list[tuple[dict[str, Any], asyncio.Future[Any]]]) -> None:
        task = asyncio.create_task(self._flush_group(group))
        self._flushes.add(task)
        task.add_done_callback(lambda t, g=group: self._flush_finished(t, g))

    def _flush_finished(
        self, task: asyncio.Task[None], group: list[tuple[dict[str, Any], asyncio.Future[Any]]]
    ) -> None:
        self._flushes.discard(task)
        if task.cancelled():
            # Tache annulee avant sa premiere execution : son `finally` n'a
            # jamais tourne, les futures du groupe sont encore ouvertes.
            self._fail_group(group, "batch adapter cancelled")

    async def _flush_after_delay(self) -> None:
        try:
            await asyncio.sleep(self.wait_s)
        except asyncio.CancelledError:
            return
        await self._flush_group()

    @staticmethod
    def _fail_group(
        group: list[tuple[dict[str, Any], asyncio.Future[Any]]], message: str
    ) -> None:
        for _body, fut in group:
            if not fut.done():
                fut.set_result((502, {"error": {"message": message}}, {}))

    async def _flush_group(
        self, group: list[tuple[dict[str, Any], asyncio.Future[Any]]] | None = None
    ) -> None:
        if group is None:
            async with self._pending_lock:
                if not self.pending:
                    return
                group = self.pending[:self.max_group]
                self.pending = self.pending[self.max_group:]
                if self.pending and (self._flush_task is None or self._flush_task.done()):
                    self._flush_task = asyncio.create_task(self._flush_after_delay())
        try:
            await self._dispatch_group(group)
        except asyncio.CancelledError:
            # `except Exception` ne voit pas CancelledError (BaseException depuis
            # 3.8) : sans ce chemin, les futures du groupe restaient non
            # resolues et les requetes clientes bloquees.
            self._fail_group(group, "batch adapter cancelled")
            raise
        except Exception as exc:
            LOG.warning("batch adapter group failed: %s", exc)
            self._fail_group(group, str(exc)[:300])
        finally:
            # Toute future du groupe finit resolue, quel que soit le chemin de
            # sortie : _fail_group ne touche que les futures encore ouvertes.
            self._fail_group(group, "batch adapter ended without a result")

    async def _dispatch_group(
        self, group: list[tuple[dict[str, Any], asyncio.Future[Any]]]
    ) -> None:
        # Un corps non-objet est rejete ici : sinon `.get("model")` levait un
        # AttributeError hors du try et le groupe restait sans reponse.
        resolved: list[tuple[int, dict[str, Any]]] = []
        for index, (body, fut) in enumerate(group):
            if not isinstance(body, dict):
                if not fut.done():
                    fut.set_result((400, {"error": {"message": "body must be an object"}}, {}))
                continue
            resolved.append((index, body))
        if not resolved:
            return
        # Group requests by model so llama-swap does not reload between items.
        ordered = sorted(resolved, key=lambda pair: str(pair[1].get("model") or ""))
        lines = [
            json.dumps(
                {
                    "custom_id": f"adapter_{index}",
                    "method": "POST",
                    "url": "/v1/chat/completions",
                    "body": body,
                },
                ensure_ascii=False,
            )
            for index, body in ordered
        ]
        fmeta = self.create_file("adapter.jsonl", "batch", ("\n".join(lines) + "\n").encode("utf-8"))
        bmeta = self.create_batch(fmeta["id"], "/v1/chat/completions", "24h")
        ev = self._done_events.setdefault(bmeta["id"], asyncio.Event())
        try:
            # Borne interne configurable ([batch] adapter_timeout_s, 1800 s par
            # defaut). 300 s etait faux : un lot peut attendre la fenetre hors
            # pointe jusqu'a BATCH_WINDOW_S (borne par modele du worker). La borne
            # reste finie
            # et rend un 502 diagnostique au lieu de bloquer le client ; la
            # requete cliente garde sa propre borne, plus large
            # ([batch] adapter_result_timeout_s, voir chat_via_batch).
            await asyncio.wait_for(ev.wait(), timeout=self.adapter_timeout_s)
        except TimeoutError:
            self.cancel_batch(bmeta["id"])
            LOG.warning(
                "batch %s: adapter timed out after %ss", bmeta["id"], self.adapter_timeout_s
            )
            raise RuntimeError(
                f"batch adapter timeout after {self.adapter_timeout_s:g}s "
                f"(batch {bmeta['id']})"
            ) from None
        except asyncio.CancelledError:
            self.cancel_batch(bmeta["id"])
            raise
        meta = self._load_batch(bmeta["id"]) or bmeta
        if meta["status"] != "completed" or not meta.get("output_file_id"):
            raise RuntimeError(f"batch failed: {meta['status']}")
        rows: dict[str, dict[str, Any]] = {}
        for line in self._file_path(meta["output_file_id"]).read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            row = json.loads(line)
            rows[row["custom_id"]] = row
        for index, _body in resolved:
            fut = group[index][1]
            if fut.done():
                continue
            row = rows.get(f"adapter_{index}")
            if row is None:
                fut.set_result((502, {"error": {"message": "missing batch result"}}, {}))
                continue
            resp = row.get("response", {})
            fut.set_result((resp.get("status_code", 500), resp.get("body", {}), {}))
