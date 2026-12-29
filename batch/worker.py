"""Batch worker: replay each input line through the gateway's low window."""
from __future__ import annotations

import asyncio
import copy
import json
import logging
import os
import time
import uuid
from typing import Any

from telemetry import record_backend_error, record_batch_item

LOG = logging.getLogger("bc250-gateway.batch")

BATCH_WINDOW_S = 24 * 3600


class BatchWorkerMixin:
    """Resumes, replays and finalizes a batch with bounded per-model concurrency."""

    # Une ligne differee est re-verifiee a ce rythme : un lot cede vite, il ne
    # bloque pas le noeud en attendant une fenetre.
    YIELD_S = 0.25
    # Borne d'un sommeil d'admission, et granularite de la surveillance de
    # l'etat : un passage a `ready` coupe le sommeil (voir _probe_sleep).
    PROBE_MIN_S = 1.0
    PROBE_MAX_S = 60.0
    READY_POLL_S = 0.25

    def _on_done(self, batch_id: str, task: asyncio.Task[None]) -> None:
        self.tasks.pop(batch_id, None)
        # Toute tache terminee libere son event : un waiter (adaptateur,
        # annulation) ne doit pas patienter sur un event que plus personne ne
        # signalera. L'event sort du dict pour ne pas fuir a chaque lot.
        ev = self._done_events.pop(batch_id, None)
        if ev is not None:
            ev.set()
        if task.cancelled():
            return
        exc = task.exception()
        if exc is not None:
            LOG.error("batch worker %s failed: %s", batch_id, exc)


    def _spawn_batch(self, batch_id: str) -> None:
        self._done_events.setdefault(batch_id, asyncio.Event())
        task = asyncio.create_task(self._run(batch_id))
        self.tasks[batch_id] = task
        task.add_done_callback(lambda t, bid=batch_id: self._on_done(bid, t))


    # -- priority ----------------------------------------------------------- #
    @staticmethod
    def _model_of(item: dict[str, Any]) -> str:
        """Model a batch line targets; "" when the line does not name one."""
        body = item.get("body")
        model = body.get("model") if isinstance(body, dict) else None
        return model if isinstance(model, str) else ""

    def _high_pressure(self) -> bool:
        """True while high-priority traffic waits for, or holds, the node.

        Un lot est du travail de fond : une requete interactive passe devant,
        qu'elle attende un slot ou qu'elle occupe deja la machine. Sans
        planificateur actif, les requetes en vol sont le seul signal visible.
        """
        sched = getattr(self.gw, "sched", None)
        snapshot = getattr(sched, "snapshot", None)
        if callable(snapshot) and getattr(sched, "enabled", True):
            state = snapshot()
            return bool(state.get("waiting_high") or state.get("running_high"))
        return getattr(self.gw, "active_requests", 0) > 0

    def _speech_blocked(self, item: dict[str, Any]) -> bool:
        """True when loading this line's model requires the speech server down."""
        model = self._model_of(item)
        models = getattr(getattr(self, "cfg", None), "speech_stop_for_models", ()) or ()
        return bool(model) and model in models

    def _speech_session_live(self) -> bool:
        return bool(getattr(self.gw, "active_speech_sessions", 0))

    async def _release_speech(self, item: dict[str, Any]) -> None:
        """Stop an idle speech server so this line can load its model.

        Meme contrat que le proxy : stop_speech_if_running refuse tant qu'une
        session est ouverte, donc un lot ne coupe jamais une conversation.
        """
        stop = getattr(self.gw, "stop_speech_if_running", None)
        if not self._speech_blocked(item) or self._speech_session_live() or not callable(stop):
            return
        await stop(f"batch model {self._model_of(item)}")

    def _state_marker(self) -> tuple[str, float]:
        """Etat d'alimentation et son horodatage : un passage a `ready` se voit."""
        return (
            str(getattr(self.gw, "state", "")),
            float(getattr(self.gw, "ready_since", 0.0) or 0.0),
        )

    async def _probe_sleep(self, retry_s: int, deadline: float) -> None:
        """Sleep until the next admission probe, not for the whole retry_after.

        Dormir le `retry-after` entier (jusqu'a 60 s) ratait le seul evenement
        qui rend une ligne admissible sur-le-champ : le backend qui passe a
        `ready` (`opportunistic`). On surveille l'etat et on re-sonde aussitot.
        """
        delay = min(max(self.PROBE_MIN_S, retry_s), self.PROBE_MAX_S)
        end = min(time.monotonic() + delay, deadline)
        marker = self._state_marker()
        while time.monotonic() < end:
            if self._state_marker() != marker:
                return
            await asyncio.sleep(min(self.READY_POLL_S, end - time.monotonic()))

    # -- worker ------------------------------------------------------------- #
    def _high_pressure_excluding(self, own_active: int) -> bool:
        """Like `_high_pressure`, ignoring this group's own fallback slots.

        A scheduler snapshot already separates high-priority traffic. Only the
        no-scheduler fallback counts every active request, where a parallel
        batch group would otherwise block itself after its first line.
        """
        if own_active <= 0 or not self._high_pressure():
            return False
        # Respect an overridden _high_pressure: its True is authoritative.
        if getattr(self._high_pressure, "__func__", None) is not BatchWorkerMixin._high_pressure:
            return True
        sched = getattr(self.gw, "sched", None)
        snapshot = getattr(sched, "snapshot", None)
        if callable(snapshot) and getattr(sched, "enabled", True):
            return True
        return getattr(self.gw, "active_requests", 0) > own_active

    async def _admitted(self, deadline: float, item: dict[str, Any] | None = None,
                        own_active: int = 0) -> bool:
        """Wait for the gateway's low-priority window; never bypass it."""
        item = item or {}
        while time.monotonic() < deadline:
            if self._speech_blocked(item) and self._speech_session_live():
                # La conversation occupe le modele que la ligne chargerait.
                await asyncio.sleep(self.YIELD_S)
                continue
            high = (self._high_pressure_excluding(own_active)
                    if own_active > 0 else self._high_pressure())
            if high:
                await asyncio.sleep(self.YIELD_S)
                continue
            allowed, retry_s, _reason = await self.gw.check_low_admission()
            if allowed:
                return True
            await self._probe_sleep(retry_s, deadline)
        return False

    def _batch_concurrency(self, model: str) -> int:
        """How many lines of one model group may be in flight at once.

        `min(sched.model_cap(model), cfg.low_slots)`; an undeclared model keeps
        one line at a time (retro-compatible serial replay).
        """
        sched = getattr(self.gw, "sched", None)
        cap_fn = getattr(sched, "model_cap", None)
        if callable(cap_fn):
            try:
                model_cap = int(cap_fn(model))
            except (TypeError, ValueError):
                model_cap = 1
        else:
            slots = getattr(sched, "model_slots", None)
            try:
                model_cap = int(slots.get(model, 1)) if isinstance(slots, dict) else 1
            except (TypeError, ValueError):
                model_cap = 1
        cfg = getattr(self, "cfg", None)
        try:
            low_slots = int(getattr(cfg, "low_slots", 1))
        except (TypeError, ValueError):
            low_slots = 1
        return max(1, min(model_cap, max(1, low_slots)))

    async def _execute_one(self, item: dict[str, Any]) -> tuple[int, dict[str, Any]]:
        # Copie profonde : reasoning_fn mute le corps, qui appartient a la ligne
        # d'entree. Le round-trip json d'avant payait deux serialisations
        # completes par requete et reecrivait les cles non-chaines.
        body = copy.deepcopy(item["body"])
        self.reasoning_fn(self.cfg, item["url"].lstrip("/"), body)
        payload = json.dumps(body, ensure_ascii=False, separators=(",", ":")).encode()
        # Keep-alive: reuse the gateway's pooled httpx client instead of forcing
        # a fresh TCP connection for every line.
        headers = {"Content-Type": "application/json"}
        r = await self.gw._client.post(
            self.cfg.backend_url + item["url"], headers=headers, content=payload,
            timeout=httpx_timeout(),
        )
        try:
            parsed = r.json()
        except Exception:
            parsed = {"error": {"message": r.text[:500]}}
        return r.status_code, parsed

    @staticmethod
    def _parse_line(line: str, index: int) -> tuple[dict[str, Any] | None, tuple[str, str] | None]:
        """Parse one input line into (item, None) or (None, (custom_id, message))."""
        fallback = f"line_{index:04d}"
        try:
            item = json.loads(line)
        except ValueError as exc:
            return None, (fallback, f"invalid JSON: {exc}")
        if not isinstance(item, dict):
            return None, (fallback, "line is not a JSON object")
        custom_id = item.get("custom_id")
        if not isinstance(custom_id, str) or not custom_id:
            return None, (fallback, "missing custom_id")
        if not isinstance(item.get("body"), dict):
            return None, (custom_id, "body must be an object")
        return item, None

    @staticmethod
    def _error_row(custom_id: str, status_code: int, message: str) -> dict[str, Any]:
        return {
            "id": "batch_req_" + uuid.uuid4().hex[:16],
            "custom_id": custom_id,
            "response": {
                "status_code": status_code,
                "request_id": "req_" + uuid.uuid4().hex[:16],
                "body": {"error": {"message": message}},
            },
            "error": {"message": message},
        }

    def _enter_active(self) -> bool:
        """Reserve one active_requests slot; pair it with _exit_active."""
        try:
            self.gw.active_requests = getattr(self.gw, "active_requests", 0) + 1
        except Exception:  # noqa: BLE001 - gateway without the counter: nothing to pair
            return False
        return True

    def _exit_active(self) -> None:
        # Pas de max(0, ...) : le clamp masquerait un desequilibre et pourrait
        # effacer l'increment d'une requete interactive concurrente.
        current = getattr(self.gw, "active_requests", 0)
        if current > 0:
            self.gw.active_requests = current - 1

    async def _replay_item(self, item: dict[str, Any], admitted: bool) -> dict[str, Any]:
        status_code = 500
        body: dict[str, Any] = {"error": {"message": "batch deadline exceeded"}}
        model = self._model_of(item)
        if admitted:
            # Le modele de la ligne est passe au reveil, comme tout appelant :
            # un lot qui reveille la carte pour MODEL_B ne doit pas declencher
            # le warmup du modele par defaut, et le warmup ne doit pas poster
            # en parallele de la premiere ligne du lot.
            if not await self.gw.ensure_ready(model or None):
                body = {"error": {"message": "backend unavailable"}}
            else:
                warmup = getattr(self.gw, "warmup", None)
                if warmup is not None:
                    try:
                        warmup.on_request(model, "low")
                    except Exception as exc:  # noqa: BLE001 - fail-open by contract
                        LOG.debug("batch warmup preemption ignored: %s", exc)
                leased = self._enter_active()
                note_model = getattr(self.gw, "note_active_model", None)
                tracked = False
                if callable(note_model):
                    try:
                        note_model(model, 1)
                        tracked = True
                    except Exception as exc:  # noqa: BLE001 - diagnostic only
                        LOG.debug("batch active-model note ignored: %s", exc)
                try:
                    # Le serveur de parole est arrete ici, hors session ouverte
                    # (voir _release_speech) : le modele de la ligne doit tenir
                    # la machine seule.
                    await self._release_speech(item)
                    status_code, body = await self._execute_one(item)
                except Exception as exc:
                    record_backend_error(where="batch")
                    await self.gw.note_backend_error(exc, "batch")
                    status_code = 502
                    body = {"error": {"message": str(exc)[:500]}}
                finally:
                    if tracked and callable(note_model):
                        try:
                            note_model(model, -1)
                        except Exception as exc:  # noqa: BLE001 - diagnostic only
                            LOG.debug("batch active-model release ignored: %s", exc)
                    if leased:
                        self._exit_active()
                    self.gw.note_request("low")
                    self.gw.last_low_request = time.monotonic()
        record_batch_item(model=self._model_of(item),
                          status="completed" if status_code == 200 else "failed")
        return {
            "id": "batch_req_" + uuid.uuid4().hex[:16],
            "custom_id": item["custom_id"],
            "response": {
                "status_code": status_code,
                "request_id": "req_" + uuid.uuid4().hex[:16],
                "body": body,
            },
            "error": None if status_code == 200 else body.get("error"),
        }

    def _replay_plan(self, lines: list[str]) -> list[tuple[int, str]]:
        """Order the input lines by model, index preserved, custom_id untouched.

        Le fichier arrive dans l'ordre de soumission : un client qui entrelace
        les modeles faisait payer un rechargement backend entre presque chaque
        ligne. Grouper par modele rend chaque rechargement utile pour tout le
        groupe ; `custom_id`, seule cle de rapprochement pour l'appelant, n'est
        jamais touche. Les lignes invalides passent en dernier : elles ne
        consomment aucun appel upstream, seulement leur ligne d'erreur.
        """
        groups: dict[str, list[int]] = {}
        malformed: list[int] = []
        for index, line in enumerate(lines):
            item, _error = self._parse_line(line, index)
            if item is None:
                malformed.append(index)
            else:
                groups.setdefault(self._model_of(item), []).append(index)
        ordered = [index for indexes in groups.values() for index in indexes]
        return [(index, lines[index]) for index in [*ordered, *malformed]]

    def _model_semaphore(self, model: str) -> asyncio.Semaphore:
        """Shared per-model bound across every batch of this BatchManager.

        The bound must not live inside one `_run_group` invocation: several
        batches (resumed after restart, submitted via the API or the adapter)
        run at the same time and would each add their own concurrency on top of
        the backend's `--parallel N`. The semaphore is created lazily on the
        running loop and sized `min(model_cap(model), low_slots)`.
        """
        semaphores = getattr(self, "_model_semaphores", None)
        if semaphores is None:
            semaphores = {}
            self._model_semaphores = semaphores
        sem = semaphores.get(model)
        if sem is None:
            sem = asyncio.Semaphore(self._batch_concurrency(model))
            semaphores[model] = sem
        return sem

    async def _run_group(self, group: list[tuple[int, str, dict[str, Any]]],
                         model: str, deadline: float, batch_id: str,
                         write_row: Any) -> None:
        """Replay one model group under the shared per-model bound.

        Up to `min(model_cap(model), low_slots)` lines of this model run at
        once across all concurrent batches of the manager. Workers pull lines
        in plan order, so capacity is refilled as soon as a line finishes. Once
        high pressure or a live speech session holds the node, `_admitted`
        parks the next line (no new upstream call) while already in-flight
        lines finish and write their row. Rows are written synchronously under
        the event loop (atomic per line, completion order for concurrent lines,
        never interleaved); the final fsync happens once the whole batch is
        done. Cancellation awaits the workers so every in-flight request
        releases its active slot and semaphore place, and only fully written
        rows count as done for a resume.
        """
        cap = self._batch_concurrency(model)
        limiter = self._model_semaphore(model)
        pending = iter(group)
        inflight = [0]

        async def worker() -> None:
            item: dict[str, Any] | None = None
            while True:
                if item is None:
                    try:
                        _index, _line, item = next(pending)
                    except StopIteration:
                        return
                    latest = self._load_batch(batch_id)
                    if latest is not None and latest.get("status") == "cancelled":
                        return
                own = inflight[0] if cap > 1 else 0
                admitted = await self._admitted(deadline, item, own_active=own)
                if not admitted:
                    async with limiter:
                        row = await self._replay_item(item, False)
                    write_row(row)
                    item = None
                    continue
                retry = False
                row = None
                async with limiter:
                    # Admission was granted before waiting for the shared place:
                    # re-check what may have changed meanwhile (high pressure,
                    # live speech session, deadline). Release and park instead
                    # of sending when the node became busy.
                    own_now = inflight[0] if cap > 1 else 0
                    high = (self._high_pressure_excluding(own_now)
                            if own_now > 0 else self._high_pressure())
                    if ((self._speech_blocked(item) and self._speech_session_live())
                            or high):
                        retry = True
                    elif time.monotonic() >= deadline:
                        row = await self._replay_item(item, False)
                    else:
                        if cap > 1:
                            inflight[0] += 1
                        try:
                            row = await self._replay_item(item, True)
                        finally:
                            if cap > 1:
                                inflight[0] -= 1
                if retry:
                    continue
                write_row(row)
                item = None

        workers = [asyncio.create_task(worker())
                   for _ in range(min(cap, len(group)))]
        try:
            await asyncio.gather(*workers)
        except BaseException:
            for task in workers:
                if not task.done():
                    task.cancel()
            await asyncio.gather(*workers, return_exceptions=True)
            raise

    async def _run(self, batch_id: str) -> None:
        ev = self._done_events.setdefault(batch_id, asyncio.Event())
        try:
            meta = self._load_batch(batch_id)
            if meta is None or meta.get("status") == "cancelled":
                return
            deadline = meta["created_at"] + BATCH_WINDOW_S - time.time() + time.monotonic()
            try:
                lines = [
                    line
                    for line in self._file_path(meta["input_file_id"]).read_text(encoding="utf-8").splitlines()
                    if line.strip()
                ]
            except Exception as exc:
                LOG.error("batch %s: cannot read input: %s", batch_id, exc)
                meta["status"] = "failed"
                meta["completed_at"] = int(time.time())
                self._save_batch(batch_id, meta)
                return

            out_id = meta.get("output_file_id") or ("file_batchout_" + uuid.uuid4().hex[:24])
            if meta.get("output_file_id") != out_id:
                meta["output_file_id"] = out_id
                self._save_batch(batch_id, meta)

            out = self._file_path(out_id)
            done_ids: set[str] = set()
            completed = 0
            failed = 0
            if out.exists():
                for existing in out.read_text(encoding="utf-8").splitlines():
                    if not existing.strip():
                        continue
                    try:
                        row = json.loads(existing)
                    except Exception:
                        continue
                    cid = row.get("custom_id")
                    if cid:
                        done_ids.add(cid)
                        if row.get("response", {}).get("status_code") == 200:
                            completed += 1
                        else:
                            failed += 1
                meta["request_counts"] = {"total": len(lines), "completed": completed, "failed": failed}
                self._save_batch(batch_id, meta)

            malformed = False
            fh = out.open("a", encoding="utf-8")

            def write_row(row: dict[str, Any]) -> None:
                # Synchronous and never interleaved: the event loop runs one
                # task at a time and there is no await between these writes.
                # Rows land in completion order for concurrent lines.
                nonlocal completed, failed
                fh.write(json.dumps(row, ensure_ascii=False) + "\n")
                fh.flush()
                cid = row.get("custom_id")
                if isinstance(cid, str):
                    done_ids.add(cid)
                if row["response"]["status_code"] == 200:
                    completed += 1
                else:
                    failed += 1
                meta["request_counts"] = {"total": len(lines), "completed": completed, "failed": failed}
                self._save_batch(batch_id, meta)

            try:
                parsed = [
                    (index, line, *self._parse_line(line, index))
                    for index, line in self._replay_plan(lines)
                ]
                claimed_ids: set[str] = set(done_ids)
                pos = 0
                while pos < len(parsed):
                    latest = self._load_batch(batch_id)
                    if latest is not None and latest.get("status") == "cancelled":
                        return
                    _index, _line, item, parse_error = parsed[pos]
                    if item is None:
                        # Une ligne invalide ne doit pas tuer le worker : le lot
                        # resterait `in_progress` et serait relance a chaque
                        # demarrage. On ecrit une ligne d'echec pour ce
                        # custom_id et on marque le lot `failed` en sortie.
                        custom_id, message = parse_error
                        row = self._error_row(custom_id, 400, message)
                        write_row(row)
                        malformed = True
                        pos += 1
                        continue
                    model_key = self._model_of(item)
                    group: list[tuple[int, str, dict[str, Any]]] = []
                    while pos < len(parsed):
                        g_index, g_line, g_item, _g_error = parsed[pos]
                        if g_item is None or self._model_of(g_item) != model_key:
                            break
                        cid = g_item["custom_id"]
                        if cid not in claimed_ids:
                            # `claimed_ids` also covers lines already launched in
                            # this run: a duplicate custom_id is never replayed
                            # twice while its first row is still in flight.
                            claimed_ids.add(cid)
                            group.append((g_index, g_line, g_item))
                        pos += 1
                    if group:
                        await self._run_group(group, model_key, deadline, batch_id,
                                              write_row)
                latest = self._load_batch(batch_id)
                if latest is not None and latest.get("status") == "cancelled":
                    return
                # fsync avant de declarer le lot termine : un redemarrage juste
                # apres ne doit pas perdre des lignes deja comptees.
                fh.flush()
                os.fsync(fh.fileno())
            finally:
                fh.close()
            meta["status"] = "failed" if malformed else "completed"
            meta["completed_at"] = int(time.time())
            meta["request_counts"] = {"total": len(lines), "completed": completed, "failed": failed}
            self._save_batch(batch_id, meta)
            LOG.info("batch %s %s: %s", batch_id, meta["status"], meta["request_counts"])
        except asyncio.CancelledError:
            meta = self._load_batch(batch_id)
            if meta is not None and meta.get("status") not in {"completed", "failed", "cancelled"}:
                meta["status"] = "cancelled"
                meta["cancelled_at"] = int(time.time())
                self._save_batch(batch_id, meta)
            raise
        finally:
            ev.set()


def httpx_timeout() -> Any:
    # imported lazily so tests can run without an installed httpx in the path
    import httpx
    return httpx.Timeout(600.0, connect=10.0)
