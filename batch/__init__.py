"""Batch API internals: persistent store, replay worker and request adapter."""
from __future__ import annotations

import asyncio
from collections.abc import Callable
from pathlib import Path
from typing import Any

from fastapi import Request

from batch.adapter import BatchAdapterMixin
from batch.store import BatchStoreMixin
from batch.worker import BatchWorkerMixin


class BatchManager(BatchStoreMixin, BatchWorkerMixin, BatchAdapterMixin):
    """Files + Batches API state machine: store, worker and adapter."""
    def __init__(
        self,
        state_dir: Path,
        gw: Any,
        cfg: Any,
        auth_fn: Callable[[Request], Any],
        reasoning_fn: Callable[[Any, str, Any], bool],
    ) -> None:
        self.dir = state_dir
        self.dir.mkdir(parents=True, exist_ok=True)
        (self.dir / "files").mkdir(exist_ok=True)
        (self.dir / "batches").mkdir(exist_ok=True)
        self.gw = gw
        self.cfg = cfg
        self.auth_fn = auth_fn
        self.reasoning_fn = reasoning_fn
        self.tasks: dict[str, asyncio.Task[None]] = {}
        self._done_events: dict[str, asyncio.Event] = {}
        # Transparent adapter: groups individual /batch/v1/chat/completions
        # calls into one gateway batch. Kept small and short-lived.
        self.wait_s = float(getattr(cfg, "batch_adapter_wait_s", 0.5))
        self.max_group = int(getattr(cfg, "batch_adapter_max_group", 16))
        # Deux bornes imbriquees, toutes deux configurables :
        #  - adapter_timeout_s ([batch] adapter_timeout_s) borne l'attente du lot
        #    porte par l'adaptateur et rend un 502 diagnostique ;
        #  - group_timeout_s ([batch] adapter_result_timeout_s) borne la requete
        #    cliente elle-meme, plus large (24 h : le lot peut attendre la
        #    fenetre hors pointe).
        self.adapter_timeout_s = float(getattr(cfg, "batch_adapter_timeout_s", 1800.0))
        self.group_timeout_s = float(getattr(cfg, "batch_adapter_result_timeout_s", 24 * 3600.0))
        self.pending: list[tuple[dict[str, Any], asyncio.Future[Any]]] = []
        self._pending_lock = asyncio.Lock()
        # _flush_task ne porte que la temporisation wait_s : une tache de flush
        # n'y est jamais stockee, donc on ne peut pas annuler un flush qui a
        # deja extrait son groupe.
        self._flush_task: asyncio.Task[None] | None = None
        self._flushes: set[asyncio.Task[None]] = set()
        # Conserve pour compatibilite : l'execution n'est plus serialisee par
        # ce verrou. La borne est un semaphore par modele partage entre TOUS
        # les lots du BatchManager (min(model_cap, low_slots), 1 par defaut) :
        # deux lots concurrents ne depassent jamais ce que le backend sert en
        # parallele. Le worker ne prend toujours pas de Ticket du planificateur
        # (son park_timeout ferait echouer les lots).
        self._model_semaphores: dict[str, asyncio.Semaphore] = {}
        self._run_lock = asyncio.Lock()
