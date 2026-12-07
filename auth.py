"""Authentication: which callers may use the gateway, and at which priority."""
from __future__ import annotations

from typing import Any

from config import ANONYMOUS_CLIENT, LEGACY_CLIENT, Client, Config


def auth_required(cfg: Config) -> bool:
    """True when at least one usable credential exists."""
    return bool(cfg.api_key) or any(client.key for client in cfg.clients)


def known_clients(cfg: Config) -> list[dict[str, str]]:
    """Clients advertised by /admin/status: name + priority, never a key."""
    usable = [{"name": c.name, "priority": c.priority} for c in cfg.clients if c.key]
    if usable:
        return usable
    implicit = LEGACY_CLIENT if cfg.api_key else ANONYMOUS_CLIENT
    return [{"name": implicit.name, "priority": implicit.priority}]


def resolve_client(cfg: Config, authorization: str) -> Client | None:
    """Map an Authorization header to a client record, or None when unauthorized."""
    token = authorization[7:] if authorization.startswith("Bearer ") else ""
    if not auth_required(cfg):
        return ANONYMOUS_CLIENT
    for client in cfg.clients:
        if client.key and token == client.key:
            return Client(name=client.name, priority=client.priority)
    if cfg.api_key and token == cfg.api_key:
        return LEGACY_CLIENT
    return None


def low_wake_refusal() -> dict[str, Any]:
    """Body for a low-priority request that finds the node asleep and may not wake it."""
    return {"error": {"message": "low-priority client cannot wake the backend "
                                 "(queue.low_can_wake = false)",
                      "type": "backend_asleep",
                      "priority": "low"}}
