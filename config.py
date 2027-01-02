"""Configuration loading, client identity, time windows, and reasoning defaults."""

from __future__ import annotations

import logging
import math
import tomllib
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Any

LOG = logging.getLogger("bc250-gateway")

# `park_timeout = 0` means "wait forever" in Scheduler.acquire. That is only
# acceptable when no low client can park a request, so the value is floored to
# this as soon as one is declared: a low client parked without a deadline keeps
# the machine awake through `active_requests > 0`.
MIN_LOW_PARK_TIMEOUT_S = 1.0


@dataclass(frozen=True)
class Client:
    """One API key and the priority it carries.

    The key is a credential: it is never logged and never echoed back, including
    in /admin/status. `repr=False` keeps it out of the generated repr too -- one
    stray `LOG.info("%s", client)` is all it would take otherwise.
    """

    name: str
    key: str = field(default="", repr=False)
    priority: str = "high"


LEGACY_CLIENT = Client(name="legacy", priority="high")
ANONYMOUS_CLIENT = Client(name="anonymous", priority="high")


def _parse_night_hours(raw: Any) -> tuple[int, int] | None:
    if not isinstance(raw, (list, tuple)) or len(raw) != 2:
        return None
    try:
        start = int(raw[0])
        end = int(raw[1])
    except (TypeError, ValueError):
        return None
    if not (0 <= start <= 23 and 0 <= end <= 23):
        return None
    return (start, end)


def _parse_time_windows(raw: Any) -> list[tuple[int, int]]:
    """Parse ["HH:MM-HH:MM", ...] into (start_minute, end_minute) in [0, 1440).

    A window with start > end wraps around midnight ("22:00-06:00"). Malformed
    entries are ignored instead of raising: one typo in a config must never take
    the gateway down, and an empty list keeps the old always-open behaviour.
    """
    windows: list[tuple[int, int]] = []
    if not isinstance(raw, (list, tuple)):
        return windows
    for item in raw:
        if not isinstance(item, str):
            continue
        parts = item.split("-")
        if len(parts) != 2:
            continue
        bounds: list[int] = []
        for part in parts:
            bits = [bit.strip() for bit in part.split(":")]
            if len(bits) != 2:
                break
            if not all(len(bit) == 2 and bit.isdigit() for bit in bits):
                break
            hour = int(bits[0])
            minute = int(bits[1])
            if not (0 <= hour <= 23 and 0 <= minute <= 59):
                break
            bounds.append(hour * 60 + minute)
        if len(bounds) != 2:
            continue
        windows.append((bounds[0], bounds[1]))
    return windows


def _parse_model_slots(raw: Any) -> dict[str, int]:
    """Parse the `[queue] model_slots` table into `model_id -> places`.

    Opt-in by design: an entry only exists where the operator declared that the
    backend actually serves that model with `--parallel N`, so a gateway never
    widens concurrency on the strength of a guess. Anything that cannot widen
    (a value below 2, a non-number) is dropped rather than kept around: a model
    capped at one place is the default for every model, and announcing it would
    switch the queue into per-model mode for nothing.
    """
    if not isinstance(raw, dict):
        LOG.warning("[queue] model_slots must be a table (model = places): ignored")
        return {}
    slots: dict[str, int] = {}
    for model, value in raw.items():
        name = str(model).strip()
        try:
            places = int(value)
        except (TypeError, ValueError):
            LOG.warning("[queue] model_slots[%s] = %r is not a number: ignored",
                        name, value)
            continue
        if not name:
            continue
        if places < 2:
            LOG.warning("[queue] model_slots[%s] = %d does not widen anything "
                        "(every model already gets one place): ignored",
                        name, places)
            continue
        slots[name] = places
    return slots


def _parse_co_resident_groups(raw: Any) -> list[list[str]]:
    """Parse the `[queue] co_resident_groups` list of model groups.

    Opt-in: each entry names models llama-swap keeps resident together (e.g.
    `[["Nemotron", "bge-m3"], ["stt-fr", "tts-fr"]]`). Two members never block
    each other or count as a swap; a model outside the group waits until the
    whole group drains. Empty (default) keeps admission exactly as before.
    Malformed entries, groups of fewer than two distinct models and models
    already claimed by an earlier group are ignored with a warning.
    """
    if raw is None or raw == []:
        return []
    if not isinstance(raw, (list, tuple)):
        LOG.warning("[queue] co_resident_groups must be a list of model lists: ignored")
        return []
    groups: list[list[str]] = []
    seen: set[str] = set()
    for entry in raw:
        if not isinstance(entry, (list, tuple)):
            LOG.warning("[queue] co_resident_groups entry %r is not a list: ignored", entry)
            continue
        members: list[str] = []
        for value in entry:
            if not isinstance(value, str):
                LOG.warning("[queue] co_resident_groups entry %r has a non-string model: ignored",
                            value)
                continue
            name = value.strip()
            if not name or name in members:
                continue
            if name in seen:
                LOG.warning("[queue] co_resident_groups: model %r already belongs to an "
                            "earlier group: ignored here", name)
                continue
            members.append(name)
        if len(members) < 2:
            LOG.warning("[queue] co_resident_groups entry %r needs at least two distinct "
                        "models: ignored", entry)
            continue
        groups.append(members)
        seen.update(members)
    return groups


def _parse_reasoning_effort_defaults(raw: Any) -> dict[str, str]:
    """Parse the reasoning_defaults.reasoning_effort_defaults table.

    Opt-in table of model = "level" (e.g. "low"). It exists for models whose
    chat template ignores "disabled" and enable_thinking = false: the gateway
    sets a usable effort level instead of leaving the template's expensive
    default (xhigh = 512 reasoning tokens) in charge.

    Malformed entries are dropped rather than injected: a non-string level, an
    empty level, or an empty model name would produce an invalid request. An
    empty table keeps the historical behaviour.
    """
    if not isinstance(raw, dict):
        LOG.warning("[reasoning_defaults] reasoning_effort_defaults must be a "
                    "table (model = level): ignored")
        return {}
    defaults: dict[str, str] = {}
    for model, value in raw.items():
        name = str(model).strip()
        if not name or not isinstance(value, str):
            continue
        level = value.strip()
        if not level:
            continue
        defaults[name] = level
    return defaults


def is_in_time_windows(minute_of_day: int, windows: list[tuple[int, int]]) -> bool:
    """True when the minute is inside a window.

    Half-open by design: the start minute is included, the end minute is not,
    which is what makes "06:00-07:00" mean sixty minutes and nothing more. A
    zero-length window is empty, not "all day": an unrestricted schedule is an
    empty list.
    """
    minute = int(minute_of_day) % 1440
    for start, end in windows:
        if start == end:
            continue
        if start < end:
            if start <= minute < end:
                return True
        elif minute >= start or minute < end:
            return True
    return False


def seconds_until_next_window(now_dt: datetime, windows: list[tuple[int, int]]) -> int:
    """Whole seconds until the next window opens; never below 1.

    With no usable window the answer is a neutral 60 s rather than an unbounded
    sleep, so a caller that retries re-reads the schedule soon after.
    """
    now_s = (
        now_dt.hour * 3600 + now_dt.minute * 60 + now_dt.second
        + now_dt.microsecond / 1_000_000
    )
    best: float | None = None
    for start, _end in windows:
        if start == _end:
            continue
        delta = (start * 60 - now_s) % 86400.0
        if delta == 0.0:
            delta = 86400.0
        if best is None or delta < best:
            best = delta
    if best is None:
        return 60
    return max(1, int(math.ceil(best)))


@dataclass
class Config:
    listen: str = "127.0.0.1"
    port: int = 8100
    api_key: str = ""

    # Identite = une cle dediee par client (voir [[gateway.clients]]). Absent =
    # aucune priorite : tout le monde est relaye a egalite, comme avant.
    clients: list[Client] = field(default_factory=list)

    # File admission tenue par la passerelle (voir [queue]) :
    backend_slots: int = 0        # 0 = pas de file du tout
    low_slots: int = 1
    park_timeout: float = 120.0
    low_can_wake: bool = True
    low_models: set[str] = field(default_factory=set)

    # Affinite modele (anti-thrashing llama-swap) : dans une meme classe de
    # priorite, servir d'abord les requetes qui visent le modele deja charge en
    # VRAM, plutot que d'en declencher un rechargement disque de 20-60 s. `high`
    # reste strictement prioritaire sur `low`. `affinity_max_skips` borne le
    # reordonnancement (anti-famine) : apres autant d'admissions qui ont double
    # la plus ancienne requete de la classe, celle-ci passe quoi qu'il en coute.
    model_affinity: bool = True
    affinity_max_skips: int = 3

    # Places par modele, opt-in (voir [queue] model_slots) : `modele = N` dit que
    # llama-swap tourne en `--parallel N` pour CE modele, et donc que la file peut
    # lui accorder N places a la fois. Vide (defaut) = aucun modele n'a droit a
    # plus d'une place et la file se contente de `backend_slots` : rien n'est mis
    # en parallele sans que l'operateur ne l'ait declare ici.
    model_slots: dict[str, int] = field(default_factory=dict)

    # Groupes de modeles co-residents (opt-in, voir [queue] co_resident_groups) :
    # liste de groupes de modeles qui tiennent ensemble en VRAM (swap:false).
    # Deux membres du meme groupe ne se bloquent pas et ne comptent pas comme un
    # swap ; un modele hors groupe attend que tout le groupe se vide. Vide
    # (defaut) = comportement inchange.
    co_resident_groups: list[list[str]] = field(default_factory=list)

    # Hors-pointe et batch (voir [queue] low_*) : la priorite basse n'entre
    # qu'en fenetre horaire, quand la carte est deja eveillee (opportuniste),
    # ou pendant une fenetre de batch. Vide = toujours ouvert (compatibilite).
    low_allowed_hours: list[tuple[int, int]] = field(default_factory=list)
    low_allow_when_awake: bool = True
    low_ha_url: str = ""
    low_ha_entity: str = ""
    low_ha_token_env: str = "HA_TOKEN"
    low_ha_allowed_states: set[str] = field(default_factory=lambda: {"on"})
    low_ha_cache_s: float = 60.0
    low_batch_delay_s: float = 0.0
    low_batch_window_s: float = 0.0
    low_batch_interval_s: float = 0.0

    backend_url: str = "http://127.0.0.1:8080"
    # Realtime (WebSocket) backend: the speech-to-speech server. Empty disables
    # the /v1/realtime route. http(s) is normalised to ws(s).
    speech_url: str = ""
    speech_start_command: list[str] = field(default_factory=list)
    speech_stop_command: list[str] = field(default_factory=list)
    speech_command_timeout: float = 30.0
    speech_idle_timeout: float = 300.0
    speech_stop_for_models: set[str] = field(default_factory=set)
    # Route Real-time dédiée au preset audio LFM3 de llama-swap. Elle ne
    # remplace PAS /v1/realtime (réservé au bridge speech-to-speech Conduit).
    # Vide = route désactivée. http(s) est normalisé en ws(s) comme speech_url.
    lfm3_realtime_url: str = ""
    lfm3_realtime_model: str = "LFM3-Audio-2B-Q4_K_M"
    # Noms de clients autorisés à joindre LFM3 sur LE endpoint /v1/realtime
    # historique (utile pour tester depuis Conduit sans changer d'URL). Les
    # autres clients gardent le bridge speech-to-speech. Vide = aucun.
    realtime_lfm3_clients: set[str] = field(default_factory=set)

    health_path: str = "/health"
    health_timeout: float = 3.0
    wake_timeout: float = 180.0
    poll_interval: float = 2.0
    models_cache: str = "/var/lib/bc250-gateway/models.json"
    # Batch API OpenAI-compatible (POST /v1/files, /v1/batches). Opt-in.
    batch_enabled: bool = False
    batch_state_dir: str = ""
    batch_adapter_wait_s: float = 0.5
    batch_adapter_max_group: int = 16
    # Borne d'attente du lot porte par l'adaptateur transparent avant de rendre
    # un 502 diagnostique au client ([batch] adapter_timeout_s). C'est la borne
    # interne : elle doit rester plus courte que adapter_result_timeout_s, qui
    # borne la requete cliente elle-meme.
    batch_adapter_timeout_s: float = 1800.0
    # Borne d'attente d'un resultat dans l'adaptateur transparent. Un lot peut
    # patienter jusqu'a la fenetre hors pointe (24 h) avant d'etre servi : la
    # borne doit donc couvrir une nuit entiere. Elle reste finie pour qu'une
    # future perdue (worker tue, lot annule, bug interne) rende un 502 au client
    # au lieu de le bloquer indefiniment.
    batch_adapter_result_timeout_s: float = 24 * 3600.0

    # Cache de slots KV (auto save/restore des prefixes systeme + tools a
    # travers les swaps llama-swap, voir [slot_cache] et slot_cache.py).
    # Opt-in : exige enabled = true ET un slot_save_path non vide (le meme
    # chemin que --slot-save-path cote llama-server). Fail-open partout.
    slot_cache_enabled: bool = False
    slot_cache_path: str = "/var/lib/bc250/slot-cache"
    slot_cache_state_file: str = ""
    slot_cache_min_prompt_tokens: int = 2000
    slot_cache_idle_delay_s: float = 15.0
    slot_cache_flush_timeout_s: float = 10.0
    slot_cache_restore_timeout_s: float = 8.0
    slot_cache_save_timeout_s: float = 60.0
    slot_cache_load_timeout_s: float = 180.0
    slot_cache_cold_after_idle_s: float = 55.0
    slot_cache_max_files: int = 4
    slot_cache_max_bytes: int = 1_500_000_000
    slot_cache_slot: int = 0
    slot_cache_url_template: str = "{backend_url}/upstream/{model}/slots/{slot}"
    slot_cache_evict_command: list[str] = field(default_factory=list)
    slot_cache_estimated_bytes_per_token: int = 65536

    # Cascade routing (voir [cascade] et cascade.py, ticket #360). Opt-in :
    # desactive par defaut. Un alias virtuel (cascade_alias) tente le pack
    # rapide deja charge, valide la reponse, puis escalade silencieusement
    # vers le modele lourd. Hors conditions, l'alias est reecrit vers le
    # modele lourd avant l'admission.
    cascade_enabled: bool = False
    cascade_alias: str = "bc250-auto-fast"
    cascade_fast_model: str = "NVIDIA-Nemotron-3.5-Bolt-E4B-UD-Q4_K_XL"
    cascade_heavy_model: str = "Qwen3.6-35B-A3B-UD-IQ2_XXS"
    cascade_max_prompt_tokens: int = 8000
    cascade_complex_max_tokens: int = 2048
    cascade_complex_code_lines: int = 12
    cascade_fast_timeout_s: float = 30.0
    cascade_heavy_timeout_s: float = 600.0
    cascade_min_avg_logprob: float = -0.75
    cascade_logprob_min_tokens: int = 3
    cascade_json_hint: bool = True
    cascade_request_logprobs: bool = True
    cascade_require_hot: bool = True
    cascade_hot_probe_timeout_s: float = 1.5
    cascade_hot_check_ttl_s: float = 5.0

    # Pre-chargement (warmup) du modele daily-driver au reveil (voir [warmup] et
    # warmup.py, ticket #416). Opt-in : desactive par defaut. Une requete
    # minimale (max_tokens = 1) est envoyee au modele cible des que la carte
    # passe waking -> ready, pour que llama-swap charge les poids pendant le
    # boot au lieu de payer 10-25 s au premier appel. Jamais bloquant, aucun
    # slot de la file, aucun swap inverse. `warmup_model` vide = repli sur
    # `cascade_fast_model` (le pack daily-driver resident).
    warmup_enabled: bool = False
    warmup_model: str = ""
    warmup_timeout_s: float = 180.0

    # Raisonnement des modeles qui le font par defaut. Un client qui envoie
    # deja le champ garde toujours la main. Voir apply_reasoning_defaults().
    reasoning_chat_template_disable: set[str] = field(default_factory=set)
    reasoning_effort_disable: set[str] = field(default_factory=set)
    # Niveau par defaut pour les modeles qui ignorent "disabled" et
    # enable_thinking = false (voir reasoning_effort_defaults). Jamais ecrit sur
    # un champ deja present dans la requete du client.
    reasoning_effort_defaults: dict[str, str] = field(default_factory=dict)

    wake_command: list[str] = field(default_factory=list)
    wake_command_timeout: float = 60.0
    cycle_after_failures: int = 2
    post_wake_check_command: list[str] = field(default_factory=list)
    post_wake_check_timeout: float = 15.0

    shutdown_enabled: bool = True
    idle_timeout: float = 1800.0
    low_idle_timeout: float = 0.0
    night_idle_timeout: float = 0.0
    night_hours: tuple[int, int] | None = None
    min_uptime: float = 300.0
    poweroff_command: list[str] = field(default_factory=list)
    plug_off_command: list[str] = field(default_factory=list)
    pre_sleep_command: list[str] = field(default_factory=list)
    pre_sleep_timeout: float = 20.0
    down_timeout: float = 120.0
    plug_off_grace: float = 90.0
    cycle_delay: float = 8.0

    keepawake_file: str = "/var/lib/bc250-gateway/keep-awake"
    monitor_interval: float = 15.0

    # Journal d'audit persistant des evenements admin/prise (ticket #456,
    # voir audit_log.py) : une ligne JSON par maintenance_on/off/expiree,
    # wake et plug_on/off dans maintenance-audit.jsonl. Vide (defaut) = a cote
    # de models_cache ; BC250_GATEWAY_AUDIT_LOG prime sur ce chemin. Rotation
    # par octets et par lignes, audit_log_backups archives conservees.
    audit_enabled: bool = True
    audit_log_path: str = ""
    audit_log_max_bytes: int = 1_000_000
    audit_log_max_lines: int = 10_000
    audit_log_backups: int = 2

    def resolved_warmup_model(self) -> str:
        """Model warmed after a wake: `[warmup] model`, else the daily-driver pack.

        No `[gateway] default_model` exists in this repository. The equivalent
        already configured is the resident daily-driver pack named as cascade's
        `fast_model` (Nemotron-E4B by default): an explicit `warmup_model`
        wins, an empty one falls back to it, and both empty leave the warmup
        with nothing to load (disabled with a warning at load time).
        """
        explicit = str(self.warmup_model or "").strip()
        if explicit:
            return explicit
        return str(self.cascade_fast_model or "").strip()

    def resolved_park_timeout(self) -> float:
        """park_timeout as the scheduler must use it.

        ``0`` disables the low-priority deadline entirely, which pins the machine
        awake for as long as a low request keeps waiting. Floor it as soon as a
        low client (or a low-routed model) is declared; with no such client, or
        with the queue disabled, the configured value is kept untouched.
        """
        if self.park_timeout > 0 or self.backend_slots <= 0:
            return self.park_timeout
        if any(client.priority == "low" for client in self.clients) or self.low_models:
            return MIN_LOW_PARK_TIMEOUT_S
        return 0.0

    @classmethod
    def load(cls, path: str) -> Config:
        raw = tomllib.loads(Path(path).read_text(encoding="utf-8"))
        c = cls()
        g = raw.get("gateway", {})
        c.listen = g.get("listen", c.listen)
        c.port = int(g.get("port", c.port))
        c.api_key = g.get("api_key", c.api_key)

        c.clients = []
        for i, item in enumerate(g.get("clients", []), 1):
            name = str(item.get("name") or f"client-{i}")
            key = str(item.get("key", ""))
            if not key:
                LOG.warning("gateway.clients[%d] (%s) has no key: entry inert, "
                            "never used for authentication", i, name)
            c.clients.append(Client(
                name=name,
                key=key,
                priority="low" if str(item.get("priority", "high")).lower() == "low" else "high",
            ))

        q = raw.get("queue", {})
        c.backend_slots = max(0, int(q.get("backend_slots", c.backend_slots)))
        c.low_slots = max(1, int(q.get("low_slots", c.low_slots)))
        c.park_timeout = max(0.0, float(q.get("park_timeout", c.park_timeout)))
        resolved_park_timeout = c.resolved_park_timeout()
        if resolved_park_timeout != c.park_timeout:
            LOG.warning("queue.park_timeout = %g with a low client would park "
                        "requests forever: clamped to %gs",
                        c.park_timeout, resolved_park_timeout)
            c.park_timeout = resolved_park_timeout
        c.low_can_wake = bool(q.get("low_can_wake", c.low_can_wake))
        c.low_models = set(q.get("low_models", []))
        c.model_affinity = bool(q.get("model_affinity", c.model_affinity))
        # 0 n'aurait plus d'anti-famine du tout : la plus ancienne requete de la
        # classe pourrait attendre indefiniment derriere les requetes affines.
        c.affinity_max_skips = max(1, int(q.get("affinity_max_skips", c.affinity_max_skips)))
        c.model_slots = _parse_model_slots(q.get("model_slots", {}))
        c.co_resident_groups = _parse_co_resident_groups(q.get("co_resident_groups", []))
        if c.co_resident_groups and c.backend_slots <= 0:
            LOG.warning("[queue] co_resident_groups is set but backend_slots = 0: no "
                        "admission queue, so the groups never apply")
        if c.model_slots and c.backend_slots <= 0:
            # Sans file, aucune place n'est comptee : le parallelisme par modele
            # est inerte, et l'annoncer evite de croire qu'il agit.
            LOG.warning("[queue] model_slots is set but backend_slots = 0: no "
                        "admission queue, so the per-model places never apply")
        elif c.model_slots:
            over = {m: n for m, n in c.model_slots.items() if n > c.backend_slots}
            if over:
                LOG.warning("[queue] model_slots %s exceed backend_slots = %d: "
                            "the global limit still caps them", over, c.backend_slots)

        c.low_allowed_hours = _parse_time_windows(q.get("low_allowed_hours", []))
        c.low_allow_when_awake = bool(q.get("low_allow_when_awake", c.low_allow_when_awake))
        c.low_ha_url = str(q.get("low_ha_url", c.low_ha_url) or "").rstrip("/")
        c.low_ha_entity = str(q.get("low_ha_entity", c.low_ha_entity) or "").strip()
        c.low_ha_token_env = str(
            q.get("low_ha_token_env", c.low_ha_token_env) or "HA_TOKEN").strip() or "HA_TOKEN"
        states_raw = q.get("low_ha_allowed_states", c.low_ha_allowed_states)
        if isinstance(states_raw, str):
            states_raw = [states_raw]
        c.low_ha_allowed_states = {
            str(s).strip().lower() for s in states_raw
        } or {"on"}
        c.low_ha_cache_s = max(0.0, float(q.get("low_ha_cache_s", c.low_ha_cache_s)))
        c.low_batch_delay_s = max(0.0, float(q.get("low_batch_delay_s", c.low_batch_delay_s)))
        c.low_batch_window_s = max(0.0, float(q.get("low_batch_window_s", c.low_batch_window_s)))
        c.low_batch_interval_s = max(
            0.0, float(q.get("low_batch_interval_s", c.low_batch_interval_s)))
        # Une fenetre plus longue que son intervalle ne se referme jamais : la
        # priorite basse entrerait en permanence. La borne est l'intervalle.
        if c.low_batch_interval_s > 0 and c.low_batch_window_s > c.low_batch_interval_s:
            LOG.warning("queue.low_batch_window_s (%gs) exceeds low_batch_interval_s "
                        "(%gs): the window would never close, clamped to the interval",
                        c.low_batch_window_s, c.low_batch_interval_s)
            c.low_batch_window_s = c.low_batch_interval_s

        b = raw.get("backend", {})
        c.backend_url = b.get("base_url", c.backend_url).rstrip("/")
        c.health_path = b.get("health_path", c.health_path)
        c.health_timeout = float(b.get("health_timeout", c.health_timeout))
        c.wake_timeout = float(b.get("wake_timeout", c.wake_timeout))
        c.poll_interval = float(b.get("poll_interval", c.poll_interval))
        c.models_cache = b.get("models_cache", c.models_cache)

        ba = raw.get("batch", {})
        c.batch_enabled = bool(ba.get("enabled", c.batch_enabled))
        c.batch_state_dir = str(ba.get("state_dir", c.batch_state_dir) or "")
        c.batch_adapter_wait_s = max(0.0, float(ba.get("adapter_wait_s", c.batch_adapter_wait_s)))
        c.batch_adapter_max_group = max(1, int(ba.get("adapter_max_group", c.batch_adapter_max_group)))
        c.batch_adapter_timeout_s = max(
            1.0, float(ba.get("adapter_timeout_s", c.batch_adapter_timeout_s)))
        c.batch_adapter_result_timeout_s = max(
            1.0, float(ba.get("adapter_result_timeout_s", c.batch_adapter_result_timeout_s)))

        sc = raw.get("slot_cache", {})
        if not isinstance(sc, dict):
            LOG.warning("[slot_cache] must be a table: ignored")
            sc = {}
        c.slot_cache_enabled = bool(sc.get("enabled", c.slot_cache_enabled))
        # slot_save_path est le nom canonique (drapeau llama-server) ; cache_dir
        # reste accepte comme alias. Vide = cache desactive.
        raw_path = sc.get("slot_save_path", sc.get("cache_dir", ""))
        c.slot_cache_path = str(raw_path or "").strip()
        c.slot_cache_state_file = str(sc.get("state_file", c.slot_cache_state_file) or "").strip()
        c.slot_cache_min_prompt_tokens = max(
            0, int(sc.get("min_prompt_tokens", c.slot_cache_min_prompt_tokens)))
        c.slot_cache_idle_delay_s = max(
            0.0, float(sc.get("idle_delay_s", c.slot_cache_idle_delay_s)))
        c.slot_cache_flush_timeout_s = max(
            0.1, float(sc.get("flush_timeout_s", c.slot_cache_flush_timeout_s)))
        c.slot_cache_restore_timeout_s = max(
            0.1, float(sc.get("restore_timeout_s", c.slot_cache_restore_timeout_s)))
        c.slot_cache_save_timeout_s = max(
            0.1, float(sc.get("save_timeout_s", c.slot_cache_save_timeout_s)))
        c.slot_cache_load_timeout_s = max(
            0.0, float(sc.get("load_timeout_s", c.slot_cache_load_timeout_s)))
        c.slot_cache_cold_after_idle_s = max(
            0.0, float(sc.get("cold_after_idle_s", c.slot_cache_cold_after_idle_s)))
        c.slot_cache_max_files = max(0, int(sc.get("max_files", c.slot_cache_max_files)))
        c.slot_cache_max_bytes = max(0, int(sc.get("max_bytes", c.slot_cache_max_bytes)))
        c.slot_cache_slot = max(0, int(sc.get("slot", c.slot_cache_slot)))
        c.slot_cache_url_template = str(
            sc.get("url_template", c.slot_cache_url_template) or c.slot_cache_url_template)
        evict = sc.get("evict_command", c.slot_cache_evict_command)
        c.slot_cache_evict_command = [str(x) for x in evict] if isinstance(evict, list) else []
        c.slot_cache_estimated_bytes_per_token = max(
            1, int(sc.get("estimated_bytes_per_token", c.slot_cache_estimated_bytes_per_token)))
        if c.slot_cache_enabled and not c.slot_cache_path:
            LOG.warning("[slot_cache] enabled = true but slot_save_path is empty: disabled")

        ca = raw.get("cascade", {})
        if not isinstance(ca, dict):
            LOG.warning("[cascade] must be a table: ignored")
            ca = {}
        c.cascade_enabled = bool(ca.get("enabled", c.cascade_enabled))
        c.cascade_alias = str(ca.get("alias", c.cascade_alias) or "").strip() or c.cascade_alias
        c.cascade_fast_model = str(ca.get("fast_model", c.cascade_fast_model) or "").strip()
        c.cascade_heavy_model = str(ca.get("heavy_model", c.cascade_heavy_model) or "").strip()
        c.cascade_max_prompt_tokens = max(
            1, int(ca.get("max_prompt_tokens", c.cascade_max_prompt_tokens)))
        c.cascade_complex_max_tokens = max(
            1, int(ca.get("complex_max_tokens", c.cascade_complex_max_tokens)))
        c.cascade_complex_code_lines = max(
            1, int(ca.get("complex_code_lines", c.cascade_complex_code_lines)))
        c.cascade_fast_timeout_s = max(
            0.1, float(ca.get("fast_timeout_s", c.cascade_fast_timeout_s)))
        c.cascade_heavy_timeout_s = max(
            1.0, float(ca.get("heavy_timeout_s", c.cascade_heavy_timeout_s)))
        try:
            min_lp = float(ca.get("min_avg_logprob", c.cascade_min_avg_logprob))
        except (TypeError, ValueError):
            min_lp = c.cascade_min_avg_logprob
        # Un seuil positif escaladerait presque tout ; 0 est la borne neutre.
        c.cascade_min_avg_logprob = min(0.0, min_lp) if math.isfinite(min_lp) else -0.75
        c.cascade_logprob_min_tokens = max(
            1, int(ca.get("logprob_min_tokens", c.cascade_logprob_min_tokens)))
        c.cascade_json_hint = bool(ca.get("json_hint", c.cascade_json_hint))
        c.cascade_request_logprobs = bool(
            ca.get("request_logprobs", c.cascade_request_logprobs))
        c.cascade_require_hot = bool(ca.get("require_hot", c.cascade_require_hot))
        c.cascade_hot_probe_timeout_s = max(
            0.1, float(ca.get("hot_probe_timeout_s", c.cascade_hot_probe_timeout_s)))
        c.cascade_hot_check_ttl_s = max(
            0.0, float(ca.get("hot_check_ttl_s", c.cascade_hot_check_ttl_s)))
        if c.cascade_enabled and not (c.cascade_fast_model and c.cascade_heavy_model):
            LOG.warning("[cascade] enabled = true requires fast_model and heavy_model: disabled")
            c.cascade_enabled = False
        elif c.cascade_enabled and c.cascade_fast_model == c.cascade_heavy_model:
            LOG.warning("[cascade] fast_model == heavy_model: disabled")
            c.cascade_enabled = False
        elif c.cascade_enabled and c.cascade_alias in {
                c.cascade_fast_model, c.cascade_heavy_model}:
            LOG.warning("[cascade] alias collides with a real model id: disabled")
            c.cascade_enabled = False

        wu = raw.get("warmup", {})
        if not isinstance(wu, dict):
            LOG.warning("[warmup] must be a table: ignored")
            wu = {}
        enabled_raw = wu.get("enabled", c.warmup_enabled)
        if isinstance(enabled_raw, bool):
            c.warmup_enabled = enabled_raw
        else:
            LOG.warning("[warmup] enabled = %r is not a boolean: keeping %s",
                        enabled_raw, c.warmup_enabled)
        model_raw = wu.get("model", c.warmup_model)
        if isinstance(model_raw, str):
            c.warmup_model = model_raw.strip()
        else:
            LOG.warning("[warmup] model = %r is not a string: ignored (fallback model)", model_raw)
            c.warmup_model = ""
        timeout_raw = wu.get("timeout_s", c.warmup_timeout_s)
        try:
            if isinstance(timeout_raw, bool):
                raise TypeError("boolean is not a timeout")
            timeout = float(timeout_raw)
            if not math.isfinite(timeout):
                raise ValueError("timeout must be finite")
            c.warmup_timeout_s = max(1.0, timeout)
        except (TypeError, ValueError):
            LOG.warning("[warmup] timeout_s = %r is not a positive number: keeping %gs",
                        timeout_raw, c.warmup_timeout_s)
        if c.warmup_enabled and not c.resolved_warmup_model():
            LOG.warning("[warmup] enabled = true but neither warmup.model nor "
                        "cascade.fast_model is set: disabled")
            c.warmup_enabled = False

        r = raw.get("reasoning_defaults", {})
        c.reasoning_chat_template_disable = set(r.get("chat_template_disable", []))
        c.reasoning_effort_disable = set(r.get("reasoning_effort_disable", []))
        c.reasoning_effort_defaults = _parse_reasoning_effort_defaults(
            r.get("reasoning_effort_defaults", {}))

        sp = raw.get("speech", {})
        c.speech_url = str(sp.get("base_url", c.speech_url) or "").rstrip("/")
        if c.speech_url.startswith("http://"):
            c.speech_url = "ws://" + c.speech_url[len("http://"):]
        elif c.speech_url.startswith("https://"):
            c.speech_url = "wss://" + c.speech_url[len("https://"):]
        c.speech_start_command = list(sp.get("start_command", []))
        c.speech_stop_command = list(sp.get("stop_command", []))
        c.speech_command_timeout = float(sp.get("command_timeout", c.speech_command_timeout))
        c.speech_idle_timeout = max(0.0, float(sp.get("idle_timeout", c.speech_idle_timeout)))
        c.speech_stop_for_models = set(sp.get("stop_for_models", []))

        lf = raw.get("realtime_lfm3", {})
        c.lfm3_realtime_url = str(lf.get("base_url", c.lfm3_realtime_url) or "").rstrip("/")
        if c.lfm3_realtime_url.startswith("http://"):
            c.lfm3_realtime_url = "ws://" + c.lfm3_realtime_url[len("http://"):]
        elif c.lfm3_realtime_url.startswith("https://"):
            c.lfm3_realtime_url = "wss://" + c.lfm3_realtime_url[len("https://"):]
        c.lfm3_realtime_model = str(lf.get("model", c.lfm3_realtime_model))
        c.realtime_lfm3_clients = set(lf.get("clients", []))

        w = raw.get("wake", {})
        c.wake_command = list(w.get("command", []))
        c.wake_command_timeout = float(w.get("timeout", c.wake_command_timeout))
        c.cycle_after_failures = max(1, int(w.get("cycle_after_failures", c.cycle_after_failures)))
        c.post_wake_check_command = list(w.get("post_wake_check_command", []))
        c.post_wake_check_timeout = float(w.get("post_wake_check_timeout", c.post_wake_check_timeout))

        s = raw.get("shutdown", {})
        c.shutdown_enabled = bool(s.get("enabled", c.shutdown_enabled))
        c.idle_timeout = float(s.get("idle_timeout", c.idle_timeout))
        c.low_idle_timeout = max(0.0, float(s.get("low_idle_timeout", c.low_idle_timeout)))
        c.night_idle_timeout = max(0.0, float(s.get("night_idle_timeout", c.night_idle_timeout)))
        c.night_hours = _parse_night_hours(s.get("night_hours"))
        c.min_uptime = float(s.get("min_uptime", c.min_uptime))
        c.poweroff_command = list(s.get("poweroff_command", []))
        c.plug_off_command = list(s.get("plug_off_command", []))
        c.pre_sleep_command = list(s.get("pre_sleep_command", []))
        c.pre_sleep_timeout = float(s.get("pre_sleep_timeout", c.pre_sleep_timeout))
        c.down_timeout = float(s.get("down_timeout", c.down_timeout))
        c.plug_off_grace = max(0.0, float(s.get("plug_off_grace", c.plug_off_grace)))
        c.cycle_delay = float(s.get("cycle_delay", c.cycle_delay))

        k = raw.get("keepawake", {})
        c.keepawake_file = k.get("flag_file", c.keepawake_file)

        au = raw.get("audit", {})
        if not isinstance(au, dict):
            LOG.warning("[audit] must be a table: ignored")
            au = {}
        c.audit_enabled = bool(au.get("enabled", c.audit_enabled))
        c.audit_log_path = str(au.get("path", c.audit_log_path) or "").strip()
        for attr, key, floor, cap in (
                ("audit_log_max_bytes", "max_bytes", 64, None),
                ("audit_log_max_lines", "max_lines", 1, None),
                ("audit_log_backups", "backups", 0, 5)):
            if key not in au:
                continue
            try:
                value = int(au[key])
            except (TypeError, ValueError):
                LOG.warning("[audit] %s = %r is not an integer: keeping %s",
                            key, au[key], getattr(c, attr))
                continue
            value = max(floor, value)
            if cap is not None:
                value = min(cap, value)
            setattr(c, attr, value)

        c.monitor_interval = float(b.get("monitor_interval", c.monitor_interval))
        return c


def apply_reasoning_defaults(cfg: Config, path: str, payload: Any) -> bool:
    """Inject a model-specific reasoning default into a chat-completions body.

    Explicit client fields always win, including an explicit null: a field
    present in the body is never rewritten. Returns True when the body changed
    so the caller can re-serialize it before forwarding.

    Only v1/chat/completions is touched; other endpoints pass through. When a
    model appears in both reasoning_effort_disable and reasoning_effort_defaults,
    the disable list wins: it is the older, explicit "turn reasoning off"
    decision, so existing configurations keep their behaviour and the outcome
    stays deterministic. The defaults table is the fallback for models whose
    chat template ignores "disabled" altogether.
    """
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
    elif (model in cfg.reasoning_effort_defaults
          and "reasoning_effort" not in payload):
        level = cfg.reasoning_effort_defaults[model]
        if level:
            payload["reasoning_effort"] = level
            changed = True
    if changed:
        LOG.info("reasoning default injected for model %s", model)
    return changed
