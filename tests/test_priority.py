#!/usr/bin/env python3
"""Unit tests for client priorities and the gateway-owned admission queue.

No pytest and no sockets: the Scheduler (and one Gateway) are driven directly in
asyncio, so every check is a few lines and a failure names its own cause.

    python tests/test_priority.py

Prints one `PASS <name>` per check, `FAIL <name>: detail` otherwise, and exits
non-zero on the first failure count.
"""
import asyncio
import logging
import pathlib
import sys
import tempfile
import time

import httpx

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent.parent))

import gateway  # noqa: E402

ok_count = 0
fail_count = 0


def check(name: str, cond: bool, detail: str = "") -> None:
    global ok_count, fail_count
    if cond:
        ok_count += 1
        print(f"PASS {name}")
    else:
        fail_count += 1
        print(f"FAIL {name}: {detail}")


async def wait_for(pred, timeout: float = 5.0) -> bool:
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if pred():
            return True
        await asyncio.sleep(0.005)
    return False


async def grab(sched: gateway.Scheduler, priority: str, name: str, order: list[str]):
    ticket = await sched.acquire(priority)
    order.append(name)
    return ticket


# --------------------------------------------------------------------------- #
# scheduler
# --------------------------------------------------------------------------- #
async def test_queue_disabled() -> None:
    sched = gateway.Scheduler(slot_limit=0, low_slots=1, park_timeout=5.0)
    started = time.monotonic()
    tickets = await asyncio.gather(*[sched.acquire("low") for _ in range(8)])
    elapsed = time.monotonic() - started
    check("file désactivée: 8 requêtes admises immédiatement", elapsed < 0.1, f"{elapsed:.3f}s")
    check("file désactivée: rien n'est compté",
          sched.snapshot()["running_low"] == 0 and sched.snapshot()["waiting_low"] == 0,
          str(sched.snapshot()))
    for ticket in tickets:
        ticket.release()
    check("file désactivée: release sans effet", sched.snapshot()["running_low"] == 0,
          str(sched.snapshot()))


async def test_strict_priority() -> None:
    sched = gateway.Scheduler(slot_limit=1, low_slots=1, park_timeout=30.0)
    order: list[str] = []
    held = await grab(sched, "low", "low1", order)
    low2 = asyncio.create_task(grab(sched, "low", "low2", order))
    await wait_for(lambda: len(sched.waiting["low"]) == 1)
    high1 = asyncio.create_task(grab(sched, "high", "high1", order))
    await wait_for(lambda: len(sched.waiting["high"]) == 1)
    check("priorité: le second low attend", order == ["low1"], str(order))
    held.release()
    ticket_high = await asyncio.wait_for(high1, 1.0)
    check("priorité: le high passe devant le low qui attendait", order == ["low1", "high1"], str(order))
    ticket_high.release()
    ticket_low = await asyncio.wait_for(low2, 1.0)
    check("priorité: le low attendu progresse ensuite", order == ["low1", "high1", "low2"], str(order))
    ticket_low.release()
    check("priorité: compteurs revenus à zéro", sched.snapshot() == {
        "slot_limit": 1, "low_slots": 1, "waiting_high": 0, "waiting_low": 0,
        "running_high": 0, "running_low": 0}, str(sched.snapshot()))


async def test_low_never_exceeds_low_slots() -> None:
    sched = gateway.Scheduler(slot_limit=4, low_slots=1, park_timeout=30.0)
    state = {"now": 0, "peak": 0}

    async def one() -> None:
        ticket = await sched.acquire("low")
        state["now"] += 1
        state["peak"] = max(state["peak"], state["now"])
        await asyncio.sleep(0.05)
        state["now"] -= 1
        ticket.release()

    await asyncio.gather(*[one() for _ in range(4)])
    check("low: jamais plus de low_slots en parallèle", state["peak"] == 1, f"pic={state['peak']}")
    check("low: file vidée à la fin", sched.snapshot()["running_low"] == 0
          and sched.snapshot()["waiting_low"] == 0, str(sched.snapshot()))


async def test_high_uses_all_slots() -> None:
    sched = gateway.Scheduler(slot_limit=4, low_slots=1, park_timeout=30.0)
    state = {"now": 0, "peak": 0}

    async def one() -> None:
        ticket = await sched.acquire("high")
        state["now"] += 1
        state["peak"] = max(state["peak"], state["now"])
        await asyncio.sleep(0.05)
        state["now"] -= 1
        ticket.release()

    await asyncio.gather(*[one() for _ in range(4)])
    check("high: les 4 créneaux sont utilisables", state["peak"] == 4, f"pic={state['peak']}")


async def test_low_admitted_while_high_runs() -> None:
    sched = gateway.Scheduler(slot_limit=2, low_slots=1, park_timeout=30.0)
    high = await sched.acquire("high")
    started = time.monotonic()
    low = await asyncio.wait_for(sched.acquire("low"), 1.0)
    elapsed = time.monotonic() - started
    # Un high qui TOURNE ne bloque pas un low : seule une attente high compte.
    check("pas de blocage: un high en cours ne parque pas un low", elapsed < 0.1, f"{elapsed:.3f}s")
    check("pas de blocage: les deux tournent", sched.snapshot()["running_high"] == 1
          and sched.snapshot()["running_low"] == 1, str(sched.snapshot()))
    low.release()
    high.release()


async def test_park_timeout() -> None:
    sched = gateway.Scheduler(slot_limit=1, low_slots=1, park_timeout=0.2)
    held = await sched.acquire("low")
    started = time.monotonic()
    timed_out = False
    try:
        await sched.acquire("low")
    except gateway.QueueTimeout:
        timed_out = True
    elapsed = time.monotonic() - started
    check("park_timeout: QueueTimeout levé", timed_out, f"elapsed={elapsed:.2f}s")
    check("park_timeout: levé après park_timeout", 0.15 <= elapsed < 2.0, f"{elapsed:.2f}s")
    check("park_timeout: aucun ticket fantôme", sched.snapshot()["waiting_low"] == 0,
          str(sched.snapshot()))
    held.release()
    check("park_timeout: compteur revenu à 0", sched.snapshot()["running_low"] == 0,
          str(sched.snapshot()))
    later = await asyncio.wait_for(sched.acquire("low"), 1.0)
    check("park_timeout: une requête suivante est admise", sched.snapshot()["running_low"] == 1,
          str(sched.snapshot()))
    later.release()


async def test_high_never_expires() -> None:
    sched = gateway.Scheduler(slot_limit=1, low_slots=1, park_timeout=0.1)
    held = await sched.acquire("low")
    task = asyncio.create_task(sched.acquire("high"))
    await wait_for(lambda: len(sched.waiting["high"]) == 1)
    await asyncio.sleep(0.3)
    check("high: park_timeout ne s'applique pas", not task.done(), "le high a expiré")
    held.release()
    ticket = await asyncio.wait_for(task, 1.0)
    check("high: admis dès le créneau libéré", sched.snapshot()["running_high"] == 1,
          str(sched.snapshot()))
    ticket.release()


async def test_cancelled_waiter() -> None:
    sched = gateway.Scheduler(slot_limit=1, low_slots=1, park_timeout=30.0)
    held = await sched.acquire("low")
    task = asyncio.create_task(sched.acquire("low"))
    await wait_for(lambda: len(sched.waiting["low"]) == 1)
    task.cancel()
    try:
        await task
    except asyncio.CancelledError:
        pass
    check("annulation: ticket retiré de la file", len(sched.waiting["low"]) == 0,
          str(sched.snapshot()))
    held.release()
    check("annulation: aucun créneau perdu", sched.snapshot()["running_low"] == 0,
          str(sched.snapshot()))
    later = await asyncio.wait_for(sched.acquire("low"), 1.0)
    check("annulation: une requête suivante est admise",
          sched.snapshot()["running_low"] == 1, str(sched.snapshot()))
    later.release()


async def test_drop_granted_ticket() -> None:
    # Le cas que le code doit traiter sans fuite : le ticket vient d'être accordé
    # au moment où son attente est annulée. drop() est exactement ce chemin.
    sched = gateway.Scheduler(slot_limit=1, low_slots=1, park_timeout=30.0)
    ticket = await sched.acquire("low")
    check("accordé puis annulé: le créneau était pris", sched.snapshot()["running_low"] == 1,
          str(sched.snapshot()))
    sched.drop(ticket)
    check("accordé puis annulé: créneau rendu immédiatement",
          sched.snapshot()["running_low"] == 0, str(sched.snapshot()))
    sched.drop(ticket)
    ticket.release()
    check("accordé puis annulé: double release sans effet",
          sched.snapshot()["running_low"] == 0, str(sched.snapshot()))
    nxt = await asyncio.wait_for(sched.acquire("low"), 1.0)
    check("accordé puis annulé: la file reste utilisable",
          sched.snapshot()["running_low"] == 1, str(sched.snapshot()))
    nxt.release()


async def test_fifo() -> None:
    sched = gateway.Scheduler(slot_limit=1, low_slots=1, park_timeout=30.0)
    order: list[str] = []
    held = await grab(sched, "low", "a", order)
    tasks = []
    for i, name in enumerate(("b", "c", "d"), start=1):
        tasks.append(asyncio.create_task(grab(sched, "low", name, order)))
        await wait_for(lambda i=i: len(sched.waiting["low"]) == i)
    held.release()
    expected = ["a"]
    for index, name in enumerate(("b", "c", "d")):
        expected = expected + [name]
        ticket = await asyncio.wait_for(tasks[index], 1.0)
        check(f"FIFO: ordre d'admission {expected}", order == expected, str(order))
        ticket.release()
    check("FIFO: file vide", len(sched.waiting["low"]) == 0, str(sched.snapshot()))


async def test_cancel_after_grant() -> None:
    # Le ticket est accordé, la tâche est annulée avant d'avoir repris : le
    # scheduler doit rendre le créneau au lieu de le perdre.
    sched = gateway.Scheduler(slot_limit=1, low_slots=1, park_timeout=30.0)
    held = await sched.acquire("low")
    task = asyncio.create_task(sched.acquire("low"))
    await wait_for(lambda: len(sched.waiting["low"]) == 1)
    held.release()
    task.cancel()
    try:
        await task
    except asyncio.CancelledError:
        pass
    check("annulation juste après l'accord: aucun créneau fuyant",
          sched.snapshot()["running_low"] == 0, str(sched.snapshot()))
    later = await asyncio.wait_for(sched.acquire("low"), 1.0)
    check("annulation juste après l'accord: la file reste utilisable",
          sched.snapshot()["running_low"] == 1, str(sched.snapshot()))
    later.release()


async def test_stream_generator_never_leaks() -> None:
    """Le vrai blocage : créneau accordé, jamais lu par le générateur.

    La tâche d'acquisition se termine (ticket en main) avant que le générateur
    n'exécute `acquire.result()`; le générateur est ensuite annulé (client qui
    raccroche). Sans relâchement dans le finally, running_* reste à 1 pour
    toujours et la passerelle est morte sans le dire.
    """
    gw = gateway.Gateway(gateway.Config(backend_slots=1, low_slots=1, park_timeout=30.0))
    for priority in ("low", "high"):
        gw.state = "ready"           # pas de pré-réveil : on teste la file seule
        gw.sched = gateway.Scheduler(slot_limit=1, low_slots=1, park_timeout=30.0)
        sched = gw.sched
        counter = f"running_{priority}"
        held = await sched.acquire(priority)
        gen = gateway._admit_then_stream(gw, priority, "POST",
                                         "http://127.0.0.1:1/v1/chat/completions", {}, b"{}")
        first = await gen.__anext__()
        check(f"{priority}: le flux parqué émet un commentaire",
              first.startswith(b": bc250-parked"), repr(first))
        held.release()
        # La tâche d'acquisition va jusqu'au bout AVANT que le générateur ne
        # lise son résultat : c'est la fenêtre exacte du blocage.
        await asyncio.sleep(0)
        check(f"{priority}: créneau accordé mais pas encore lu",
              sched.snapshot()[counter] == 1, str(sched.snapshot()))
        await gen.aclose()
        check(f"{priority}: générateur annulé -> créneau rendu",
              sched.snapshot()[counter] == 0, str(sched.snapshot()))
        try:
            later = await asyncio.wait_for(sched.acquire(priority), 1.0)
            later.release()
            admitted = True
        except asyncio.TimeoutError:
            admitted = False
        check(f"{priority}: une requête suivante est admise", admitted,
              "créneau perdu : plus rien ne passe")
        check(f"{priority}: compteurs à zéro",
              sched.snapshot()["running_low"] == 0 and sched.snapshot()["running_high"] == 0,
              str(sched.snapshot()))


async def test_drop_dispatches() -> None:
    """Retirer un high de la file rend un low admissible, et ça doit être immédiat.

    L'état est construit à la main : via acquire(), un high qui attend pendant
    qu'un créneau est libre n'existe pas (il serait admis tout de suite). Mais
    c'est précisément l'état que drop() doit savoir traiter -- sans dispatch,
    personne ne recalcule et le low brûle son park_timeout pour rien.
    """
    sched = gateway.Scheduler(slot_limit=2, low_slots=1, park_timeout=30.0)
    running = await sched.acquire("high")          # un créneau pris, un libre
    high_ticket = gateway.Ticket(sched, "high")
    high_ticket.future = asyncio.get_running_loop().create_future()
    low_ticket = gateway.Ticket(sched, "low")
    low_ticket.future = asyncio.get_running_loop().create_future()
    sched.waiting["high"].append(high_ticket)
    sched.waiting["low"].append(low_ticket)
    sched.drop(high_ticket)
    check("drop: un high retiré rend le low admissible immédiatement",
          low_ticket.granted and sched.snapshot()["running_low"] == 1, str(sched.snapshot()))
    check("drop: le ticket retiré n'est plus dans la file",
          len(sched.waiting["high"]) == 0, str(sched.snapshot()))
    low_ticket.release()
    running.release()
    check("drop: compteurs à zéro", sched.snapshot()["running_low"] == 0
          and sched.snapshot()["running_high"] == 0, str(sched.snapshot()))


async def test_backend_error_with_ticket() -> None:
    """Les deux fonctionnalités sur le même chemin : un transport cassé qui
    endort l'état ne doit ni avaler le créneau tenu, ni faire perdre la file.

    0.1.7 fait décider note_backend_error (ready/asleep) au moment où la requête
    échoue, c'est-à-dire pendant qu'elle tient son ticket. Les deux compteurs
    doivent rester indépendants : l'état peut basculer, le créneau est rendu par
    le release de la requête, pas par l'erreur.
    """
    gw = gateway.Gateway(gateway.Config(backend_slots=1, low_slots=1, park_timeout=30.0))
    sched = gw.sched
    health: list[bool] = []

    async def fake_healthy() -> bool:
        return health.pop(0) if health else False

    gw.healthy = fake_healthy  # type: ignore[method-assign]

    ticket = await sched.acquire("low")
    health.append(False)                     # la machine ne répond plus
    await gw.note_backend_error(httpx.ConnectError("connection refused"), "proxy")
    check("backend error + créneau tenu: machine muette -> asleep", gw.state == "asleep", gw.state)
    check("backend error + créneau tenu: le créneau est toujours là",
          sched.snapshot()["running_low"] == 1, str(sched.snapshot()))
    ticket.release()
    check("backend error + créneau tenu: créneau rendu par la requête",
          sched.snapshot()["running_low"] == 0, str(sched.snapshot()))
    ticket.release()
    check("backend error + créneau tenu: double release sans effet",
          sched.snapshot()["running_low"] == 0, str(sched.snapshot()))

    held = await sched.acquire("high")
    gw.state = "asleep"
    gw.last_real_request = 0.0
    health.append(True)                      # la machine répond encore
    await gw.note_backend_error(httpx.ReadError("peer closed connection"), "stream")
    check("backend error + créneau tenu: machine vivante -> ready", gw.state == "ready", gw.state)
    check("backend error + créneau tenu: l'horloge d'inactivité repart",
          time.monotonic() - gw.last_real_request < 2.0,
          f"{time.monotonic() - gw.last_real_request:.1f}s")
    check("backend error + créneau tenu: le créneau high survit à l'erreur",
          sched.snapshot()["running_high"] == 1, str(sched.snapshot()))
    held.release()
    check("backend error + créneau tenu: compteurs à zéro",
          sched.snapshot()["running_low"] == 0 and sched.snapshot()["running_high"] == 0,
          str(sched.snapshot()))
    later = await asyncio.wait_for(sched.acquire("low"), 1.0)
    check("backend error + créneau tenu: la file reste utilisable", later is not None)
    later.release()


# --------------------------------------------------------------------------- #
# config and identity
# --------------------------------------------------------------------------- #
def test_resolve_client() -> None:
    legacy = gateway.Config(api_key="sk-legacy")
    client = gateway.resolve_client(legacy, "Bearer sk-legacy")
    check("legacy: une seule clé résout en un client haut",
          client is not None and client.priority == "high" and client.name == "legacy", str(client))
    check("legacy: clé inconnue refusée", gateway.resolve_client(legacy, "Bearer nope") is None)
    check("legacy: en-tête absent refusé", gateway.resolve_client(legacy, "") is None)
    check("legacy: la clé ne sort jamais du record", client is not None and client.key == "",
          str(client))

    empty = gateway.Config()
    anon = gateway.resolve_client(empty, "")
    check("config vide: tout le monde passe, priorité haute",
          anon is not None and anon.priority == "high", str(anon))
    check("config vide: même avec un en-tête inconnu",
          gateway.resolve_client(empty, "Bearer anything") is not None)

    two = gateway.Config(clients=[gateway.Client(name="insight", key="sk-low", priority="low"),
                                  gateway.Client(name="elekt", key="sk-high", priority="high")])
    low = gateway.resolve_client(two, "Bearer sk-low")
    high = gateway.resolve_client(two, "Bearer sk-high")
    check("clients: le low résout en basse priorité",
          low is not None and low.priority == "low" and low.name == "insight", str(low))
    check("clients: le high résout en haute priorité",
          high is not None and high.priority == "high" and high.name == "elekt", str(high))
    check("clients: clé inconnue refusée", gateway.resolve_client(two, "Bearer sk-nope") is None)
    check("clients: aucun record résolu ne porte de clé",
          (low is not None and low.key == "") and (high is not None and high.key == ""))
    mixed = gateway.Config(api_key="sk-legacy", clients=[
        gateway.Client(name="insight", key="sk-low", priority="low")])
    check("clients + api_key: les deux marchent",
          gateway.resolve_client(mixed, "Bearer sk-legacy") is not None
          and gateway.resolve_client(mixed, "Bearer sk-low") is not None)

    # Une entrée sans clé ne peut authentifier personne : elle ne doit pas non
    # plus fermer la porte à tout le monde (une faute de frappe = 401 muet).
    keyless = gateway.Config(clients=[gateway.Client(name="sans-cle", priority="low")])
    anon = gateway.resolve_client(keyless, "")
    check("client sans clé: la passerelle reste ouverte",
          anon is not None and anon.priority == "high", str(anon))
    check("client sans clé: comportement de la config vide, même avec un en-tête",
          gateway.resolve_client(keyless, "Bearer nimporte") is not None)

    with_valid = gateway.Config(clients=[
        gateway.Client(name="sans-cle", priority="low"),
        gateway.Client(name="insight", key="sk-low", priority="low")])
    check("client sans clé + une clé valide: la clé valide passe",
          (gateway.resolve_client(with_valid, "Bearer sk-low") or gateway.ANONYMOUS_CLIENT).priority
          == "low")
    check("client sans clé + une clé valide: une clé inconnue est refusée",
          gateway.resolve_client(with_valid, "Bearer sk-nope") is None)


def test_client_repr() -> None:
    client = gateway.Client(name="insight", key="sk-secret", priority="low")
    check("repr ne contient pas la clé", "sk-secret" not in repr(client), repr(client))
    check("repr garde le nom et la priorité",
          "insight" in repr(client) and "low" in repr(client), repr(client))


def test_known_clients() -> None:
    two = gateway.Config(clients=[gateway.Client(name="insight", key="sk-low", priority="low"),
                                  gateway.Client(name="elekt", key="sk-high", priority="high")])
    check("status: les deux clients réels sont annoncés",
          gateway.known_clients(two) == [{"name": "insight", "priority": "low"},
                                         {"name": "elekt", "priority": "high"}],
          str(gateway.known_clients(two)))
    mixed = gateway.Config(clients=[gateway.Client(name="sans-cle", priority="low"),
                                    gateway.Client(name="elekt", key="sk-high", priority="high")])
    check("status: une entrée sans clé n'est pas annoncée",
          gateway.known_clients(mixed) == [{"name": "elekt", "priority": "high"}],
          str(gateway.known_clients(mixed)))
    keyless = gateway.Config(clients=[gateway.Client(name="sans-cle", priority="low")])
    check("status: aucune entrée utilisable -> client implicite",
          gateway.known_clients(keyless) == [{"name": "anonymous", "priority": "high"}],
          str(gateway.known_clients(keyless)))
    check("status: api_key seule -> client legacy",
          gateway.known_clients(gateway.Config(api_key="sk-legacy"))
          == [{"name": "legacy", "priority": "high"}],
          str(gateway.known_clients(gateway.Config(api_key="sk-legacy"))))
    check("status: aucune clé dans le payload clients",
          "sk-low" not in str(gateway.known_clients(two)), str(gateway.known_clients(two)))


LEGACY_TOML = """
[gateway]
listen = "127.0.0.1"
port = 8199
api_key = ""

[backend]
base_url = "http://127.0.0.1:9111"
wake_timeout = 20.0
poll_interval = 0.3
models_cache = "/tmp/models.json"
monitor_interval = 1.0

[wake]
command = ["/bin/true", "wake"]
cycle_after_failures = 2

[shutdown]
enabled = true
idle_timeout = 6.0
min_uptime = 1.0
poweroff_command = ["/bin/true", "poweroff"]
plug_off_command = ["/bin/true", "plug-off"]

[keepawake]
flag_file = "/tmp/keep-awake"
"""

QUEUE_TOML = """
[gateway]
listen = "127.0.0.1"
port = 8199
api_key = "sk-legacy"

[[gateway.clients]]
key = "sk-insight"
name = "insight"
priority = "low"

[[gateway.clients]]
key = "sk-elekt"
name = "elekt"
priority = "high"

[backend]
base_url = "http://127.0.0.1:9111"
models_cache = "/tmp/models.json"

[queue]
backend_slots = 1
low_slots = 1
park_timeout = 2.5
low_can_wake = false

[keepawake]
flag_file = "/tmp/keep-awake"
"""


def test_config_load() -> None:
    with tempfile.TemporaryDirectory() as tmp:
        path = pathlib.Path(tmp) / "config.toml"

        # Le fichier de tests/run.sh, à l'octet près : il doit continuer à charger.
        path.write_text(LEGACY_TOML)
        cfg = gateway.Config.load(str(path))
        check("ancien config: aucun client", cfg.clients == [], str(cfg.clients))
        check("ancien config: file désactivée", cfg.backend_slots == 0, str(cfg.backend_slots))
        check("ancien config: park_timeout par défaut", cfg.park_timeout == 120.0,
              str(cfg.park_timeout))
        check("ancien config: low_can_wake par défaut", cfg.low_can_wake is True)

        path.write_text(QUEUE_TOML)
        cfg = gateway.Config.load(str(path))
        check("nouveau config: deux clients", [c.name for c in cfg.clients] == ["insight", "elekt"],
              str([c.name for c in cfg.clients]))
        check("nouveau config: priorités lues",
              [c.priority for c in cfg.clients] == ["low", "high"],
              str([c.priority for c in cfg.clients]))
        check("nouveau config: backend_slots", cfg.backend_slots == 1, str(cfg.backend_slots))
        check("nouveau config: low_slots", cfg.low_slots == 1, str(cfg.low_slots))
        check("nouveau config: park_timeout", cfg.park_timeout == 2.5, str(cfg.park_timeout))
        check("nouveau config: low_can_wake", cfg.low_can_wake is False, str(cfg.low_can_wake))
        check("nouveau config: api_key legacy conservée", cfg.api_key == "sk-legacy")


KEYLESS_TOML = """
[gateway]
listen = "127.0.0.1"
port = 8199

[[gateway.clients]]
key = "sk-secret"
name = "insight"
priority = "low"

[[gateway.clients]]
name = "sans-cle"
priority = "high"

[queue]
backend_slots = 1
"""


def test_keyless_client_warns() -> None:
    records: list[str] = []
    handler = logging.Handler()
    handler.emit = lambda record: records.append(record.getMessage())  # type: ignore[method-assign]
    gateway.LOG.addHandler(handler)
    try:
        with tempfile.TemporaryDirectory() as tmp:
            path = pathlib.Path(tmp) / "config.toml"
            path.write_text(KEYLESS_TOML)
            gateway.Config.load(str(path))
    finally:
        gateway.LOG.removeHandler(handler)
    messages = [m for m in records if "no key" in m]
    check("entrée sans clé: un warning au démarrage", len(messages) == 1, str(records))
    check("entrée sans clé: le warning nomme l'entrée par son index",
          bool(messages) and "gateway.clients[2]" in messages[0] and "sans-cle" in messages[0],
          str(messages))
    check("entrée sans clé: l'entrée avec clé n'est pas signalée",
          all("insight" not in m for m in messages), str(messages))
    check("aucune clé dans les lignes de log",
          all("sk-secret" not in m for m in records), str(records))


def test_example_config() -> None:
    path = pathlib.Path(__file__).resolve().parent.parent / "config.example.toml"
    cfg = gateway.Config.load(str(path))
    # L'exemple livré doit rester inoffensif : clients déclarés, mais file fermée.
    check("config.example.toml se charge", True)
    check("config.example.toml: file désactivée par défaut", cfg.backend_slots == 0,
          str(cfg.backend_slots))
    check("config.example.toml: low_can_wake true", cfg.low_can_wake is True,
          str(cfg.low_can_wake))
    # Hors-pointe : la liste vide livrée = toujours ouvert.
    check("config.example.toml: low_allowed_hours vide (toujours ouvert)",
          cfg.low_allowed_hours == [], str(cfg.low_allowed_hours))
    # [batch] est livré commenté : les valeurs documentées doivent être celles de
    # config.py (désactivé, 0.5 s de regroupement, 16 requêtes par appel).
    check("config.example.toml: batch désactivé", cfg.batch_enabled is False,
          str(cfg.batch_enabled))
    check("config.example.toml: adapter_wait_s aligné sur le défaut",
          cfg.batch_adapter_wait_s == 0.5, str(cfg.batch_adapter_wait_s))
    check("config.example.toml: adapter_max_group aligné sur le défaut",
          cfg.batch_adapter_max_group == 16, str(cfg.batch_adapter_max_group))
    # [reasoning_defaults] : les deux listes doivent se charger telles quelles.
    check("config.example.toml: chat_template_disable lu",
          cfg.reasoning_chat_template_disable == {
              "Qwen3.5-9B-Q4_K_M",
              "Mellum2.1-12B-A2.5B-Thinking-Q4_K_M",
              "Ternary-Bonsai-2.5-27B-Q2_0",
              "ccore-web-coder-Q4_K_M",
          }, str(cfg.reasoning_chat_template_disable))
    check("config.example.toml: reasoning_effort_disable lu",
          cfg.reasoning_effort_disable == {"Olala-v1.0-mini-7A1B-q5_k_m"},
          str(cfg.reasoning_effort_disable))


def test_gateway_wiring() -> None:
    gw = gateway.Gateway(gateway.Config(backend_slots=1, low_slots=2, park_timeout=7.0))
    snap = gw.sched.snapshot()
    check("Gateway: la file est câblée depuis la config",
          gw.sched.enabled and snap["slot_limit"] == 1 and snap["low_slots"] == 2, str(snap))
    idle = gateway.Gateway(gateway.Config())
    check("Gateway: config par défaut = file éteinte", not idle.sched.enabled, str(idle.sched.snapshot()))


async def test_async() -> None:
    await test_queue_disabled()
    await test_strict_priority()
    await test_low_never_exceeds_low_slots()
    await test_high_uses_all_slots()
    await test_low_admitted_while_high_runs()
    await test_park_timeout()
    await test_high_never_expires()
    await test_cancelled_waiter()
    await test_cancel_after_grant()
    await test_drop_granted_ticket()
    await test_stream_generator_never_leaks()
    await test_drop_dispatches()
    await test_backend_error_with_ticket()
    await test_fifo()


def main() -> int:
    asyncio.run(test_async())
    test_resolve_client()
    test_client_repr()
    test_known_clients()
    test_config_load()
    test_keyless_client_warns()
    test_example_config()
    test_gateway_wiring()
    if fail_count:
        print(f"\n{fail_count} FAILED, {ok_count} passed")
        return 1
    print(f"ALL PASS {ok_count}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
