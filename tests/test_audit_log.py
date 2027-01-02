"""Audit journal (#456): JSONL records, rotation, auth, secret hygiene.

Covers the four brief points:
(a) every event (maintenance_on/off/expired, wake, plug_on, plug_off) writes
    a valid JSONL record with UTC timestamp, masked actor, reason and TTL;
(b) GET /admin/events is 401 without a key, 200 with one, respects limit,
    and leaks no secret into the response or the file;
(c) rotation bounds the journal and corrupt/missing files are tolerated;
(d) the inference path is unaffected (existing suite + a chat smoke here).
No network, no real plug: wake/plug commands are ``python -c`` no-ops and
health is stubbed, exactly like tests/test_o2_power.py.
"""
from __future__ import annotations

import asyncio
import contextlib
import json
import pathlib
import sys
import tempfile
import threading
import time
from datetime import datetime, timezone

import httpx
import pytest
from fastapi.testclient import TestClient

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
import gateway  # noqa: E402
from audit_log import AuditLog, actor_label  # noqa: E402

SENTINEL = "SENTINEL-SECRET-KEY-456"
ADMIN_KEY = "sk-admin-" + SENTINEL
LOW_KEY = "sk-low-" + SENTINEL
ADMIN_HEADERS = {"Authorization": f"Bearer {ADMIN_KEY}"}
LOW_HEADERS = {"Authorization": f"Bearer {LOW_KEY}"}
CLIENTS = [
    gateway.Client(name="admin-op", key=ADMIN_KEY, priority="high"),
    gateway.Client(name="bg", key=LOW_KEY, priority="low"),
]
NOOP = [sys.executable, "-c", "pass"]
FAIL3 = [sys.executable, "-c", "import sys; sys.exit(3)"]


def parse_utc(text: str) -> datetime:
    stamp = datetime.fromisoformat(text.replace("Z", "+00:00"))
    assert stamp.tzinfo is not None
    assert stamp.utcoffset() == timezone.utc.utcoffset(None)
    return stamp


def read_lines(path: pathlib.Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


@contextlib.contextmanager
def make_app(**overrides):
    with tempfile.TemporaryDirectory() as tmp:
        root = pathlib.Path(tmp)
        cfg = gateway.Config(
            models_cache=str(root / "models.json"),
            keepawake_file=str(root / "keep-awake"),
            clients=list(CLIENTS),
            **overrides,
        )
        gw = gateway.Gateway(cfg)
        gw._models_cache = {"data": [{"id": "high-model"}, {"id": "m1"}]}
        app = gateway.build_app(gw)
        with TestClient(app) as client:
            yield gw, client, root / "maintenance-audit.jsonl"


def make_plain_gateway(root: pathlib.Path, **overrides) -> gateway.Gateway:
    cfg = gateway.Config(
        models_cache=str(root / "models.json"),
        keepawake_file=str(root / "keep-awake"),
        **overrides,
    )
    gw = gateway.Gateway(cfg)
    gw._models_cache = {"data": [{"id": "m1"}]}
    return gw


# --------------------------------------------------------------------------- #
# (a) unit: one valid record per event
# --------------------------------------------------------------------------- #
def test_each_event_writes_a_valid_jsonl_record(tmp_path: pathlib.Path) -> None:
    path = tmp_path / "maintenance-audit.jsonl"
    log = AuditLog(path)
    specs = [
        ("maintenance_on", dict(actor="admin-op", reason="upgrade", ttl_seconds=7200, result="ok")),
        ("maintenance_off", dict(actor="admin-op", reason="upgrade", ttl_seconds=7200, result="ok")),
        ("maintenance_expired", dict(actor="system", reason="upgrade", ttl_seconds=60, result="expired")),
        ("wake", dict(actor="admin-op", result="ok", model="Qwen3.5-4B")),
        ("plug_on", dict(actor="system", reason="wake", result="ok")),
        ("plug_off", dict(actor="system", reason="sleep", result="ok")),
    ]
    for event, kwargs in specs:
        entry = log.record(event, **kwargs)
        assert entry is not None and entry["event"] == event

    records = read_lines(path)
    assert [r["event"] for r in records] == [s[0] for s in specs]
    for record in records:
        parse_utc(record["utc"])
        assert record["utc"].endswith("Z")
        for key in ("utc", "event", "actor", "reason", "ttl_seconds", "result"):
            assert key in record, record
    assert records[0]["actor"] == "admin-op"
    assert records[0]["reason"] == "upgrade"
    assert records[0]["ttl_seconds"] == 7200
    assert records[2]["result"] == "expired"
    assert records[3]["model"] == "Qwen3.5-4B"
    assert "model" not in records[4]
    # read() is newest-first.
    assert [r["event"] for r in log.read(100)] == [s[0] for s in reversed(specs)]


def test_record_scrubs_configured_secrets_and_bearer_tokens(tmp_path: pathlib.Path) -> None:
    path = tmp_path / "audit.jsonl"
    log = AuditLog(path, secrets=[ADMIN_KEY])
    entry = log.record("maintenance_on", actor=ADMIN_KEY,
                       reason=f"deploy Bearer {ADMIN_KEY} again {ADMIN_KEY}",
                       ttl_seconds=60, result=f"ok {ADMIN_KEY}")
    assert entry is not None
    text = path.read_text()
    assert SENTINEL not in text and ADMIN_KEY not in text
    assert entry["actor"] == "***"
    assert "***" in entry["reason"]
    assert SENTINEL not in json.dumps(log.read())
    # An unconfigured bearer token in free text is pattern-redacted too.
    other = log.record("wake", actor="system", reason="Bearer abcdefghij123456", result="ok")
    assert other is not None and "abcdefghij123456" not in other["reason"]


def test_short_configured_secret_is_scrubbed_from_file_and_events(
        tmp_path: pathlib.Path) -> None:
    # Review #456: scrubbing must not skip credentials shorter than 8 chars.
    short = "s3cr3t"
    path = tmp_path / "audit.jsonl"
    log = AuditLog(path, secrets=[short])
    entry = log.record("maintenance_on", actor=short,
                       reason=f"deploy {short} Bearer {short}", ttl_seconds=60,
                       result="ok", model=short, detail=short)
    assert entry is not None
    assert short not in path.read_text()
    assert short not in json.dumps(log.read())
    assert entry["actor"] == "***" and "***" in entry["reason"]

    with tempfile.TemporaryDirectory() as tmp:
        root = pathlib.Path(tmp)
        cfg = gateway.Config(
            models_cache=str(root / "models.json"),
            keepawake_file=str(root / "keep-awake"),
            clients=[gateway.Client(name="short-op", key=short, priority="high")],
        )
        gw = gateway.Gateway(cfg)
        gw._models_cache = {"data": []}
        headers = {"Authorization": f"Bearer {short}"}
        with TestClient(gateway.build_app(gw)) as client:
            r = client.post("/admin/maintenance", headers=headers, json={
                "enabled": True, "reason": f"window {short}", "ttl_seconds": 60})
            assert r.status_code == 200
            answer = client.get("/admin/events", headers=headers)
            assert answer.status_code == 200
            assert short not in answer.text
            assert short not in (root / "maintenance-audit.jsonl").read_text()
            events = answer.json()["events"]
            assert events[0]["event"] == "maintenance_on"
            assert "***" in events[0]["reason"]


def test_actor_label_uses_name_never_key() -> None:
    client = gateway.Client(name="operator", key=ADMIN_KEY, priority="high")
    assert actor_label(client) == "operator"
    assert actor_label("plain-name") == "plain-name"
    assert actor_label(None) == "unknown"
    assert SENTINEL not in actor_label(client)


def test_ttl_and_event_normalization(tmp_path: pathlib.Path) -> None:
    log = AuditLog(tmp_path / "a.jsonl")
    entry = log.record("Wake!! NOW", actor="system", ttl_seconds=True, result="ok")
    assert entry is not None
    assert entry["event"] == "wake_now"
    assert entry["ttl_seconds"] is None
    entry = log.record("wake", actor="system", ttl_seconds=90.0, result="ok")
    assert entry is not None and entry["ttl_seconds"] == 90
    entry = log.record("wake", actor="system", ttl_seconds="abc", result="ok")
    assert entry is not None and entry["ttl_seconds"] is None


# --------------------------------------------------------------------------- #
# (c) unit: rotation, corruption, fail-open, concurrency
# --------------------------------------------------------------------------- #
def test_rotation_by_lines_keeps_newest(tmp_path: pathlib.Path) -> None:
    path = tmp_path / "maintenance-audit.jsonl"
    log = AuditLog(path, max_lines=3, backups=1)
    for i in range(7):
        log.record("wake", actor="system", reason=f"r{i}", result="ok")
    assert pathlib.Path(str(path) + ".1").exists()
    current = read_lines(path)
    assert len(current) <= 3
    reasons = [r["reason"] for r in log.read(100)]
    assert reasons == ["r6", "r5", "r4", "r3"]


def test_rotation_by_bytes_caps_archives(tmp_path: pathlib.Path) -> None:
    path = tmp_path / "maintenance-audit.jsonl"
    log = AuditLog(path, max_bytes=350, backups=2)
    for i in range(30):
        log.record("plug_on", actor="system", reason=f"marker-{i}", result="ok")
    events = log.read(1000)
    assert events and events[0]["reason"] == "marker-29"
    assert 1 <= len(events) < 30 or len(events) == 30
    assert pathlib.Path(str(path) + ".1").exists()
    assert pathlib.Path(str(path) + ".2").exists()
    assert not pathlib.Path(str(path) + ".3").exists()
    for candidate in (path, pathlib.Path(str(path) + ".1"), pathlib.Path(str(path) + ".2")):
        assert candidate.stat().st_size < 350 + 300
        for record in read_lines(candidate):
            assert record["event"] == "plug_on"


def test_read_tolerates_missing_and_corrupt_file(tmp_path: pathlib.Path) -> None:
    path = tmp_path / "maintenance-audit.jsonl"
    log = AuditLog(path, secrets=[ADMIN_KEY])
    assert log.read() == []
    assert not path.exists()
    good1 = json.dumps({"utc": "2027-01-02T00:00:00Z", "event": "plug_on",
                        "actor": "system", "reason": "wake", "ttl_seconds": None,
                        "result": "ok"})
    good2 = json.dumps({"utc": "2027-01-02T00:01:00Z", "event": "wake",
                        "actor": "x", "reason": ADMIN_KEY, "ttl_seconds": None,
                        "result": "ok", "unexpected": "dropped"})
    handmade = '{"utc": "2027-01-02T00:02:00Z", "event": "sample-without-actor"}'
    path.write_text("\n".join([good1, "not json", "[]", '{"foo": 1}', "", handmade, good2]) + "\n")
    events = log.read(100)
    assert [e["event"] for e in events] == ["wake", "sample_without_actor", "plug_on"]
    assert SENTINEL not in json.dumps(events)
    assert "unexpected" not in events[0]
    assert events[2]["ttl_seconds"] is None and events[2]["result"] == "ok"


def test_disabled_and_unwritable_logs_fail_open(tmp_path: pathlib.Path) -> None:
    disabled = AuditLog(tmp_path / "off.jsonl", enabled=False)
    assert disabled.record("wake", result="ok") is None
    assert not (tmp_path / "off.jsonl").exists()
    assert disabled.read() == []

    blocker = tmp_path / "blocker"
    blocker.write_text("not a directory")
    broken = AuditLog(blocker / "audit.jsonl")
    assert broken.record("wake", result="ok") is None  # never raises
    assert broken.read() == []


def test_concurrent_records_are_complete_lines(tmp_path: pathlib.Path) -> None:
    path = tmp_path / "audit.jsonl"
    log = AuditLog(path, max_bytes=10_000_000, max_lines=100_000)

    def worker(n: int) -> None:
        for i in range(25):
            log.record("wake", actor=f"t{n}", reason=f"{n}-{i}", result="ok")

    threads = [threading.Thread(target=worker, args=(n,)) for n in range(8)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()
    records = read_lines(path)
    assert len(records) == 200
    assert len({r["reason"] for r in records}) == 200


# --------------------------------------------------------------------------- #
# (b) integration: GET /admin/events auth, limit, secret hygiene
# --------------------------------------------------------------------------- #
def test_admin_events_auth_limit_and_no_secret_leak() -> None:
    with make_app() as (_gw, client, audit_path):
        assert client.get("/admin/events").status_code == 401
        bad = client.get("/admin/events", headers={"Authorization": "Bearer wrong"})
        assert bad.status_code == 401
        assert SENTINEL not in bad.text
        # Same gate as /admin/status: any authenticated caller may read.
        low = client.get("/admin/events", headers=LOW_HEADERS)
        assert low.status_code == 200 and low.json()["events"] == []

        r = client.post("/admin/maintenance", headers=ADMIN_HEADERS, json={
            "enabled": True, "reason": f"upgrade key={ADMIN_KEY}", "ttl_seconds": 600})
        # Note: the pre-existing maintenance response echoes the caller's own
        # reason verbatim (status does too) - the #456 guarantee is that the
        # journal and /admin/events never carry it, asserted below.
        assert r.status_code == 200
        r = client.post("/admin/maintenance", headers=ADMIN_HEADERS, json={
            "enabled": True, "reason": "second", "ttl_seconds": 700})
        assert r.status_code == 200
        r = client.post("/admin/maintenance", headers=ADMIN_HEADERS, json={
            "enabled": False, "reason": "done"})
        assert r.status_code == 200

        answer = client.get("/admin/events", headers=ADMIN_HEADERS)
        assert answer.status_code == 200
        assert SENTINEL not in answer.text and ADMIN_KEY not in answer.text
        file_text = audit_path.read_text()
        assert SENTINEL not in file_text and ADMIN_KEY not in file_text
        body = answer.json()
        assert body["limit"] == 100 and body["count"] == 3 and len(body["events"]) == 3
        off, second, first = body["events"]  # newest first
        assert off["event"] == "maintenance_off" and off["actor"] == "admin-op"
        assert off["reason"] == "done" and off["ttl_seconds"] == 700
        assert second["event"] == "maintenance_on" and second["reason"] == "second"
        assert second["ttl_seconds"] == 700
        assert first["event"] == "maintenance_on" and first["ttl_seconds"] == 600
        assert "***" in first["reason"]
        for event in body["events"]:
            parse_utc(event["utc"])

        limited = client.get("/admin/events?limit=2", headers=ADMIN_HEADERS).json()
        assert limited["limit"] == 2 and limited["count"] == 2
        assert limited["events"][0]["event"] == "maintenance_off"
        clamped = client.get("/admin/events?limit=99999", headers=ADMIN_HEADERS).json()
        assert clamped["limit"] == 1000 and clamped["count"] == 3
        zero = client.get("/admin/events?limit=0", headers=ADMIN_HEADERS).json()
        assert zero["limit"] == 1 and zero["count"] == 1
        negative = client.get("/admin/events?limit=-3", headers=ADMIN_HEADERS).json()
        assert negative["limit"] == 1 and negative["count"] == 1
        assert client.get("/admin/events?limit=abc",
                          headers=ADMIN_HEADERS).status_code == 400
        assert client.get("/admin/events?limit=1.5",
                          headers=ADMIN_HEADERS).status_code == 400
        # Still never accessible without a key once records exist.
        assert client.get("/admin/events").status_code == 401


def test_low_priority_cannot_toggle_maintenance_and_writes_no_record() -> None:
    with make_app() as (gw, client, audit_path):
        r = client.post("/admin/maintenance", headers=LOW_HEADERS, json={
            "enabled": True, "reason": "sneaky", "ttl_seconds": 60})
        assert r.status_code == 403
        r = client.post("/admin/wake", headers=LOW_HEADERS)
        assert r.status_code == 403
        assert gw.maintenance.enabled is False
        events = client.get("/admin/events", headers=ADMIN_HEADERS).json()["events"]
        assert events == []
        assert not audit_path.exists()


def test_maintenance_expiry_is_audited() -> None:
    with make_app() as (_gw, client, _audit_path):
        r = client.post("/admin/maintenance", headers=ADMIN_HEADERS, json={
            "enabled": True, "reason": "short window", "ttl_seconds": 0.05})
        assert r.status_code == 200
        time.sleep(0.12)
        status = client.get("/admin/status", headers=ADMIN_HEADERS)
        assert status.status_code == 200
        assert status.json()["maintenance"]["enabled"] is False  # lazy expiry ran
        events = client.get("/admin/events", headers=ADMIN_HEADERS).json()["events"]
        assert events[0]["event"] == "maintenance_expired"
        assert events[0]["result"] == "expired"
        assert events[0]["actor"] == "system"
        assert events[0]["reason"] == "short window"
        assert events[0]["ttl_seconds"] is not None
        assert abs(float(events[0]["ttl_seconds"]) - 0.05) < 0.01
        assert events[1]["event"] == "maintenance_on"


def test_admin_wake_and_plug_on_are_audited() -> None:
    with make_app(wake_command=NOOP, plug_off_command=NOOP,
                  wake_timeout=5.0, poll_interval=0.01, cycle_delay=0.01) as (gw, client, audit_path):
        answers = iter([False, True, True])

        async def fake_healthy() -> bool:
            return next(answers, True)

        gw.healthy = fake_healthy  # type: ignore[method-assign]
        r = client.post("/admin/wake", headers=ADMIN_HEADERS)
        assert r.status_code == 200 and r.json()["ok"] is True
        answer = client.get("/admin/events", headers=ADMIN_HEADERS)
        assert SENTINEL not in answer.text
        events = answer.json()["events"]
        assert [e["event"] for e in events] == ["wake", "plug_on"], events
        assert events[0]["actor"] == "admin-op" and events[0]["result"] == "ok"
        assert events[1]["actor"] == "admin-op"  # endpoint context propagates
        assert events[1]["reason"] == "wake" and events[1]["result"] == "ok"
        assert SENTINEL not in audit_path.read_text()


# --------------------------------------------------------------------------- #
# (a)+(d) power paths and inference non-regression
# --------------------------------------------------------------------------- #
async def test_plug_on_off_success_and_failure_records(tmp_path: pathlib.Path) -> None:
    gw = make_plain_gateway(tmp_path, wake_command=NOOP, plug_off_command=NOOP)
    try:
        assert await gw._power_on() is True
        await gw._power_off_plug(reason="sleep")
        gw.cfg.plug_off_command = FAIL3
        with pytest.raises(gateway.PowerError):
            await gw._power_off_plug(reason="sleep")
    finally:
        await gw._client.aclose()
    events = gw.audit_log.read(10)
    assert [(e["event"], e["result"]) for e in events] == [
        ("plug_off", "failed"), ("plug_off", "ok"), ("plug_on", "ok")]
    assert events[0]["detail"]


async def test_failed_wake_records_wake_and_plug_on_failed(tmp_path: pathlib.Path) -> None:
    gw = make_plain_gateway(tmp_path, wake_command=FAIL3, wake_timeout=1.0,
                            poll_interval=0.01)
    gw.healthy = lambda: _false_coro()  # type: ignore[method-assign]
    try:
        assert await gw.ensure_ready() is False
        assert gw.state == "asleep"
    finally:
        await gw._client.aclose()
    events = gw.audit_log.read(10)
    assert [(e["event"], e["result"]) for e in events] == [
        ("wake", "failed"), ("plug_on", "failed")]
    assert events[0]["actor"] == "system"


async def _false_coro() -> bool:
    return False


async def test_sleep_backend_plug_off_is_audited(tmp_path: pathlib.Path) -> None:
    gw = make_plain_gateway(tmp_path, plug_off_command=NOOP, idle_timeout=1.0,
                            min_uptime=0.0, down_timeout=5.0, plug_off_grace=0.05)
    gw.state = "ready"
    gw.ready_since = time.monotonic() - 3600
    gw.last_real_request = time.monotonic() - 3600

    async def fake_healthy() -> bool:
        return False

    gw.healthy = fake_healthy  # type: ignore[method-assign]
    try:
        assert await gw.sleep_backend() is True
    finally:
        await gw._client.aclose()
    events = gw.audit_log.read(10)
    assert events and events[0]["event"] == "plug_off"
    assert events[0]["reason"] == "sleep" and events[0]["result"] == "ok"


def test_chat_still_served_and_already_ready_writes_no_wake_record() -> None:
    seen: list[str] = []

    async def handler(request: httpx.Request) -> httpx.Response:
        seen.append(request.url.path)
        return httpx.Response(200, json={"id": "ok", "choices": []})

    with tempfile.TemporaryDirectory() as tmp:
        root = pathlib.Path(tmp)
        cfg = gateway.Config(models_cache=str(root / "models.json"),
                             keepawake_file=str(root / "keep-awake"))
        gw = gateway.Gateway(cfg)
        gw.state = "ready"
        gw.ready_since = time.monotonic()
        gw._models_cache = {"data": [{"id": "high-model"}]}
        gw._client = httpx.AsyncClient(transport=httpx.MockTransport(handler))
        app = gateway.build_app(gw)
        with TestClient(app) as client:
            r = client.post("/v1/chat/completions",
                            json={"model": "high-model", "messages": []})
            assert r.status_code == 200 and r.json()["id"] == "ok"
            assert seen == ["/v1/chat/completions"]
            # Already-ready wake is a no-op: no wake/plug spam in the journal.
            assert gw.audit_log.read() == []
            events = client.get("/admin/events")
            assert events.status_code == 200 and events.json()["events"] == []


# --------------------------------------------------------------------------- #
# Path resolution + configuration
# --------------------------------------------------------------------------- #
def test_audit_path_derived_from_models_cache(tmp_path: pathlib.Path) -> None:
    gw = make_plain_gateway(tmp_path)
    assert gw.audit_log.path == tmp_path / "maintenance-audit.jsonl"
    gw.enable_maintenance("upgrade", 60.0)
    assert (tmp_path / "maintenance-audit.jsonl").exists()


def test_audit_path_env_overrides_derived(tmp_path: pathlib.Path, monkeypatch) -> None:
    custom = tmp_path / "elsewhere" / "custom.jsonl"
    monkeypatch.setenv("BC250_GATEWAY_AUDIT_LOG", str(custom))
    gw = make_plain_gateway(tmp_path)
    assert gw.audit_log.path == custom
    gw.enable_maintenance("upgrade", 60.0)
    assert custom.exists()
    assert not (tmp_path / "maintenance-audit.jsonl").exists()


def test_config_load_audit_section(tmp_path: pathlib.Path) -> None:
    cfg_path = tmp_path / "config.toml"
    cfg_path.write_text(
        "[audit]\n"
        "enabled = false\n"
        "path = \"custom-audit.jsonl\"\n"
        "max_bytes = 10\n"
        "max_lines = 9\n"
        "backups = 99\n")
    cfg = gateway.Config.load(str(cfg_path))
    assert cfg.audit_enabled is False
    assert cfg.audit_log_path == "custom-audit.jsonl"
    assert cfg.audit_log_max_bytes == 64  # floored: a record must fit
    assert cfg.audit_log_max_lines == 9
    assert cfg.audit_log_backups == 5  # capped

    cfg_path.write_text("[audit]\nbackups = \"many\"\nmax_bytes = \"big\"\n")
    cfg = gateway.Config.load(str(cfg_path))
    assert cfg.audit_log_backups == 2 and cfg.audit_log_max_bytes == 1_000_000
    assert cfg.audit_enabled is True and cfg.audit_log_path == ""


def test_direct_maintenance_calls_audit_with_system_actor(tmp_path: pathlib.Path) -> None:
    gw = make_plain_gateway(tmp_path)
    gw.enable_maintenance("direct", 120.0)
    gw.disable_maintenance()
    events = gw.audit_log.read()
    assert [e["event"] for e in events] == ["maintenance_off", "maintenance_on"]
    assert all(e["actor"] == "system" for e in events)
    assert events[1]["ttl_seconds"] == 120
    # A no-op release (already off) writes nothing.
    gw.disable_maintenance()
    assert gw.audit_log.read()[0]["event"] == "maintenance_off"
    asyncio.run(gw._client.aclose())
