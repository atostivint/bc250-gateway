"""Unit and integration tests for cascade routing (ticket #360).

Level 1 (fast pack) and the heavy escalation are exercised through the real
FastAPI app with a fake upstream client: no network, no GPU.
"""
from __future__ import annotations

import asyncio
import json
import sys
from pathlib import Path
from typing import Any

import httpx
import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import cascade
import gateway
from cascade import (
    CascadeManager,
    average_logprob,
    evaluate_response,
    expects_json,
    fenced_code_lines,
    is_complex_request,
    validate_schema,
    validate_tool_calls,
)

FAST = cascade.DEFAULT_FAST_MODEL
HEAVY = cascade.DEFAULT_HEAVY_MODEL
ALIAS = cascade.DEFAULT_ALIAS

TOOLS = [
    {
        "type": "function",
        "function": {
            "name": "read_file",
            "description": "Read a file from disk",
            "parameters": {
                "type": "object",
                "properties": {"path": {"type": "string"}},
                "required": ["path"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "pwd",
            "description": "Print the current directory",
            "parameters": {"type": "object", "properties": {}},
        },
    },
]


# --------------------------------------------------------------------------- #
# helpers
# --------------------------------------------------------------------------- #
def completion(content: Any = "ok", *, tool_calls: Any = None, logprobs: Any = None,
               finish: str = "stop", function_call: Any = None) -> dict[str, Any]:
    message: dict[str, Any] = {"role": "assistant", "content": content}
    if tool_calls is not None:
        message["tool_calls"] = tool_calls
    if function_call is not None:
        message["function_call"] = function_call
    choice: dict[str, Any] = {"index": 0, "message": message, "finish_reason": finish}
    if logprobs is not None:
        choice["logprobs"] = logprobs
    return {"id": "cmpl-test", "object": "chat.completion", "choices": [choice]}


def lp(*values: float) -> dict[str, Any]:
    return {"content": [{"token": f"t{i}", "logprob": v} for i, v in enumerate(values)]}


def chat_payload(model: str = ALIAS, user: str = "Bonjour, reponds en une phrase.",
                 *, system: str | None = None, stream: bool = False,
                 max_tokens: int | None = 64, **extra: Any) -> dict[str, Any]:
    messages: list[dict[str, Any]] = []
    if system is not None:
        messages.append({"role": "system", "content": system})
    messages.append({"role": "user", "content": user})
    payload: dict[str, Any] = {"model": model, "messages": messages}
    if max_tokens is not None:
        payload["max_tokens"] = max_tokens
    if stream:
        payload["stream"] = True
    payload.update(extra)
    return payload


class _StreamResponse:
    def __init__(self, chunks: list[bytes]) -> None:
        self.status_code = 200
        self._chunks = chunks

    async def aread(self) -> bytes:
        return b""

    async def aiter_raw(self):
        for chunk in self._chunks:
            yield chunk


class _StreamContext:
    def __init__(self, chunks: list[bytes]) -> None:
        self._chunks = chunks

    async def __aenter__(self) -> _StreamResponse:
        return _StreamResponse(self._chunks)

    async def __aexit__(self, *exc: object) -> bool:
        return False


class FakeUpstream:
    """Minimal httpx.AsyncClient slice: records every request body it receives."""

    def __init__(self, responder: Any = None, *, running: Any = None,
                 models: Any = None, chunks: list[bytes] | None = None) -> None:
        self.responder = responder
        self.running = running
        self.models = models if models is not None else {
            "object": "list",
            "data": [{"id": FAST}, {"id": HEAVY}],
        }
        self.chunks = chunks or [b'data: {"choices":[{"delta":{"content":"hi"}}]}\n\n',
                                 b"data: [DONE]\n\n"]
        self.requests: list[tuple[str, str, dict[str, Any], dict[str, str]]] = []
        self.streams: list[dict[str, Any]] = []
        self.gets: list[str] = []

    async def request(self, method: str, url: str, **kwargs: Any) -> httpx.Response:
        raw = kwargs.get("content") or b""
        body = json.loads(raw) if raw else {}
        headers = dict(kwargs.get("headers") or {})
        self.requests.append((method, url, body, headers))
        if self.responder is None:
            return httpx.Response(200, json=completion("ok"), request=httpx.Request(method, url))
        result = self.responder(body)
        if isinstance(result, BaseException):
            raise result
        return result

    async def get(self, url: str, **kwargs: Any) -> httpx.Response:
        self.gets.append(url)
        req = httpx.Request("GET", url)
        if url.endswith("/running"):
            if isinstance(self.running, BaseException):
                raise self.running
            return httpx.Response(200, json={"running": self.running or []}, request=req)
        if url.endswith("/v1/models"):
            return httpx.Response(200, json=self.models, request=req)
        return httpx.Response(200, json={"status": "ok"}, request=req)

    def stream(self, method: str, url: str, **kwargs: Any) -> _StreamContext:
        raw = kwargs.get("content") or b""
        self.streams.append(json.loads(raw) if raw else {})
        return _StreamContext(self.chunks)

    async def aclose(self) -> None:
        pass


def make_cfg(tmp_path: Path, **overrides: Any) -> gateway.Config:
    values: dict[str, Any] = {
        "backend_url": "http://backend:8080",
        "models_cache": str(tmp_path / "models.json"),
        "keepawake_file": str(tmp_path / "keep-awake"),
    }
    values.update(overrides)
    return gateway.Config(**values)


def make_gw(tmp_path: Path, upstream: FakeUpstream, *, cascade_cfg: dict[str, Any] | None = None,
            **overrides: Any) -> gateway.Gateway:
    cfg_values: dict[str, Any] = {"cascade_enabled": True}
    cfg_values.update(cascade_cfg or {})
    cfg_values.update(overrides)
    cfg = make_cfg(tmp_path, **cfg_values)
    gw = gateway.Gateway(cfg)
    gw._models_cache = {"object": "list", "data": [{"id": FAST}, {"id": HEAVY}]}
    gw.state = "ready"
    gw.ready_since = 1.0
    gw._client = upstream
    return gw


def _http(obj: Any, status: int = 200) -> httpx.Response:
    return httpx.Response(status, json=obj,
                          request=httpx.Request("POST", "http://backend:8080/v1/chat/completions"))


def two_level(fast_response: Any, heavy_response: Any = None) -> Any:
    """Responder: fast model gets fast_response, heavy gets heavy_response."""
    def responder(body: dict[str, Any]) -> Any:
        if body.get("model") == FAST:
            if callable(fast_response) and not isinstance(fast_response, BaseException):
                return fast_response(body)
            return fast_response
        if callable(heavy_response) and not isinstance(heavy_response, BaseException):
            return heavy_response(body)
        if heavy_response is not None:
            return heavy_response
        return _http(completion("secours"))
    return responder


# --------------------------------------------------------------------------- #
# 1. configuration
# --------------------------------------------------------------------------- #
def test_cascade_config_disabled_by_default(tmp_path: Path) -> None:
    cfg_file = tmp_path / "empty.toml"
    cfg_file.write_text("", encoding="utf-8")
    cfg = gateway.Config.load(str(cfg_file))
    assert cfg.cascade_enabled is False
    assert cfg.cascade_alias == "bc250-auto-fast"
    assert cfg.cascade_fast_model == FAST
    assert cfg.cascade_heavy_model == HEAVY
    assert cfg.cascade_max_prompt_tokens == 8000
    assert cfg.cascade_min_avg_logprob == -0.75
    assert cfg.cascade_require_hot is True
    mgr = CascadeManager(cfg)
    assert mgr.enabled is False
    assert mgr.is_alias(ALIAS) is False


def test_cascade_config_parsing_and_clamps(tmp_path: Path) -> None:
    cfg_file = tmp_path / "cascade.toml"
    cfg_file.write_text(
        '[cascade]\n'
        'enabled = true\n'
        'alias = "mon-alias"\n'
        'fast_model = "fast-x"\n'
        'heavy_model = "heavy-y"\n'
        'max_prompt_tokens = 0\n'
        'complex_max_tokens = -5\n'
        'complex_code_lines = 0\n'
        'fast_timeout_s = 0.01\n'
        'min_avg_logprob = 0.5\n'
        'logprob_min_tokens = 0\n'
        'json_hint = false\n'
        'request_logprobs = false\n'
        'require_hot = false\n'
        'hot_probe_timeout_s = 0.01\n'
        'hot_check_ttl_s = -1.0\n',
        encoding="utf-8",
    )
    cfg = gateway.Config.load(str(cfg_file))
    assert cfg.cascade_enabled is True
    assert cfg.cascade_alias == "mon-alias"
    assert cfg.cascade_fast_model == "fast-x"
    assert cfg.cascade_heavy_model == "heavy-y"
    assert cfg.cascade_max_prompt_tokens == 1
    assert cfg.cascade_complex_max_tokens == 1
    assert cfg.cascade_complex_code_lines == 1
    assert cfg.cascade_fast_timeout_s == 0.1
    assert cfg.cascade_min_avg_logprob == 0.0          # positive threshold clamped to 0
    assert cfg.cascade_logprob_min_tokens == 1
    assert cfg.cascade_json_hint is False
    assert cfg.cascade_request_logprobs is False
    assert cfg.cascade_require_hot is False
    assert cfg.cascade_hot_probe_timeout_s == 0.1
    assert cfg.cascade_hot_check_ttl_s == 0.0
    mgr = CascadeManager(cfg)
    assert mgr.enabled is True and mgr.alias == "mon-alias"


def test_cascade_config_rejects_misconfiguration(tmp_path: Path) -> None:
    template = '[cascade]\nenabled = true\n{alias}fast_model = "{fast}"\nheavy_model = "{heavy}"\n'
    for name, kwargs in {
        "no_fast": {"alias": "", "fast": "", "heavy": "heavy"},
        "same": {"alias": "", "fast": "same", "heavy": "same"},
        "alias_collision": {"alias": 'alias = "fast"\n', "fast": "fast", "heavy": "heavy"},
    }.items():
        path = tmp_path / f"{name}.toml"
        path.write_text(template.format(**kwargs), encoding="utf-8")
        cfg = gateway.Config.load(str(path))
        assert cfg.cascade_enabled is False, name
        assert CascadeManager(cfg).enabled is False, name


def test_cascade_manager_disables_itself_on_bad_cfg() -> None:
    cfg = gateway.Config(cascade_enabled=True, cascade_fast_model="", cascade_heavy_model=HEAVY)
    assert CascadeManager(cfg).enabled is False
    cfg = gateway.Config(cascade_enabled=True, cascade_fast_model=FAST, cascade_heavy_model=HEAVY,
                         cascade_alias=FAST)
    assert CascadeManager(cfg).enabled is False


# --------------------------------------------------------------------------- #
# 2. request heuristics and plan
# --------------------------------------------------------------------------- #
def test_plan_choices_and_counters() -> None:
    mgr = CascadeManager(gateway.Config(cascade_enabled=True))
    short = chat_payload()
    assert mgr.needs_hot(short, stream=False) is True
    p = mgr.plan(short, stream=False, fast_hot=True)
    assert p.decision == "cascade" and p.reason == "hot" and p.cascade is True
    assert (p.alias, p.fast_model, p.heavy_model) == (ALIAS, FAST, HEAVY)

    p = mgr.plan(short, stream=False, fast_hot=False)
    assert p.decision == "direct_heavy" and p.reason == "not_hot" and p.cascade is False

    long_prompt = chat_payload(user="x" * 40000)
    assert mgr.needs_hot(long_prompt, stream=False) is False
    p = mgr.plan(long_prompt, stream=False, fast_hot=True)
    assert p.decision == "direct_heavy" and p.reason == "long_prompt"

    code = "\n".join(f"ligne {i} = {i} * 2" for i in range(12))
    fenced = chat_payload(user="Corrige ce code :\n```python\n" + code + "\n```")
    assert mgr.needs_hot(fenced, stream=False) is False
    p = mgr.plan(fenced, stream=False, fast_hot=True)
    assert p.decision == "direct_heavy" and p.reason == "complex"

    big_budget = chat_payload(max_tokens=4096)
    assert mgr.needs_hot(big_budget, stream=False) is False
    assert mgr.plan(big_budget, stream=False, fast_hot=True).reason == "complex"

    streamed = chat_payload(stream=True)
    assert mgr.needs_hot(streamed, stream=True) is False
    p = mgr.plan(streamed, stream=True, fast_hot=True)
    assert p.decision == "direct_heavy" and p.reason == "stream"

    st = mgr.stats
    assert st["alias_requests"] == 6
    assert st["cascade_attempts"] == 1
    assert st["direct_by_reason"] == {
        "stream": 1, "not_hot": 1, "long_prompt": 1, "complex": 2, "fail_open": 0,
    }
    assert st["fast_ok"] == 0 and st["escalated"] == 0


def test_plan_ignore_hot_when_require_hot_false() -> None:
    mgr = CascadeManager(gateway.Config(cascade_enabled=True, cascade_require_hot=False))
    payload = chat_payload()
    assert mgr.needs_hot(payload, stream=False) is False
    plan = mgr.plan(payload, stream=False, fast_hot=False)
    assert plan.decision == "cascade"


def test_heuristics_json_and_complexity() -> None:
    assert expects_json({"response_format": {"type": "json_object"}}) is True
    assert expects_json({"response_format": {"type": "json_schema"}}) is True
    assert expects_json({"messages": [{"role": "user", "content": "Reponds en JSON stp"}]}) is True
    assert expects_json({"messages": [{"role": "user", "content": "Reponds en JSON stp"}]},
                        json_hint=False) is False
    assert expects_json({"messages": [{"role": "user", "content": "Bonjour"}]}) is False
    # System prompt mentioning JSON does not count when a user message exists.
    assert expects_json({"messages": [
        {"role": "system", "content": "You may return json"},
        {"role": "user", "content": "Bonjour"},
    ]}) is False
    assert fenced_code_lines({"messages": [{"role": "user", "content": "```\na\nb\n\n```"}]}) == 2
    assert fenced_code_lines({"messages": [{"role": "user", "content": "no code"}]}) == 0
    assert is_complex_request(chat_payload(max_tokens=2048)) is False
    assert is_complex_request(chat_payload(max_tokens=2049)) is True
    assert is_complex_request(chat_payload(max_completion_tokens=3000)) is True
    eleven = "\n".join(f"x{i}" for i in range(11))
    assert is_complex_request(chat_payload(user="```\n" + eleven + "\n```")) is False
    twelve = "\n".join(f"x{i}" for i in range(12))
    assert is_complex_request(chat_payload(user="```\n" + twelve + "\n```")) is True
    # Tool definitions are not user code and never trigger the code gate.
    assert is_complex_request(chat_payload(tools=TOOLS)) is False


# --------------------------------------------------------------------------- #
# 3. deterministic response validation
# --------------------------------------------------------------------------- #
def test_evaluate_valid_text_and_logprobs() -> None:
    payload = chat_payload()
    verdict = evaluate_response(payload, completion("Bonjour !"))
    assert verdict.ok is True and verdict.reason == "ok"
    assert verdict.avg_logprob is None

    verdict = evaluate_response(payload, completion("Bonjour !", logprobs=lp(-0.1, -0.2, -0.05)))
    assert verdict.ok is True
    assert verdict.avg_logprob == pytest.approx(-0.35 / 3, abs=1e-6)

    # Fewer than logprob_min_tokens readable logprobs: never judged on logprob.
    verdict = evaluate_response(payload, completion("Bonjour !", logprobs=lp(-2.0, -2.0)))
    assert verdict.ok is True

    # Exactly at the threshold is accepted, below escalates.
    assert evaluate_response(payload, completion("ok", logprobs=lp(-0.75, -0.75, -0.75))).ok is True
    verdict = evaluate_response(payload, completion("ok", logprobs=lp(-0.75, -0.76, -0.75)))
    assert verdict.ok is False and verdict.reason == "low_logprob"

    avg, count = average_logprob(completion("ok", logprobs=lp(-1.0, -2.0)))
    assert avg == -1.5 and count == 2
    assert average_logprob(completion("ok")) == (None, 0)
    assert average_logprob({"choices": [{"logprobs": {"content": [{"logprob": True}]}}]}) == (None, 0)
    assert average_logprob({"choices": [{"logprobs": {"content": [{"logprob": float("nan")}]}}]}) == (None, 0)


def test_evaluate_json_and_schema() -> None:
    payload = chat_payload(response_format={"type": "json_object"})
    assert evaluate_response(payload, completion('{"a": 1}')).ok is True
    # response_format demands raw JSON: a Markdown fence is invalid there.
    v = evaluate_response(payload, completion('```json\n{"a": 1}\n```'))
    assert v.ok is False and v.reason == "invalid_json"
    v = evaluate_response(payload, completion("pas du json"))
    assert v.ok is False and v.reason == "invalid_json"
    v = evaluate_response(payload, completion("[1, 2]"))
    assert v.ok is False and v.reason == "invalid_json"

    schema = {
        "type": "object",
        "required": ["name", "count"],
        "properties": {"name": {"type": "string"}, "count": {"type": "integer"}},
        "additionalProperties": False,
    }
    schema_payload = chat_payload(response_format={
        "type": "json_schema", "json_schema": {"name": "r", "schema": schema},
    })
    assert evaluate_response(schema_payload, completion('{"name": "a", "count": 2}')).ok is True
    v = evaluate_response(schema_payload, completion('```json\n{"name": "a", "count": 2}\n```'))
    assert v.ok is False and v.reason == "invalid_json"
    v = evaluate_response(schema_payload, completion('{"name": "a"}'))
    assert v.ok is False and v.reason == "schema_mismatch"
    v = evaluate_response(schema_payload, completion('{"name": "a", "count": "deux"}'))
    assert v.ok is False and v.reason == "schema_mismatch"
    v = evaluate_response(schema_payload, completion('{"name": "a", "count": 2, "x": 1}'))
    assert v.ok is False and v.reason == "schema_mismatch"

    # Prompt JSON hint without response_format: prose escalates, JSON passes.
    hinted = chat_payload(user="Reponds uniquement en JSON: donne la capitale de la France.")
    assert evaluate_response(hinted, completion('{"ville": "Paris"}')).ok is True
    # The softer json_hint path (no response_format) still tolerates one fence.
    assert evaluate_response(hinted, completion('```json\n{"ville": "Paris"}\n```')).ok is True
    assert evaluate_response(hinted, completion('{"ville": NaN}')).reason == "invalid_json"
    v = evaluate_response(hinted, completion("La capitale est Paris."))
    assert v.ok is False and v.reason == "invalid_json"
    # json_hint=false keeps plain prose acceptable for hinted prompts.
    assert evaluate_response(hinted, completion("La capitale est Paris."), json_hint=False).ok is True


def test_validate_schema_subset() -> None:
    assert validate_schema(1, {"type": ["integer", "string"]}) is None
    assert validate_schema(True, {"type": "integer"}) is not None
    assert validate_schema("x", {"enum": ["a", "b"]}) is not None
    assert validate_schema("b", {"enum": ["a", "b"]}) is None
    assert validate_schema({"a": [1, 2]}, {"type": "object", "properties": {
        "a": {"type": "array", "items": {"type": "integer"}}}}) is None
    assert validate_schema({"a": [1, "x"]}, {"type": "object", "properties": {
        "a": {"type": "array", "items": {"type": "integer"}}}}) is not None
    assert validate_schema("x", {"anyOf": [{"type": "string"}, {"type": "integer"}]}) is None
    assert validate_schema(2.5, {"oneOf": [{"type": "string"}, {"type": "number"}]}) is None
    assert validate_schema("x", {"oneOf": [{"type": "string"}, {"type": "number"}]}) is None
    assert validate_schema({}, {"allOf": [{"type": "object"}, {"required": ["a"]}]}) is not None
    # Unknown keywords are ignored, never a rejection.
    assert validate_schema("x", {"type": "string", "format": "unknown-keyword"}) is None
    assert validate_schema("anything", {"future_keyword": True}) is None
    # enum / const compare JSON types: True is not 1 and False is not 0.
    assert validate_schema(True, {"enum": [1]}) is not None
    assert validate_schema(False, {"enum": [0]}) is not None
    assert validate_schema(1, {"enum": [True]}) is not None
    assert validate_schema(1, {"enum": [1]}) is None
    assert validate_schema(1.0, {"enum": [1]}) is None
    assert validate_schema(True, {"const": 1}) is not None
    assert validate_schema(False, {"const": 0}) is not None
    assert validate_schema(1, {"const": 1}) is None
    assert validate_schema([True], {"type": "array", "items": {"enum": [1]}}) is not None
    # additionalProperties:false applies even when properties is absent.
    assert validate_schema({"a": 1}, {"type": "object", "properties": {
        "a": {"type": "integer"}}, "additionalProperties": False}) is None
    assert validate_schema({"a": 1, "b": 2}, {"type": "object", "properties": {
        "a": {"type": "integer"}}, "additionalProperties": False}) is not None
    assert validate_schema({"x": 1}, {"type": "object", "additionalProperties": False}) is not None
    assert validate_schema({}, {"type": "object", "additionalProperties": False}) is None


def test_evaluate_tool_calls() -> None:
    payload = chat_payload(user="Lis le fichier README.", tools=TOOLS)

    def call(name: str, arguments: Any) -> list[dict[str, Any]]:
        return [{"id": "c1", "type": "function",
                 "function": {"name": name, "arguments": arguments}}]

    assert evaluate_response(payload, completion(None, tool_calls=call("read_file", '{"path": "README.md"}'))).ok is True
    assert evaluate_response(payload, completion(None, tool_calls=call("pwd", ""))).ok is True
    assert evaluate_response(payload, completion(None, tool_calls=call("pwd", "{}"))).ok is True
    assert evaluate_response(payload, completion(None, function_call={"name": "pwd", "arguments": "{}"})).ok is True

    cases = {
        "invalid_json_args": call("read_file", '{"path": '),
        "unknown_tool": call("delete_everything", "{}"),
        "missing_required": call("read_file", "{}"),
        "array_args": call("read_file", '["README.md"]'),
        "no_name": [{"type": "function", "function": {"name": "", "arguments": "{}"}}],
        "not_object": ["oops"],
        "null_args": [{"type": "function", "function": {"name": "read_file"}}],
        "empty_list": [],
    }
    for name, tool_calls in cases.items():
        verdict = evaluate_response(payload, completion(None, tool_calls=tool_calls))
        assert verdict.ok is False and verdict.reason == "malformed_tool_call", name
    assert "arguments" in validate_tool_calls({"tool_calls": call("read_file", "{")}, payload)


def test_evaluate_refusal_uncertainty_empty_truncated() -> None:
    payload = chat_payload()
    for text in ("Je ne peux pas vous aider avec cela.", "I'm sorry, I cannot help with that.",
                 "En tant que IA, je refuse."):
        v = evaluate_response(payload, completion(text))
        assert v.ok is False and v.reason == "refusal", text
    for text in ("Je ne suis pas sûr de la réponse.", "I am not sure about this.",
                 "Je ne sais pas.", "Pas assez d'informations pour répondre."):
        v = evaluate_response(payload, completion(text))
        assert v.ok is False and v.reason == "uncertainty", text
    assert evaluate_response(payload, completion("")).reason == "empty"
    assert evaluate_response(payload, completion("   ")).reason == "empty"
    assert evaluate_response(payload, completion("ok", finish="length")).reason == "truncated"
    assert evaluate_response(payload, completion("ok", finish="length")).reason == "truncated"
    assert evaluate_response(payload, ["not", "a", "dict"]).reason == "invalid_response"
    assert evaluate_response(payload, {}).reason == "invalid_response"
    # Content parts list is supported.
    parts = completion([{"type": "text", "text": "Bonjour"}])
    assert evaluate_response(payload, parts).ok is True
    # A regular answer is not a refusal.
    assert evaluate_response(payload, completion("Voici comment faire : " + "etape " * 40)).ok is True


def test_strict_json_rejects_nan_infinity() -> None:
    payload = chat_payload(response_format={"type": "json_object"})
    for bad in ('{"a": NaN}', '{"a": Infinity}', '{"a": -Infinity}'):
        v = evaluate_response(payload, completion(bad))
        assert v.ok is False and v.reason == "invalid_json", bad
    hinted = chat_payload(user="Reponds en JSON.")
    assert evaluate_response(hinted, completion('{"a": NaN}')).reason == "invalid_json"
    # Tool-call arguments use the same strict parser.
    base = chat_payload(user="Lis.", tools=TOOLS)
    call = [{"type": "function", "function": {"name": "pwd", "arguments": '{"x": NaN}'}}]
    assert evaluate_response(base, completion(None, tool_calls=call)).reason == "malformed_tool_call"


def test_evaluate_tool_choice_required_and_named() -> None:
    base = chat_payload(user="Lis README.", tools=TOOLS)
    required = dict(base, tool_choice="required")
    v = evaluate_response(required, completion("Je vais lire le fichier."))
    assert v.ok is False and v.reason == "missing_tool_call"

    named = dict(base, tool_choice={"type": "function", "function": {"name": "pwd"}})
    v = evaluate_response(named, completion("ok"))
    assert v.ok is False and v.reason == "missing_tool_call"
    assert "requires a tool call" in v.detail

    wrong = [{"type": "function", "function": {"name": "read_file", "arguments": '{"path": "README.md"}'}}]
    v = evaluate_response(named, completion(None, tool_calls=wrong))
    assert v.ok is False and v.reason == "malformed_tool_call"
    assert "tool_choice requires tool 'pwd'" in v.detail

    # tool_choice required accepts any valid call; named accepts only its tool.
    assert evaluate_response(required, completion(None, tool_calls=wrong)).ok is True
    right = [{"type": "function", "function": {"name": "pwd", "arguments": "{}"}}]
    assert evaluate_response(named, completion(None, tool_calls=right)).ok is True
    assert evaluate_response(required, completion(None, function_call={"name": "pwd", "arguments": "{}"})).ok is True
    assert validate_tool_calls({"tool_calls": wrong}, named) is not None
    assert validate_tool_calls({"tool_calls": right}, named) is None

    # auto / none / malformed tool_choice impose nothing.
    for choice in ("auto", "none", {"type": "function"}, 42):
        assert evaluate_response(dict(base, tool_choice=choice), completion("ok")).ok is True


def test_evaluate_validates_every_choice_with_n_gt_1() -> None:
    payload = chat_payload()
    first = completion("Bonjour")["choices"][0]
    assert evaluate_response(payload, {"choices": [first, completion("Salut")["choices"][0]]}).ok is True

    refusal = completion("Je ne peux pas vous aider.")["choices"][0]
    v = evaluate_response(payload, {"choices": [first, refusal]})
    assert v.ok is False and v.reason == "refusal"
    assert "choices[1]" in v.detail

    bad_json = completion("pas du json")["choices"][0]
    v = evaluate_response(chat_payload(response_format={"type": "json_object"}),
                          {"choices": [completion('{"a": 1}')["choices"][0], bad_json]})
    assert v.ok is False and v.reason == "invalid_json"

    truncated = completion("ok", finish="length")["choices"][0]
    assert evaluate_response(payload, {"choices": [first, truncated]}).reason == "truncated"

    low = completion("ok", logprobs=lp(-2.0, -2.0, -2.0))["choices"][0]
    v = evaluate_response(payload, {"choices": [first, low]})
    assert v.ok is False and v.reason == "low_logprob"


def test_fast_payload_forces_logprobs_and_applies_model_defaults() -> None:
    cfg = gateway.Config(cascade_enabled=True, reasoning_chat_template_disable={FAST})
    mgr = CascadeManager(cfg)
    for client_value in (False, None):
        payload = chat_payload()
        payload["logprobs"] = client_value
        body = mgr.fast_payload(payload, FAST)
        assert body["logprobs"] is True
        assert body["model"] == FAST
        assert body["chat_template_kwargs"] == {"enable_thinking": False}
        assert payload["logprobs"] is client_value          # input untouched
    body = mgr.fast_payload(chat_payload(), FAST)
    assert body["logprobs"] is True
    assert "logprobs" not in chat_payload()

    # request_logprobs = false leaves the client's choice alone (no injection).
    off = CascadeManager(gateway.Config(cascade_enabled=True, cascade_request_logprobs=False))
    assert off.fast_payload(chat_payload(logprobs=False), FAST)["logprobs"] is False
    assert "logprobs" not in off.fast_payload(chat_payload(), FAST)

    # heavy_payload applies heavy_model defaults and never injects logprobs.
    mgr_heavy = CascadeManager(gateway.Config(cascade_enabled=True,
                                              reasoning_chat_template_disable={HEAVY}))
    heavy = mgr_heavy.heavy_payload(chat_payload(logprobs=False))
    assert heavy["model"] == HEAVY
    assert heavy["logprobs"] is False
    assert heavy["chat_template_kwargs"] == {"enable_thinking": False}
    plain = CascadeManager(gateway.Config(cascade_enabled=True)).heavy_payload(chat_payload())
    assert "chat_template_kwargs" not in plain


def test_fast_payload_deep_copies_nested_fields() -> None:
    cfg = gateway.Config(cascade_enabled=True,
                         reasoning_chat_template_disable={FAST})
    mgr = CascadeManager(cfg)
    tools = [{"type": "function", "function": {"name": "pwd", "parameters": {
        "type": "object", "properties": {}}}}]
    payload = chat_payload(tools=tools)
    payload["chat_template_kwargs"] = {"custom": 1}

    fast = mgr.fast_payload(payload, FAST)
    # The fast copy gets the reasoning default, without mutating the input...
    assert fast["chat_template_kwargs"] == {"custom": 1, "enable_thinking": False}
    assert payload["chat_template_kwargs"] == {"custom": 1}
    # ...nor the heavy replay, which shares nothing mutable with the fast copy.
    heavy = mgr.heavy_payload(payload)
    assert heavy["chat_template_kwargs"] == {"custom": 1}
    assert "enable_thinking" not in heavy["chat_template_kwargs"]
    assert heavy["chat_template_kwargs"] is not payload["chat_template_kwargs"]
    assert heavy["messages"] == payload["messages"]
    assert heavy["messages"] is not payload["messages"]
    assert heavy["tools"] is not payload["tools"]
    assert heavy["tools"][0] is not payload["tools"][0]

    # Mutating nested structures of one copy leaves the others untouched.
    fast["messages"][0]["content"] = "changed"
    fast["tools"][0]["function"]["name"] = "changed"
    fast["chat_template_kwargs"]["extra"] = True
    assert payload["messages"][0]["content"] != "changed"
    assert payload["tools"][0]["function"]["name"] == "pwd"
    assert payload["chat_template_kwargs"] == {"custom": 1}
    assert heavy["messages"][0]["content"] != "changed"
    assert heavy["tools"][0]["function"]["name"] == "pwd"
    assert heavy["chat_template_kwargs"] == {"custom": 1}


def test_add_virtual_model() -> None:
    mgr = CascadeManager(gateway.Config(cascade_enabled=True))
    raw = {"object": "list", "data": [{"id": FAST}]}
    out = mgr.add_virtual_model(raw)
    assert out is not raw
    assert [m["id"] for m in out["data"]] == [FAST, ALIAS]
    assert out["data"][-1]["virtual"] is True
    assert raw["data"] == [{"id": FAST}]          # input untouched
    assert mgr.add_virtual_model(out) is out     # idempotent
    disabled = CascadeManager(gateway.Config(cascade_enabled=False))
    assert disabled.add_virtual_model(raw) is raw


# --------------------------------------------------------------------------- #
# 4. hot detection
# --------------------------------------------------------------------------- #
def test_fast_is_hot_from_scheduler_and_running_probe(tmp_path: Path) -> None:
    async def scenario() -> None:
        clock = {"t": 100.0}
        upstream = FakeUpstream(running=[{"model": FAST, "state": "ready"}])
        gw = make_gw(tmp_path, upstream, cascade_hot_check_ttl_s=5.0)
        mgr = CascadeManager(gw.cfg, mono=lambda: clock["t"])

        # Scheduler knows the loaded model: never probes.
        gw.sched.note_loaded_model(FAST)
        assert await mgr.fast_is_hot(gw) is True
        gw.sched.note_loaded_model(HEAVY)
        assert await mgr.fast_is_hot(gw) is False
        assert upstream.gets == []

        # Fresh gateway (loaded_model unknown): probe /running, cache for TTL.
        gw2 = make_gw(tmp_path, upstream, cascade_hot_check_ttl_s=5.0)
        mgr2 = CascadeManager(gw2.cfg, mono=lambda: clock["t"])
        assert gw2.sched.loaded_model is None
        assert await mgr2.fast_is_hot(gw2) is True
        assert upstream.gets[-1].endswith("/running")
        assert len(upstream.gets) == 1
        assert await mgr2.fast_is_hot(gw2) is True
        assert len(upstream.gets) == 1              # cache hit
        clock["t"] += 6.0
        assert await mgr2.fast_is_hot(gw2) is True
        assert len(upstream.gets) == 2              # TTL expired

        # Not ready / other model -> not hot.
        upstream.running = [{"model": FAST, "state": "loading"}]
        mgr3 = CascadeManager(gw2.cfg, mono=lambda: clock["t"])
        assert await mgr3.fast_is_hot(gw2) is False
        upstream.running = [{"model": HEAVY, "state": "ready"}]
        mgr4 = CascadeManager(gw2.cfg, mono=lambda: clock["t"])
        assert await mgr4.fast_is_hot(gw2) is False

        # Probe errors are fail-open (not hot).
        upstream.running = httpx.ConnectError("down")
        mgr5 = CascadeManager(gw2.cfg, mono=lambda: clock["t"])
        assert await mgr5.fast_is_hot(gw2) is False
        await gw._client.aclose()
        await gw2._client.aclose()
    asyncio.run(scenario())


# --------------------------------------------------------------------------- #
# 5. proxy integration
# --------------------------------------------------------------------------- #
def test_proxy_alias_fast_ok_no_escalation(tmp_path: Path) -> None:
    from fastapi.testclient import TestClient

    upstream = FakeUpstream(two_level(_http(completion("Bonjour !", logprobs=lp(-0.1, -0.2, -0.05)))))
    gw = make_gw(tmp_path, upstream)
    gw.sched.note_loaded_model(FAST)
    app = gateway.build_app(gw)
    with TestClient(app) as client:
        r = client.post("/v1/chat/completions", json=chat_payload())
        assert r.status_code == 200
        assert r.json()["choices"][0]["message"]["content"] == "Bonjour !"
        assert r.headers["x-bc250-cascade"] == "fast"
        assert r.headers["x-bc250-state"] == "ready"
        assert len(upstream.requests) == 1
        _, url, body, _ = upstream.requests[0]
        assert url == "http://backend:8080/v1/chat/completions"
        assert body["model"] == FAST
        assert body["logprobs"] is True
        assert body.get("stream") is None
        st = gw.cascade.stats
        assert st["alias_requests"] == 1 and st["cascade_attempts"] == 1
        assert st["fast_ok"] == 1 and st["escalated"] == 0
        assert gw.sched.loaded_model == FAST
        snap = gw.cascade.snapshot()
        assert snap["last"]["outcome"] == "fast_ok"
        assert snap["last"]["served_model"] == FAST
        assert snap["stats"]["fast_calls"] == 1
    asyncio.run(gw._client.aclose())


def test_proxy_alias_fast_returns_valid_tool_call(tmp_path: Path) -> None:
    from fastapi.testclient import TestClient

    tool_calls = [{"id": "c1", "type": "function",
                   "function": {"name": "read_file", "arguments": '{"path": "README.md"}'}}]
    upstream = FakeUpstream(two_level(_http(completion(None, tool_calls=tool_calls))))
    gw = make_gw(tmp_path, upstream)
    gw.sched.note_loaded_model(FAST)
    app = gateway.build_app(gw)
    with TestClient(app) as client:
        r = client.post("/v1/chat/completions",
                        json=chat_payload(user="Lis README.md", tools=TOOLS))
        assert r.status_code == 200
        assert r.headers["x-bc250-cascade"] == "fast"
        assert r.json()["choices"][0]["message"]["tool_calls"][0]["function"]["name"] == "read_file"
        assert [b["model"] for _, _, b, _ in upstream.requests] == [FAST]
        assert gw.cascade.stats["fast_ok"] == 1
    asyncio.run(gw._client.aclose())


def test_proxy_alias_escalates_invalid_json(tmp_path: Path) -> None:
    from fastapi.testclient import TestClient

    payload = chat_payload(user="Donne la config en JSON.", response_format={"type": "json_object"})
    upstream = FakeUpstream(two_level(
        _http(completion("pas du json", logprobs=lp(-0.1, -0.1, -0.1))),
        _http(completion('{"ok": true}')),
    ))
    gw = make_gw(tmp_path, upstream)
    gw.sched.note_loaded_model(FAST)
    app = gateway.build_app(gw)
    with TestClient(app) as client:
        r = client.post("/v1/chat/completions", json=payload)
        assert r.status_code == 200
        assert r.json()["choices"][0]["message"]["content"] == '{"ok": true}'
        assert r.headers["x-bc250-cascade"] == "escalated:invalid_json"
        assert [b["model"] for _, _, b, _ in upstream.requests] == [FAST, HEAVY]
        fast_body = upstream.requests[0][2]
        heavy_body = upstream.requests[1][2]
        assert fast_body["model"] == FAST and fast_body["logprobs"] is True
        assert fast_body["response_format"] == {"type": "json_object"}
        assert heavy_body["model"] == HEAVY
        assert "logprobs" not in heavy_body                # injected field never leaks
        assert heavy_body["response_format"] == {"type": "json_object"}
        st = gw.cascade.stats
        assert st["fast_ok"] == 0 and st["escalated"] == 1
        assert st["escalated_by_reason"] == {"invalid_json": 1}
        assert gw.sched.loaded_model == HEAVY
    asyncio.run(gw._client.aclose())


@pytest.mark.parametrize("scenario,expected_reason", [
    ("refusal", "refusal"),
    ("uncertainty", "uncertainty"),
    ("malformed_tool_call", "malformed_tool_call"),
    ("low_logprob", "low_logprob"),
    ("truncated", "truncated"),
    ("empty", "empty"),
    ("schema_mismatch", "schema_mismatch"),
    ("missing_tool_call", "missing_tool_call"),
])
def test_proxy_alias_escalation_rules(tmp_path: Path, scenario: str,
                                      expected_reason: str) -> None:
    from fastapi.testclient import TestClient

    payload = chat_payload()
    fast_resp = _http(completion("ok"))
    if scenario == "refusal":
        fast_resp = _http(completion("Je ne peux pas vous aider avec cela."))
    elif scenario == "uncertainty":
        fast_resp = _http(completion("Je ne suis pas sûr de la réponse."))
    elif scenario == "malformed_tool_call":
        payload = chat_payload(user="Lis le fichier", tools=TOOLS)
        bad = [{"type": "function", "function": {"name": "read_file", "arguments": "{oops"}}]
        fast_resp = _http(completion(None, tool_calls=bad))
    elif scenario == "low_logprob":
        fast_resp = _http(completion("ok", logprobs=lp(-1.5, -1.2, -1.4)))
    elif scenario == "truncated":
        fast_resp = _http(completion("ok", finish="length"))
    elif scenario == "empty":
        fast_resp = _http(completion(""))
    elif scenario == "missing_tool_call":
        payload = chat_payload(user="Lis le fichier", tools=TOOLS, tool_choice="required")
        fast_resp = _http(completion("Je vais lire le fichier."))
    elif scenario == "schema_mismatch":
        payload = chat_payload(user="Donne un JSON avec name.", response_format={
            "type": "json_schema",
            "json_schema": {"name": "x", "schema": {"type": "object", "required": ["name"]}},
        })
        fast_resp = _http(completion('{"autre": 1}'))
    upstream = FakeUpstream(two_level(fast_resp, _http(completion("reponse lourde"))))
    gw = make_gw(tmp_path, upstream)
    gw.sched.note_loaded_model(FAST)
    app = gateway.build_app(gw)
    with TestClient(app) as client:
        r = client.post("/v1/chat/completions", json=payload)
        assert r.status_code == 200
        assert r.json()["choices"][0]["message"]["content"] == "reponse lourde"
        assert r.headers["x-bc250-cascade"] == f"escalated:{expected_reason}"
        assert [b["model"] for _, _, b, _ in upstream.requests] == [FAST, HEAVY]
        st = gw.cascade.stats
        assert st["escalated"] == 1
        assert st["escalated_by_reason"] == {expected_reason: 1}
        assert gw.sched.loaded_model == HEAVY
    asyncio.run(gw._client.aclose())


@pytest.mark.parametrize("failure,reason", [
    ("http_500", "fast_http_500"),
    ("connect", "fast_transport_error"),
    ("timeout", "fast_timeout"),
])
def test_proxy_alias_fast_unavailable_falls_back_to_heavy(tmp_path: Path, failure: str,
                                                          reason: str) -> None:
    from fastapi.testclient import TestClient

    if failure == "http_500":
        fast_resp: Any = _http({"error": "boom"}, status=500)
    elif failure == "connect":
        fast_resp = httpx.ConnectError("fast down")
    else:
        fast_resp = httpx.ReadTimeout("fast slow")
    upstream = FakeUpstream(two_level(fast_resp, _http(completion("secours"))))
    gw = make_gw(tmp_path, upstream)
    gw.sched.note_loaded_model(FAST)
    app = gateway.build_app(gw)
    with TestClient(app) as client:
        r = client.post("/v1/chat/completions", json=chat_payload())
        assert r.status_code == 200
        assert r.json()["choices"][0]["message"]["content"] == "secours"
        assert r.headers["x-bc250-cascade"] == f"escalated:{reason}"
        assert [b["model"] for _, _, b, _ in upstream.requests] == [FAST, HEAVY]
        st = gw.cascade.stats
        assert st["escalated"] == 1 and st["escalated_by_reason"] == {reason: 1}
        assert st["fast_unavailable"] == 1
        assert gw.sched.loaded_model == HEAVY
    asyncio.run(gw._client.aclose())


def test_proxy_alias_heavy_failure_is_502(tmp_path: Path) -> None:
    from fastapi.testclient import TestClient

    upstream = FakeUpstream(two_level(
        httpx.ConnectError("fast down"), httpx.ConnectError("heavy down")))
    gw = make_gw(tmp_path, upstream)
    gw.sched.note_loaded_model(FAST)
    app = gateway.build_app(gw)
    with TestClient(app) as client:
        r = client.post("/v1/chat/completions", json=chat_payload())
        assert r.status_code == 502
        assert "backend error" in r.json()["error"]["message"]
        assert gw.cascade.stats["escalated"] == 1
        assert gw.cascade.stats["fast_unavailable"] == 1
    asyncio.run(gw._client.aclose())


def test_proxy_alias_fail_open_on_evaluation_error(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from fastapi.testclient import TestClient

    upstream = FakeUpstream(two_level(_http(completion("rapide")), _http(completion("lourd"))))
    gw = make_gw(tmp_path, upstream)
    gw.sched.note_loaded_model(FAST)

    def boom(payload: Any, data: Any) -> Any:
        raise RuntimeError("parser bug")
    monkeypatch.setattr(gw.cascade, "evaluate", boom)
    app = gateway.build_app(gw)
    with TestClient(app) as client:
        r = client.post("/v1/chat/completions", json=chat_payload())
        assert r.status_code == 200
        assert r.json()["choices"][0]["message"]["content"] == "lourd"
        assert r.headers["x-bc250-cascade"] == "escalated:fail_open"
        assert [b["model"] for _, _, b, _ in upstream.requests] == [FAST, HEAVY]
        st = gw.cascade.stats
        assert st["fail_open"] == 1
        assert st["escalated_by_reason"] == {"fail_open": 1}
    asyncio.run(gw._client.aclose())


def test_proxy_alias_fail_open_on_plan_error(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from fastapi.testclient import TestClient

    upstream = FakeUpstream(two_level(_http(completion("lourd")), _http(completion("lourd"))))
    gw = make_gw(tmp_path, upstream)
    gw.sched.note_loaded_model(FAST)

    def boom(*args: Any, **kwargs: Any) -> Any:
        raise RuntimeError("planner bug")
    monkeypatch.setattr(gw.cascade, "plan", boom)
    app = gateway.build_app(gw)
    with TestClient(app) as client:
        r = client.post("/v1/chat/completions", json=chat_payload())
        assert r.status_code == 200
        assert r.json()["choices"][0]["message"]["content"] == "lourd"
        assert r.headers["x-bc250-cascade"] == "direct:fail_open"
        assert [b["model"] for _, _, b, _ in upstream.requests] == [HEAVY]
        st = gw.cascade.stats
        assert st["fail_open"] == 1 and st["direct_by_reason"]["fail_open"] == 1
        assert st["cascade_attempts"] == 0
    asyncio.run(gw._client.aclose())


def test_proxy_alias_not_hot_long_complex_route_direct_heavy(tmp_path: Path) -> None:
    from fastapi.testclient import TestClient

    code = "\n".join(f"ligne {i} = {i}" for i in range(14))
    cases = [
        ("not_hot", chat_payload(), HEAVY),
        ("long_prompt", chat_payload(user="x" * 40000), FAST),
        ("complex", chat_payload(user="Corrige:\n```python\n" + code + "\n```"), FAST),
    ]
    for reason, payload, loaded in cases:
        upstream = FakeUpstream(two_level(_http(completion("rapide")), _http(completion("lourd"))))
        gw = make_gw(tmp_path, upstream)
        gw.sched.note_loaded_model(loaded)
        app = gateway.build_app(gw)
        with TestClient(app) as client:
            r = client.post("/v1/chat/completions", json=payload)
            assert r.status_code == 200, reason
            assert r.json()["choices"][0]["message"]["content"] == "lourd", reason
            assert r.headers["x-bc250-cascade"] == f"direct:{reason}"
            assert [b["model"] for _, _, b, _ in upstream.requests] == [HEAVY], reason
            assert "logprobs" not in upstream.requests[0][2]
            st = gw.cascade.stats
            assert st["direct_heavy"] == 1 and st["direct_by_reason"][reason] == 1
            assert st["cascade_attempts"] == 0 and st["alias_requests"] == 1
        asyncio.run(gw._client.aclose())


def test_proxy_alias_uses_running_probe_when_scheduler_unknown(tmp_path: Path) -> None:
    from fastapi.testclient import TestClient

    upstream = FakeUpstream(two_level(_http(completion("Bonjour !"))),
                            running=[{"model": FAST, "state": "ready"}])
    gw = make_gw(tmp_path, upstream)
    assert gw.sched.loaded_model is None
    app = gateway.build_app(gw)
    with TestClient(app) as client:
        r = client.post("/v1/chat/completions", json=chat_payload())
        assert r.status_code == 200
        assert r.headers["x-bc250-cascade"] == "fast"
        assert any(u.endswith("/running") for u in upstream.gets)
        assert [b["model"] for _, _, b, _ in upstream.requests] == [FAST]
    asyncio.run(gw._client.aclose())


def test_proxy_alias_stream_is_documented_bypass(tmp_path: Path) -> None:
    from fastapi.testclient import TestClient

    upstream = FakeUpstream(two_level(_http(completion("rapide"))))
    gw = make_gw(tmp_path, upstream)
    gw.sched.note_loaded_model(FAST)
    app = gateway.build_app(gw)
    with TestClient(app) as client:
        r = client.post("/v1/chat/completions", json=chat_payload(stream=True))
        assert r.status_code == 200
        assert r.headers["content-type"].startswith("text/event-stream")
        assert "beta" not in r.text and "[DONE]" in r.text
        assert r.headers["x-bc250-cascade"] == "direct:stream"
        assert upstream.requests == []                  # never hits level-1 non-stream path
        assert len(upstream.streams) == 1
        assert upstream.streams[0]["model"] == HEAVY
        assert upstream.streams[0]["stream"] is True
        st = gw.cascade.stats
        assert st["direct_by_reason"]["stream"] == 1
        assert st["cascade_attempts"] == 0 and st["fast_ok"] == 0 and st["escalated"] == 0
        assert gw.sched.loaded_model == HEAVY
    asyncio.run(gw._client.aclose())


def test_proxy_alias_unknown_model_when_disabled_or_non_chat(tmp_path: Path) -> None:
    from fastapi.testclient import TestClient

    upstream = FakeUpstream()
    gw = make_gw(tmp_path, upstream, cascade_enabled=False)
    app = gateway.build_app(gw)
    with TestClient(app) as client:
        r = client.post("/v1/chat/completions", json=chat_payload())
        assert r.status_code == 404
        assert r.json()["error"]["code"] == "model_not_found"
        assert gw.unknown_model_rejects == 1
        assert upstream.requests == []
        assert gw.cascade.stats["alias_requests"] == 0
    asyncio.run(gw._client.aclose())

    # Enabled, but the virtual alias only exists on /v1/chat/completions.
    upstream2 = FakeUpstream()
    gw2 = make_gw(tmp_path, upstream2)
    gw2.sched.note_loaded_model(FAST)
    app2 = gateway.build_app(gw2)
    with TestClient(app2) as client:
        r = client.post("/v1/embeddings", json={"model": ALIAS, "input": "hello"})
        assert r.status_code == 404
        assert gw2.unknown_model_rejects == 1
        assert upstream2.requests == []
        # The real models are of course still accepted.
        r = client.post("/v1/chat/completions", json=chat_payload(model=HEAVY))
        assert r.status_code == 200
        assert [b["model"] for _, _, b, _ in upstream2.requests] == [HEAVY]
    asyncio.run(gw2._client.aclose())


def test_proxy_alias_forces_logprobs_when_client_sends_false(tmp_path: Path) -> None:
    from fastapi.testclient import TestClient

    upstream = FakeUpstream(two_level(_http(completion("Bonjour !"))))
    gw = make_gw(tmp_path, upstream)
    gw.sched.note_loaded_model(FAST)
    app = gateway.build_app(gw)
    with TestClient(app) as client:
        r = client.post("/v1/chat/completions", json=chat_payload(logprobs=False))
        assert r.status_code == 200
        assert r.headers["x-bc250-cascade"] == "fast"
        assert upstream.requests[0][2]["logprobs"] is True
    asyncio.run(gw._client.aclose())


def test_proxy_alias_direct_heavy_applies_heavy_reasoning_defaults(tmp_path: Path) -> None:
    from fastapi.testclient import TestClient

    upstream = FakeUpstream(two_level(_http(completion("rapide")), _http(completion("lourd"))))
    gw = make_gw(tmp_path, upstream, reasoning_chat_template_disable={HEAVY})
    gw.sched.note_loaded_model(HEAVY)          # not hot -> direct heavy rewrite
    app = gateway.build_app(gw)
    with TestClient(app) as client:
        r = client.post("/v1/chat/completions", json=chat_payload(user="Explique brievement."))
        assert r.status_code == 200
        assert r.headers["x-bc250-cascade"] == "direct:not_hot"
        assert len(upstream.requests) == 1
        body = upstream.requests[0][2]
        assert body["model"] == HEAVY
        assert body["chat_template_kwargs"] == {"enable_thinking": False}
    asyncio.run(gw._client.aclose())


def test_proxy_alias_escalation_applies_heavy_reasoning_defaults(tmp_path: Path) -> None:
    from fastapi.testclient import TestClient

    payload = chat_payload(user="Donne la config en JSON.", response_format={"type": "json_object"})
    upstream = FakeUpstream(two_level(
        _http(completion("pas du json")),
        _http(completion('{"ok": true}')),
    ))
    gw = make_gw(tmp_path, upstream, reasoning_chat_template_disable={HEAVY})
    gw.sched.note_loaded_model(FAST)
    app = gateway.build_app(gw)
    with TestClient(app) as client:
        r = client.post("/v1/chat/completions", json=payload)
        assert r.status_code == 200
        assert r.headers["x-bc250-cascade"] == "escalated:invalid_json"
        fast_body = upstream.requests[0][2]
        heavy_body = upstream.requests[1][2]
        assert "chat_template_kwargs" not in fast_body
        assert heavy_body["model"] == HEAVY
        assert heavy_body["chat_template_kwargs"] == {"enable_thinking": False}
        assert "logprobs" not in heavy_body
    asyncio.run(gw._client.aclose())


def test_proxy_alias_status_metrics_and_models(tmp_path: Path) -> None:
    from fastapi.testclient import TestClient

    upstream = FakeUpstream(two_level(_http(completion("Bonjour !", logprobs=lp(-0.1, -0.2)))))
    gw = make_gw(tmp_path, upstream)
    gw.sched.note_loaded_model(FAST)
    app = gateway.build_app(gw)
    with TestClient(app) as client:
        assert client.post("/v1/chat/completions", json=chat_payload()).status_code == 200
        status = client.get("/admin/status")
        assert status.status_code == 200
        block = status.json()["cascade"]
        assert block["enabled"] is True
        assert block["alias"] == ALIAS
        assert block["fast_model"] == FAST and block["heavy_model"] == HEAVY
        assert block["stats"]["alias_requests"] == 1
        assert block["stats"]["cascade_attempts"] == 1
        assert block["stats"]["fast_ok"] == 1
        assert block["stats"]["fast_calls"] == 1
        assert block["stats"]["fast_ms_avg"] >= 0
        assert block["last"]["outcome"] == "fast_ok"
        assert block["last"]["served_model"] == FAST

        metrics = client.get("/metrics")
        assert metrics.status_code == 200
        text = metrics.text
        assert "bc250_gateway_cascade_enabled 1" in text
        assert 'bc250_gateway_cascade_requests_total{outcome="fast_ok"} 1' in text
        assert 'bc250_gateway_cascade_requests_total{outcome="escalated"} 0' in text
        assert 'bc250_gateway_cascade_requests_total{outcome="direct_heavy"} 0' in text
        assert 'bc250_gateway_cascade_escalations_total{reason="none"} 0' in text

        models = client.get("/v1/models")
        assert models.status_code == 200
        ids = [m["id"] for m in models.json()["data"]]
        assert ALIAS in ids and FAST in ids and HEAVY in ids
        # The persisted on-disk cache stays the raw upstream catalog (no alias).
        cache = json.loads((tmp_path / "models.json").read_text(encoding="utf-8"))
        assert ALIAS not in [m["id"] for m in cache["data"]]
    asyncio.run(gw._client.aclose())


def test_proxy_alias_disabled_status_and_metrics(tmp_path: Path) -> None:
    from fastapi.testclient import TestClient

    upstream = FakeUpstream()
    gw = make_gw(tmp_path, upstream, cascade_enabled=False)
    app = gateway.build_app(gw)
    with TestClient(app) as client:
        status = client.get("/admin/status")
        assert status.status_code == 200
        block = status.json()["cascade"]
        assert block["enabled"] is False
        assert block["stats"]["alias_requests"] == 0
        text = client.get("/metrics").text
        assert "bc250_gateway_cascade_enabled 0" in text
        models = client.get("/v1/models")
        assert models.status_code == 200
        ids = [m["id"] for m in models.json()["data"]]
        assert ALIAS not in ids
    asyncio.run(gw._client.aclose())


def test_proxy_alias_skips_slot_cache(tmp_path: Path) -> None:
    from fastapi.testclient import TestClient

    upstream = FakeUpstream(two_level(_http(completion("Bonjour !"))))
    gw = make_gw(tmp_path, upstream,
                 slot_cache_enabled=True,
                 slot_cache_path=str(tmp_path / "slot-cache"),
                 slot_cache_state_file=str(tmp_path / "slot-index.json"))
    gw.sched.note_loaded_model(FAST)
    app = gateway.build_app(gw)
    big_system = "Tu es Hermes.\n" + "x" * 9000
    with TestClient(app) as client:
        r = client.post("/v1/chat/completions", json=chat_payload(system=big_system))
        assert r.status_code == 200
        assert r.headers["x-bc250-cascade"] == "fast"
        assert gw.slot_cache.stats["candidates"] == 0
    asyncio.run(gw._client.aclose())