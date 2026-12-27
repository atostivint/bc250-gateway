"""Cascade routing: virtual Fast-Pack alias with deterministic escalation (#360).

Opt-in through `[cascade]` in the TOML config (disabled by default). When
enabled, a virtual model alias (default `bc250-auto-fast`) is accepted on
/v1/chat/completions only:

  * when the fast pack model is already loaded in VRAM (hot), the prompt is
    short and not code-heavy, the request is first sent to the fast model with
    `logprobs: true`;
  * the reply is checked deterministically (JSON / JSON schema, tool-call
    structure, refusal / uncertainty wording, average logprob, truncation) and
    any failure silently escalates the ORIGINAL request to the heavy model;
  * in every other case (streaming, not hot, long prompt, complex code,
    non-chat endpoint, feature disabled) the alias is resolved before
    admission: rewritten to the heavy model, or refused as an unknown model
    when the feature is disabled;
  * fail-open: any internal router / parser failure falls back to the plain
    heavy path, and a failed, unavailable or timed-out fast attempt escalates
    to the heavy model instead of failing the client request.

The module never touches the GPU or the network by itself: `Gateway._client` is
used for the upstream calls, exactly like the normal proxy path.
"""
from __future__ import annotations

import copy
import json
import logging
import math
import re
import time
from dataclasses import dataclass
from typing import Any

import httpx

from config import apply_reasoning_defaults
from slot_cache import estimate_prompt_tokens

LOG = logging.getLogger("bc250-gateway")

DEFAULT_ALIAS = "bc250-auto-fast"
DEFAULT_FAST_MODEL = "NVIDIA-Nemotron-3.5-Bolt-E4B-UD-Q4_K_XL"
DEFAULT_HEAVY_MODEL = "Qwen3.6-35B-A3B-UD-IQ2_XXS"

# Deterministic refusal / uncertainty cues. Only the visible assistant content
# is scanned; a match escalates to the heavy model where reasoning is stronger.
REFUSAL_PATTERNS: tuple[re.Pattern[str], ...] = tuple(re.compile(p, re.IGNORECASE) for p in (
    r"\bi\s+(?:cannot|can't|can not|won't|will not)\s+(?:help|assist|comply|do|provide|answer|complete|fulfill)\b",
    r"\bi(?:'m| am)\s+(?:sorry|unable|not able)\b",
    r"\bas an ai\b",
    r"\bi\s+refuse\b",
    r"\bi\s+(?:must|have to)\s+decline\b",
    r"\bje\s+ne\s+peux\s+pas\b",
    r"\bje\s+suis\s+d[ée]sol[ée]e?\b",
    r"\bje\s+refuse\b",
    r"\bje\s+ne\s+suis\s+pas\s+(?:en\s+mesure|capable)\b",
    r"\bje\s+ne\s+dispose\s+pas\b",
    r"\bimpossible\s+de\s+(?:r[ée]pondre|faire|fournir|d[ée]terminer|traiter)\b",
))

UNCERTAINTY_PATTERNS: tuple[re.Pattern[str], ...] = tuple(re.compile(p, re.IGNORECASE) for p in (
    r"\bi(?:'m| am)\s+not\s+sure\b",
    r"\bi(?:'m| am)\s+uncertain\b",
    r"\bi\s+(?:do not|don't)\s+know\b",
    r"\bi\s+cannot\s+be\s+sure\b",
    r"\bnot\s+certain\b",
    r"\bje\s+ne\s+suis\s+pas\s+s[ûu]r\b",
    r"\bje\s+ne\s+sais\s+pas\b",
    r"\bpas\s+s[ûu]r\s+de\b",
    r"\bpas\s+assez\s+d'informations\b",
    r"\bje\s+n'ai\s+pas\s+(?:acc[èe]s|assez\s+d'informations)\b",
))

_JSON_HINT_RE = re.compile(r"\bjson\b", re.IGNORECASE)
_FENCE_RE = re.compile(r"```[^\n]*\n(.*?)```", re.DOTALL)
_FENCED_JSON_RE = re.compile(r"^\s*```(?:json)?\s*\n?(.*?)\n?```\s*$", re.DOTALL | re.IGNORECASE)


@dataclass(frozen=True)
class Verdict:
    """Outcome of level-1 validation."""

    ok: bool
    reason: str = "ok"
    avg_logprob: float | None = None
    detail: str = ""


@dataclass(frozen=True)
class CascadePlan:
    """Routing decision for one virtual-alias request."""

    alias: str
    decision: str          # "cascade" | "direct_heavy"
    reason: str            # "hot" | "stream" | "long_prompt" | "complex" | "not_hot" | "fail_open"
    fast_model: str
    heavy_model: str

    @property
    def cascade(self) -> bool:
        return self.decision == "cascade"


@dataclass
class CascadeOutcome:
    """One completed cascade exchange, ready for the proxy to relay."""

    response: httpx.Response
    served_model: str
    escalated: bool
    reason: str
    header: str
    elapsed_ms: float = 0.0
    fast_ms: float | None = None
    avg_logprob: float | None = None


# --------------------------------------------------------------------------- #
# request heuristics
# --------------------------------------------------------------------------- #
def message_text(message: Any) -> str:
    """Visible text of a chat message (string content or typed content parts)."""
    if not isinstance(message, dict):
        return ""
    content = message.get("content")
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts: list[str] = []
        for part in content:
            if isinstance(part, str):
                parts.append(part)
            elif isinstance(part, dict) and isinstance(part.get("text"), str):
                parts.append(part["text"])
        return "".join(parts)
    return ""


def _messages(payload: Any) -> list[dict[str, Any]]:
    if not isinstance(payload, dict):
        return []
    messages = payload.get("messages")
    if not isinstance(messages, list):
        return []
    return [m for m in messages if isinstance(m, dict)]


def _query_text(payload: Any) -> str:
    """Text of the last user message (or system, when no user message exists)."""
    messages = _messages(payload)
    for msg in reversed(messages):
        if msg.get("role") == "user":
            return message_text(msg)
    for msg in messages:
        if msg.get("role") in {"system", "developer"}:
            return message_text(msg)
    return ""


def expects_json(payload: Any, *, json_hint: bool = True) -> bool:
    """True when the request demands (or explicitly asks for) a JSON answer."""
    if not isinstance(payload, dict):
        return False
    rf = payload.get("response_format")
    if isinstance(rf, dict):
        kind = str(rf.get("type", "")).lower()
        if kind in {"json_object", "json_schema"}:
            return True
    if payload.get("json_schema") or payload.get("guided_json"):
        return True
    if json_hint:
        return bool(_JSON_HINT_RE.search(_query_text(payload)))
    return False


def fenced_code_lines(payload: Any) -> int:
    """Number of non-blank lines inside Markdown code fences of the request."""
    text = "\n".join(message_text(m) for m in _messages(payload))
    total = 0
    for match in _FENCE_RE.finditer(text):
        total += sum(1 for line in match.group(1).splitlines() if line.strip())
    return total


def is_complex_request(payload: Any, *, max_tokens: int = 2048,
                       code_lines: int = 12) -> bool:
    """Deterministic "complex code" gate: big budget or a large code fence."""
    if not isinstance(payload, dict):
        return False
    for key in ("max_tokens", "max_completion_tokens"):
        value = payload.get(key)
        if isinstance(value, (int, float)) and not isinstance(value, bool) and value > max_tokens:
            return True
    return fenced_code_lines(payload) >= code_lines


# --------------------------------------------------------------------------- #
# response validation
# --------------------------------------------------------------------------- #
def average_logprob(data: Any, index: int = 0) -> tuple[float | None, int]:
    """Mean token logprob of one choice (default first), from OpenAI-style `logprobs`."""
    if not isinstance(data, dict):
        return None, 0
    choices = data.get("choices")
    if (not isinstance(choices, list) or index < 0 or index >= len(choices)
            or not isinstance(choices[index], dict)):
        return None, 0
    lp = choices[index].get("logprobs")
    if not isinstance(lp, dict):
        return None, 0
    items = lp.get("content")
    if not isinstance(items, list):
        return None, 0
    values: list[float] = []
    for item in items:
        if not isinstance(item, dict):
            continue
        value = item.get("logprob")
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            continue
        if math.isnan(value):
            continue
        values.append(float(value))
    if not values:
        return None, 0
    return sum(values) / len(values), len(values)


def _matches_type(value: Any, kind: Any) -> bool:
    if not isinstance(kind, str):
        return False
    if kind == "object":
        return isinstance(value, dict)
    if kind == "array":
        return isinstance(value, list)
    if kind == "string":
        return isinstance(value, str)
    if kind == "integer":
        return isinstance(value, int) and not isinstance(value, bool)
    if kind == "number":
        return isinstance(value, (int, float)) and not isinstance(value, bool)
    if kind == "boolean":
        return isinstance(value, bool)
    if kind == "null":
        return value is None
    return True


def _reject_json_constant(token: str) -> Any:
    raise ValueError(f"non-finite JSON constant {token!r}")


def _strict_json_loads(text: str) -> Any:
    """json.loads that rejects NaN / Infinity / -Infinity (invalid JSON)."""
    return json.loads(text, parse_constant=_reject_json_constant)


def _json_equal(left: Any, right: Any) -> bool:
    """JSON equality that never lets a boolean satisfy a number (True != 1)."""
    if isinstance(left, bool) or isinstance(right, bool):
        return isinstance(left, bool) and isinstance(right, bool) and left is right
    if isinstance(left, (int, float)) and isinstance(right, (int, float)):
        return left == right
    if isinstance(left, dict) and isinstance(right, dict):
        return (left.keys() == right.keys()
                and all(_json_equal(left[k], right[k]) for k in left))
    if isinstance(left, list) and isinstance(right, list):
        return (len(left) == len(right)
                and all(_json_equal(a, b) for a, b in zip(left, right)))
    return type(left) is type(right) and left == right


def validate_schema(value: Any, schema: Any, path: str = "$") -> str | None:
    """Small deterministic JSON-Schema subset validator (error string or None).

    Supports type, enum, const, required, properties, additionalProperties:false
    (boolean), items and anyOf/oneOf/allOf. Unknown keywords are ignored rather
    than guessed: a schema the gateway cannot read never rejects a valid reply.
    """
    if not isinstance(schema, dict):
        return None
    if "type" in schema:
        types = schema["type"] if isinstance(schema["type"], list) else [schema["type"]]
        if not any(_matches_type(value, t) for t in types):
            return f"{path}: expected type {schema['type']!r}"
    if isinstance(schema.get("enum"), list) and not any(
            _json_equal(value, allowed) for allowed in schema["enum"]):
        return f"{path}: value not in enum"
    if "const" in schema and not _json_equal(value, schema["const"]):
        return f"{path}: value != const"
    if isinstance(value, dict):
        required = schema.get("required")
        if isinstance(required, list):
            for key in required:
                if isinstance(key, str) and key not in value:
                    return f"{path}: missing required property {key!r}"
        props = schema.get("properties")
        if isinstance(props, dict):
            for key, sub in props.items():
                if key in value:
                    err = validate_schema(value[key], sub, f"{path}.{key}")
                    if err:
                        return err
        if schema.get("additionalProperties") is False:
            allowed_props = props if isinstance(props, dict) else {}
            for key in value:
                if key not in allowed_props:
                    return f"{path}: unexpected property {key!r}"
    if isinstance(value, list) and isinstance(schema.get("items"), dict):
        for i, item in enumerate(value):
            err = validate_schema(item, schema["items"], f"{path}[{i}]")
            if err:
                return err
    for comb in ("anyOf", "oneOf", "allOf"):
        branches = schema.get(comb)
        if not isinstance(branches, list) or not branches:
            continue
        errors = [validate_schema(value, branch, path) for branch in branches]
        if comb == "allOf":
            for err in errors:
                if err:
                    return err
        elif comb == "anyOf":
            if all(errors):
                return f"{path}: no anyOf branch matched"
        elif comb == "oneOf":
            matched = sum(1 for err in errors if err is None)
            if matched != 1:
                return f"{path}: oneOf matched {matched} branches"
    return None


def _parse_json_content(content: str, *, allow_fence: bool = False) -> tuple[bool, Any]:
    """Parse JSON content; Markdown fences are tolerated only when allow_fence.

    response_format json_object/json_schema demands raw JSON (allow_fence=False);
    the softer json_hint path (a prompt asking for JSON, no response_format) may
    wrap it in a single fenced block. NaN/Infinity are rejected in both paths.
    """
    text = content.strip()
    if allow_fence:
        match = _FENCED_JSON_RE.match(text)
        if match:
            text = match.group(1).strip()
    try:
        return True, _strict_json_loads(text)
    except (ValueError, TypeError):
        return False, None


def validate_json_output(content: str, payload: Any) -> tuple[bool, str, str]:
    """Validate content against response_format (and prompt JSON hint rules).

    Returns (ok, reason, detail) where reason is "invalid_json" or
    "schema_mismatch" on failure.
    """
    rf = payload.get("response_format") if isinstance(payload, dict) else None
    kind = str(rf.get("type", "")).lower() if isinstance(rf, dict) else ""
    # Strict raw JSON when response_format asks for it; Markdown fences are only
    # tolerated on the json_hint path (prompt asks for JSON, no response_format).
    ok, value = _parse_json_content(content, allow_fence=kind not in {"json_object", "json_schema"})
    if not ok:
        return False, "invalid_json", "content is not valid JSON"
    if kind == "json_object" and not isinstance(value, dict):
        return False, "invalid_json", "expected a JSON object"
    schema: Any = None
    if kind == "json_schema" and isinstance(rf, dict):
        wrapper = rf.get("json_schema")
        if isinstance(wrapper, dict):
            schema = wrapper.get("schema")
        if schema is None:
            schema = rf.get("schema")
    if schema is not None:
        err = validate_schema(value, schema)
        if err:
            return False, "schema_mismatch", err
    return True, "ok", ""


def declared_tools(payload: Any) -> dict[str, dict[str, Any]] | None:
    """Declared tools by function name, or None when the request declares none."""
    if not isinstance(payload, dict):
        return None
    tools = payload.get("tools")
    if not isinstance(tools, list) or not tools:
        return None
    names: dict[str, dict[str, Any]] = {}
    for tool in tools:
        if not isinstance(tool, dict):
            continue
        fn = tool.get("function")
        if not isinstance(fn, dict):
            continue
        name = fn.get("name")
        if isinstance(name, str) and name.strip():
            names[name] = fn
    return names


def tool_choice_requirement(payload: Any) -> tuple[str | None, str | None]:
    """Return ("required", None) or ("named", name) when the request forces a tool call.

    `tool_choice: "required"` forces some tool call; the OpenAI named form
    `{"type": "function", "function": {"name": "..."}}` forces that exact tool.
    `"auto"`, `"none"`, missing or malformed values impose nothing.
    """
    if not isinstance(payload, dict):
        return None, None
    choice = payload.get("tool_choice")
    if choice == "required":
        return "required", None
    if isinstance(choice, dict):
        fn = choice.get("function")
        name = fn.get("name") if isinstance(fn, dict) else choice.get("name")
        if isinstance(name, str) and name.strip():
            return "named", name
    return None, None


def validate_tool_calls(message: dict[str, Any], payload: Any) -> str | None:
    """Check tool-call structure, JSON arguments, declared names, required args, tool_choice."""
    calls: Any = message.get("tool_calls")
    if calls is None and isinstance(message.get("function_call"), dict):
        calls = [{"function": message["function_call"]}]
    if not isinstance(calls, list) or not calls:
        return "tool_calls must be a non-empty list"
    declared = declared_tools(payload)
    for index, call in enumerate(calls):
        if not isinstance(call, dict):
            return f"tool_calls[{index}] is not an object"
        fn = call.get("function")
        if not isinstance(fn, dict):
            return f"tool_calls[{index}].function is missing"
        name = fn.get("name")
        if not isinstance(name, str) or not name.strip():
            return f"tool_calls[{index}].function.name is empty"
        args = fn.get("arguments")
        if isinstance(args, dict):
            parsed: Any = args
        elif isinstance(args, str):
            raw = args.strip()
            if raw == "":
                parsed = {}
            else:
                try:
                    parsed = _strict_json_loads(raw)
                except (ValueError, TypeError) as exc:
                    return f"tool_calls[{index}] arguments are not valid JSON: {exc}"
        else:
            return f"tool_calls[{index}].function.arguments is missing"
        if not isinstance(parsed, dict):
            return f"tool_calls[{index}] arguments must be a JSON object"
        if declared is not None:
            if name not in declared:
                return f"tool_calls[{index}] calls undeclared tool {name!r}"
            params = declared[name].get("parameters")
            required = params.get("required") if isinstance(params, dict) else None
            if isinstance(required, list):
                for key in required:
                    if isinstance(key, str) and key not in parsed:
                        return f"tool_calls[{index}] misses required argument {key!r}"
    mode, required_name = tool_choice_requirement(payload)
    if mode == "named" and required_name is not None:
        called = [call["function"].get("name") for call in calls
                  if isinstance(call, dict) and isinstance(call.get("function"), dict)]
        if required_name not in called:
            return f"tool_choice requires tool {required_name!r}"
    return None


def evaluate_response(payload: Any, data: Any, *, min_avg_logprob: float = -0.75,
                      logprob_min_tokens: int = 3, json_hint: bool = True,
                      refusal_patterns: tuple[re.Pattern[str], ...] = REFUSAL_PATTERNS,
                      uncertainty_patterns: tuple[re.Pattern[str], ...] = UNCERTAINTY_PATTERNS
                      ) -> Verdict:
    """Deterministic accept / escalate verdict for one level-1 response.

    Every choice of `data["choices"]` is validated (n > 1 included): the first
    invalid choice decides the escalation reason. `tool_choice: "required"` or a
    named function choice turns a missing tool call into `missing_tool_call`.
    """
    if not isinstance(data, dict):
        return Verdict(False, "invalid_response", detail="response is not a JSON object")
    choices = data.get("choices")
    if not isinstance(choices, list) or not choices:
        return Verdict(False, "invalid_response", detail="missing choices[0]")
    if not all(isinstance(choice, dict) for choice in choices):
        return Verdict(False, "invalid_response", detail="choice is not a JSON object")
    required_mode, _required_name = tool_choice_requirement(payload)
    report_avg: float | None = None
    for index, choice in enumerate(choices):
        prefix = f"choices[{index}]: " if len(choices) > 1 else ""
        message = choice.get("message")
        if not isinstance(message, dict):
            return Verdict(False, "invalid_response",
                           detail=f"{prefix}missing choices[{index}].message")
        if choice.get("finish_reason") == "length":
            return Verdict(False, "truncated", detail=f"{prefix}finish_reason=length")
        content = message_text(message).strip()
        has_tool_call = (("tool_calls" in message and message.get("tool_calls") is not None)
                         or isinstance(message.get("function_call"), dict))
        if required_mode is not None and not has_tool_call:
            return Verdict(False, "missing_tool_call",
                           detail=f"{prefix}tool_choice requires a tool call")
        if has_tool_call:
            err = validate_tool_calls(message, payload)
            if err:
                return Verdict(False, "malformed_tool_call", detail=f"{prefix}{err}")
        else:
            if not content:
                return Verdict(False, "empty", detail=f"{prefix}empty assistant content")
            for pattern in refusal_patterns:
                match = pattern.search(content)
                if match:
                    return Verdict(False, "refusal", detail=f"{prefix}{match.group(0)[:80]}")
            for pattern in uncertainty_patterns:
                match = pattern.search(content)
                if match:
                    return Verdict(False, "uncertainty", detail=f"{prefix}{match.group(0)[:80]}")
            if expects_json(payload, json_hint=json_hint):
                ok, reason, detail = validate_json_output(content, payload)
                if not ok:
                    return Verdict(False, reason, detail=f"{prefix}{detail}")
        avg, count = average_logprob(data, index)
        if index == 0:
            report_avg = avg
        if (avg is not None and count >= max(1, logprob_min_tokens)
                and avg < min_avg_logprob):
            return Verdict(False, "low_logprob", avg_logprob=avg,
                           detail=f"{prefix}avg_logprob {avg:.3f} < {min_avg_logprob}")
    return Verdict(True, "ok", avg_logprob=report_avg)


# --------------------------------------------------------------------------- #
# routing manager
# --------------------------------------------------------------------------- #
class CascadeManager:
    """Routing decisions, counters and upstream execution for the virtual alias."""

    def __init__(self, cfg: Any, *, mono: Any = time.monotonic) -> None:
        self.cfg = cfg
        self._mono = mono
        self.enabled = bool(getattr(cfg, "cascade_enabled", False))
        self.alias = str(getattr(cfg, "cascade_alias", DEFAULT_ALIAS) or DEFAULT_ALIAS).strip() \
            or DEFAULT_ALIAS
        self.fast_model = str(getattr(cfg, "cascade_fast_model", DEFAULT_FAST_MODEL) or "").strip()
        self.heavy_model = str(getattr(cfg, "cascade_heavy_model", DEFAULT_HEAVY_MODEL) or "").strip()
        if self.enabled and not (self.fast_model and self.heavy_model):
            LOG.warning("[cascade] enabled = true requires fast_model and heavy_model: disabled")
            self.enabled = False
        elif self.enabled and self.fast_model == self.heavy_model:
            LOG.warning("[cascade] fast_model == heavy_model: disabled")
            self.enabled = False
        elif self.enabled and self.alias in {self.fast_model, self.heavy_model}:
            LOG.warning("[cascade] alias collides with a real model id: disabled")
            self.enabled = False
        self.max_prompt_tokens = max(1, int(getattr(cfg, "cascade_max_prompt_tokens", 8000)))
        self.complex_max_tokens = max(1, int(getattr(cfg, "cascade_complex_max_tokens", 2048)))
        self.complex_code_lines = max(1, int(getattr(cfg, "cascade_complex_code_lines", 12)))
        self.fast_timeout_s = max(0.1, float(getattr(cfg, "cascade_fast_timeout_s", 30.0)))
        self.heavy_timeout_s = max(1.0, float(getattr(cfg, "cascade_heavy_timeout_s", 600.0)))
        self.min_avg_logprob = float(getattr(cfg, "cascade_min_avg_logprob", -0.75))
        self.logprob_min_tokens = max(1, int(getattr(cfg, "cascade_logprob_min_tokens", 3)))
        self.json_hint = bool(getattr(cfg, "cascade_json_hint", True))
        self.request_logprobs = bool(getattr(cfg, "cascade_request_logprobs", True))
        self.require_hot = bool(getattr(cfg, "cascade_require_hot", True))
        self.hot_probe_timeout_s = max(0.1, float(getattr(cfg, "cascade_hot_probe_timeout_s", 1.5)))
        self.hot_check_ttl_s = max(0.0, float(getattr(cfg, "cascade_hot_check_ttl_s", 5.0)))
        self._hot_cache: tuple[bool, float] | None = None
        self.stats: dict[str, Any] = {
            "alias_requests": 0,
            "cascade_attempts": 0,
            "fast_ok": 0,
            "escalated": 0,
            "direct_heavy": 0,
            "fail_open": 0,
            "escalated_by_reason": {},
            "direct_by_reason": {
                "stream": 0, "not_hot": 0, "long_prompt": 0, "complex": 0, "fail_open": 0,
            },
            "fast_calls": 0,
            "fast_unavailable": 0,
            "fast_ms_total": 0.0,
            "fast_ms_max": 0.0,
            "last": None,
        }

    # -- decisions ---------------------------------------------------------- #
    def is_alias(self, model: Any) -> bool:
        """True only when the feature is enabled and `model` is the virtual alias."""
        return bool(self.enabled and isinstance(model, str) and model == self.alias)

    def needs_hot(self, payload: Any, *, stream: bool) -> bool:
        """Whether the decision still depends on the fast pack being loaded."""
        if stream:
            return False
        if estimate_prompt_tokens(payload) > self.max_prompt_tokens:
            return False
        if is_complex_request(payload, max_tokens=self.complex_max_tokens,
                              code_lines=self.complex_code_lines):
            return False
        return self.require_hot

    def plan(self, payload: Any, *, stream: bool, fast_hot: bool) -> CascadePlan:
        """Pure routing decision; counters are updated exactly once here."""
        self.stats["alias_requests"] += 1
        reason: str | None = None
        if stream:
            reason = "stream"
        elif estimate_prompt_tokens(payload) > self.max_prompt_tokens:
            reason = "long_prompt"
        elif is_complex_request(payload, max_tokens=self.complex_max_tokens,
                                code_lines=self.complex_code_lines):
            reason = "complex"
        elif self.require_hot and not fast_hot:
            reason = "not_hot"
        if reason is not None:
            self.stats["direct_heavy"] += 1
            by_reason = self.stats["direct_by_reason"]
            by_reason[reason] = by_reason.get(reason, 0) + 1
            return CascadePlan(self.alias, "direct_heavy", reason,
                               self.fast_model, self.heavy_model)
        self.stats["cascade_attempts"] += 1
        return CascadePlan(self.alias, "cascade", "hot", self.fast_model, self.heavy_model)

    def record_fail_open(self) -> None:
        """Count a router failure that fell back to the plain heavy path."""
        self.stats["fail_open"] += 1
        self.stats["direct_heavy"] += 1
        by_reason = self.stats["direct_by_reason"]
        by_reason["fail_open"] = by_reason.get("fail_open", 0) + 1

    async def fast_is_hot(self, gw: Any) -> bool:
        """Whether the fast pack is loaded: scheduler knowledge first, then /running probe.

        The scheduler's `loaded_model` property is authoritative as soon as the
        gateway has admitted or served one request. When it is still unknown
        (fresh process), llama-swap's /running is probed and cached for
        hot_check_ttl_s. Any probe failure returns False (conservative: no
        speculative swap toward the fast model).
        """
        try:
            loaded = gw.sched.loaded_model
        except Exception:  # noqa: BLE001 - fail-open
            loaded = None
        if loaded is not None:
            return loaded == self.fast_model
        now = self._mono()
        if self._hot_cache is not None and now - self._hot_cache[1] < self.hot_check_ttl_s:
            return self._hot_cache[0]
        try:
            url = gw.cfg.backend_url.rstrip("/") + "/running"
            r = await gw._client.get(url, timeout=self.hot_probe_timeout_s)
            if r.status_code != 200:
                return False
            data = r.json()
            running = data.get("running") if isinstance(data, dict) else None
            if not isinstance(running, list):
                return False
            hot = any(
                isinstance(entry, dict)
                and entry.get("model") == self.fast_model
                and str(entry.get("state", "ready")).lower() == "ready"
                for entry in running
            )
            self._hot_cache = (hot, now)
            return hot
        except Exception as exc:  # noqa: BLE001 - fail-open
            LOG.debug("cascade hot probe ignored: %s", exc)
            return False

    def add_virtual_model(self, payload: Any) -> Any:
        """Expose the alias in a /v1/models payload when the feature is enabled."""
        if not self.enabled or not isinstance(payload, dict):
            return payload
        data = payload.get("data")
        if not isinstance(data, list):
            return payload
        if any(isinstance(m, dict) and m.get("id") == self.alias for m in data):
            return payload
        entry = {
            "id": self.alias,
            "object": "model",
            "created": 0,
            "owned_by": "bc250-gateway",
            "virtual": True,
            "name": f"{self.alias} (cascade {self.fast_model} -> {self.heavy_model})",
        }
        out = dict(payload)
        out["data"] = [*data, entry]
        return out

    # -- upstream execution ------------------------------------------------- #
    def fast_payload(self, payload: dict[str, Any], model: str) -> dict[str, Any]:
        """Request body for level 1: fast model, forced logprobs, per-model defaults.

        `request_logprobs` forces `logprobs: true` even when the client sent
        `false` or `null`: the low_logprob gate must not be silently disabled
        by the client. `[reasoning_defaults]` indexed on the fast model are
        applied here (the proxy only saw the alias before routing).
        The payload is deep-copied: applying nested defaults must never mutate
        a shared `chat_template_kwargs` / messages / tools structure that the
        heavy replay or the caller still holds.
        """
        out = copy.deepcopy(payload)
        out["model"] = model
        out.pop("stream", None)
        if self.request_logprobs:
            out["logprobs"] = True
        apply_reasoning_defaults(self.cfg, "v1/chat/completions", out)
        return out

    def heavy_payload(self, payload: dict[str, Any]) -> dict[str, Any]:
        """Original request replayed against the heavy model, with heavy defaults.

        Injected level-1 fields (`logprobs`) are never added; `[reasoning_defaults]`
        indexed on the heavy model are applied on this copy, which is a deep
        copy: no mutable field (messages, tools, chat_template_kwargs) is shared
        with the client payload or with the level-1 copy.
        """
        out = copy.deepcopy(payload)
        out["model"] = self.heavy_model
        out.pop("stream", None)
        apply_reasoning_defaults(self.cfg, "v1/chat/completions", out)
        return out

    def evaluate(self, payload: Any, data: Any) -> Verdict:
        return evaluate_response(
            payload, data,
            min_avg_logprob=self.min_avg_logprob,
            logprob_min_tokens=self.logprob_min_tokens,
            json_hint=self.json_hint,
        )

    def _note_fast_timing(self, ms: float) -> None:
        self.stats["fast_calls"] += 1
        self.stats["fast_ms_total"] = round(self.stats["fast_ms_total"] + ms, 3)
        self.stats["fast_ms_max"] = round(max(self.stats["fast_ms_max"], ms), 3)

    def _note_escalation(self, reason: str, fast_ms: float | None = None) -> None:
        self.stats["escalated"] += 1
        by_reason = self.stats["escalated_by_reason"]
        by_reason[reason] = by_reason.get(reason, 0) + 1
        if reason.startswith("fast_"):
            self.stats["fast_unavailable"] += 1
        self.stats["last"] = {
            "outcome": "escalated",
            "reason": reason,
            "fast_ms": round(fast_ms, 2) if fast_ms is not None else None,
        }

    def _heavy_body(self, payload: dict[str, Any]) -> bytes:
        return json.dumps(self.heavy_payload(payload), ensure_ascii=False,
                          separators=(",", ":")).encode()

    async def _escalate(self, gw: Any, plan: CascadePlan, method: str, url: str,
                        headers: dict[str, str], payload: dict[str, Any], reason: str,
                        started: float, fast_ms: float | None = None,
                        detail: str = "") -> CascadeOutcome:
        self._note_escalation(reason, fast_ms)
        body = self._heavy_body(payload)
        r = await gw._client.request(
            method, url, headers=headers, content=body,
            timeout=httpx.Timeout(self.heavy_timeout_s, connect=10.0),
        )
        elapsed_ms = (time.monotonic() - started) * 1000
        self.stats["last"].update({
            "served_model": self.heavy_model,
            "elapsed_ms": round(elapsed_ms, 2),
            "detail": detail[:120],
        })
        LOG.info("cascade escalated to %s (%s%s)", self.heavy_model, reason,
                 f": {detail[:80]}" if detail else "")
        return CascadeOutcome(
            response=r,
            served_model=self.heavy_model,
            escalated=True,
            reason=reason,
            header=f"escalated:{reason}",
            elapsed_ms=round(elapsed_ms, 2),
            fast_ms=round(fast_ms, 2) if fast_ms is not None else None,
        )

    async def execute(self, gw: Any, plan: CascadePlan, method: str, url: str,
                      headers: dict[str, str], payload: dict[str, Any]) -> CascadeOutcome:
        """Try level 1, evaluate, escalate if needed.

        Only the heavy request's transport error escapes (the proxy owns the
        backend-error / 502 path, unchanged). Every level-1 failure escalates.
        """
        started = time.monotonic()
        fast_body = json.dumps(self.fast_payload(payload, plan.fast_model),
                               ensure_ascii=False, separators=(",", ":")).encode()
        try:
            r = await gw._client.request(
                method, url, headers=headers, content=fast_body,
                timeout=httpx.Timeout(self.fast_timeout_s, connect=10.0),
            )
        except httpx.TimeoutException as exc:
            self._note_fast_timing((time.monotonic() - started) * 1000)
            return await self._escalate(gw, plan, method, url, headers, payload,
                                        "fast_timeout", started, detail=str(exc))
        except httpx.RequestError as exc:
            self._note_fast_timing((time.monotonic() - started) * 1000)
            return await self._escalate(gw, plan, method, url, headers, payload,
                                        "fast_transport_error", started, detail=str(exc))
        fast_ms = (time.monotonic() - started) * 1000
        self._note_fast_timing(fast_ms)
        if not (200 <= r.status_code < 300):
            return await self._escalate(gw, plan, method, url, headers, payload,
                                        f"fast_http_{r.status_code}", started,
                                        fast_ms=fast_ms, detail=f"status {r.status_code}")
        try:
            data = r.json()
        except Exception as exc:  # noqa: BLE001 - invalid JSON body from fast model
            return await self._escalate(gw, plan, method, url, headers, payload,
                                        "invalid_response", started, fast_ms=fast_ms,
                                        detail=f"unparseable response body: {exc}")
        try:
            verdict = self.evaluate(payload, data)
        except Exception as exc:  # noqa: BLE001 - fail-open: plain heavy replay
            self.stats["fail_open"] += 1
            return await self._escalate(gw, plan, method, url, headers, payload,
                                        "fail_open", started, fast_ms=fast_ms,
                                        detail=f"evaluation error: {exc}")
        if not verdict.ok:
            return await self._escalate(gw, plan, method, url, headers, payload,
                                        verdict.reason, started, fast_ms=fast_ms,
                                        detail=verdict.detail)
        elapsed_ms = (time.monotonic() - started) * 1000
        self.stats["fast_ok"] += 1
        self.stats["last"] = {
            "outcome": "fast_ok",
            "reason": "ok",
            "served_model": self.fast_model,
            "fast_ms": round(fast_ms, 2),
            "elapsed_ms": round(elapsed_ms, 2),
            "avg_logprob": round(verdict.avg_logprob, 4)
            if verdict.avg_logprob is not None else None,
        }
        return CascadeOutcome(
            response=r,
            served_model=self.fast_model,
            escalated=False,
            reason="ok",
            header="fast",
            elapsed_ms=round(elapsed_ms, 2),
            fast_ms=round(fast_ms, 2),
            avg_logprob=verdict.avg_logprob,
        )

    # -- observability ------------------------------------------------------ #
    def snapshot(self) -> dict[str, Any]:
        """JSON-safe view for /admin/status."""
        st = self.stats
        fast_calls = int(st["fast_calls"])
        return {
            "enabled": self.enabled,
            "alias": self.alias,
            "fast_model": self.fast_model,
            "heavy_model": self.heavy_model,
            "max_prompt_tokens": self.max_prompt_tokens,
            "complex_max_tokens": self.complex_max_tokens,
            "complex_code_lines": self.complex_code_lines,
            "fast_timeout_s": self.fast_timeout_s,
            "heavy_timeout_s": self.heavy_timeout_s,
            "min_avg_logprob": self.min_avg_logprob,
            "logprob_min_tokens": self.logprob_min_tokens,
            "json_hint": self.json_hint,
            "request_logprobs": self.request_logprobs,
            "require_hot": self.require_hot,
            "hot_probe_timeout_s": self.hot_probe_timeout_s,
            "hot_check_ttl_s": self.hot_check_ttl_s,
            "stats": {
                "alias_requests": st["alias_requests"],
                "cascade_attempts": st["cascade_attempts"],
                "fast_ok": st["fast_ok"],
                "escalated": st["escalated"],
                "direct_heavy": st["direct_heavy"],
                "fail_open": st["fail_open"],
                "fast_calls": fast_calls,
                "fast_unavailable": st["fast_unavailable"],
                "fast_ms_total": round(st["fast_ms_total"], 3),
                "fast_ms_max": round(st["fast_ms_max"], 3),
                "fast_ms_avg": round(st["fast_ms_total"] / fast_calls, 3) if fast_calls else 0.0,
                "escalated_by_reason": dict(sorted(st["escalated_by_reason"].items())),
                "direct_by_reason": dict(st["direct_by_reason"]),
            },
            "last": dict(st["last"]) if isinstance(st["last"], dict) else None,
        }
