"""Pluggable model adapters.

Subscription CLIs (codex, claude, agy, gemini, llm) run as local subprocesses, so a
study spends the plans you already pay for. HTTP providers call Messages or
Chat Completions endpoints. mock is a deterministic
offline simulator.
"""

from __future__ import annotations

import hashlib
import json
import math
import os
import re
import shutil
import signal
import subprocess
import tempfile
import time
import urllib.error
import urllib.parse
import urllib.request
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable

from voxsilici.models import (
    BUCKETS,
    FEED_RESPONSE_JSON_SCHEMA,
    RESPONSE_JSON_SCHEMA,
    STUDY_KIND_FEED,
    distribution_mean_score,
    normalize_distribution,
    validate_and_normalize_feed_response,
    validate_and_normalize_response,
)

EXTRA_BIN_DIRS = (
    Path.home() / ".local" / "bin",
    Path("/opt/homebrew/bin"),
    Path("/usr/local/bin"),
)


# HTTP providers. One entry per provider; the key comes from
# the env var, else (macOS) the login Keychain generic-password item named in `keychain`.
# The key is never written to run artifacts or logs.
HTTP_PROVIDERS: dict[str, dict[str, str | None]] = {
    "openrouter": {
        "family": "chat", "base_url": "https://openrouter.ai/api/v1",
        "default_model": None, "key_env": "OPENROUTER_API_KEY",
    },
    "deftrouter": {
        "family": "chat", "base_url": "https://api.deftrouter.com/v1",
        "default_model": "gpt-6.3-astra", "key_env": "DEFTROUTER_API_KEY",
    },
    "ollama": {
        "family": "chat", "base_url": "http://127.0.0.1:11434/v1",
        "default_model": None, "key_env": None,
    },
    "vllm": {
        "family": "chat", "base_url": "http://127.0.0.1:8000/v1",
        "default_model": None, "key_env": None,
    },
    "openai-compat": {
        "family": "chat", "base_url": None, "base_url_env": "VOX_OPENAI_BASE_URL",
        "default_model": None, "key_env": "VOX_OPENAI_API_KEY",
    },
    "minimax": {
        "base_url": "https://api.minimax.io/anthropic",
        "base_url_env": "MINIMAX_BASE_URL",
        "default_model": "MiniMax-M4",
        "key_env": "MINIMAX_API_KEY",
        "keychain": "minimax-api-key",
        "notes": "MiniMax M4 via Anthropic-compatible API (coding-plan or API key)",
    },
    "anthropic": {
        "base_url": "https://api.anthropic.com",
        "base_url_env": "ANTHROPIC_BASE_URL",
        "default_model": "claude-sonnet-5-5",
        "key_env": "ANTHROPIC_API_KEY",
        "keychain": "anthropic-api-key",
        "notes": "Claude via the Anthropic API (pay per token; use `claude` for a subscription)",
    },
}
HTTP_MAX_TOKENS = 8192
# Overloaded or rate-limited: wait and send the same request again.
HTTP_RETRY_STATUS = {429, 500, 502, 503, 529}
HTTP_BACKOFF_S: tuple[float, ...] = (3.0, 10.0, 30.0)


@dataclass(frozen=True)
class AdapterResult:
    ok: bool
    normalized: dict[str, Any] | None
    raw_text: str
    latency_ms: int
    error: str | None = None
    stderr: str = ""
    resolved_model: str | None = None
    cli_version: str | None = None
    web_search_requests: int | None = None


_VERSION_CACHE: dict[str, str] = {}


def get_cli_version(provider: str) -> str:
    if provider == "mock":
        return "deterministic-v2"
    if provider in HTTP_PROVIDERS:
        return f"api {_http_base_url(provider)}"
    if provider in _VERSION_CACHE:
        return _VERSION_CACHE[provider]
    path = find_binary(provider)
    if not path:
        return "unknown"
    try:
        proc = subprocess.run([path, "--version"], capture_output=True, text=True, timeout=5)
        out = (proc.stdout or proc.stderr).strip()
        ver = out.splitlines()[0] if out else "installed"
    except Exception:
        ver = "installed"
    _VERSION_CACHE[provider] = ver
    return ver


def _read_codex_default_model() -> str | None:
    cfg = Path.home() / ".codex" / "config.toml"
    try:
        if cfg.exists():
            import tomllib

            data = tomllib.loads(cfg.read_text(encoding="utf-8"))
            model = data.get("model")
            effort = data.get("model_reasoning_effort")
            if model:
                return f"{model} (effort={effort})" if effort else str(model)
    except Exception:
        pass
    return None


def _extract_provenance(
    spec: ModelSpec,
    parsed: dict[str, Any],
    stderr: str,
) -> tuple[str, int | None]:
    """Extract (resolved_model, web_search_requests) from CLI JSON envelope or stderr."""
    web_reqs: int | None = None
    if isinstance(parsed, dict):
        # Claude Code JSON envelope includes modelUsage + server_tool_use
        mu = parsed.get("modelUsage")
        if isinstance(mu, dict) and mu:
            first_key = next(iter(mu.keys()))
            entry = mu.get(first_key) or {}
            canonical = entry.get("canonicalModel") or first_key
            if "webSearchRequests" in entry:
                web_reqs = int(entry["webSearchRequests"])
            return str(canonical), web_reqs
        if isinstance(parsed.get("usage"), dict):
            stu = parsed["usage"].get("server_tool_use")
            if isinstance(stu, dict) and "web_search_requests" in stu:
                web_reqs = int(stu["web_search_requests"])
        if parsed.get("model"):
            return str(parsed["model"]), web_reqs

    # Codex CLI prints `model: <name>` on stderr header
    if spec.provider == "codex":
        m = re.search(r"(?m)^model:\s*([^\s]+)", stderr or "")
        if m:
            return m.group(1).strip(), web_reqs
        if spec.model:
            return spec.model, web_reqs
        default_m = _read_codex_default_model()
        if default_m:
            return default_m, web_reqs

    if spec.model:
        return spec.model, web_reqs
    return f"{spec.provider} (default)", web_reqs


@dataclass(frozen=True)
class ModelSpec:
    raw: str
    provider: str
    model: str | None
    label: str



def _run_group(
    cmd: list[str],
    *,
    input: str | None = None,
    timeout: float,
) -> subprocess.CompletedProcess[str]:
    """Run a model CLI in its own process group and kill the whole group at the timeout.

    `subprocess.run` kills only the direct child at the timeout. A child of the CLI keeps
    the output pipes open, so the call then waits for the pipes and never returns.
    """
    proc = subprocess.Popen(
        cmd,
        stdin=subprocess.PIPE if input is not None else None,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        start_new_session=os.name != "nt",
    )
    try:
        stdout, stderr = proc.communicate(input, timeout=timeout)
    except subprocess.TimeoutExpired:
        if os.name == "nt":
            proc.kill()
        else:
            try:
                os.killpg(proc.pid, signal.SIGKILL)
            except ProcessLookupError:
                pass
        proc.communicate()
        raise
    return subprocess.CompletedProcess(cmd, proc.returncode, stdout, stderr)

def find_binary(name: str) -> str | None:
    """Locate a CLI binary on PATH or common user install locations (~/.local/bin, Homebrew)."""
    found = shutil.which(name)
    if found:
        return found
    for d in EXTRA_BIN_DIRS:
        cand = d / name
        if cand.exists() and os.access(cand, os.X_OK):
            return str(cand)
    return None


def parse_model_spec(spec: str) -> ModelSpec:
    """Parse specs like 'codex', 'claude:sonnet', 'agy:gemini-4-neon-medium', 'mock:gemini'."""
    spec = spec.strip()
    if ":" in spec:
        provider, model = spec.split(":", 1)
        provider = provider.strip().lower()
        model = model.strip() or None
    else:
        provider = spec.lower()
        model = None
    label = f"{provider}:{model}" if model else provider
    return ModelSpec(raw=spec, provider=provider, model=model, label=label)


def extract_json_object(text: str) -> dict[str, Any]:
    """Extract the outermost JSON object from CLI stdout, handling code fences or envelopes."""
    stripped = text.strip()
    if not stripped:
        raise ValueError("Empty model output")

    try:
        parsed = json.loads(stripped)
        if isinstance(parsed, dict):
            return parsed
    except json.JSONDecodeError:
        pass

    fence = re.search(r"```(?:json)?\s*(\{.*?\})\s*```", stripped, flags=re.DOTALL)
    if fence:
        return json.loads(fence.group(1))

    start = stripped.find("{")
    end = stripped.rfind("}")
    if start != -1 and end > start:
        return json.loads(stripped[start : end + 1])

    raise ValueError(f"Could not locate JSON object in output: {stripped[:200]!r}")


def _unwrap_cli_envelope(parsed: dict[str, Any], marker_key: str = "distribution") -> dict[str, Any]:
    """Unwrap JSON envelopes returned by claude/agy/gemini `--output-format json`.

    `marker_key` is a required field of the response schema that identifies the payload.
    """
    if marker_key in parsed:
        return parsed
    for key in ("structured_output", "result", "response", "text", "output", "content"):
        val = parsed.get(key)
        if isinstance(val, dict) and marker_key in val:
            return val
        if isinstance(val, str) and val.strip():
            try:
                inner = extract_json_object(val)
                if isinstance(inner, dict):
                    return inner
            except Exception:
                continue
    return parsed


def doctor_report() -> list[dict[str, Any]]:
    """Inspect which local model CLIs are installed and ready."""
    checks = [
        ("codex", "codex", "OpenAI / Codex CLI (codex exec, closed-book -c web_search=disabled)"),
        ("claude", "claude", "Anthropic / Claude Code CLI (claude -p --tools '' --json-schema)"),
        ("agy", "agy", "Antigravity CLI (Gemini 4 / Claude / GPT-OSS via agy --print --json-schema)"),
        ("gemini", "gemini", "Google standalone Gemini CLI (gemini -p --output-format json)"),
        ("llm", "llm", "Simon Willison llm CLI (API & open-weight plugins)"),
        ("mock", None, "Built-in deterministic local simulator (no tokens/network)"),
    ]
    rows: list[dict[str, Any]] = []
    for provider, binary, desc in checks:
        if binary is None:
            rows.append(
                {
                    "provider": provider,
                    "available": True,
                    "path": "built-in",
                    "version": "deterministic-v2",
                    "notes": desc,
                }
            )
            continue
        path = find_binary(binary)
        version = ""
        if path:
            try:
                proc = subprocess.run(
                    [path, "--version"],
                    capture_output=True,
                    text=True,
                    timeout=5,
                )
                out = (proc.stdout or proc.stderr).strip()
                version = out.splitlines()[0] if out else "installed"
            except Exception:
                version = "installed"
        rows.append(
            {
                "provider": provider,
                "available": bool(path),
                "path": path or "not found",
                "version": version,
                "notes": desc,
            }
        )
    for provider, cfg in HTTP_PROVIDERS.items():
        if cfg.get("family") == "chat":
            base = _chat_base(provider)
            key_env = cfg.get("key_env")
            rows.append({
                "provider": provider,
                "available": bool(base and (not key_env or _http_api_key(provider))),
                "path": base or "set VOX_OPENAI_BASE_URL",
                "version": "Chat Completions",
                "notes": ("key: $" + key_env if key_env else "local, no key")
                         + ("; specify :model" if not cfg["default_model"] else ""),
            })
            continue
        has_key = _http_api_key(provider) is not None
        rows.append(
            {
                "provider": provider,
                "available": has_key,
                "path": _http_base_url(provider),
                "version": f"api (default {cfg['default_model']})",
                "notes": f"{cfg['notes']}; key: ${cfg['key_env']}"
                + (f" or Keychain '{cfg['keychain']}'" if cfg.get("keychain") else "")
                + ("" if has_key else " (not found)"),
            }
        )
    return rows


def _run_codex(
    prompt: str,
    model: str | None,
    timeout_s: int,
    allow_web: bool,
    schema: dict[str, Any] = RESPONSE_JSON_SCHEMA,
) -> tuple[str, str]:
    binary = find_binary("codex")
    if not binary:
        raise FileNotFoundError("codex CLI not found on PATH or ~/.local/bin")
    with tempfile.TemporaryDirectory(prefix="vox_codex_") as tmpdir:
        schema_path = Path(tmpdir) / "schema.json"
        out_path = Path(tmpdir) / "last_message.json"
        schema_path.write_text(json.dumps(schema), encoding="utf-8")
        cmd = [
            binary,
            "exec",
            "--ephemeral",
            "--skip-git-repo-check",
            "-s",
            "read-only",
            "--color",
            "never",
            "--output-schema",
            str(schema_path),
            "-o",
            str(out_path),
        ]
        # Closed-book turns the web tool off; --allow-web asks for live search, not the cached index.
        cmd.extend(["-c", 'web_search="live"' if allow_web else 'web_search="disabled"'])
        # A rating needs no command. With the user's default `on-request`, a model that tries one
        # makes `codex exec` reject the approval and exit 1, so the call fails at random.
        cmd.extend(["-c", 'approval_policy="never"'])
        if model:
            cmd.extend(["-m", model])
        cmd.append("-")
        proc = _run_group(
            cmd,
            input=prompt,
            timeout=timeout_s,
        )
        if proc.returncode != 0:
            raise RuntimeError(f"codex exited {proc.returncode}: {proc.stderr.strip()[:400]}")
        raw = out_path.read_text(encoding="utf-8") if out_path.exists() else proc.stdout
        return raw, proc.stderr


# The only Claude Code tools a web-enabled run gets.
WEB_TOOLS_CLAUDE = "WebSearch,WebFetch"


def _run_claude(
    prompt: str,
    model: str | None,
    timeout_s: int,
    allow_web: bool,
    schema: dict[str, Any] = RESPONSE_JSON_SCHEMA,
) -> tuple[str, str]:
    binary = find_binary("claude")
    if not binary:
        raise FileNotFoundError("claude CLI not found on PATH or ~/.local/bin")
    cmd = [
        binary,
        "-p",
        "--output-format",
        "json",
        "--json-schema",
        json.dumps(schema),
        "--no-session-persistence",
        "--disable-slash-commands",
    ]
    if allow_web:
        # Web search and page fetch only, pre-approved (print mode refuses a tool that needs a prompt);
        # no Bash, no file tools, no MCP servers.
        cmd.extend(["--tools", WEB_TOOLS_CLAUDE, "--allowedTools", WEB_TOOLS_CLAUDE, "--strict-mcp-config"])
    else:
        # Disable all built-in tools (WebSearch, WebFetch, Bash, etc.) & MCP servers for pure closed-book runs
        cmd.extend(["--tools", "", "--strict-mcp-config"])
    if model:
        cmd.extend(["--model", model])
    proc = _run_group(
        cmd,
        input=prompt,
        timeout=timeout_s,
    )
    if proc.returncode != 0:
        raise RuntimeError(f"claude exited {proc.returncode}: {(proc.stderr or proc.stdout).strip()[:400]}")
    return proc.stdout, proc.stderr


def _run_agy(
    prompt: str,
    model: str | None,
    timeout_s: int,
    allow_web: bool,
    schema: dict[str, Any] = RESPONSE_JSON_SCHEMA,
) -> tuple[str, str]:
    binary = find_binary("agy")
    if not binary:
        raise FileNotFoundError("agy CLI not found on PATH or ~/.local/bin")
    with tempfile.TemporaryDirectory(prefix="vox_agy_") as tmpdir:
        schema_path = Path(tmpdir) / "schema.json"
        schema_path.write_text(json.dumps(schema), encoding="utf-8")
        cmd = [
            binary,
            "--print",
            prompt,
            "--output-format",
            "json",
            "--json-schema",
            str(schema_path),
            "--disable-slash-commands",
            "--print-timeout",
            f"{timeout_s}s",
        ]
        if model:
            cmd.extend(["--model", model])
        proc = _run_group(
            cmd,
            timeout=timeout_s + 10,
        )
        if proc.returncode != 0:
            raise RuntimeError(f"agy exited {proc.returncode}: {(proc.stderr or proc.stdout).strip()[:400]}")
        return proc.stdout, proc.stderr


def _run_gemini(
    prompt: str,
    model: str | None,
    timeout_s: int,
    allow_web: bool,
) -> tuple[str, str]:
    binary = find_binary("gemini")
    if not binary:
        raise FileNotFoundError("gemini CLI not found on PATH or ~/.local/bin (tip: use agy:gemini-4-neon-medium)")
    cmd = [binary, "-p", "", "--output-format", "json"]
    if model:
        cmd.extend(["-m", model])
    proc = _run_group(
        cmd,
        input=prompt,
        timeout=timeout_s,
    )
    if proc.returncode != 0:
        raise RuntimeError(f"gemini exited {proc.returncode}: {proc.stderr.strip()[:400]}")
    return proc.stdout, proc.stderr


def _run_llm(prompt: str, model: str | None, timeout_s: int) -> tuple[str, str]:
    binary = find_binary("llm")
    if not binary:
        raise FileNotFoundError("llm CLI not found on PATH")
    cmd = [binary]
    if model:
        cmd.extend(["-m", model])
    proc = _run_group(
        cmd,
        input=prompt,
        timeout=timeout_s,
    )
    if proc.returncode != 0:
        raise RuntimeError(f"llm exited {proc.returncode}: {proc.stderr.strip()[:400]}")
    return proc.stdout, proc.stderr


def _http_base_url(provider: str) -> str:
    cfg = HTTP_PROVIDERS[provider]
    if cfg.get("family") == "chat":
        return _chat_base(provider)
    env = cfg.get("base_url_env")
    return (os.environ.get(env) if env else None) or str(cfg["base_url"])


def _http_api_key(provider: str) -> str | None:
    cfg = HTTP_PROVIDERS[provider]
    if not cfg.get("key_env"):
        return None
    key = os.environ.get(str(cfg["key_env"]))
    if key:
        return key.strip()
    service = cfg.get("keychain")
    security = shutil.which("security")
    if service and security:
        try:
            proc = subprocess.run(
                [security, "find-generic-password", "-s", str(service), "-w"],
                capture_output=True, text=True, timeout=10,
            )
            if proc.returncode == 0 and proc.stdout.strip():
                return proc.stdout.strip()
        except Exception:
            return None
    return None


def _chat_base(provider: str) -> str:
    cfg = HTTP_PROVIDERS[provider]
    url = os.environ.get(cfg.get("base_url_env") or "") or cfg["base_url"] or ""
    try:
        parsed = urllib.parse.urlsplit(url)
        local = parsed.hostname in {"localhost", "127.0.0.1", "::1"}
        if (not parsed.hostname or parsed.username is not None or parsed.query or parsed.fragment
                or not (parsed.scheme == "https" or (local and parsed.scheme == "http"))):
            return ""
        # Validate the port before opening a connection.
        _ = parsed.port
    except ValueError:
        return ""
    return url.rstrip("/")


class _NoRedirect(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, *args, **kwargs):
        return None


def _chat_open(req, timeout_s):
    return urllib.request.build_opener(_NoRedirect()).open(req, timeout=timeout_s)


def _run_chat(
    provider: str, prompt: str, model: str | None, timeout_s: int, schema: dict[str, Any],
) -> tuple[str, str]:
    """Request structured data without tools. Schema fallback requires an explicit rejection."""
    cfg = HTTP_PROVIDERS[provider]
    base = _chat_base(provider)
    model = model or cfg["default_model"]
    if not base or not model:
        raise ValueError(f"{provider}: configure a valid base URL and specify provider:model")
    key = _http_api_key(provider)
    if cfg.get("key_env") and not key:
        raise PermissionError(f"{provider}: set ${cfg['key_env']}")
    headers = {"Content-Type": "application/json"}
    if key:
        headers["Authorization"] = "Bearer " + key
    mode = os.environ.get("VOX_CHAT_FORMAT", "auto")
    if mode not in {"auto", "json_schema", "prompt"}:
        raise ValueError("VOX_CHAT_FORMAT must be auto, json_schema or prompt")
    structured = mode != "prompt"
    attempts = 0
    waits = iter(HTTP_BACKOFF_S)
    while True:
        attempts += 1
        messages = [{"role": "user", "content": prompt}]
        body = {"model": model, "messages": messages, "stream": False, "max_tokens": HTTP_MAX_TOKENS}
        if structured:
            body["response_format"] = {
                "type": "json_schema",
                "json_schema": {"name": "respond", "schema": schema, "strict": True},
            }
        else:
            messages.insert(0, {"role": "system", "content":
                "Return one JSON object matching this schema:\n" + json.dumps(schema)})
        req = urllib.request.Request(base + "/chat/completions", json.dumps(body).encode(), headers)
        try:
            with _chat_open(req, timeout_s) as response:
                data = json.load(response)
        except urllib.error.HTTPError as exc:
            if exc.code in HTTP_RETRY_STATUS:
                wait = next(waits, None)
                if wait is not None:
                    time.sleep(wait)
                    continue
            if structured and mode == "auto" and exc.code in {400, 422}:
                try:
                    error = json.loads(exc.read(4096)).get("error", {})
                except (ValueError, AttributeError):
                    error = {}
                if (isinstance(error, dict) and error.get("param") == "response_format"
                        and error.get("code") in ("unsupported_value", "unsupported_parameter")):
                    structured = False
                    continue
            raise RuntimeError(f"{provider} HTTP {exc.code}") from None
        except (OSError, ValueError):
            raise RuntimeError(f"{provider}: chat request failed") from None
        try:
            text = data["choices"][0]["message"]["content"]
            if not isinstance(text, str) or (key and key in text):
                raise ValueError
            payload = extract_json_object(text)
            if key and key in json.dumps(payload, ensure_ascii=False):
                raise ValueError
            resolved = data.get("model") or model
            if not isinstance(resolved, str) or (key and key in resolved):
                raise ValueError
        except (KeyError, IndexError, TypeError, ValueError, AttributeError):
            raise ValueError(f"{provider}: invalid chat response") from None
        path = "json_schema" if structured else "prompt"
        envelope = {"model": resolved, "structured_output": payload, "format": path}
        return json.dumps(envelope), f"attempts={attempts} format={path}"


def _run_http(
    provider: str,
    prompt: str,
    model: str | None,
    timeout_s: int,
    schema: dict[str, Any] = RESPONSE_JSON_SCHEMA,
) -> tuple[str, str]:
    """Call an Anthropic-compatible Messages API. A forced tool call carries the JSON schema.

    The API exposes no tools to the model besides `respond`, so the call is closed-book.
    """
    cfg = HTTP_PROVIDERS[provider]
    key = _http_api_key(provider)
    if not key:
        hint = f"set ${cfg['key_env']}"
        if cfg.get("keychain"):
            hint += f" or add a Keychain item: security add-generic-password -s {cfg['keychain']} -a $USER -w"
        raise PermissionError(f"No API key for {provider}: {hint}")
    body = {
        "model": model or cfg["default_model"],
        "max_tokens": HTTP_MAX_TOKENS,
        "tools": [
            {
                "name": "respond",
                "description": "Return your complete answer as structured data.",
                "input_schema": schema,
            }
        ],
        "tool_choice": {"type": "tool", "name": "respond"},
        "messages": [{"role": "user", "content": prompt}],
    }
    req = urllib.request.Request(
        _http_base_url(provider).rstrip("/") + "/v1/messages",
        data=json.dumps(body).encode("utf-8"),
        headers={
            "x-api-key": key,
            "anthropic-version": "2023-06-01",
            "content-type": "application/json",
        },
        method="POST",
    )
    for attempt, wait in enumerate(HTTP_BACKOFF_S + (None,)):
        try:
            with urllib.request.urlopen(req, timeout=timeout_s) as resp:
                data = json.loads(resp.read().decode("utf-8"))
            return _http_envelope(data), f"attempts={attempt + 1}"
        except urllib.error.HTTPError as exc:
            detail = exc.read().decode("utf-8", "replace")[:400]
            if exc.code in HTTP_RETRY_STATUS and wait is not None:
                time.sleep(wait)
                continue
            raise RuntimeError(f"{provider} HTTP {exc.code}: {detail}") from None
    raise RuntimeError(f"{provider}: no response")  # unreachable


def _http_envelope(data: dict[str, Any]) -> str:
    """Turn a Messages API response into the envelope invoke_model unwraps."""
    blocks = data.get("content") or []
    payload: Any = None
    for b in blocks:
        if isinstance(b, dict) and b.get("type") == "tool_use":
            payload = b.get("input")
            break
    if payload is None:
        text = "".join(b.get("text", "") for b in blocks if isinstance(b, dict) and b.get("type") == "text")
        payload = extract_json_object(text)
    return json.dumps({"model": data.get("model"), "structured_output": payload, "usage": data.get("usage")})


def _mock_repeat_jitter(meta: dict[str, Any], model_name: str, salt: str = "") -> float:
    """A stable value in [-1, 1] per repeat, so repeated mock calls differ like real samples.

    Zero when the call is not part of a repeated run, so single-call mock output is unchanged.
    """
    if "repeat" not in meta:
        return 0.0
    key = "|".join(str(meta.get(k, "")) for k in ("study_id", "subgroup_id", "framing_id", "variant_id", "repeat"))
    digest = hashlib.sha256(f"{model_name}|{salt}|{key}".encode()).digest()
    return (int.from_bytes(digest[:4], "big") / 0xFFFFFFFF) * 2.0 - 1.0


def _run_mock(
    prompt: str,
    model: str | None,
    meta: dict[str, Any],
) -> tuple[str, str]:
    """Deterministic multi-model simulator for fast offline testing & UI development."""
    model_name = (model or "baseline").lower()
    subgroup_id = str(meta.get("subgroup_id", "unknown"))
    study_id = str(meta.get("study_id", "study"))
    framing_id = str(meta.get("framing_id", "neutral"))
    tags = [str(t).lower() for t in meta.get("subgroup_tags", [])]

    seed_bytes = hashlib.sha256(f"{study_id}|{subgroup_id}".encode()).digest()
    base_u = (int.from_bytes(seed_bytes[:4], "big") / 0xFFFFFFFF) * 2.0 - 1.0

    sentiment = base_u * 0.6
    if any(t in tags for t in ("labor", "progressive", "urban", "service", "public_sector", "remote_capable")):
        sentiment += 0.55
    if any(t in tags for t in ("business_owner", "libertarian", "executive", "investor", "finance")):
        sentiment -= 0.60
    if any(t in tags for t in ("rural", "retiree", "traditional", "in_person")):
        sentiment -= 0.25
    if "competitiveness" in framing_id or "business" in framing_id:
        sentiment -= 0.22
    elif "worker" in framing_id or "fairness" in framing_id:
        sentiment += 0.20

    model_bias = {
        "gemini": 0.05,
        "claude": 0.14,
        "gpt": -0.09,
        "codex": -0.09,
        "deepseek": -0.14,
    }.get(model_name, 0.0)

    if any(t in tags for t in ("swing", "independent", "young_professional", "suburban")):
        model_bias *= 3.8

    mu = max(-1.65, min(1.65, sentiment + model_bias + 0.12 * _mock_repeat_jitter(meta, model_name)))
    is_polarized = any(t in tags for t in ("polarized", "mixed", "suburban", "independent"))
    sigma = 1.35 if is_polarized else 0.92
    raw_weights: dict[str, float] = {}
    for b, x in zip(BUCKETS, (-2.0, -1.0, 0.0, 1.0, 2.0)):
        val = math.exp(-0.5 * ((x - mu) / sigma) ** 2)
        if is_polarized and abs(x) >= 1.0:
            val *= 1.35
        raw_weights[b] = val

    dist = normalize_distribution(raw_weights)
    mean_score = distribution_mean_score(dist)

    shared_frames = ["economic_security", "institutional_trust"]
    if any(t in tags for t in ("business_owner", "executive", "investor")):
        shared_frames = ["competitiveness", "regulatory_burden"]
    elif any(t in tags for t in ("urban", "remote_capable", "young_professional")):
        shared_frames = ["convenience_friction", "cost_of_living"]
    elif any(t in tags for t in ("rural", "retiree", "in_person")):
        shared_frames = ["fairness_equity", "community_self_reliance"]

    model_unique_frame = {
        "gemini": "practical_enforceability",
        "claude": "social_cohesion",
        "gpt": "competitiveness",
        "codex": "competitiveness",
        "deepseek": "technological_innovation",
    }.get(model_name, "personal_autonomy")

    salience = round(min(0.95, max(0.30, 0.55 + abs(mean_score) * 0.22)), 2)

    payload = {
        "distribution": dist,
        "mean_score": mean_score,
        "salience": salience,
        "primary_frames": shared_frames + [model_unique_frame],
        "top_for": [
            f"Protects household stability and predictability for {subgroup_id.replace('_', ' ')} respondents.",
            "Creates clearer rules instead of ad-hoc disruption.",
        ],
        "top_against": [
            "Skepticism that institutions will execute the policy cleanly without unintended costs.",
            "Concern about knock-on effects on competitiveness and local prices.",
        ],
        "tipping_point": "Concrete evidence from pilot regions showing measurable gains without hidden costs.",
        "uncertainty_note": (
            f"Simulated by mock:{model_name}; real polling could shift if media framing polarizes this segment."
        ),
    }
    return json.dumps(payload), ""


@dataclass(frozen=True)
class ResponseContract:
    """Which JSON schema a call enforces and how its payload is validated."""

    schema: dict[str, Any]
    validator: Callable[[dict[str, Any]], dict[str, Any]]
    marker_key: str


OPINION_CONTRACT = ResponseContract(RESPONSE_JSON_SCHEMA, validate_and_normalize_response, "distribution")
FEED_CONTRACT = ResponseContract(FEED_RESPONSE_JSON_SCHEMA, validate_and_normalize_feed_response, "stop_rate")


def _run_mock_feed(model: str | None, meta: dict[str, Any]) -> tuple[str, str]:
    """Deterministic feed-v1 simulator: stable per (variant text, subgroup, model)."""
    model_name = (model or "baseline").lower()
    text = str(meta.get("variant_text", ""))
    subgroup_id = str(meta.get("subgroup_id", "unknown"))
    tags = [str(t).lower() for t in meta.get("subgroup_tags", [])]

    def _u(salt: str) -> float:
        digest = hashlib.sha256(f"{salt}|{text}|{subgroup_id}".encode()).digest()
        return int.from_bytes(digest[:4], "big") / 0xFFFFFFFF

    model_bias = {"gemini": 4.0, "claude": -2.0, "gpt": 1.0, "codex": 1.0}.get(model_name, 0.0)
    first_line = text.split("\n", 1)[0].split(" / ", 1)[0]
    words = len(first_line.split())
    # Short concrete first lines read faster; very long ones lose comprehension.
    clarity = 70.0 - max(0, words - 12) * 2.5 + _u("clarity") * 20.0
    if any(t in tags for t in ("ai_native", "operator", "builder")):
        clarity += 6.0
    if any(t in tags for t in ("scroller", "casual")):
        clarity -= 8.0
    hook = 18.0 + _u("hook") * 30.0 + (4.0 if "?" in first_line else 0.0)
    ad = 15.0 + _u("ad") * 25.0 + (10.0 if any(w in text.lower() for w in ("download", "try it", "link in bio")) else 0.0)

    def _clamp(v: float) -> float:
        return round(max(0.0, min(100.0, v)), 1)

    hook += 3.0 * _mock_repeat_jitter(meta, model_name, "hook")
    clarity += 3.0 * _mock_repeat_jitter(meta, model_name, "clarity")
    payload = {
        "stop_rate": _clamp(hook + model_bias),
        "comprehension": _clamp(clarity + model_bias),
        "save_rate": _clamp(1.0 + _u("save") * 6.0),
        "reply_rate": _clamp(0.5 + _u("reply") * 3.0 + (1.5 if "?" in text else 0.0)),
        "perceived_as_ad": _clamp(ad - model_bias),
        "one_line_takeaway": f"A post about {first_line[:60].lower()}",
        "confusions": ["what the app actually does"] if clarity < 55 else [],
        "best_line": first_line[:80],
        "weakest_line": text.split(" / ")[-1][:80],
        "uncertainty_note": f"Simulated by mock:{model_name}; real reach depends on the ranking algorithm.",
    }
    return json.dumps(payload), ""


def _run_mock_rate(model: str | None, meta: dict[str, Any]) -> tuple[str, str]:
    """Deterministic rate-v1 simulator: stable per (item, axis, model)."""
    model_name = (model or "baseline").lower()
    item = str(meta.get("item_id", ""))
    axis_ids = [str(a) for a in meta.get("axis_ids", [])]
    bias = {"gemini": 0.6, "claude": -0.4, "gpt": 0.2, "codex": 0.2}.get(model_name, 0.0)

    def _u(salt: str) -> float:
        digest = hashlib.sha256(f"{salt}|{item}".encode()).digest()
        return int.from_bytes(digest[:4], "big") / 0xFFFFFFFF

    scores = {a: round(max(0.0, min(10.0, _u(a) * 10.0 + bias)), 1) for a in axis_ids}
    payload = {
        "scores": scores,
        "rationales": {a: f"mock:{model_name} score for {a}" for a in axis_ids},
        "familiarity": "low" if _u("fam") < 0.2 else "high",
        "uncertainty_note": f"Simulated by mock:{model_name}.",
    }
    return json.dumps(payload), ""


def invoke_model(
    spec: ModelSpec,
    prompt: str,
    timeout_s: int = 120,
    allow_web: bool = False,
    meta: dict[str, Any] | None = None,
    contract: ResponseContract = OPINION_CONTRACT,
) -> AdapterResult:
    """Execute a single model adapter call and validate its structured response."""
    t0 = time.monotonic()
    schema = contract.schema
    raw_text = ""
    stderr = ""
    try:
        if spec.provider == "codex":
            raw_text, stderr = _run_codex(prompt, spec.model, timeout_s, allow_web=allow_web, schema=schema)
        elif spec.provider == "claude":
            raw_text, stderr = _run_claude(prompt, spec.model, timeout_s, allow_web=allow_web, schema=schema)
        elif spec.provider == "agy":
            raw_text, stderr = _run_agy(prompt, spec.model, timeout_s, allow_web=allow_web, schema=schema)
        elif spec.provider == "gemini":
            raw_text, stderr = _run_gemini(prompt, spec.model, timeout_s, allow_web=allow_web)
        elif spec.provider == "llm":
            raw_text, stderr = _run_llm(prompt, spec.model, timeout_s)
        elif HTTP_PROVIDERS.get(spec.provider, {}).get("family") == "chat":
            raw_text, stderr = _run_chat(spec.provider, prompt, spec.model, timeout_s, schema)
        elif spec.provider in HTTP_PROVIDERS:
            raw_text, stderr = _run_http(spec.provider, prompt, spec.model, timeout_s, schema=schema)
        elif spec.provider == "mock":
            if (meta or {}).get("kind") == STUDY_KIND_FEED:
                raw_text, stderr = _run_mock_feed(spec.model, meta or {})
            elif (meta or {}).get("kind") == "rate":
                raw_text, stderr = _run_mock_rate(spec.model, meta or {})
            else:
                raw_text, stderr = _run_mock(prompt, spec.model, meta or {})
        else:
            raise ValueError(
                f"Unknown provider '{spec.provider}'. Supported: codex, claude, agy, gemini, llm, "
                + ", ".join(HTTP_PROVIDERS)
                + ", mock"
            )

        parsed = extract_json_object(raw_text)
        resolved_model, web_reqs = _extract_provenance(spec, parsed, stderr)
        unwrapped = _unwrap_cli_envelope(parsed, contract.marker_key)
        normalized = contract.validator(unwrapped)
        latency_ms = int((time.monotonic() - t0) * 1000)
        return AdapterResult(
            ok=True,
            normalized=normalized,
            raw_text=raw_text,
            latency_ms=latency_ms,
            stderr=stderr,
            resolved_model=resolved_model,
            cli_version=get_cli_version(spec.provider),
            web_search_requests=web_reqs,
        )
    except Exception as exc:
        latency_ms = int((time.monotonic() - t0) * 1000)
        return AdapterResult(
            ok=False,
            normalized=None,
            raw_text=raw_text,
            latency_ms=latency_ms,
            error=str(exc),
            stderr=stderr,
            resolved_model=spec.model,
            cli_version=get_cli_version(spec.provider),
        )
