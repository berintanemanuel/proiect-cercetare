"""Simple OpenAI-compatible LLM client with local SQLite caching and JSON extraction."""

from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import re
import sqlite3
import threading
import time
from typing import Callable
import urllib.error
import urllib.parse
import urllib.request


def load_dotenv_file(env_path: str | None = None) -> None:
    """Load simple KEY=VALUE pairs from the project .env file if it exists."""
    default_root_env = Path(__file__).resolve().parent.parent / ".env"
    path = Path(env_path) if env_path else (Path(".env") if Path(".env").exists() else default_root_env)
    if not path.exists():
        return
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, val = line.split("=", 1)
        key = key.strip()
        val = val.strip().strip('"').strip("'")
        if key and key not in os.environ:
            os.environ[key] = val


def _escape_unescaped_inner_quotes(text: str) -> str:
    """Escape unescaped double quotes occurring inside JSON string literals."""
    out: list[str] = []
    in_str = False
    escape = False
    n = len(text)
    for i, ch in enumerate(text):
        if escape:
            out.append(ch)
            escape = False
            continue
        if ch == "\\" and in_str:
            out.append(ch)
            escape = True
            continue
        if ch == '"':
            if not in_str:
                in_str = True
                out.append(ch)
            else:
                j = i + 1
                while j < n and text[j] in " \t\r\n":
                    j += 1
                if j >= n or text[j] in ",}]:":
                    in_str = False
                    out.append(ch)
                else:
                    out.append('\\"')
            continue
        out.append(ch)
    return "".join(out)


def _repair_json_candidate(text: str) -> str:
    """Repair common small-LLM JSON glitches (missing opening quote on string values, trailing commas)."""
    repaired = re.sub(
        r'("\s*:\s*)(?!\s*["\[\{\d\-]|\s*(?:true|false|null)\b)([^"\s][^}]*?)"(?=\s*(?:,\s*"[^"]+"\s*:|\}))',
        lambda m: m.group(1) + json.dumps(m.group(2).strip()),
        text,
        flags=re.DOTALL,
    )
    return re.sub(r",\s*([}\]])", r"\1", repaired)


def _try_parse_json_dict(candidate: str) -> dict | None:
    """Attempt to parse a JSON object with strict=False and progressive repairs."""
    no_trailing = re.sub(r",\s*([}\]])", r"\1", candidate)
    attempts = (
        candidate,
        no_trailing,
        _escape_unescaped_inner_quotes(no_trailing),
        _repair_json_candidate(candidate),
    )
    for text in attempts:
        try:
            parsed = json.loads(text, strict=False)
            if isinstance(parsed, dict):
                return parsed
        except json.JSONDecodeError:
            continue
    return None


def extract_json_object(raw_text: str) -> dict:
    """Extract and parse the first JSON object from an LLM response string."""
    cleaned = re.sub(r"<(?:thought|think)>.*?</(?:thought|think)>", "", raw_text, flags=re.DOTALL | re.IGNORECASE)
    cleaned = re.sub(r"```(?:json)?\s*", "", cleaned, flags=re.IGNORECASE)
    cleaned = cleaned.replace("```", "").strip()

    # Try direct parse first (strict=False handles raw newlines/tabs inside JSON strings)
    parsed = _try_parse_json_dict(cleaned)
    if parsed is not None:
        return parsed

    # Scan for the first balanced {...} block
    start = cleaned.find("{")
    if start == -1:
        raise ValueError(f"No JSON object found in response: {raw_text[:200]}")

    depth = 0
    in_str = False
    escape = False
    for idx in range(start, len(cleaned)):
        ch = cleaned[idx]
        if escape:
            escape = False
            continue
        if ch == "\\":
            escape = True
            continue
        if ch == '"':
            in_str = not in_str
            continue
        if not in_str:
            if ch == "{":
                depth += 1
            elif ch == "}":
                depth -= 1
                if depth == 0:
                    candidate = cleaned[start : idx + 1]
                    parsed = _try_parse_json_dict(candidate)
                    if parsed is not None:
                        return parsed
                    raise ValueError(f"Expected JSON object in response: {raw_text[:200]}")

    # Fallback repair when an unmatched quote prevented balanced-brace scanning
    end = cleaned.rfind("}")
    if end > start:
        parsed = _try_parse_json_dict(cleaned[start : end + 1])
        if parsed is not None:
            return parsed

    raise ValueError(f"Unbalanced JSON braces in response: {raw_text[:200]}")


def _salvage_truncated_json(raw_text: str) -> dict | None:
    """Attempt to close a truncated JSON object (e.g. hit max_tokens inside a trailing string)."""
    cleaned = raw_text.strip()
    cleaned = re.sub(r"<think>.*?</think>", "", cleaned, flags=re.DOTALL).strip()
    if cleaned.startswith("```"):
        cleaned = re.sub(r"^```(?:json)?\s*", "", cleaned)
        cleaned = re.sub(r"\s*```$", "", cleaned)

    start = cleaned.find("{")
    if start == -1:
        return None
    frag = cleaned[start:]

    stack: list[str] = []
    in_str = False
    escape = False
    for ch in frag:
        if escape:
            escape = False
            continue
        if ch == "\\" and in_str:
            escape = True
            continue
        if ch == '"':
            in_str = not in_str
            continue
        if not in_str:
            if ch == "{":
                stack.append("}")
            elif ch == "[":
                stack.append("]")
            elif ch in ("}", "]") and stack and stack[-1] == ch:
                stack.pop()

    if not stack and not in_str:
        return _try_parse_json_dict(frag)

    repaired = frag.rstrip()
    if escape:
        repaired = repaired[:-1]
    if in_str:
        repaired += '"'
    repaired = re.sub(r",\s*$", "", repaired)
    repaired += "".join(reversed(stack))
    return _try_parse_json_dict(repaired)


def _is_local_endpoint(url: str) -> bool:
    """Return True if the endpoint targets a local loopback host (e.g. LM Studio or Ollama)."""
    hostname = urllib.parse.urlparse(url).hostname
    return hostname in {"127.0.0.1", "localhost", "::1"}


def _resolve_endpoint_and_key(model: str, api_key: str | None, base_url: str | None) -> tuple[str, str]:
    """Resolve the chat completions URL and API key based on model or environment variables."""
    load_dotenv_file()

    url = base_url or os.environ.get("LLM_BASE_URL")
    key = api_key or os.environ.get("LLM_API_KEY")

    if not url:
        if model.startswith("lmstudio/"):
            url = os.environ.get("LM_STUDIO_BASE_URL", "http://127.0.0.1:1234/v1/chat/completions")
            key = key or "lm-studio"
        elif model.startswith("ollama/"):
            url = "http://localhost:11434/v1/chat/completions"
            key = key or "ollama"
        elif model.startswith(("gemini", "gemma")):
            url = "https://generativelanguage.googleapis.com/v1beta/openai/chat/completions"
            key = key or os.environ.get("GEMINI_API_KEY")
        elif "llama" in model.lower() or "mixtral" in model.lower() or os.environ.get("GROQ_API_KEY"):
            url = "https://api.groq.com/openai/v1/chat/completions"
            key = key or os.environ.get("GROQ_API_KEY")
        else:
            url = "https://api.openai.com/v1/chat/completions"
            key = key or os.environ.get("OPENAI_API_KEY")

    if url and not url.endswith("/chat/completions"):
        parsed = urllib.parse.urlparse(url)
        suffix = "/v1/chat/completions" if not parsed.path.strip("/") else "/chat/completions"
        url = url.rstrip("/") + suffix

    if url and not key and _is_local_endpoint(url):
        key = "local"

    return url, (key or "")


GEMINI_FALLBACK_MODELS: tuple[str, ...] = (
    "gemini-3.1-flash-lite",
    "gemini-3-flash-preview",
    "gemini-flash-lite-latest",
    "gemini-3.5-flash-lite",
    "gemini-3.6-flash",
    "gemini-3.5-flash",
)


def _parse_usage(raw_usage: object) -> dict[str, int] | None:
    """Extract normalized token counts from an OpenAI-compatible usage payload."""
    if not isinstance(raw_usage, dict):
        return None
    prompt = raw_usage.get("prompt_tokens", raw_usage.get("input_tokens"))
    completion = raw_usage.get("completion_tokens", raw_usage.get("output_tokens"))
    total = raw_usage.get("total_tokens")
    if prompt is None and completion is None and total is None:
        return None
    p_int = int(prompt) if prompt is not None else 0
    c_int = int(completion) if completion is not None else 0
    t_int = int(total) if total is not None else (p_int + c_int)
    return {
        "prompt_tokens": p_int,
        "completion_tokens": c_int,
        "total_tokens": t_int,
    }


class LLMClient:
    """Lightweight LLM client with deterministic SQLite response caching and usage telemetry."""

    def __init__(
        self,
        model: str | None = None,
        api_key: str | None = None,
        base_url: str | None = None,
        cache_path: str = "cache/llm_cache.db",
        temperature: float = 0.0,
        transport: Callable[[list[dict[str, str]], str, float], str] | None = None,
        strict_model: bool = False,
        max_tokens: int | None = None,
        disable_thinking: bool = False,
    ) -> None:
        load_dotenv_file()
        self.model = model or os.environ.get("LLM_MODEL", "gemini-3-flash-preview")
        self.temperature = temperature
        self.transport = transport
        self.strict_model = strict_model
        self.max_tokens = max_tokens
        self.disable_thinking = bool(disable_thinking)
        self.endpoint, self.api_key = _resolve_endpoint_and_key(self.model, api_key, base_url)
        self._exhausted_models: set[str] = set()
        self._lock = threading.Lock()
        self._thread_local = threading.local()
        self.reset_usage_stats()

        self.cache_path = Path(cache_path)
        self.cache_path.parent.mkdir(parents=True, exist_ok=True)
        self._init_db()

    def _connect(self) -> sqlite3.Connection:
        return sqlite3.connect(self.cache_path, timeout=30.0)

    def reset_usage_stats(self) -> None:
        """Reset accumulated call, token, and latency counters."""
        with self._lock:
            self._stats = {
                "total_requests": 0,
                "live_calls": 0,
                "cache_hits": 0,
                "json_retries": 0,
                "prompt_tokens": 0,
                "completion_tokens": 0,
                "total_tokens": 0,
                "tokens_reported_calls": 0,
                "recorded_latency_ms": 0.0,
                "latency_reported_calls": 0,
            }

    def _record_usage_unlocked(
        self,
        usage: dict[str, int] | None,
        latency_ms: float | None,
    ) -> None:
        if usage is not None:
            self._stats["prompt_tokens"] += usage["prompt_tokens"]
            self._stats["completion_tokens"] += usage["completion_tokens"]
            self._stats["total_tokens"] += usage["total_tokens"]
            self._stats["tokens_reported_calls"] += 1
        if latency_ms is not None:
            self._stats["recorded_latency_ms"] += float(latency_ms)
            self._stats["latency_reported_calls"] += 1

    def get_usage_stats(self, num_items: int | None = None) -> dict:
        """Return a JSON-serializable summary of call, token, and latency telemetry."""
        with self._lock:
            st = dict(self._stats)
        tok_n = st["tokens_reported_calls"]
        lat_n = st["latency_reported_calls"]
        summary: dict[str, object] = {
            "total_requests": st["total_requests"],
            "live_calls": st["live_calls"],
            "cache_hits": st["cache_hits"],
            "json_retries": st["json_retries"],
            "prompt_tokens": st["prompt_tokens"],
            "completion_tokens": st["completion_tokens"],
            "total_tokens": st["total_tokens"],
            "tokens_reported_calls": tok_n,
            "mean_prompt_tokens": round(st["prompt_tokens"] / tok_n, 1) if tok_n else None,
            "mean_completion_tokens": round(st["completion_tokens"] / tok_n, 1) if tok_n else None,
            "mean_total_tokens": round(st["total_tokens"] / tok_n, 1) if tok_n else None,
            "recorded_latency_ms": round(st["recorded_latency_ms"], 1),
            "mean_latency_ms": round(st["recorded_latency_ms"] / lat_n, 1) if lat_n else None,
        }
        if num_items is not None and num_items > 0:
            summary["num_items"] = num_items
            summary["calls_per_item"] = round(st["total_requests"] / num_items, 3)
        return summary

    def decoding_metadata(self) -> dict:
        """Return explicit model and decoding reproducibility metadata."""
        ignores_temp = "gemini-3.5-flash-lite" in self.model.lower()
        return {
            "model": self.model,
            "endpoint": self.endpoint,
            "requested_temperature": self.temperature,
            "temperature_honored": not ignores_temp,
            "effective_temperature_note": (
                "Google API ignores custom temperature on gemini-3.5-flash-lite (defaults to 1.0)."
                if ignores_temp
                else f"Requested temperature={self.temperature} passed to endpoint."
            ),
            "max_tokens": self.max_tokens,
            "strict_model": self.strict_model,
            "disable_thinking": self.disable_thinking,
        }

    def _init_db(self) -> None:
        with self._lock, self._connect() as conn:
            conn.execute("PRAGMA journal_mode=WAL")
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS responses (
                    cache_key TEXT PRIMARY KEY,
                    model TEXT,
                    response_text TEXT,
                    created_at TEXT,
                    prompt_tokens INTEGER,
                    completion_tokens INTEGER,
                    total_tokens INTEGER,
                    latency_ms REAL
                )
                """
            )
            existing_cols = {
                row[1] for row in conn.execute("PRAGMA table_info(responses)").fetchall()
            }
            migrations = (
                ("prompt_tokens", "INTEGER"),
                ("completion_tokens", "INTEGER"),
                ("total_tokens", "INTEGER"),
                ("latency_ms", "REAL"),
            )
            for col_name, col_type in migrations:
                if col_name not in existing_cols:
                    conn.execute(f"ALTER TABLE responses ADD COLUMN {col_name} {col_type}")

    def _make_cache_key(self, messages: list[dict[str, str]], model_override: str | None = None) -> str:
        target_model = model_override or self.model
        key_obj: dict[str, object] = {
            "model": target_model,
            "temperature": self.temperature,
            "messages": messages,
        }
        if self.disable_thinking:
            key_obj["disable_thinking"] = True
        payload = json.dumps(
            key_obj,
            sort_keys=True,
            ensure_ascii=False,
        )
        return hashlib.sha256(payload.encode("utf-8")).hexdigest()

    def _candidate_cache_keys(self, messages: list[dict[str, str]]) -> list[str]:
        candidate_keys = [self._make_cache_key(messages, self.model)]
        if (
            not self.strict_model
            and self.transport is None
            and "generativelanguage.googleapis.com" in self.endpoint
            and (self.model in GEMINI_FALLBACK_MODELS or self._exhausted_models)
        ):
            for m in GEMINI_FALLBACK_MODELS:
                k = self._make_cache_key(messages, m)
                if k not in candidate_keys:
                    candidate_keys.append(k)
        return candidate_keys

    def _get_cached_entry(
        self,
        messages: list[dict[str, str]],
    ) -> tuple[str, dict[str, int] | None, float | None] | None:
        with self._lock, self._connect() as conn:
            for key in self._candidate_cache_keys(messages):
                row = conn.execute(
                    """
                    SELECT response_text, prompt_tokens, completion_tokens, total_tokens, latency_ms
                    FROM responses
                    WHERE cache_key = ?
                    """,
                    (key,),
                ).fetchone()
                if row is not None:
                    text, p_tok, c_tok, t_tok, lat_ms = row
                    usage = (
                        {
                            "prompt_tokens": int(p_tok or 0),
                            "completion_tokens": int(c_tok or 0),
                            "total_tokens": int(t_tok if t_tok is not None else (p_tok or 0) + (c_tok or 0)),
                        }
                        if (p_tok is not None or c_tok is not None or t_tok is not None)
                        else None
                    )
                    return text, usage, (float(lat_ms) if lat_ms is not None else None)
        return None

    def _get_cached_response(self, messages: list[dict[str, str]]) -> str | None:
        entry = self._get_cached_entry(messages)
        return entry[0] if entry is not None else None

    def _save_cached_response(
        self,
        messages: list[dict[str, str]],
        response_text: str,
        usage: dict[str, int] | None = None,
        latency_ms: float | None = None,
    ) -> None:
        cache_key = self._make_cache_key(messages, self.model)
        with self._lock, self._connect() as conn:
            conn.execute(
                """
                INSERT OR REPLACE INTO responses (
                    cache_key, model, response_text, created_at,
                    prompt_tokens, completion_tokens, total_tokens, latency_ms
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    cache_key,
                    self.model,
                    response_text,
                    datetime.now(timezone.utc).isoformat(),
                    usage["prompt_tokens"] if usage else None,
                    usage["completion_tokens"] if usage else None,
                    usage["total_tokens"] if usage else None,
                    latency_ms,
                ),
            )

    def _delete_cached_responses(self, messages: list[dict[str, str]]) -> None:
        keys = self._candidate_cache_keys(messages)
        placeholders = ",".join("?" for _ in keys)
        with self._lock, self._connect() as conn:
            conn.execute(f"DELETE FROM responses WHERE cache_key IN ({placeholders})", keys)

    def _effective_temperature(self) -> float:
        override = getattr(self._thread_local, "temperature_override", None)
        return self.temperature if override is None else float(override)

    def _invoke_model(self, messages: list[dict[str, str]]) -> str:
        if self.transport is not None:
            return self.transport(messages, self.model, self._effective_temperature())
        return self._http_call(messages)

    def _invoke_model_with_meta(
        self,
        messages: list[dict[str, str]],
        temperature_override: float | None = None,
        frequency_penalty_override: float | None = None,
    ) -> tuple[str, dict[str, int] | None, float]:
        self._thread_local.last_http_usage = None
        self._thread_local.last_http_latency_ms = None
        self._thread_local.temperature_override = temperature_override
        self._thread_local.frequency_penalty_override = frequency_penalty_override
        t0 = time.perf_counter()
        try:
            raw_text = self._invoke_model(messages)
        finally:
            self._thread_local.temperature_override = None
            self._thread_local.frequency_penalty_override = None
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        http_lat = getattr(self._thread_local, "last_http_latency_ms", None)
        http_usage = getattr(self._thread_local, "last_http_usage", None)
        latency_ms = http_lat if http_lat is not None else elapsed_ms
        return raw_text, http_usage, latency_ms

    def complete_text(self, system_prompt: str, user_prompt: str) -> str:
        """Return raw text response from cache or LLM API."""
        messages = [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt},
        ]
        cached_entry = self._get_cached_entry(messages)
        if cached_entry is not None:
            text, usage, lat_ms = cached_entry
            with self._lock:
                self._stats["total_requests"] += 1
                self._stats["cache_hits"] += 1
                self._record_usage_unlocked(usage, lat_ms)
            return text

        response_text, usage, lat_ms = self._invoke_model_with_meta(messages)
        with self._lock:
            self._stats["total_requests"] += 1
            self._stats["live_calls"] += 1
            self._record_usage_unlocked(usage, lat_ms)
        self._save_cached_response(messages, response_text, usage=usage, latency_ms=lat_ms)
        return response_text

    def complete_json(self, system_prompt: str, user_prompt: str) -> dict:
        """Return parsed JSON dictionary from cache or LLM API, retrying on invalid JSON."""
        base_messages = [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt},
        ]
        cached_entry = self._get_cached_entry(base_messages)
        if cached_entry is not None:
            cached_text, usage, lat_ms = cached_entry
            try:
                parsed = extract_json_object(cached_text)
                with self._lock:
                    self._stats["total_requests"] += 1
                    self._stats["cache_hits"] += 1
                    self._record_usage_unlocked(usage, lat_ms)
                return parsed
            except (ValueError, json.JSONDecodeError):
                self._delete_cached_responses(base_messages)

        last_err: Exception | None = None
        last_raw_text: str = ""
        last_usage: dict[str, int] | None = None
        last_lat_ms: float = 0.0
        for attempt in range(4):
            if attempt == 0:
                messages = base_messages
                temp_override = None
                freq_penalty = None
            else:
                with self._lock:
                    self._stats["json_retries"] += 1
                temp_override = round(min(0.7, max(self.temperature, 0.2 * attempt)), 2)
                freq_penalty = round(min(1.0, 0.35 * attempt), 2)
                messages = [
                    {"role": "system", "content": system_prompt},
                    {
                        "role": "user",
                        "content": (
                            f"{user_prompt}\n\n"
                            "IMPORTANT: Respond in English ONLY with ONE concise, complete valid JSON object "
                            "(keep explanation/reasoning/evidence brief so it never truncates). "
                            "Properly double-quote all keys and string values."
                        ),
                    },
                ]
            raw_text, usage, lat_ms = self._invoke_model_with_meta(
                messages,
                temperature_override=temp_override,
                frequency_penalty_override=freq_penalty,
            )
            last_raw_text, last_usage, last_lat_ms = raw_text, usage, lat_ms
            with self._lock:
                self._stats["live_calls"] += 1
                self._record_usage_unlocked(usage, lat_ms)
            try:
                parsed = extract_json_object(raw_text)
                with self._lock:
                    self._stats["total_requests"] += 1
                self._save_cached_response(base_messages, raw_text, usage=usage, latency_ms=lat_ms)
                return parsed
            except (ValueError, json.JSONDecodeError) as err:
                last_err = err

        salvaged = _salvage_truncated_json(last_raw_text)
        if salvaged is not None:
            with self._lock:
                self._stats["total_requests"] += 1
            self._save_cached_response(
                base_messages,
                json.dumps(salvaged, ensure_ascii=False),
                usage=last_usage,
                latency_ms=last_lat_ms,
            )
            return salvaged

        raise ValueError(f"Failed to parse JSON after retries: {last_err}") from last_err

    def _switch_to_next_gemini_model(self, reason: str) -> bool:
        """Rotate to the next available Gemini free-tier model when quota/503 is hit."""
        if (
            self.strict_model
            or "generativelanguage.googleapis.com" not in self.endpoint
            or not self.model.startswith("gemini")
        ):
            return False
        self._exhausted_models.add(self.model)
        for candidate in GEMINI_FALLBACK_MODELS:
            if candidate not in self._exhausted_models:
                print(f"  [Model Switch] '{self.model}' unavailable ({reason}) -> switching to '{candidate}'")
                self.model = candidate
                return True
        return False

    def _http_call(self, messages: list[dict[str, str]]) -> str:
        """Send standard OpenAI-compatible /chat/completions HTTP POST request."""
        if not self.api_key:
            raise RuntimeError(
                f"No API key found for model '{self.model}'. "
                "Set GEMINI_API_KEY, GROQ_API_KEY, OPENAI_API_KEY, or LLM_API_KEY in .env."
            )

        is_local = _is_local_endpoint(self.endpoint)
        is_gemini = "generativelanguage.googleapis.com" in self.endpoint
        timeout_sec = 180 if is_local else 60

        for attempt in range(10):
            model_name = self.model.removeprefix("ollama/").removeprefix("lmstudio/")
            payload_obj: dict[str, object] = {
                "model": model_name,
                "messages": messages,
                "temperature": self._effective_temperature(),
            }
            if self.max_tokens is not None:
                payload_obj["max_tokens"] = self.max_tokens
            freq_penalty = getattr(self._thread_local, "frequency_penalty_override", None)
            if freq_penalty is not None and not is_gemini:
                payload_obj["frequency_penalty"] = float(freq_penalty)
            if self.disable_thinking:
                payload_obj["chat_template_kwargs"] = {"enable_thinking": False}
            body = json.dumps(payload_obj).encode("utf-8")

            req = urllib.request.Request(
                self.endpoint,
                data=body,
                headers={
                    "Content-Type": "application/json",
                    "Authorization": f"Bearer {self.api_key}",
                    "User-Agent": "vbc-fallacy-research/1.0",
                },
                method="POST",
            )
            try:
                t0 = time.perf_counter()
                with urllib.request.urlopen(req, timeout=timeout_sec) as resp:
                    data = json.loads(resp.read().decode("utf-8"))
                self._thread_local.last_http_latency_ms = (time.perf_counter() - t0) * 1000.0
                self._thread_local.last_http_usage = _parse_usage(data.get("usage"))
                if is_gemini:
                    time.sleep(3.0)  # Smoothly pace live requests under free-tier 15 RPM limit
                return data["choices"][0]["message"].get("content") or ""
            except urllib.error.HTTPError as err:
                error_body = err.read().decode("utf-8", errors="replace")
                # Only switch model permanently if its DAILY quota (GenerateRequestsPerDay) is exhausted
                if err.code == 429 and (
                    "GenerateRequestsPerDay" in error_body or "RequestsPerDay" in error_body
                ):
                    if self._switch_to_next_gemini_model("daily quota reached"):
                        continue
                    if self.strict_model:
                        raise RuntimeError(
                            f"Daily quota reached for '{self.model}' in strict single-model mode: {error_body}"
                        ) from err
                if err.code in (429, 500, 503):
                    wait_sec = 12 if err.code == 429 else 6 * (attempt + 1)
                    print(f"  [HTTP {err.code} on {self.model}] Waiting {wait_sec}s before retry...")
                    time.sleep(wait_sec)
                    continue
                raise RuntimeError(f"LLM API error ({err.code}): {error_body}") from err
            except (TimeoutError, urllib.error.URLError, OSError) as err:
                wait_sec = 6 * (attempt + 1)
                print(f"  [Timeout/Network error on {self.model}: {err}] Retrying in {wait_sec}s...")
                time.sleep(wait_sec)
                continue
        raise RuntimeError("LLM API failed after maximum retries.")
