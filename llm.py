"""Universal LLM Router supporting:
  1. hf_space    (Primary: Your fine-tuned Qwen2.5-3B-QLoRA-v2 hosted on Hugging Face ZeroGPU Space — $0, no Colab!)
  2. custom_lora (Optional: Colab Cloudflared Tunnel or local vLLM/llama.cpp server)
  3. groq        (Multi-Account Key Pool fallback when HF Space quota is reached or offline)
Includes persistent SQLite disk caching, proactive header pacing, and clean SQL extraction."""
import os, time, hashlib, sqlite3, requests, re
try:
    from dotenv import load_dotenv
    load_dotenv(override=True)
except ImportError:
    pass

CACHE_DB = ".llm_cache.sqlite"
_HF_CLIENT = None
_HF_CLIENT_SPACE = None

def _default_model_name() -> str:
    prov = os.getenv("LLM_PROVIDER", "hf_space").strip().lower()
    if prov in ("hf_space", "custom_lora"):
        return os.getenv("CUSTOM_LORA_NAME", "Qwen2.5-3B-QLoRA-v2").strip()
    return os.getenv("GROQ_MODEL", "openai/gpt-oss-120b").strip()

_LAST_USED: dict[str, str] = {
    "provider": os.getenv("LLM_PROVIDER", "hf_space").strip().lower(),
    "model": _default_model_name(),
}

_BUCKET_COOLDOWN: dict[tuple[int, str], float] = {}
_CURRENT_KEY_IDX: int = 0


def _get_groq_keys() -> list[str]:
    keys: list[str] = []
    multi = os.getenv("GROQ_API_KEYS", "")
    for k in multi.split(","):
        k = k.strip()
        if k and not k.startswith("your_") and k not in keys:
            keys.append(k)
    for env_name in ["GROQ_API_KEY"] + [f"GROQ_API_KEY_{i}" for i in range(1, 25)]:
        k = os.getenv(env_name, "").strip()
        if k and not k.startswith("your_") and k not in keys:
            keys.append(k)
    return keys


def _init_cache():
    con = sqlite3.connect(CACHE_DB)
    con.execute("CREATE TABLE IF NOT EXISTS cache (key TEXT PRIMARY KEY, model TEXT, response TEXT)")
    con.commit()
    con.close()


def _get_cache(prov: str, mod: str, system: str, user: str, temperature: float) -> tuple[str, str] | None:
    if os.getenv("LLM_CACHE", "1") == "0":
        return None
    try:
        con = sqlite3.connect(CACHE_DB)
        k = hashlib.sha256(f"{prov}|{mod}|{temperature}|{system}|{user}".encode("utf-8")).hexdigest()
        row = con.execute("SELECT model, response FROM cache WHERE key = ?", (k,)).fetchone()
        con.close()
        if row and row[1]:
            return str(row[0]), str(row[1])
    except Exception:
        pass
    return None


def _set_cache(prov: str, model: str, system: str, user: str, temperature: float, response: str):
    if os.getenv("LLM_CACHE", "1") == "0" or not response:
        return
    try:
        k = hashlib.sha256(f"{prov}|{model}|{temperature}|{system}|{user}".encode("utf-8")).hexdigest()
        con = sqlite3.connect(CACHE_DB)
        con.execute("INSERT OR REPLACE INTO cache (key, model, response) VALUES (?, ?, ?)", (k, model, response))
        con.commit()
        con.close()
    except Exception:
        pass


_init_cache()


def _clean(t: str) -> str:
    if not t:
        return ""
    t = re.sub(r"<think>.*?</think>", "", t, flags=re.DOTALL).strip()
    m = re.search(r"```(?:sql)?\s*(.*?)\s*```", t, flags=re.DOTALL | re.IGNORECASE)
    if m:
        t = m.group(1).strip()
    else:
        t = re.sub(r"^```(?:sql)?|```$", "", t.strip(), flags=re.M).strip()

    comment_lines: list[str] = []
    sql_lines: list[str] = []
    for line in t.splitlines():
        stripped = line.strip()
        if not sql_lines and stripped.startswith("--"):
            comment_lines.append(stripped.replace(";", ","))
        elif not sql_lines and not stripped:
            continue
        else:
            sql_lines.append(line)

    body = "\n".join(sql_lines).strip()
    body = re.sub(r"^SQL\s*:\s*", "", body, flags=re.IGNORECASE).strip()

    if body and not re.match(r"^(SELECT|WITH)\b", body, flags=re.IGNORECASE):
        sel_match = re.search(r"\b((?:WITH\b.*?\bSELECT|SELECT)\b.*?)(?:;|$)", body, flags=re.DOTALL | re.IGNORECASE)
        if sel_match:
            body = sel_match.group(1).strip().rstrip("`").strip()

    if body:
        body = body.split(";")[0].strip().rstrip("`").strip() + ";"

    if comment_lines and body:
        return "\n".join(comment_lines) + "\n" + body
    return body or "\n".join(comment_lines)


def _call_hf_space(system: str, user: str) -> str:
    """Calls your fine-tuned Qwen2.5-3B-QLoRA-v2 hosted on Hugging Face ZeroGPU Space."""
    global _HF_CLIENT, _HF_CLIENT_SPACE
    from gradio_client import Client

    space_id = os.getenv("HF_SPACE_ID", "afishskibidisigma/qwen3b-multilingual-sql-v2").strip()
    hf_token = os.getenv("HF_TOKEN", "").strip() or None
    model_name = os.getenv("CUSTOM_LORA_NAME", "Qwen2.5-3B-QLoRA-v2").strip()

    if _HF_CLIENT is None or _HF_CLIENT_SPACE != space_id:
        _HF_CLIENT = Client(space_id, token=hf_token) if hf_token else Client(space_id)
        _HF_CLIENT_SPACE = space_id

    raw = _HF_CLIENT.predict(
        system_prompt=system,
        user_prompt=user,
        api_name="/predict",
    )
    _LAST_USED["provider"] = "hf_space"
    _LAST_USED["model"] = model_name
    return _clean(str(raw))


def _call_custom_lora(system: str, user: str, temperature: float = 0.0) -> str:
    """Calls an OpenAI-compatible custom LoRA endpoint (Colab Cloudflared Tunnel or local vLLM/llama.cpp server)."""
    base_url = os.getenv("CUSTOM_LORA_URL", "").strip().rstrip("/")
    model_name = os.getenv("CUSTOM_LORA_NAME", "Qwen2.5-3B-QLoRA-v2").strip()
    if not base_url:
        raise RuntimeError("CUSTOM_LORA_URL is not set in .env")

    url = f"{base_url}/v1/chat/completions" if not base_url.endswith("/chat/completions") else base_url
    r = requests.post(
        url,
        timeout=45,
        headers={"Content-Type": "application/json"},
        json={
            "model": model_name,
            "temperature": temperature,
            "messages": [
                {"role": "system", "content": system},
                {"role": "user", "content": user},
            ],
        },
    )
    if not r.ok:
        raise RuntimeError(f"Custom LoRA HTTP {r.status_code}: {r.text[:250]}")
    _LAST_USED["provider"] = "custom_lora"
    _LAST_USED["model"] = model_name
    return _clean(r.json()["choices"][0]["message"]["content"])


def _parse_reset_seconds(val: str | None, default: float = 5.0) -> float:
    if not val:
        return default
    val = val.strip()
    try:
        return float(val)
    except ValueError:
        pass
    total = 0.0
    m_min = re.search(r"(\d+)\s*m(?!s)", val)
    m_sec = re.search(r"([\d.]+)\s*s", val)
    m_ms = re.search(r"([\d.]+)\s*ms", val)
    if m_min:
        total += float(m_min.group(1)) * 60.0
    if m_sec:
        total += float(m_sec.group(1))
    if m_ms:
        total += float(m_ms.group(1)) / 1000.0
    return total if total > 0 else default


def _update_header_cooldown(key_idx: int, model: str, headers: requests.structures.CaseInsensitiveDict):
    rem_tok = headers.get("x-ratelimit-remaining-tokens")
    rem_req = headers.get("x-ratelimit-remaining-requests")
    reset_tok = headers.get("x-ratelimit-reset-tokens")
    reset_req = headers.get("x-ratelimit-reset-requests")
    try:
        if rem_tok is not None and int(rem_tok) < 2000:
            wait_s = min(_parse_reset_seconds(reset_tok, 6.0), 25.0)
            _BUCKET_COOLDOWN[(key_idx, model)] = time.time() + wait_s
        elif rem_req is not None and int(rem_req) <= 1:
            wait_s = min(_parse_reset_seconds(reset_req, 4.0), 25.0)
            _BUCKET_COOLDOWN[(key_idx, model)] = time.time() + wait_s
    except Exception:
        pass


def list_groq_models() -> list[str]:
    keys = _get_groq_keys()
    if not keys:
        return []
    try:
        r = requests.get(
            "https://api.groq.com/openai/v1/models",
            headers={"Authorization": "Bearer " + keys[0]},
            timeout=10,
        )
        if r.ok:
            return sorted(
                str(m["id"])
                for m in r.json().get("data", [])
                if not any(x in str(m["id"]).lower() for x in ("whisper", "guard", "tts", "orpheus"))
            )
    except Exception:
        pass
    return []


def get_active_provider_and_model() -> tuple[str, str]:
    return _LAST_USED["provider"], _LAST_USED["model"]


def _call_groq_pool(system: str, user: str, temperature: float = 0.0) -> str:
    global _CURRENT_KEY_IDX
    keys = _get_groq_keys()
    if not keys:
        raise RuntimeError("No GROQ_API_KEY configured in .env!")

    preferred = os.getenv("GROQ_MODEL", "openai/gpt-oss-120b").strip()
    allow_failover = os.getenv("LLM_FAILOVER", "0").strip() == "1"
    models = [preferred]
    if allow_failover:
        for m in ("openai/gpt-oss-120b", "openai/gpt-oss-20b", "qwen/qwen3.8-27b"):
            if m not in models:
                models.append(m)

    last_err: Exception = RuntimeError("All Groq keys/models exhausted.")

    for attempt in range(10):
        for model in models:
            now = time.time()
            chosen_idx: int | None = None
            earliest_ready = float("inf")
            for offset in range(len(keys)):
                idx = (_CURRENT_KEY_IDX + offset) % len(keys)
                ready_at = _BUCKET_COOLDOWN.get((idx, model), 0.0)
                if ready_at <= now:
                    chosen_idx = idx
                    break
                if ready_at < earliest_ready:
                    earliest_ready = ready_at
                    chosen_idx = idx

            assert chosen_idx is not None
            wait_needed = _BUCKET_COOLDOWN.get((chosen_idx, model), 0.0) - time.time()
            if wait_needed > 0:
                if wait_needed > 60.0 and len(models) > 1:
                    continue
                print(
                    f"    [All {len(keys)} Keys Cooling Down] Waiting {min(wait_needed, 25.0):.1f}s for Key #{chosen_idx + 1}...",
                    flush=True,
                )
                time.sleep(min(wait_needed, 25.0))

            api_key = keys[chosen_idx]
            _CURRENT_KEY_IDX = (chosen_idx + 1) % len(keys)

            payload: dict = {
                "model": model,
                "temperature": temperature,
                "messages": [
                    {"role": "system", "content": system},
                    {"role": "user", "content": user},
                ],
            }
            if "openai/gpt-oss" in model:
                payload["reasoning_format"] = "hidden"

            try:
                r = requests.post(
                    "https://api.groq.com/openai/v1/chat/completions",
                    timeout=50,
                    headers={
                        "Authorization": "Bearer " + api_key,
                        "Content-Type": "application/json",
                    },
                    json=payload,
                )

                if r.status_code == 200:
                    _update_header_cooldown(chosen_idx, model, r.headers)
                    res = _clean(r.json()["choices"][0]["message"]["content"])
                    _LAST_USED["provider"] = "groq"
                    _LAST_USED["model"] = model
                    return res

                if r.status_code == 429:
                    lower_txt = r.text.lower()
                    if "tokens per day" in lower_txt or "requests per day" in lower_txt:
                        print(
                            f"    [Key #{chosen_idx + 1} Daily Limit Reached on {model}] Switching to next key...",
                            flush=True,
                        )
                        _BUCKET_COOLDOWN[(chosen_idx, model)] = time.time() + 3600.0
                        last_err = RuntimeError(f"GROQ_DAILY_LIMIT on Key #{chosen_idx + 1} ({model})")
                        continue

                    retry_after = r.headers.get("retry-after")
                    m_wait = re.search(r"try again in\s+([\d.]+)s", r.text)
                    if retry_after:
                        wait_s = _parse_reset_seconds(retry_after, 6.0) + 1.0
                    elif m_wait:
                        wait_s = float(m_wait.group(1)) + 1.2
                    else:
                        wait_s = 6.0 * (attempt + 1)

                    _BUCKET_COOLDOWN[(chosen_idx, model)] = time.time() + wait_s
                    if len(keys) > 1:
                        print(
                            f"    [Key #{chosen_idx + 1} 429] Cooling down {wait_s:.1f}s -> Rotating to next key...",
                            flush=True,
                        )
                    else:
                        print(
                            f"    [Key #{chosen_idx + 1} 429] Waiting {wait_s:.1f}s...",
                            flush=True,
                        )
                        time.sleep(min(wait_s, 25.0))
                    last_err = RuntimeError(f"API 429: {r.text[:250]}")
                    continue

                if r.status_code in (500, 502, 503, 504):
                    time.sleep(3.0)
                    last_err = RuntimeError(f"API {r.status_code}: {r.text[:250]}")
                    continue

                raise RuntimeError(f"API {r.status_code}: {r.text[:300]}")
            except requests.exceptions.RequestException as e:
                last_err = e
                time.sleep(2.0)
                continue

    raise last_err


def complete(
    system: str,
    user: str,
    provider: str | None = None,
    temperature: float = 0.0,
) -> str:
    prov = (provider or os.getenv("LLM_PROVIDER", "hf_space")).strip().lower()
    if prov in ("hf_space", "custom_lora"):
        mod = os.getenv("CUSTOM_LORA_NAME", "Qwen2.5-3B-QLoRA-v2").strip()
    else:
        mod = os.getenv("GROQ_MODEL", "openai/gpt-oss-120b").strip()

    cached = _get_cache(prov, mod, system, user, temperature)
    if cached is not None:
        _LAST_USED["provider"] = prov
        _LAST_USED["model"] = cached[0]
        return cached[1]

    allow_failover = os.getenv("LLM_FAILOVER", "0").strip() == "1"

    if prov == "hf_space":
        try:
            res = _call_hf_space(system, user)
            _set_cache("hf_space", _LAST_USED["model"], system, user, temperature, res)
            return res
        except Exception:
            if allow_failover and _get_groq_keys():
                res = _call_groq_pool(system, user, temperature)
                _set_cache("groq", _LAST_USED["model"], system, user, temperature, res)
                return res
            raise

    if prov == "custom_lora":
        try:
            res = _call_custom_lora(system, user, temperature)
            _set_cache("custom_lora", _LAST_USED["model"], system, user, temperature, res)
            return res
        except Exception:
            if allow_failover and _get_groq_keys():
                res = _call_groq_pool(system, user, temperature)
                _set_cache("groq", _LAST_USED["model"], system, user, temperature, res)
                return res
            raise

    res = _call_groq_pool(system, user, temperature)
    _set_cache("groq", _LAST_USED["model"], system, user, temperature, res)
    return res
