"""
The ONLY place that calls a model. Every call is logged (purpose, tokens, time, cost,
the model name the API actually answered with), so the cost of every experiment is
measured the same way.

Backends:
  openai    : any OpenAI-compatible API (DeepInfra, Gemini's OpenAI endpoint, OpenRouter, ...)
  anthropic : the native Claude Messages API (api.anthropic.com, or DeepInfra's Anthropic-compatible endpoint).
              Claude 5.5 models refuse any temperature/top_p value and keep thinking on unless the request turns
              it off, so this backend sends NO temperature and sends the thinking setting from `extra_body`.
  mock      : fake model for testing the pipeline at zero cost
"""
import hashlib
import json
import os
import random
import re
import sqlite3
import threading
import time
from dataclasses import dataclass, field

import requests


@dataclass
class Usage:
    calls: int = 0
    in_tokens: int = 0
    out_tokens: int = 0
    cost_usd: float = 0.0
    seconds: float = 0.0
    log: list = field(default_factory=list)     # one entry per call (kept in the trace)

    def add(self, other):
        self.calls += other.calls
        self.in_tokens += other.in_tokens
        self.out_tokens += other.out_tokens
        self.cost_usd += other.cost_usd
        self.seconds += other.seconds
        self.log += other.log
        return self


class Cache:
    """Optional on-disk cache: the same prompt to the same model is never paid twice
    (useful when a run crashes and is restarted). Keep it on the LOCAL disk, not on Drive."""

    def __init__(self, path):
        self.lock = threading.Lock()
        self.db = sqlite3.connect(path, check_same_thread=False)
        self.db.execute("CREATE TABLE IF NOT EXISTS c (k TEXT PRIMARY KEY, v TEXT)")

    def get(self, k):
        with self.lock:
            r = self.db.execute("SELECT v FROM c WHERE k=?", (k,)).fetchone()
        return json.loads(r[0]) if r else None

    def put(self, k, v):
        with self.lock:
            self.db.execute("INSERT OR REPLACE INTO c VALUES (?,?)", (k, json.dumps(v)))
            self.db.commit()


class LLM:
    def __init__(self, key, spec, temperature=0.0, seed=42, max_tokens=400, cache=None):
        self.key = key                      # "qwen", "glimmer", "gemini"
        self.spec = spec
        self.backend = spec["backend"]
        self.model = spec["model"]
        self.temperature, self.seed, self.max_tokens = temperature, seed, max_tokens
        self.price_in = spec.get("price_per_m", {}).get("input", 0.0)
        self.price_out = spec.get("price_per_m", {}).get("output", 0.0)
        self.sem = threading.Semaphore(spec.get("max_concurrency", 8))
        self.cache = cache
        if self.backend == "openai":
            self.url = spec["base_url"].rstrip("/") + "/chat/completions"
            self.api_key = os.environ.get(spec.get("api_key_env", ""), "")
            if not self.api_key:
                raise RuntimeError(f"Missing API key: set the environment variable {spec.get('api_key_env')}")
        elif self.backend == "anthropic":
            self.url = spec["base_url"].rstrip("/") + "/v1/messages"
            self.api_key = os.environ.get(spec.get("api_key_env", ""), "")
            if not self.api_key:
                raise RuntimeError(f"Missing API key: set the environment variable {spec.get('api_key_env')}")

    # ------------------------------------------------------------------ #
    def chat(self, messages, purpose):
        """Returns (text, Usage). `purpose` = query / judge / revise / arbiter / research_query."""
        prefix = self.spec.get("system_prefix")          # e.g. Muse Glimmer: "Reasoning strength: low"
        if prefix:
            if messages and messages[0]["role"] == "system":
                messages = [{"role": "system", "content": prefix + "\n\n" + messages[0]["content"]}] + messages[1:]
            else:
                messages = [{"role": "system", "content": prefix}] + messages
        if self.backend == "anthropic":
            body = _anthropic_body(self.model, messages, self.spec.get("max_tokens", self.max_tokens),
                                   self.spec.get("extra_body"))
        else:
            body = {"model": self.model, "messages": messages, "temperature": self.temperature,
                    "max_tokens": self.spec.get("max_tokens", self.max_tokens)}
            if self.spec.get("send_seed", True):
                body["seed"] = self.seed
            body.update(self.spec.get("extra_body") or {})
        ck = hashlib.sha256(json.dumps(body, sort_keys=True).encode()).hexdigest()
        if self.cache is not None:
            hit = self.cache.get(ck)
            if hit:
                text, i, o, served = hit
                return text, self._usage(purpose, i, o, 0.0, served, cached=True)
        t0 = time.time()
        with self.sem:
            if self.backend == "mock":
                text, i, o, served = _mock(messages, self.model)
            elif self.backend == "anthropic":
                text, i, o, served, finish = self._post_anthropic(body)
                if not (text or "").strip() and finish == "length":
                    print(f"   ! {self.key}: empty answer, all {o} output tokens used -> is thinking really off?")
            else:
                text, i, o, served, finish = self._post(body)
                if not (text or "").strip() and finish == "length":
                    print(f"   ! {self.key}: empty answer, all {o} output tokens used (reasoning?) -> raise max_tokens")
        sec = time.time() - t0
        text = re.sub(r"<think>.*?</think>", "", text or "", flags=re.S).strip()   # drop reasoning blocks if any
        if self.cache is not None:
            self.cache.put(ck, [text, i, o, served])
        return text, self._usage(purpose, i, o, sec, served)

    def _usage(self, purpose, i, o, sec, served, cached=False):
        cost = (i * self.price_in + o * self.price_out) / 1e6
        return Usage(calls=1, in_tokens=i, out_tokens=o, cost_usd=cost, seconds=sec,
                     log=[{"model": self.key, "served_model": served, "purpose": purpose,
                           "in": i, "out": o, "cost": round(cost, 6), "sec": round(sec, 2), "cached": cached}])

    def _post(self, body):
        last = None
        for attempt in range(6):
            try:
                r = requests.post(self.url, timeout=300, json=body,
                                  headers={"Authorization": f"Bearer {self.api_key}"})
                if r.status_code in (429, 500, 502, 503, 504):
                    last = f"HTTP {r.status_code}: {r.text[:200]}"
                    wait = min(60, 5 * 2 ** attempt)
                    print(f"   ! {self.key}: HTTP {r.status_code}, waiting {wait}s")
                    time.sleep(wait)
                    continue
                if r.status_code >= 400:
                    raise RuntimeError(f"{self.key}: HTTP {r.status_code}: {r.text[:300]}")
                j = r.json()
                u = j.get("usage") or {}
                ch = j["choices"][0]
                text = ch["message"].get("content") or ""
                return (text, u.get("prompt_tokens", 0), u.get("completion_tokens", 0), j.get("model", self.model),
                        ch.get("finish_reason"))
            except (requests.ConnectionError, requests.Timeout) as e:
                last = e
                time.sleep(5 * (attempt + 1))
        raise RuntimeError(f"{self.key}: failed after retries ({last})")


    def _post_anthropic(self, body):
        """The native Messages API. Returns the same 5 values as _post."""
        headers = {"x-api-key": self.api_key, "content-type": "application/json",
                   "anthropic-version": self.spec.get("anthropic_version", "2023-06-01")}
        last = None
        for attempt in range(8):
            try:
                r = requests.post(self.url, timeout=300, json=body, headers=headers)
                if r.status_code in (429, 500, 502, 503, 504, 529):      # 529 = overloaded
                    last = f"HTTP {r.status_code}: {r.text[:200]}"
                    wait = min(60, 5 * 2 ** attempt)
                    ra = r.headers.get("retry-after")
                    if ra and ra.replace(".", "", 1).isdigit():
                        wait = max(wait, min(120, float(ra)))
                    print(f"   ! {self.key}: HTTP {r.status_code}, waiting {wait:.0f}s")
                    time.sleep(wait)
                    continue
                if r.status_code >= 400:
                    raise RuntimeError(f"{self.key}: HTTP {r.status_code}: {r.text[:500]}")
                j = r.json()
                u = j.get("usage") or {}
                text = "".join(b.get("text", "") for b in j.get("content", []) if b.get("type") == "text")
                i = (u.get("input_tokens", 0) + u.get("cache_creation_input_tokens", 0)
                     + u.get("cache_read_input_tokens", 0))
                finish = "length" if j.get("stop_reason") == "max_tokens" else j.get("stop_reason")
                return text, i, u.get("output_tokens", 0), j.get("model", self.model), finish
            except (requests.ConnectionError, requests.Timeout) as e:
                last = e
                time.sleep(5 * (attempt + 1))
        raise RuntimeError(f"{self.key}: failed after retries ({last})")


def _anthropic_body(model, messages, max_tokens, extra):
    """OpenAI-style messages -> Messages API body: the system text goes to `system`, NO temperature/top_p/seed
    (Claude 5.5 returns 400 for any value), and the thinking setting comes from the model's `extra_body`."""
    system = "\n".join(m["content"] for m in messages if m["role"] == "system")
    rest = [{"role": m["role"], "content": m["content"]} for m in messages if m["role"] != "system"]
    body = {"model": model, "max_tokens": max_tokens, "messages": rest}
    if system:
        body["system"] = system
    body.update(extra or {})
    return body


def build_llms(cfg, cache_path=None):
    cache = Cache(cache_path) if cache_path else None
    return {k: LLM(k, spec, cfg.get("temperature", 0.0), cfg.get("seed", 42),
                   cfg.get("max_output_tokens", 400), cache)
            for k, spec in cfg["models"].items()}


# ---------------------------------------------------------------------- #
def _mock(messages, model):
    """Deterministic fake answers in the exact output format (tests only)."""
    prompt = messages[-1]["content"]
    rnd = random.Random(hashlib.md5((prompt + model).encode()).hexdigest())
    n_in = sum(len(m["content"]) for m in messages) // 4
    if "SEARCH QUERY" in prompt:
        words = re.findall(r"[A-Za-z]{4,}", prompt)
        return "Query: " + " ".join(rnd.sample(words, min(6, len(words)))), n_in, 15, "mock"
    block = re.search(r"\nOPTIONS\n(.*?)\n\s*\n", prompt, flags=re.S)
    opts = [int(o) for o in re.findall(r"^(\d+)\. ", block.group(1) if block else "", flags=re.M)] or [1]
    ids = re.findall(r"\[S(\d+)\]", prompt)
    multi = "Python list" in prompt
    ans = str(sorted(rnd.sample(opts, 1))) if multi else str(rnd.choice(opts[:2]))
    ev = ", ".join("S" + i for i in rnd.sample(ids, min(2, len(ids)))) if ids and rnd.random() < .8 else "none"
    suff = "yes" if rnd.random() < .6 else "no"
    miss = "none" if suff == "yes" else "details on " + " ".join(rnd.sample(re.findall(r"[a-z]{5,}", prompt), 2))
    text = (f"Rationale: mock reasoning.\nEvidence: [{ev}]\nSufficient: {suff}\nMissing: {miss}\nAnswer: {ans}")
    return text, n_in, 40, "mock"
