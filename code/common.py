"""Shared helpers: config from environment (.env), cached/rate-limited calls to the endpoint."""
import json
import os
import threading
import time
from pathlib import Path

import httpx
import ssl
import truststore
from dotenv import load_dotenv

ROOT = Path(__file__).resolve().parent.parent
load_dotenv(ROOT / ".env")

BASE = os.environ["ENDPOINT_URL"].rstrip("/")
KEY = os.environ["ENDPOINT_KEY"]
RAW = ROOT / "raw"
RAW.mkdir(exist_ok=True)

CTX = truststore.SSLContext(ssl.PROTOCOL_TLS_CLIENT)  # OS trust store (works behind TLS-inspecting proxies)
_lock = threading.Lock()
_count_file = RAW / "request_count.txt"


def count_request(n=1):
    """Persistent counter so the ~1000 request budget is tracked across runs."""
    with _lock:
        c = int(_count_file.read_text()) if _count_file.exists() else 0
        _count_file.write_text(str(c + n))
        return c + n


def call(route, payload, auth=True, key=None, timeout=90, max_retries=3, method="POST"):
    """One logical request with polite retry on 429/502/503. Returns a dict with status, body, latency."""
    headers = {"Content-Type": "application/json"}
    if auth:
        headers["Authorization"] = f"Bearer {key if key is not None else KEY}"
    data = payload if isinstance(payload, (str, bytes)) else json.dumps(payload)
    attempt = 0
    while True:
        attempt += 1
        count_request()
        t0 = time.perf_counter()
        try:
            r = httpx.request(method, BASE + route, headers=headers, content=data, timeout=timeout, verify=CTX)
            latency = time.perf_counter() - t0
            try:
                body = r.json()
            except Exception:
                body = r.text
            res = {"status": r.status_code, "latency_s": round(latency, 3), "body": body, "attempts": attempt}
        except Exception as e:  # network error / timeout
            res = {"status": None, "latency_s": round(time.perf_counter() - t0, 3), "body": None,
                   "error": repr(e), "attempts": attempt}
        if res["status"] in (429, 502, 503) and attempt <= max_retries:
            time.sleep(5 * attempt)
            continue
        return res


def load_jsonl(path):
    if not Path(path).exists():
        return {}
    out = {}
    for line in open(path):
        if line.strip():
            d = json.loads(line)
            out[d["id"]] = d
    return out


def append_jsonl(path, rec):
    with _lock, open(path, "a") as f:
        f.write(json.dumps(rec, ensure_ascii=False) + "\n")
