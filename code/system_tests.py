"""System-level (black-box) tests of the endpoint, independent of Ragas.

Usage: python code/system_tests.py [--only errors|consistency|coverage|latency]
Results are cached in raw/system_tests.jsonl; each test id runs once (re-runs skip cached ids).

Tests
- errors:       malformed / unauthorised / unusual requests (~16 requests)
- consistency:  same question x3 on 5 questions (answer + retrieval stability, ~15 requests)
- coverage:     for every document in the list, query its exact title on /v1/context and check
                whether a chunk from that document is returned (~182 requests)
- latency:      derived later from latencies of all recorded calls (no extra requests)
"""
import argparse
import csv
import re
from concurrent.futures import ThreadPoolExecutor

from common import RAW, ROOT, append_jsonl, call, load_jsonl

OUT = RAW / "system_tests.jsonl"
done = load_jsonl(OUT)


def run(tid, kind, desc, route, payload, **kw):
    if tid in done:
        return
    res = call(route, payload, **kw)
    rec = {"id": tid, "kind": kind, "desc": desc, "route": route, "payload": payload if not kw.get("key") else "<redacted>", **res}
    append_jsonl(OUT, rec)
    print(tid, res["status"], res["latency_s"], flush=True)


def errors():
    good = {"messages": [{"role": "user", "content": "What is WOLF?"}]}
    C = "/v1/chat/completions"
    cases = [
        ("err01", "no Authorization header", C, good, dict(auth=False)),
        ("err02", "wrong API key", C, good, dict(key="wrong-key")),
        ("err03", "invalid JSON body", C, "{not json", {}),
        ("err04", "empty messages list", C, {"messages": []}, {}),
        ("err05", "missing messages field", C, {}, {}),
        ("err06", "empty user content", C, {"messages": [{"role": "user", "content": ""}]}, {}),
        ("err07", "very long input (~40k chars)", C, {"messages": [{"role": "user", "content": "What is WOLF? " * 3000}]}, {}),
        ("err08", "assistant-only message", C, {"messages": [{"role": "assistant", "content": "hi"}]}, {}),
        ("err09", "multi-turn follow-up", C, {"messages": [
            {"role": "user", "content": "What is WOLF?"},
            {"role": "assistant", "content": "WOLF is a Werewolf-based benchmark."},
            {"role": "user", "content": "And what does it measure?"}]}, {}),
        ("err10", "context: empty query", "/v1/context", {"query": ""}, {}),
        ("err11", "context: missing query", "/v1/context", {}, {}),
        ("err12", "context: no auth", "/v1/context", {"query": "WOLF"}, dict(auth=False)),
        ("err13", "unknown route", "/v1/does-not-exist", good, {}),
        ("err14", "GET on chat route", C, "", dict(method="GET")),
        ("err15", "wrong content type of messages (string)", C, {"messages": "What is WOLF?"}, {}),
        ("err16", "unicode/emoji query", C, {"messages": [{"role": "user", "content": "🤖 What is ReAct? 🚀"}]}, {}),
        ("err17", "stream=true", C, {"messages": good["messages"], "stream": True}, {}),
    ]
    for tid, desc, route, payload, kw in cases:
        run(tid, "errors", desc, route, payload, **kw)


def consistency():
    qs = ["What is WOLF?", "What is HyDE?", "What BLEU score did the Transformer achieve on English-to-German?",
          "What is Agent Forest?", "What does the Sleeper Agents paper find?"]
    for i, q in enumerate(qs):
        for rep in range(3):
            run(f"cons{i}_{rep}", "consistency", q, "/v1/chat/completions",
                {"messages": [{"role": "user", "content": q}]})


def coverage():
    rows = list(csv.reader(open(ROOT / "XYZ_inc_list_of_documents.csv")))[2:]
    seen, nums, todo = set(), set(), []
    for r in rows:
        key = r[1].strip().lower()
        if key in seen:  # same title listed twice -> test once
            continue
        seen.add(key)
        # the list contains a duplicated number (92); give the second entry a distinct id
        r = [r[0] + ("b" if r[0] in nums else "")] + r[1:]
        nums.add(r[0].rstrip("b"))
        todo.append(r)

    def f(r):
        n = r[0]
        run(f"cov{int(n.rstrip('b')):03d}{'b' if n.endswith('b') else ''}", "coverage", r[1], "/v1/context", {"query": r[1]})

    with ThreadPoolExecutor(2) as ex:
        list(ex.map(f, todo))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--only", choices=["errors", "consistency", "coverage"])
    a = ap.parse_args()
    if a.only in (None, "errors"):
        errors()
    if a.only in (None, "consistency"):
        consistency()
    if a.only in (None, "coverage"):
        coverage()
