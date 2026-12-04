"""Query both endpoint routes for every test-set question; cache raw responses in raw/responses.jsonl.

Usage: python code/collect.py [--limit N]
Already-collected question ids are skipped (cache), so the script is safe to re-run.
"""
import argparse
import csv
from concurrent.futures import ThreadPoolExecutor

from common import RAW, ROOT, append_jsonl, call, load_jsonl

OUT = RAW / "responses.jsonl"


def work(row):
    q = row["question"]
    ctx = call("/v1/context", {"query": q})
    chat = call("/v1/chat/completions", {"messages": [{"role": "user", "content": q}]})
    rec = {"id": row["id"], "question": q, "context": ctx, "chat": chat}
    append_jsonl(OUT, rec)
    print(row["id"], ctx["status"], chat["status"], chat["latency_s"], flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--limit", type=int, default=None)
    a = ap.parse_args()
    rows = list(csv.DictReader(open(ROOT / "data/test_set.csv")))
    done = load_jsonl(OUT)
    todo = [r for r in rows if r["id"] not in done][: a.limit]
    print(f"{len(todo)} questions to collect ({len(done)} cached)")
    with ThreadPoolExecutor(2) as ex:  # at most 2 requests in parallel
        list(ex.map(work, todo))


if __name__ == "__main__":
    main()
