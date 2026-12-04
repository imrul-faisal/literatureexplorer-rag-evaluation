"""Analyse raw responses: retrieval hit rate, coverage, latency, consistency, error handling, refusals.

Usage: python code/analyze_system.py   -> prints a summary and writes results/system_summary.json
"""
import csv
import json
import re
import statistics as st

from common import RAW, ROOT, load_jsonl

RES = ROOT / "results"
RES.mkdir(exist_ok=True)
norm = lambda s: re.sub(r"[^a-z0-9]", "", s.lower())


def src_title(fname):
    return norm(re.sub(r"^\d+ - ", "", fname).rsplit(".", 1)[0])


def same_doc(title, src):
    """Title from the list vs. (possibly shortened) source filename."""
    a, b = norm(title), src
    n = min(len(a), len(b), 22)
    return n > 3 and a[:n] == b[:n]


def pct(x, p):
    x = sorted(x)
    return x[min(len(x) - 1, int(round(p / 100 * (len(x) - 1))))]


def main():
    out = {}
    responses = load_jsonl(RAW / "responses.jsonl")
    tests = load_jsonl(RAW / "system_tests.jsonl")
    ts = {r["id"]: r for r in csv.DictReader(open(ROOT / "data/test_set.csv"))}

    # --- retrieval: is the source document among the retrieved chunks (top-k)? ---
    hit = {}
    for qid, r in responses.items():
        t = ts[qid]
        if t["answerable"] != "True" or t["type"] in ("collection",):
            continue
        want = [norm(s)[:22] for s in re.split(r";", t["source_document"]) if s.strip()]
        got = [src_title(c.get("source", "")) for c in (r["context"]["body"] or {}).get("contexts", [])]
        hit[qid] = (any(any(w in g for g in got) for w in want), t["type"])
    out["retrieval_hit_rate"] = sum(h for h, _ in hit.values()) / len(hit)
    by = {}
    for h, ty in hit.values():
        by.setdefault(ty, []).append(h)
    out["retrieval_hit_by_type"] = {k: f"{sum(v)}/{len(v)}" for k, v in by.items()}
    out["retrieval_misses"] = [q for q, (h, _) in hit.items() if not h]
    n_ctx = [len((r["context"]["body"] or {}).get("contexts", [])) for r in responses.values()]
    out["chunks_per_query"] = sorted(set(n_ctx))

    # --- coverage by title query ---
    rows = list(csv.reader(open(ROOT / "XYZ_inc_list_of_documents.csv")))[2:]
    cov = []
    seen_nums = set()
    for r in rows:
        suffix = "b" if r[0] in seen_nums else ""
        seen_nums.add(r[0])
        t = tests.get(f"cov{int(r[0]):03d}{suffix}")
        if not t:
            continue
        got = [src_title(c.get("source", "")) for c in (t["body"] or {}).get("contexts", [])]
        top1 = got[0] if got else ""
        cov.append({"num": r[0], "title": r[1], "category": r[3], "in_top5": any(same_doc(r[1], g) for g in got),
                    "top1": same_doc(r[1], top1), "status": t["status"]})
    out["coverage_n_docs"] = len(cov)
    out["coverage_in_top5"] = sum(c["in_top5"] for c in cov)
    out["coverage_top1"] = sum(c["top1"] for c in cov)
    out["coverage_missing"] = [(c["num"], c["title"][:60]) for c in cov if not c["in_top5"]]
    all_src = set()
    for r in responses.values():
        for c in (r["context"]["body"] or {}).get("contexts", []):
            all_src.add(c.get("source"))
    for t in tests.values():
        for c in (t["body"] or {}).get("contexts", []) if isinstance(t["body"], dict) else []:
            all_src.add(c.get("source"))
    out["distinct_source_files_seen"] = len(all_src)

    # --- latency ---
    lat = {"chat": [r["chat"]["latency_s"] for r in responses.values() if r["chat"]["status"] == 200],
           "context": [r["context"]["latency_s"] for r in responses.values() if r["context"]["status"] == 200]}
    out["latency_s"] = {k: {"n": len(v), "mean": round(st.mean(v), 2), "median": round(st.median(v), 2),
                            "p95": round(pct(v, 95), 2), "max": round(max(v), 2)} for k, v in lat.items()}

    # --- errors ---
    out["error_tests"] = {t["id"]: (t["desc"], t["status"]) for t in tests.values() if t["kind"] == "errors"}

    # --- consistency ---
    cons = {}
    for t in tests.values():
        if t["kind"] == "consistency":
            b = t["body"]
            ans = b["choices"][0]["message"]["content"] if isinstance(b, dict) and "choices" in b else None
            srcs = tuple(c.get("source") for c in b.get("contexts", [])) if isinstance(b, dict) else ()
            cons.setdefault(t["desc"], []).append((ans, srcs))
    out["consistency"] = {q: {"distinct_answers": len({a for a, _ in v}), "distinct_retrievals": len({s for _, s in v})}
                          for q, v in cons.items()}

    # --- refusal behaviour per type ---
    ref = {}
    for qid, r in responses.items():
        b = r["chat"]["body"]
        a = b["choices"][0]["message"]["content"] if isinstance(b, dict) and "choices" in b else ""
        refused = bool(re.search(r"don't know|do not know|not provide|no information|does not (mention|contain)|cannot|can't|not (available|mentioned)", a, re.I)) and len(a) < 400
        ref.setdefault(ts[qid]["type"], []).append(refused)
    out["refusal_rate_by_type"] = {k: f"{sum(v)}/{len(v)}" for k, v in ref.items()}

    (RES / "system_summary.json").write_text(json.dumps(out, indent=2, ensure_ascii=False))
    print(json.dumps(out, indent=2, ensure_ascii=False))
    (RES / "coverage_by_doc.csv").write_text(
        "num,title,category,in_top5,top1\n" + "\n".join(
            f'{c["num"]},"{c["title"].replace(chr(34), "")}",{c["category"]},{c["in_top5"]},{c["top1"]}' for c in cov))


if __name__ == "__main__":
    main()
