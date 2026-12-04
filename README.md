# LiteratureExplorer – evaluation (Assignment 2)

Black-box evaluation of the XYZ Inc. RAG endpoint: Ragas metrics on the outputs plus system-level tests
(coverage, latency, error handling, consistency).

## Layout

| Path | Content |
|---|---|
| `data/test_set.csv`, `.json` | Final test set (54 questions: type, reference answer, source document) |
| `raw/responses.jsonl` | Raw responses of `/v1/context` and `/v1/chat/completions` for every test question |
| `raw/system_tests.jsonl` | Raw responses of the error, consistency and coverage tests |
| `raw/request_count.txt` | Number of requests sent to the endpoint (budget: about 1,000) |
| `results/` | Analysis outputs (`system_summary.json`, `coverage_by_doc.csv`, `ragas_<judge>.jsonl`) |
| `code/` | Scripts (below) |
| `XYZ_inc_list_of_documents.csv` | Document list provided by XYZ Inc. |

## Setup

```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt   # tested with Python 3.14.7
cp .env.example .env     # then fill in ENDPOINT_URL, ENDPOINT_KEY and the JUDGE_* values (or LEHMUS_KEY)
```

`.env` holds the secrets and must never be committed. `truststore` makes the scripts use the OS certificate store
(needed behind TLS-inspecting proxies).

## Running

All commands are run from the project root.

1. `python code/build_testset.py` – writes `data/test_set.csv/.json`.
2. `python code/collect.py` – queries both routes for each test question (2 parallel requests). Cached in
   `raw/responses.jsonl`; already collected questions are skipped. `--limit N` collects only N questions.
3. `python code/system_tests.py [--only errors|consistency|coverage]` – black-box system tests, cached in
   `raw/system_tests.jsonl`.
4. `python code/analyze_system.py` – retrieval hit rate, document coverage, latency, consistency, error handling,
   refusal behaviour → `results/system_summary.json`, `results/coverage_by_doc.csv`.
5. `python code/run_ragas.py --judge custom` – Ragas evaluation with any OpenAI-compatible judge configured in `.env`
   (`JUDGE_BASE_URL`, `JUDGE_API_KEY`, `JUDGE_MODEL`, `JUDGE_EMBED_MODEL`). **The submitted results use Gemini 3.5 Flash Lite**
   (`JUDGE_MODEL=gemini-3.5-flash-lite`, `JUDGE_EMBED_MODEL=gemini-embedding-001`, base URL
   `https://generativelanguage.googleapis.com/v1beta/openai/`). `--judge large|small` uses the Lehmus AI models (GPT OSS 120B /
   Gemma4 26B; needs the university network or VPN). Options: `--limit N`, `--workers N` (default 4). Scores are cached per question in `results/ragas_<judge>.jsonl` (submitted: `results/ragas_custom.jsonl`); re-running resumes.

Steps 2–4 only need internet access and the endpoint key. Step 5 does not call the endpoint; it uses only the cached
`raw/responses.jsonl`, so it can be run on any machine that can reach Lehmus AI after copying `data/`, `raw/`, `code/`
and `.env`.

## Ragas metrics used

| Metric | Why |
|---|---|
| Faithfulness | Is the answer supported by the retrieved chunks (hallucination check). Reference-free |
| Response relevancy | Does the answer address the question. Reference-free |
| Context recall | Do the retrieved chunks contain the information in the reference answer |
| Context precision (with reference) | Are relevant chunks ranked high among the 5 retrieved |
| Factual correctness | Claim-level agreement of the answer with the reference |
| AspectCritic (custom rubric) | Out-of-scope, false-premise, vague, adversarial and corrupt-source questions have no reference answer, so appropriate handling is judged with a rubric |

Agent, tool-call and topic-adherence metrics do not apply (single-turn, no agent, no tools). Collection/metadata
questions are excluded from Ragas and checked in the system tests.

## Reproducibility details

- Judge run: Gemini 3.5 Flash Lite (`gemini-3.5-flash-lite`), embeddings `gemini-embedding-001`, temperature 0, one run per
  question, executed on 2026-12-04 with Ragas 0.4.4 (all versions in `requirements.txt`).
- Test-set taxonomy (54 questions): 34 content questions with a reference (21 factual, 7 detail, 4 multi-document,
  2 multilingual), 4 collection/metadata questions (not scored with Ragas) and 16 behaviour questions (6 out-of-scope,
  3 false-premise, 3 vague, 3 adversarial, 1 corrupt-source). The retrieval hit rate uses 36 questions: the 34 content
  questions plus the 2 false-premise questions that have a source paper.
- 50 questions were scored with Ragas. 6 of 202 individual metric scores are `null` in `results/ragas_custom.jsonl`
  (judge failure); they are excluded from the means, not counted as zero.
- `raw/request_count.txt` (331) counts every HTTP attempt to the endpoint, including automatic retries after HTTP 502
  (the three malformed-input tests are retried up to 3 times) and a few development calls.
- The endpoint's `page` metadata of retrieved chunks was not validated against the PDFs.

## Notes

- The document list contains duplicates (ReAct, HyDE and Agent Harness titles appear twice; number 92 is used twice),
  so 180 distinct titles are tested for coverage.
- Reference answers were written from the source papers, not generated by the system under test.
- Judge used for the reported results: Gemini 3.5 Flash Lite (Lehmus AI was not reachable from the author's managed laptop). Lehmus options kept: GPT OSS 120B (`azsydsttjnlbfjbgqnwd`), Gemma4 26B MoE (`wnofibsjlomanbprgbdp`), embeddings
  `sxnzyzvwqxurdogkfxoe`, all via Lehmus AI.
