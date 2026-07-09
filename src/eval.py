"""Evaluation harness: measures Recall@5, MRR, LLM-judged answer accuracy,
and latency for each pipeline defined in config.PIPELINES, against the
golden question set. This is the file that produces the results table you
put on your resume.

Recall is defined at the *source + keyword* level rather than exact chunk-id
match, because the baseline and hybrid pipelines use different chunking
strategies and therefore produce different chunk ids for the same content —
an exact-id comparison would be meaningless across pipelines. A retrieval is
a "hit" if a chunk from the correct source document containing one of the
golden answer's keywords appears in the top-k.
"""
import json
import time
from pathlib import Path

import pandas as pd

from src.config import GOLDEN_SET_PATH, PIPELINES, RESULTS_DIR, DATA_PROCESSED
from src.chunking import fixed_size_chunks, section_aware_chunks
from src.retrieve import Index
from src.generate import generate_answer, judge_answer


def load_golden_set() -> list[dict]:
    with open(GOLDEN_SET_PATH) as f:
        return [json.loads(line) for line in f if line.strip()]


def load_source_docs() -> dict[str, str]:
    docs = {}
    for path in Path(DATA_PROCESSED).glob("*.txt"):
        docs[path.stem] = path.read_text(encoding="utf-8")
    return docs


def build_chunks(docs: dict[str, str], strategy: str):
    chunks = []
    for source, text in docs.items():
        if strategy == "fixed":
            chunks += fixed_size_chunks(text, source)
        else:
            chunks += section_aware_chunks(text, source)
    return chunks


def hit(golden_item: dict, retrieved: list[tuple[str, str]]) -> tuple[bool, int]:
    """Returns (is_hit, rank_of_first_hit), 1-indexed."""
    keywords = [kw.lower() for kw in golden_item["answer_keywords"]]
    for rank, (doc_id, text) in enumerate(retrieved, start=1):
        source_ok = doc_id.startswith(golden_item["source"])
        if source_ok and any(kw in text.lower() for kw in keywords):
            return True, rank
    return False, 0


def run_pipeline(name: str, cfg: dict, golden_set: list[dict], docs: dict[str, str]) -> dict:
    print(f"\n=== Running pipeline: {name} ===")
    chunks = build_chunks(docs, cfg["chunking"])
    index = Index(collection_name=name)
    index.build(chunks)

    hits, mrr_sum, correct = 0, 0.0, 0
    latencies = []
    for item in golden_set:
        start = time.perf_counter()

        if cfg["retrieval"] == "dense":
            retrieved = index.dense_search(item["question"], k=10)
        else:
            retrieved = index.hybrid_search(item["question"], k=10)

        if cfg["rerank"]:
            retrieved = index.rerank(item["question"], retrieved, k=5)
        else:
            retrieved = retrieved[:5]

        is_hit, rank = hit(item, retrieved)
        hits += int(is_hit)
        mrr_sum += (1 / rank) if is_hit else 0

        answer = generate_answer(item["question"], [text for _, text in retrieved])
        correct += judge_answer(item["question"], item["answer"], answer)

        latencies.append(time.perf_counter() - start)

    n = len(golden_set)
    latencies.sort()
    return {
        "pipeline": name,
        "recall@5": round(hits / n, 3),
        "mrr": round(mrr_sum / n, 3),
        "answer_accuracy": round(correct / n, 3),
        "p50_latency_s": round(latencies[n // 2], 3),
        "p95_latency_s": round(latencies[min(int(n * 0.95), n - 1)], 3),
    }


def main():
    golden_set = load_golden_set()
    docs = load_source_docs()
    if not docs:
        raise SystemExit("No processed filings found in data/processed/ — run `python -m src.ingest` first.")
    if not golden_set:
        raise SystemExit("eval/golden_set.jsonl is empty — add golden Q&A pairs first (see src/make_golden_candidates.py).")

    results = [run_pipeline(name, cfg, golden_set, docs) for name, cfg in PIPELINES.items()]

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    df = pd.DataFrame(results)
    df.to_csv(RESULTS_DIR / "results.csv", index=False)
    print("\n" + df.to_string(index=False))


if __name__ == "__main__":
    main()
