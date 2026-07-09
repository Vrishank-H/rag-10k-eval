"""Generates candidate Q&A pairs from the processed filings for the golden
eval set. Review and edit these BY HAND before trusting them — an LLM
writing its own eval questions can produce ambiguous questions or keywords
that don't actually appear verbatim in the source. Aim to hand-verify at
least ~15 of your final 50.

Writes to eval/golden_candidates.jsonl (kept separate from golden_set.jsonl
so nothing unreviewed accidentally ends up in the eval you report numbers
from). Move the ones you've checked into golden_set.jsonl yourself.
"""
import json
import random

from src.chunking import section_aware_chunks
from src.eval import load_source_docs
from src.generate import get_client
from src.config import GENERATION_MODEL, GOLDEN_CANDIDATES_PATH

N_CANDIDATES = 60


def main():
    docs = load_source_docs()
    if not docs:
        raise SystemExit("No processed filings found in data/processed/ — run `python -m src.ingest` first.")

    chunks = []
    for source, text in docs.items():
        chunks += section_aware_chunks(text, source)

    sample = random.sample(chunks, min(N_CANDIDATES, len(chunks)))
    candidates = []
    for chunk in sample:
        prompt = (
            "Given this excerpt from a company's 10-K filing, write ONE specific, "
            "factual question that can be answered using only this excerpt, along "
            "with the answer and 2-4 short keyword phrases from the excerpt that a "
            "correct answer must contain verbatim. Respond with ONLY JSON, no other "
            "text: "
            '{"question": "...", "answer": "...", "answer_keywords": ["...", "..."]}\n\n'
            f"Excerpt:\n{chunk.text[:1500]}"
        )
        resp = get_client().messages.create(
            model=GENERATION_MODEL,
            max_tokens=300,
            messages=[{"role": "user", "content": prompt}],
        )
        try:
            parsed = json.loads(resp.content[0].text)
            parsed["source"] = chunk.source
            candidates.append(parsed)
        except json.JSONDecodeError:
            continue

    with open(GOLDEN_CANDIDATES_PATH, "w") as f:
        for c in candidates:
            f.write(json.dumps(c) + "\n")
    print(f"Wrote {len(candidates)} candidates to {GOLDEN_CANDIDATES_PATH} — review before use.")


if __name__ == "__main__":
    main()
