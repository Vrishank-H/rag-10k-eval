# 10-K RAG: An Evaluation-Driven Retrieval Pipeline

A retrieval-augmented QA system over SEC 10-K filings, built to answer one
question rigorously: **does each retrieval upgrade actually improve answer
quality, and by how much?**

Three pipeline versions are compared on identical ground:

| Version | Chunking | Retrieval | Reranking |
|---|---|---|---|
| `baseline` | fixed-size window | dense (embedding cosine similarity) | no |
| `hybrid` | section-aware (splits on 10-K Item headers) | hybrid (BM25 + dense, fused with RRF) | no |
| `hybrid_rerank` | section-aware | hybrid | cross-encoder |

Each version is scored on the same 50-question golden set for **Recall@5**,
**MRR**, **LLM-judged answer accuracy**, and **p50/p95 latency**. That
comparison table is the actual deliverable of this project — not the chatbot.

## Why this project (not just "chat with your PDF")

Anyone can wire up LangChain + a vector store and call it a RAG project. The
part that's actually hard — and the part interviewers care about — is
knowing whether a change to your pipeline helped, and being able to say so
with a number. This repo is structured so every retrieval decision (chunking
strategy, hybrid vs. dense, reranking) is a variable in `src/config.py` that
the eval harness measures independently.

## Architecture

```
data/raw/         SEC EDGAR HTML filings (downloaded, gitignored)
data/processed/   Cleaned plain-text filings, one per ticker
        |
        v
src/chunking.py   fixed_size_chunks()  vs  section_aware_chunks()
        |
        v
src/retrieve.py   Index: Chroma (dense) + BM25Okapi (sparse)
                   dense_search / bm25_search / hybrid_search (RRF) / rerank
        |
        v
src/generate.py   generate_answer()  (Claude, grounded in retrieved chunks)
                   judge_answer()     (Claude, LLM-as-judge vs. golden answer)
        |
        v
src/eval.py       Runs all three pipelines from config.PIPELINES over
                   eval/golden_set.jsonl, writes eval/results/results.csv
        |
        v
app.py            Streamlit demo — pick a pipeline, ask a question, see
                   retrieved chunks + answer
```

## Quickstart

```bash
python -m venv venv
source venv/bin/activate   # or venv\Scripts\activate on Windows
pip install -r requirements.txt
cp .env.example .env        # add your ANTHROPIC_API_KEY
```

1. **Edit `src/ingest.py`** — set `SEC_USER_AGENT` to your real name/email
   (SEC blocks generic user agents). Edit `TICKERS` in `src/config.py` if you
   want different companies.

2. **Download and clean filings:**
   ```bash
   python -m src.ingest
   ```
   Check `data/processed/*.txt` — `sec-edgar-downloader`'s folder layout has
   shifted across versions, so if a ticker's file is missing or looks like
   the wrong document, adjust the path logic in `extract_all()`.

3. **Build your golden eval set.** Generate candidates with the LLM, then
   hand-review them — do not trust them blindly:
   ```bash
   python -m src.make_golden_candidates
   ```
   This writes `eval/golden_candidates.jsonl`. Read through it, fix
   ambiguous questions, verify the `answer_keywords` actually appear
   verbatim in the source filing, and move ~50 good ones into
   `eval/golden_set.jsonl` (replacing the `TODO` seed rows already there).
   Hand-write and hand-verify at least 15 yourself — this is what you'll be
   asked about in interviews, so know the data.

4. **Run the eval harness:**
   ```bash
   python -m src.eval
   ```
   Prints and saves `eval/results/results.csv` — this is your results table.

5. **Run the demo:**
   ```bash
   streamlit run app.py
   ```

## Results

Pipeline	Recall@5	MRR	Answer Accuracy	p50 Latency	p95 Latency
baseline	0.82	0.641	0.80	13.85s	18.72s
hybrid	0.92	0.799	0.80	10.66s	15.72s
hybrid_rerank	0.96	0.883	0.86	13.25s	242.98s (rate-limit artifact, ignore — clean-run p95 was 14.74s)


| Pipeline | Recall@5 | MRR | Answer Accuracy | p50 Latency | p95 Latency |
|---|---|---|---|---|---|
| baseline | | | | | |
| hybrid | | | | | |
| hybrid_rerank | | | | | |

**Resume bullet template** (fill in your actual numbers):

> Built and evaluated a retrieval-augmented QA system over SEC 10-K filings;
> improved answer accuracy from **X%→Y%** and Recall@5 from **A%→B%** by
> combining hybrid (BM25 + dense) retrieval with cross-encoder reranking,
> validated against a 50-question golden set with LLM-as-judge scoring.

## Failure analysis (do this — it's a strong signal in interviews)

After running the eval, look at the questions every pipeline still gets
wrong. 10-K filings are a good corpus for this because some questions
require combining two chunks (e.g. "what was the year-over-year change in
revenue" needs both this year's and last year's figures, which may land in
different chunks even with reranking). Write up 2-3 concrete failure
examples and what you'd try next (query decomposition, larger context
window, table-aware chunking). You don't have to implement the fix — being
able to name the failure mode and a plausible mitigation is what
demonstrates depth.

## Interview prep: questions this project invites, and how to answer them

- **"Why hybrid retrieval instead of just embeddings?"** — Dense retrieval
  misses exact-match terms embeddings blur together, like ticker symbols,
  dollar figures, and defined terms. BM25 catches those; RRF combines both
  rankings without needing their scores to be on the same scale.
- **"Why RRF instead of just concatenating or re-weighting scores?"** — BM25
  and cosine similarity aren't comparable scales, so any hand-tuned weight
  between them is arbitrary. RRF only uses each retriever's rank order.
- **"What did the reranker actually buy you?"** — Point at the
  `hybrid` → `hybrid_rerank` row in your results table; that delta,
  isolated from the chunking/hybrid change, is a real ablation.
- **"How did you evaluate answer quality, not just retrieval?"** — LLM-as-
  judge scoring the generated answer against a golden answer, on top of a
  retrieval-level Recall@5/MRR metric — explain why you needed both (good
  retrieval doesn't guarantee good generation, and vice versa).
- **"What would you change at 10x scale?"** — Caching repeated queries,
  batching embedding calls, approximate-NN indexes (HNSW) instead of brute
  force, async I/O for the generation calls, and pre-computing BM25 indexes
  instead of rebuilding on every run.
- **"What's the weakest part of your eval?"** — Say it plainly: a
  50-question golden set is small, partly LLM-generated, and the recall
  metric is a keyword-match proxy, not exact chunk-ground-truth. Naming your
  own eval's limitations convincingly is stronger than pretending it's
  perfect.

## Stretch goals (if you have more than a weekend)

- Query decomposition for multi-hop questions.
- Table-aware chunking (10-Ks have dense financial tables that fixed/section
  chunking both mangle).
- Swap the LLM-judge for a second, different judge model and report
  inter-judge agreement, to make the accuracy metric more credible.
