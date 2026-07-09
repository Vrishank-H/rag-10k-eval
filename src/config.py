from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent

DATA_RAW = ROOT / "data" / "raw"
DATA_PROCESSED = ROOT / "data" / "processed"
CHROMA_DIR = ROOT / "data" / "chroma"

EVAL_DIR = ROOT / "eval"
GOLDEN_SET_PATH = EVAL_DIR / "golden_set.jsonl"
GOLDEN_CANDIDATES_PATH = EVAL_DIR / "golden_candidates.jsonl"
RESULTS_DIR = EVAL_DIR / "results"

EMBEDDING_MODEL = "BAAI/bge-small-en-v1.5"
RERANKER_MODEL = "BAAI/bge-reranker-base"

GENERATION_MODEL = "claude-sonnet-5"
JUDGE_MODEL = "claude-sonnet-5"

# Edit this list to whichever companies you want in the corpus. Fewer tickers
# means faster iteration on your first pass through the pipeline.
TICKERS = ["AAPL", "MSFT", "AMZN", "TSLA", "NVDA"]

# The three pipeline versions the eval harness compares. This dict is the
# entire "story" of the project: each row is one deliberate engineering
# decision, and eval.py measures what it bought you.
PIPELINES = {
    "baseline": {"chunking": "fixed", "retrieval": "dense", "rerank": False},
    "hybrid": {"chunking": "section", "retrieval": "hybrid", "rerank": False},
    "hybrid_rerank": {"chunking": "section", "retrieval": "hybrid", "rerank": True},
}
