"""Answer generation and LLM-as-judge scoring, both backed by the Anthropic API."""
import os

from anthropic import Anthropic

from src.config import GENERATION_MODEL, JUDGE_MODEL

_client = None


def get_client() -> Anthropic:
    global _client
    if _client is None:
        _client = Anthropic(api_key=os.environ["ANTHROPIC_API_KEY"])
    return _client


def generate_answer(question: str, contexts: list[str]) -> str:
    context_block = "\n\n---\n\n".join(contexts)
    prompt = (
        "Answer the question using ONLY the context below. "
        "If the context doesn't contain the answer, say so explicitly.\n\n"
        f"Context:\n{context_block}\n\nQuestion: {question}"
    )
    resp = get_client().messages.create(
        model=GENERATION_MODEL,
        max_tokens=500,
        messages=[{"role": "user", "content": prompt}],
    )
    return resp.content[0].text


def judge_answer(question: str, golden_answer: str, model_answer: str) -> int:
    """Returns 1 if model_answer is substantively correct vs. golden_answer, else 0."""
    prompt = (
        "You are grading a QA system. Given the question, the reference (golden) "
        "answer, and the model's answer, respond with exactly '1' if the model's "
        "answer is substantively correct and consistent with the reference, or '0' "
        "if it is wrong, contradictory, or a non-answer. Respond with only the digit, "
        "no other text.\n\n"
        f"Question: {question}\nReference answer: {golden_answer}\nModel answer: {model_answer}"
    )
    resp = get_client().messages.create(
        model=JUDGE_MODEL,
        max_tokens=5,
        messages=[{"role": "user", "content": prompt}],
    )
    return 1 if "1" in resp.content[0].text else 0
