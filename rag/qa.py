"""Question answering with a local LLM, with or without retrieved context, and answer scoring."""
import re

import requests

from .retrieval import OLLAMA

LLM = "gemma3:4b"

QUESTIONS = {
    "revenue": "What were {name}'s total revenues (net sales) for the fiscal year ended {period}?",
    "net_income": "What was {name}'s net income for the fiscal year ended {period}?",
    "total_assets": "What were {name}'s total assets as of {period}?",
}

SYSTEM = ("You are a financial analyst. Answer with one number in millions of US dollars, "
          "formatted like: ANSWER: 12,345. If the excerpts show the table is in thousands, convert to millions. "
          "Then give the excerpt number you used, like: SOURCE: [2].")


def ask(question, contexts=None, model=LLM):
    if contexts:
        ctx = "\n\n".join(f"[{i + 1}] {c}" for i, c in enumerate(contexts))
        prompt = f"10-K excerpts:\n{ctx}\n\nQuestion: {question}\nUse only the excerpts."
    else:
        prompt = f"Question: {question}\nAnswer from memory."
    r = requests.post(f"{OLLAMA}/api/chat", json={
        "model": model, "stream": False, "options": {"temperature": 0, "num_ctx": 8192},
        "messages": [{"role": "system", "content": SYSTEM}, {"role": "user", "content": prompt}]}, timeout=600)
    r.raise_for_status()
    return r.json()["message"]["content"]


NUM = re.compile(r"ANSWER:\s*\$?\s*(-?[\d,]+(?:\.\d+)?)\s*(billion|million|thousand)?", re.I)
SCALE = {"billion": 1e9, "million": 1e6, "thousand": 1e3, None: 1e6}


def parse_answer(text):
    """Dollar value from 'ANSWER: 12,345' (millions unless a unit word follows)."""
    m = NUM.search(text)
    if not m:
        return None
    unit = m.group(2).lower() if m.group(2) else None
    return float(m.group(1).replace(",", "")) * SCALE[unit]


def correct(pred, truth, tol=0.01):
    return pred is not None and truth != 0 and abs(pred - truth) / abs(truth) <= tol


def contains_truth(chunk, truth):
    """Does the chunk show the figure as reported (in millions or thousands, any rounding)?"""
    nums = set(re.findall(r"\d+", re.sub(r"(?<=\d),(?=\d{3})", "", chunk)))
    cands = {str(round(abs(truth) / s)) for s in (1e6, 1e3)} | {str(int(abs(truth) / s)) for s in (1e6, 1e3)}
    return bool(cands & nums)
