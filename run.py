"""End-to-end experiment: closed-book LLM vs. RAG with BM25, dense and hybrid retrieval.

For every company, asks for revenue, net income and total assets from its latest
10-K and scores the answer against the XBRL value tagged in that same filing
(correct = within 1%). Also measures retrieval hit rate: whether any of the top-k
chunks actually contains the reported figure.
"""
import csv
import json
import sys
import time
from pathlib import Path

import numpy as np

from rag.edgar import fetch
from rag.qa import QUESTIONS, ask, contains_truth, correct, parse_answer
from rag.retrieval import Index, embed

TICKERS = ["AAPL", "MSFT", "AMZN", "GOOGL", "META", "NVDA", "WMT", "COST", "HD", "LOW",
           "TGT", "KO", "PEP", "PG", "JNJ", "PFE", "MRK", "XOM", "CVX", "CAT",
           "DE", "BA", "NKE", "MCD", "SBUX", "DIS", "NFLX", "ORCL", "CSCO", "INTC"]
MODES = ["closed_book", "bm25", "dense", "hybrid", "hybrid_qe"]
K = 6
OUT = Path("output")
OUT.mkdir(exist_ok=True)
VEC = Path("data/vectors")
VEC.mkdir(parents=True, exist_ok=True)


def index_for(f):
    p = VEC / f"{f['ticker']}.npy"
    if p.exists():
        return Index(f["text"], vectors=np.load(p))
    idx = Index(f["text"])
    np.save(p, idx.vecs)
    return idx


def main(tickers):
    rows = []
    t0 = time.time()
    skipped = []
    for t in tickers:
        try:
            f = fetch(t)
        except LookupError as e:  # e.g. latest 10-K not in EDGAR's "recent" window
            print(f"{t}: skipped ({e})", flush=True)
            skipped.append(t)
            continue
        idx = index_for(f)
        for q, truth in f["truth"].items():
            question = QUESTIONS[q].format(name=f["name"], period=f["period"])
            for mode in MODES:
                if mode == "closed_book":
                    hits, ctx = [], None
                else:
                    hits = idx.search(question, mode=mode, k=K)
                    ctx = [idx.chunks[i] for i in hits]
                reply = ask(question, ctx)
                pred = parse_answer(reply)
                rows.append({
                    "ticker": t, "question": q, "mode": mode, "truth": truth["value"], "pred": pred,
                    "correct": correct(pred, truth["value"]),
                    "retrieval_hit": None if ctx is None else any(contains_truth(c, truth["value"]) for c in ctx),
                    "n_chunks": len(idx.chunks), "reply": reply.strip()[:300],
                })
        print(f"{t}: done ({len(idx.chunks)} chunks, {time.time() - t0:.0f}s)", flush=True)

    with open(OUT / "results.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]))
        w.writeheader(); w.writerows(rows)

    summary = {}
    for mode in MODES:
        r = [x for x in rows if x["mode"] == mode]
        s = {"questions": len(r), "accuracy": round(sum(x["correct"] for x in r) / len(r), 3)}
        if mode != "closed_book":
            s["retrieval_hit_rate"] = round(sum(x["retrieval_hit"] for x in r) / len(r), 3)
            got = [x for x in r if x["retrieval_hit"]]
            s["accuracy_when_retrieved"] = round(sum(x["correct"] for x in got) / max(1, len(got)), 3)
        summary[mode] = s
    summary["_meta"] = {"companies": len(tickers) - len(skipped), "skipped": skipped, "top_k": K, "seconds": round(time.time() - t0)}
    (OUT / "summary.json").write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    args = [a for a in sys.argv[1:] if not a.startswith("--modes=")]
    for a in sys.argv[1:]:
        if a.startswith("--modes="):
            MODES = a.split("=", 1)[1].split(",")
    main(args or TICKERS)
