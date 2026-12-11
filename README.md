# SEC 10-K Question Answering with Retrieval-Augmented Generation (RAG)

Asks a small local LLM factual questions about companies' latest annual reports
(10-Ks) and measures, against ground truth, how much retrieval helps. Everything
runs locally with [Ollama](https://ollama.com): `nomic-embed-text` for embeddings,
`gemma3:4b` for answers. No API keys.

## Results (29 large-cap companies, 86 questions, run 2026-12-11)

Questions: each company's revenue, net income and total assets for the fiscal
year in its latest 10-K. Ground truth is the XBRL value tagged in that same
filing (SEC `companyfacts` API). An answer counts as correct within 1%.

| Setup | Answer accuracy | Retrieval hit rate* |
|---|---|---|
| LLM alone (closed book) | 0.0% | n/a |
| RAG, BM25 keyword retrieval | 40.7% | 48.8% |
| RAG, dense embeddings | 64.0% | 84.9% |
| RAG, hybrid (BM25 + dense, reciprocal rank fusion) | 58.1% | 76.7% |
| **RAG, hybrid + financial query expansion** | **69.8%** | **97.7%** |

\* share of questions where at least one of the top 6 retrieved chunks contains the reported figure.

What the numbers say:
- A 4B-parameter model cannot recall exact financials (0/86), but with the right
  excerpts it answers about 7 in 10 exactly.
- Plain hybrid retrieval was worse than dense alone because BM25 dragged in
  chunks that repeat question words ("total", "fiscal year") but not the figure.
- Expanding the query with how statements actually label line items ("total net
  sales", "consolidated balance sheets") fixed retrieval: the right number is in
  the context for 84 of 86 questions. Total assets improved most (9 → 17 of 29 correct).
- The remaining misses are generation errors: the small model picks the prior-year
  column, reads a segment subtotal, or ignores the answer format (10 of 86).
  A larger model or column-aware table parsing is the next step.

XOM was skipped: its latest 10-K is outside EDGAR's "recent filings" window.

## How it works

1. **Ingest** (`rag/edgar.py`): finds each company's latest 10-K through EDGAR's
   submissions API, converts the HTML to text while keeping table cells separated,
   and pulls the matching XBRL facts for scoring.
2. **Index** (`rag/retrieval.py`): ~1,200-character chunks with overlap
   (200–840 per filing), an in-house BM25, and normalized `nomic-embed-text` vectors
   cached to disk. Retrieval is filtered to the company asked about.
3. **Retrieve**: BM25, dense cosine similarity, or both fused with reciprocal rank
   fusion, optionally after domain query expansion.
4. **Answer** (`rag/qa.py`): the top 6 chunks go to `gemma3:4b` at temperature 0
   with instructions to answer in millions and cite the excerpt used.
5. **Evaluate** (`run.py`): parses the answer and scores it against XBRL, and
   checks retrieval separately so retrieval and generation errors can be told apart.

## Run it

```bash
ollama pull nomic-embed-text && ollama pull gemma3:4b
python -m venv .venv && .venv/bin/pip install -r requirements.txt
.venv/bin/python -m pytest -q      # unit tests
.venv/bin/python run.py            # full experiment, ~12 min on an M-series Mac
.venv/bin/python run.py AAPL MSFT --modes=closed_book,hybrid_qe
```

With Docker (Ollama stays on the host):

```bash
docker build -t sec-filings-rag .
docker run --rm sec-filings-rag python -m pytest -q
docker run --rm --add-host=host.docker.internal:host-gateway sec-filings-rag
```

CI runs the tests on Linux and inside the Docker image on every push.

Outputs: `output/summary.json` and `output/results.csv` (every question, answer and score).
