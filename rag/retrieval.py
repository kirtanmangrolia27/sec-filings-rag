"""Chunking, BM25, dense embeddings (Ollama) and reciprocal rank fusion."""
import os
import math
import re
from collections import Counter

import numpy as np
import requests

OLLAMA = os.environ.get("OLLAMA_HOST", "http://localhost:11434")
EMBED_MODEL = "nomic-embed-text"
TOKEN = re.compile(r"[a-z0-9]+(?:[.,][0-9]+)*")


def chunk(text, size=1200, overlap=200):
    """Split on line boundaries into ~size-character chunks with overlap."""
    lines, chunks, cur = text.split("\n"), [], ""
    for line in lines:
        while len(line) > size:  # very long table rows
            head, line = line[:size], line[size - overlap:]
            if cur:
                chunks.append(cur); cur = cur[-overlap:]
            chunks.append(head)
        if len(cur) + len(line) + 1 > size and cur:
            chunks.append(cur)
            cur = cur[-overlap:]
        cur = (cur + "\n" + line) if cur else line
    if cur.strip():
        chunks.append(cur)
    return chunks


def tokenize(s):
    return TOKEN.findall(s.lower())


class BM25:
    def __init__(self, docs, k1=1.5, b=0.75):
        self.k1, self.b = k1, b
        self.tf = [Counter(tokenize(d)) for d in docs]
        self.len = np.array([sum(t.values()) for t in self.tf], dtype=float)
        self.avg = self.len.mean() if len(docs) else 0.0
        df = Counter(w for t in self.tf for w in t)
        n = len(docs)
        self.idf = {w: math.log(1 + (n - c + 0.5) / (c + 0.5)) for w, c in df.items()}

    def scores(self, query):
        q = tokenize(query)
        out = np.zeros(len(self.tf))
        for i, tf in enumerate(self.tf):
            s = 0.0
            for w in q:
                f = tf.get(w)
                if f:
                    s += self.idf[w] * f * (self.k1 + 1) / (f + self.k1 * (1 - self.b + self.b * self.len[i] / self.avg))
            out[i] = s
        return out


def embed(texts, prefix="search_document: ", batch=64):
    vecs = []
    for i in range(0, len(texts), batch):
        r = requests.post(f"{OLLAMA}/api/embed", json={"model": EMBED_MODEL,
                          "input": [prefix + t for t in texts[i:i + batch]]}, timeout=600)
        r.raise_for_status()
        vecs.extend(r.json()["embeddings"])
    m = np.asarray(vecs, dtype=np.float32)
    return m / np.linalg.norm(m, axis=1, keepdims=True)


def rrf(rankings, k=60):
    """Reciprocal rank fusion of several ranked id lists."""
    score = Counter()
    for ranked in rankings:
        for r, idx in enumerate(ranked):
            score[idx] += 1.0 / (k + r + 1)
    return [i for i, _ in score.most_common()]


# Financial statement line items are named differently from how people ask about them.
EXPANSIONS = {
    "revenue": "total net sales revenues total revenue net revenues consolidated statements of operations",
    "net income": "net income net earnings attributable consolidated statements of operations",
    "total assets": "total assets consolidated balance sheets total liabilities and shareholders equity",
}


def expand_query(q):
    ql = q.lower()
    extra = [v for k, v in EXPANSIONS.items() if k in ql]
    return q + (" " + " ".join(extra) if extra else "")


class Index:
    """Per-filing index so retrieval is filtered to the company asked about."""

    def __init__(self, text, vectors=None):
        self.chunks = chunk(text)
        self.bm25 = BM25(self.chunks)
        self.vecs = vectors if vectors is not None else embed(self.chunks)

    def search(self, query, mode="hybrid", k=6):
        if mode == "hybrid_qe":  # hybrid retrieval with domain query expansion
            query, mode = expand_query(query), "hybrid"
        if mode in ("bm25", "hybrid"):
            bm = list(np.argsort(-self.bm25.scores(query))[:50])
        if mode in ("dense", "hybrid"):
            qv = embed([query], prefix="search_query: ")[0]
            de = list(np.argsort(-(self.vecs @ qv))[:50])
        ranked = bm if mode == "bm25" else de if mode == "dense" else rrf([bm, de])
        return [int(i) for i in ranked[:k]]
