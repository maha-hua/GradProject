"""
RAG part (as in Das et al., Fig. 4-5), the same for every experiment and both datasets:
  1. Chunking   : consecutive units of the same section, at most `chunk_size` units
  2. Embedding  : BAAI/bge-large-en-v1.5        (tfidf = no-download fallback for tests)
  3. Retrieval  : top `k_candidates` chunks by cosine similarity
  4. Re-ranking : cross-encoder BAAI/bge-reranker-base keeps the best `top_k` chunks
Chunks are returned in document order. Every unit is shown as "[S{uid}] text".
"""
import threading

import numpy as np

BGE_QUERY_PREFIX = "Represent this sentence for searching relevant passages: "


def make_chunks(doc, chunk_size=4):
    chunks, cur, cur_sec = [], [], object()
    for u in doc.units:
        if cur and (u.section != cur_sec or len(cur) >= chunk_size):
            chunks.append(cur)
            cur = []
        cur.append(u)
        cur_sec = u.section
    if cur:
        chunks.append(cur)
    return [{"cid": i, "ids": [u.uid for u in c], "text": " ".join(u.text for u in c),
             "render": "\n".join(f"[S{u.uid}] {u.text}" for u in c)} for i, c in enumerate(chunks)]


def render_chunks(chunks):
    return "\n---\n".join(c["render"] for c in sorted(chunks, key=lambda c: c["cid"]))


def render_units(doc, uids):
    m = doc.unit_map()
    return "\n".join(f"[S{i}] {m[i].text}" for i in sorted(uids) if i in m)


def render_document(doc):
    return "\n".join(f"[S{u.uid}] {u.text}" for u in doc.units)


def chunk_uids(chunks):
    return sorted({i for c in chunks for i in c["ids"]})


class Retriever:
    def __init__(self, cfg):
        r = cfg["retrieval"]
        self.kind, self.chunk_size = r["kind"], r["chunk_size"]
        self.k_candidates, self.top_k = r["k_candidates"], r["top_k"]
        self.lock = threading.Lock()          # models are shared by all worker threads
        self._chunks, self._index = {}, {}
        self.reranker = None
        if self.kind == "bge":
            from sentence_transformers import CrossEncoder, SentenceTransformer
            self.encoder = SentenceTransformer(r["embed_model"])
            if r.get("use_rerank", True):
                self.reranker = CrossEncoder(r["rerank_model"])

    # ---------- per-document index ----------
    def chunks(self, doc):
        if doc.doc_id not in self._chunks:
            self._chunks[doc.doc_id] = make_chunks(doc, self.chunk_size)
        return self._chunks[doc.doc_id]

    def _idx(self, doc):
        if doc.doc_id in self._index:
            return self._index[doc.doc_id]
        texts = [c["text"] for c in self.chunks(doc)]
        if self.kind == "bge":
            idx = ("bge", self.encoder.encode(texts, normalize_embeddings=True, batch_size=32,
                                              show_progress_bar=False))
        else:
            from sklearn.feature_extraction.text import TfidfVectorizer
            vec = TfidfVectorizer(stop_words="english", ngram_range=(1, 2), sublinear_tf=True).fit(texts)
            idx = ("tfidf", vec, vec.transform(texts))
        self._index[doc.doc_id] = idx
        return idx

    def prepare(self, docs):
        """Embed all documents once, before the threads start (faster, and avoids GPU contention)."""
        for d in docs:
            with self.lock:
                self._idx(d)

    # ---------- search ----------
    def _scores(self, doc, query):
        idx = self._idx(doc)
        if idx[0] == "bge":
            q = self.encoder.encode([BGE_QUERY_PREFIX + query], normalize_embeddings=True)[0]
            return idx[1] @ q
        return (idx[2] @ idx[1].transform([query]).T).toarray().ravel()

    def _rerank(self, query, chunks):
        if self.reranker is None or len(chunks) <= 1:
            return chunks
        s = self.reranker.predict([(query, c["text"]) for c in chunks])
        return [chunks[i] for i in np.argsort(-np.asarray(s))]

    def retrieve(self, doc, query, k=None):
        """Top-k chunks for `query` (embedding search -> re-rank), in document order."""
        k = k or self.top_k
        with self.lock:
            allc = self.chunks(doc)
            sc = self._scores(doc, query)
            cand = [allc[i] for i in np.argsort(-sc)[: self.k_candidates]]
            if self.reranker is None:          # no re-ranker: keep the similarity order
                ranked = cand
            else:
                ranked = self._rerank(query, cand)
        return sorted(ranked[:k], key=lambda c: c["cid"])

    def rerank_pool(self, query, chunks, k=None):
        """Re-rank a given pool of chunks (e.g. the union of two agents' chunks, case 3c)."""
        k = k or self.top_k
        uniq = list({c["cid"]: c for c in chunks}.values())
        with self.lock:
            if self.reranker is None:          # tfidf fallback: rank the pool by similarity
                ranked = sorted(uniq, key=lambda c: -_overlap(query, c["text"]))
            else:
                ranked = self._rerank(query, uniq)
        return sorted(ranked[:k], key=lambda c: c["cid"])


def _overlap(q, t):
    qs = set(q.lower().split())
    return len(qs & set(t.lower().split())) / (len(qs) or 1)
