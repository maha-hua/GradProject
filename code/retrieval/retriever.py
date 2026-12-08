"""
The search pipeline (as in Das et al., Fig. 4-5, adapted to a checklist task — decision 7).
The same pipeline serves every experiment and both datasets; the settings decide what it does.

  1. Pieces      : the document is cut into pieces that are searched
                   unit: chunk    -> chunks of `chunk_size` sentences (v1.0)
                   unit: sentence -> every sentence is its own piece ("search small")
  2. Candidates  : the `k_candidates` pieces closest in MEANING to the query (BAAI/bge-large-en-v1.5)
                   keyword_search: true -> also ranked by KEYWORDS (BM25); the two rankings are fused (RRF)
                   mmr_lambda: 0..1     -> optional: avoid near-duplicate candidates (MMR)
  3. Re-ranking  : a cross-encoder re-orders the candidates
  4. Selection   : best pieces first, up to `top_k` pieces
                   neighbors: n   -> each chosen piece brings n sentences before and after it, from the
                                     same section ("return big")
                   max_units: m   -> never show the model more than m sentences
  5. Output      : text blocks in document order, every sentence shown as "[S{uid}] text"

With the default settings (unit: chunk, chunk_size: 4, no keywords, neighbors: 0) the result is exactly
the v1.0 retriever; tests/test_retrieval.py checks this against retrieval/legacy_v10.py.
"""
import re
import threading

import numpy as np

from . import models
from .chunks import is_heading, make_chunks, passages_from_positions, passages_from_uids
from .fusion import rrf
from .keyword import BM25

BGE_QUERY_PREFIX = "Represent this sentence for searching relevant passages: "
DEFAULTS = {"unit": "chunk", "chunk_size": 4, "keyword_search": False, "rrf_k": 60, "mmr_lambda": None,
            "use_rerank": True, "neighbors": 0, "max_units": None, "section_in_text": False,
            "skip_headings": False}


def _section_name(section):
    """'["Methods", "Randomisation"]' -> 'Methods, Randomisation'."""
    return re.sub(r"[\[\]'\"]", "", str(section or "")).strip()


class Retriever:
    def __init__(self, cfg):
        r = {**DEFAULTS, **cfg["retrieval"]}
        self.settings = r
        self.kind = r["kind"]                                   # bge | tfidf (tfidf = tests, no download)
        self.chunk_size = 1 if r["unit"] == "sentence" else r["chunk_size"]
        self.k_candidates, self.top_k = r["k_candidates"], r["top_k"]
        self.keyword_search, self.rrf_k, self.mmr_lambda = r["keyword_search"], r["rrf_k"], r["mmr_lambda"]
        self.neighbors, self.max_units = int(r["neighbors"] or 0), r["max_units"]
        self.section_in_text = r["section_in_text"]
        self.skip_headings = bool(r["skip_headings"])           # true = section titles are not searched and not shown
        self._views = {}
        # passages (merged runs of sentences) instead of fixed chunks
        self.passage_mode = r["unit"] == "sentence" or self.neighbors > 0 or self.max_units is not None
        self.lock = threading.Lock()                            # models are shared by all worker threads
        self._chunks, self._index, self._bm25, self._pos = {}, {}, {}, {}
        self.encoder = self.reranker = None
        if self.kind == "bge":
            self.embed_model = r["embed_model"]
            self.encoder = models.encoder(self.embed_model)
            if r["use_rerank"]:
                self.reranker = models.reranker(r["rerank_model"])

    # ------------------------------------------------------------------ pieces of one document
    def _view(self, doc):
        """The document the search works on: the same document, without its section titles when skip_headings is on."""
        if not self.skip_headings:
            return doc
        if doc.doc_id not in self._views:
            self._views[doc.doc_id] = type(doc)(doc_id=doc.doc_id, doc_type=doc.doc_type,
                                                units=[u for u in doc.units if not is_heading(u)])
        return self._views[doc.doc_id]

    def chunks(self, doc):
        doc = self._view(doc)
        if doc.doc_id not in self._chunks:
            self._chunks[doc.doc_id] = make_chunks(doc, self.chunk_size)
        return self._chunks[doc.doc_id]

    def _search_texts(self, doc):
        if not self.section_in_text:
            return [c["text"] for c in self.chunks(doc)]
        sec = {u.uid: _section_name(u.section) for u in doc.units}
        return [(sec[c["ids"][0]] + ": " if sec[c["ids"][0]] else "") + c["text"] for c in self.chunks(doc)]

    def _idx(self, doc):
        if doc.doc_id in self._index:
            return self._index[doc.doc_id]
        texts = self._search_texts(doc)
        if self.kind == "bge":
            idx = ("bge", models.embeddings(self.embed_model, texts))
        else:
            from sklearn.feature_extraction.text import TfidfVectorizer
            vec = TfidfVectorizer(stop_words="english", ngram_range=(1, 2), sublinear_tf=True).fit(texts)
            idx = ("tfidf", vec, vec.transform(texts))
        self._index[doc.doc_id] = idx
        return idx

    def _keywords(self, doc):
        if doc.doc_id not in self._bm25:
            self._bm25[doc.doc_id] = BM25(self._search_texts(doc))
        return self._bm25[doc.doc_id]

    def prepare(self, docs):
        """Embed all documents once, before the threads start (faster, and avoids GPU contention)."""
        for d in docs:
            with self.lock:
                self._idx(self._view(d))

    # ------------------------------------------------------------------ steps
    def _scores(self, doc, query):
        idx = self._idx(doc)
        if idx[0] == "bge":
            q = self.encoder.encode([BGE_QUERY_PREFIX + query], normalize_embeddings=True)[0]
            return idx[1] @ q
        return (idx[2] @ idx[1].transform([query]).T).toarray().ravel()

    def _similarity(self, doc, pool):
        idx = self._idx(doc)
        if idx[0] == "bge":
            e = idx[1][pool]
            return e @ e.T
        x = idx[2][pool]
        return (x @ x.T).toarray()

    def _mmr(self, doc, order, sc):
        """Keep k_candidates pieces that are relevant AND different from each other."""
        pool = [int(i) for i in order[: 2 * self.k_candidates]]
        sim, lam = self._similarity(doc, pool), float(self.mmr_lambda)
        chosen, left = [], list(range(len(pool)))
        while left and len(chosen) < self.k_candidates:
            best = max(left, key=lambda j: lam * sc[pool[j]] - (1 - lam) * (max(sim[j][c] for c in chosen)
                                                                            if chosen else 0.0))
            chosen.append(best)
            left.remove(best)
        return [pool[j] for j in chosen]

    def _candidates(self, doc, query):
        sc = self._scores(doc, query)
        order = np.argsort(-sc)
        if self.keyword_search:
            kw = self._keywords(doc).scores(query)
            kw_order = [int(i) for i in np.argsort(-kw, kind="stable") if kw[i] > 0]
            order = rrf([order, kw_order], k=self.rrf_k)
        if self.mmr_lambda is not None:
            return self._mmr(doc, order, sc), sc
        return [int(i) for i in order[: self.k_candidates]], sc

    def _rerank(self, query, chunks):
        """Returns (chunks best first, their scores or None)."""
        if self.reranker is None or len(chunks) <= 1:
            return chunks, None
        s = np.asarray(self.reranker.predict([(query, c["text"]) for c in chunks]))
        order = np.argsort(-s)
        return [chunks[i] for i in order], [float(s[i]) for i in order]

    def _positions(self, doc):
        if doc.doc_id not in self._pos:
            self._pos[doc.doc_id] = {u.uid: i for i, u in enumerate(doc.units)}
        return self._pos[doc.doc_id]

    def _select(self, doc, ranked, k):
        """Best pieces first; each brings its neighbours; stop at k pieces or when max_units is full."""
        pos, units, chosen, seeds = self._positions(doc), doc.units, [], []
        seen = set()
        for c in ranked:
            if len(seeds) >= k:
                break
            base = [pos[i] for i in c["ids"]]
            need = [p for p in base if p not in seen]
            if self.max_units is not None and len(seen) + len(need) > self.max_units:
                break                                             # no room left for this piece itself
            around = []
            for d in range(1, self.neighbors + 1):                # nearest neighbours first
                for p, edge in ((base[0] - d, base[0]), (base[-1] + d, base[-1])):
                    if 0 <= p < len(units) and units[p].section == units[edge].section:
                        around.append(p)
            for p in need + around:
                if p in seen:
                    continue
                if self.max_units is not None and len(seen) >= self.max_units:
                    break
                seen.add(p)
                chosen.append(p)
            seeds.append(c["cid"])
        return passages_from_positions(doc, chosen), seeds

    # ------------------------------------------------------------------ search
    def retrieve_detailed(self, doc, query, k=None):
        """The text blocks plus what the search tests need (which pieces were picked, best score)."""
        k = k or self.top_k
        doc = self._view(doc)
        with self.lock:
            allc = self.chunks(doc)
            cand_idx, sc = self._candidates(doc, query)
            cand = [allc[i] for i in cand_idx]
            ranked, scores = self._rerank(query, cand)
            top = scores[0] if scores else (float(sc[cand_idx[0]]) if cand_idx else None)
            if not self.passage_mode:                             # v1.0: the k best chunks, as they are
                kept = ranked[:k]
                return {"chunks": sorted(kept, key=lambda c: c["cid"]), "seeds": [c["cid"] for c in kept],
                        "top_score": top}
            blocks, seeds = self._select(doc, ranked, k)
            return {"chunks": blocks, "seeds": seeds, "top_score": top}

    def retrieve_multi(self, doc, queries, k=None):
        """Several queries for ONE question (one per answer option). Each query is searched and re-ranked on its
        own; the rankings are fused (RRF), so every query gets its share; then the usual selection and the usual
        sentence budget apply. With one query this is exactly retrieve_detailed."""
        queries = list(dict.fromkeys(q.strip() for q in queries if q and q.strip()))
        if len(queries) <= 1:
            return self.retrieve_detailed(doc, queries[0] if queries else "", k)
        k = k or self.top_k
        doc = self._view(doc)
        with self.lock:
            allc = self.chunks(doc)
            rankings, top = [], None
            for q in queries:
                cand_idx, sc = self._candidates(doc, q)
                ranked, scores = self._rerank(q, [allc[i] for i in cand_idx])
                rankings.append([c["cid"] for c in ranked])
                best = scores[0] if scores else (float(sc[cand_idx[0]]) if cand_idx else None)
                top = best if top is None or (best is not None and best > top) else top
            fused = [allc[i] for i in rrf(rankings, k=self.rrf_k)]
            if not self.passage_mode:
                kept = fused[:k]
                return {"chunks": sorted(kept, key=lambda c: c["cid"]), "seeds": [c["cid"] for c in kept],
                        "top_score": top}
            blocks, seeds = self._select(doc, fused, k)
            return {"chunks": blocks, "seeds": seeds, "top_score": top}

    def retrieve(self, doc, query, k=None):
        """Text blocks for `query`, in document order."""
        return self.retrieve_detailed(doc, query, k)["chunks"]

    def restore(self, doc, saved):
        """Rebuild text blocks saved as [{"cid":.., "ids":[..]}] (Stage A files).

        Under the lock like every other entry point: `_view` and `chunks` fill the shared `_views` and
        `_chunks` caches, and this is called from the worker threads (core/io.chunks_from_json)."""
        with self.lock:
            doc = self._view(doc)
            if not self.passage_mode:
                allc = self.chunks(doc)
                return [allc[c["cid"]] for c in saved]
            return [b for c in saved for b in passages_from_uids(doc, c["ids"])]
