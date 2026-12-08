"""
The search models are big, so they are loaded once and shared by every Retriever in the same run
(the search tests build one Retriever per test). Embeddings of a document are also kept.
"""
import hashlib

_ENCODERS, _RERANKERS, _EMBEDDINGS = {}, {}, {}


def encoder(name):
    if name not in _ENCODERS:
        from sentence_transformers import SentenceTransformer
        _ENCODERS[name] = SentenceTransformer(name)
    return _ENCODERS[name]


def reranker(name):
    if name not in _RERANKERS:
        from sentence_transformers import CrossEncoder
        _RERANKERS[name] = CrossEncoder(name)
    return _RERANKERS[name]


def embeddings(name, texts):
    """Embeddings of the pieces of one document (same call as v1.0, so the numbers are identical)."""
    key = (name, hashlib.md5("\u241e".join(texts).encode("utf-8")).hexdigest())
    if key not in _EMBEDDINGS:
        _EMBEDDINGS[key] = encoder(name).encode(texts, normalize_embeddings=True, batch_size=32,
                                                show_progress_bar=False)
    return _EMBEDDINGS[key]


def clear():
    _ENCODERS.clear(); _RERANKERS.clear(); _EMBEDDINGS.clear()
