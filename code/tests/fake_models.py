"""
Stand-ins for the two search models, so the 'bge' code path can be tested without downloading anything.
They are deterministic and only as smart as word overlap. Never used in a real run.
"""
import hashlib
import re
import sys
import types

import numpy as np

DIM = 64


def _vec(text):
    v = np.zeros(DIM)
    for w in re.findall(r"[a-z0-9]+", text.lower()):
        h = int(hashlib.md5(w.encode()).hexdigest(), 16)
        v[h % DIM] += 1.0 + (h >> 8) % 3
    n = np.linalg.norm(v)
    return v / n if n else v


class SentenceTransformer:
    def __init__(self, name):
        self.name = name

    def encode(self, texts, normalize_embeddings=True, batch_size=32, show_progress_bar=False):
        return np.vstack([_vec(t) for t in texts])


class CrossEncoder:
    def __init__(self, name):
        self.name = name

    def predict(self, pairs):
        out = []
        for q, t in pairs:
            a, b = set(re.findall(r"[a-z0-9]+", q.lower())), re.findall(r"[a-z0-9]+", t.lower())
            out.append(sum(w in a for w in b) / (len(b) or 1) + len(t) * 1e-6)
        return np.array(out)


def install():
    """Make `from sentence_transformers import ...` return the stand-ins."""
    m = types.ModuleType("sentence_transformers")
    m.SentenceTransformer, m.CrossEncoder = SentenceTransformer, CrossEncoder
    sys.modules["sentence_transformers"] = m
    from retrieval import models
    models.clear()
