"""
Builds the search index (the bge embeddings) of every test document once, and saves it in data/index/,
so the online demo does not have to embed a document while the committee waits.

    python demo/build_index.py

The embeddings are exactly what the search would compute itself: the same model, the same pieces of text
(the retriever's own cutting), in full precision. Each file is named by the fingerprint the search already
uses for its cache (code/retrieval/models.py: model + MD5 of the texts), so a file is used only when the text
of the document and the search settings are the same; anything else is computed live as before.
"""
import hashlib
import os
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

import engine as E                      # noqa: E402
from retrieval import models            # noqa: E402

OUT = os.path.join(HERE, "data", "index")


def key_of(texts):
    return hashlib.md5("␞".join(texts).encode("utf-8")).hexdigest()


def main():
    eng = E.Engine(mock=False, warm_up=False)
    os.makedirs(OUT, exist_ok=True)
    t0, n = time.time(), 0
    for ds in eng.S["datasets"]:
        r = eng._retriever(ds)
        docs = {t.doc.doc_id: t.doc for t in eng._tasks[ds].values()}
        for d in docs.values():
            texts = r._search_texts(r._view(d))
            path = os.path.join(OUT, key_of(texts) + ".npy")
            if not os.path.exists(path):
                np.save(path, np.asarray(models.embeddings(r.embed_model, texts), dtype=np.float32))
            n += 1
            print(f"{ds} {d.doc_id}: {len(texts)} pieces | {n} done | {time.time() - t0:.0f} s", flush=True)


if __name__ == "__main__":
    main()
