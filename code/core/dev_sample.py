"""
The development sample: documents drawn ONCE from the train split and kept in configs/dev_sample.yaml.
Steps 1 to 4 all run on these same documents, so their results can be compared.

  medical : N pairs of papers (each pair = one protocol + one results paper)  -> 2N documents
  legal   : N contracts
"""
import datetime
import os
import random

import yaml

CODE_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
PATH = os.path.join(CODE_ROOT, "configs", "dev_sample.yaml")
SIZES = {"medical_pairs": 20, "legal_contracts": 120}        # same size as the test split (plan v1.1)


def _read(path):
    if not os.path.exists(path):
        return {}
    with open(path, encoding="utf-8") as f:
        return yaml.safe_load(f) or {}


def draw(dataset, loader, seed, sizes=None):
    """Random document ids from the train split (fixed seed, sorted ids -> the same draw every time)."""
    sizes = sizes or SIZES
    ids = sorted(d.doc_id for d in loader.documents("train") if d.units)
    rnd = random.Random(seed)
    if dataset == "medical":                                  # doc_id = "<pair>_<1 protocol | 2 results>"
        pairs = sorted({i.rsplit("_", 1)[0] for i in ids}, key=lambda p: (len(p), p))
        both = [p for p in pairs if f"{p}_1" in ids and f"{p}_2" in ids]
        chosen = sorted(rnd.sample(both, sizes["medical_pairs"]), key=lambda p: (len(p), p))
        return [f"{p}_{k}" for p in chosen for k in (1, 2)]
    return sorted(rnd.sample(ids, sizes["legal_contracts"]))


def ensure(dataset, loader, seed, path=None, sizes=None):
    """The sample of one dataset. Drawn and saved the first time, only read afterwards (never drawn again)."""
    path = path or PATH
    data = _read(path)
    if dataset not in data:
        data[dataset] = {"documents": draw(dataset, loader, seed, sizes), "seed": seed, "split": "train",
                         "drawn_on": datetime.date.today().isoformat()}
        with open(path, "w", encoding="utf-8") as f:
            f.write("# The development sample. Drawn once from the train split. Do not edit and do not redraw.\n")
            yaml.safe_dump(data, f, sort_keys=False)
    return list(data[dataset]["documents"])


def tasks_of(dataset, loader, seed, path=None, sizes=None, limit_docs=None):
    """All (document x question) tasks of the development sample."""
    docs = ensure(dataset, loader, seed, path, sizes)
    if limit_docs:
        docs = docs[:limit_docs]
    keep = set(docs)
    return [t for t in loader.tasks("train") if t.doc.doc_id in keep]
