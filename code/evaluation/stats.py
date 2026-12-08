"""
Paired comparison of two experiments on the SAME tasks.

  python evaluation/stats.py --dataset medical --split test --a exp3/qwen --b exp4/multi

  - McNemar test on per-task exact-match correctness (are the two error patterns different?)
  - Bootstrap 95% CI of the accuracy difference, resampling DOCUMENTS (tasks of one document stay together)

OLD ENTRY POINT. Kept only because tests/test_smoke.py uses it. It reads `final_answer` exactly as saved,
WITHOUT the two fixed rules of evaluation/rules.py, so its numbers are not the numbers of any step and must
not be quoted next to them. Every step uses evaluation/paired.py and its own stepX.py instead.
"""
import argparse
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from data.base import load_dataset      # noqa: E402
from core.io import load_config, read_jsonl, result_dir   # noqa: E402
from evaluation.metrics import is_correct       # noqa: E402

DRIVE = "/content/drive/MyDrive"


def mcnemar(b, c):
    """b = A right & B wrong, c = A wrong & B right. Exact binomial test (two-sided)."""
    from math import comb
    n = b + c
    if n == 0:
        return 1.0
    k = min(b, c)
    p = sum(comb(n, i) for i in range(0, k + 1)) / 2 ** n
    return min(1.0, 2 * p)


def compare(dataset, split, a, b, shared, results, n_boot=2000, seed=0):
    print("NOTE: evaluation/stats.py compares the answers BEFORE the two fixed rules. The steps use "
          "evaluation/paired.py; do not report these numbers beside a step's numbers.")
    loader = load_dataset(load_config(dataset), shared)
    tasks = {t.key: t for t in loader.tasks(split)}

    def load(tag):
        exp, variant = tag.split("/")
        recs = read_jsonl(os.path.join(result_dir(results, dataset, exp, split, variant), "predictions.jsonl"))
        return {f"{r['doc_id']}|{r['item_id']}": r["final_answer"] for r in recs}

    A, B = load(a), load(b)
    keys = sorted(set(A) & set(B) & set(tasks))
    ok_a, ok_b, docs = [], [], []
    for k in keys:
        t = tasks[k]
        g = loader.gold_answer(t)
        if g is None:
            continue
        ok_a.append(is_correct(A[k], g, t.item)); ok_b.append(is_correct(B[k], g, t.item)); docs.append(t.doc.doc_id)
    ok_a, ok_b, docs = np.array(ok_a), np.array(ok_b), np.array(docs)
    b_ = int(np.sum(ok_a & ~ok_b)); c_ = int(np.sum(~ok_a & ok_b))
    rng = np.random.default_rng(seed)
    ud = np.unique(docs)
    idx = {d: np.where(docs == d)[0] for d in ud}
    diffs = []
    for _ in range(n_boot):
        s = np.concatenate([idx[d] for d in rng.choice(ud, len(ud), replace=True)])
        diffs.append(ok_b[s].mean() - ok_a[s].mean())
    res = {"a": a, "b": b, "n_tasks": len(ok_a), "acc_a": round(ok_a.mean(), 4), "acc_b": round(ok_b.mean(), 4),
           "diff_b_minus_a": round(ok_b.mean() - ok_a.mean(), 4),
           "ci95": [round(float(np.percentile(diffs, 2.5)), 4), round(float(np.percentile(diffs, 97.5)), 4)],
           "a_right_b_wrong": b_, "a_wrong_b_right": c_, "mcnemar_p": round(mcnemar(b_, c_), 5)}
    return res


def main(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument("--dataset", required=True)
    p.add_argument("--split", default="test")
    p.add_argument("--a", required=True, help="exp/variant, e.g. exp3/qwen")
    p.add_argument("--b", required=True, help="exp/variant, e.g. exp4/multi")
    p.add_argument("--shared", default=os.path.join(DRIVE, "GradProject-shared"))
    p.add_argument("--results", default=os.path.join(DRIVE, "GradProject-v1.1", "results"))
    p.add_argument("--mock", action="store_true")
    a = p.parse_args(argv)
    if a.mock:
        a.results = os.path.join(a.results, "_mock")
    r = compare(a.dataset, a.split, a.a, a.b, a.shared, a.results)
    for k, v in r.items():
        print(f"{k:18s} {v}")
    return r


if __name__ == "__main__":
    main()
