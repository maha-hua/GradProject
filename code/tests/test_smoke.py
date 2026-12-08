"""
Smoke test: every experiment, both datasets, with the MOCK model (zero cost).
Checks that the pipeline runs end to end and that the output files have the agreed shape.

  python tests/test_smoke.py                                  # synthetic fixtures (anywhere)
  python tests/test_smoke.py --real --limit_docs 3            # real data on Drive, mock model

Every experiment must pass this before a real run.
"""
import argparse
import os
import shutil
import sys
import tempfile

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

import run                                         # noqa: E402
from core.io import raw_runs, read_jsonl           # noqa: E402
from evaluation import evaluate, report, stats     # noqa: E402

REQUIRED = {"dataset", "split", "exp", "doc_id", "item_id", "models", "final_answer", "cited_units", "path",
            "trace", "n_calls", "in_tokens", "out_tokens", "cost_usd", "reused_calls", "version", "config_hash"}
ORDER = ["stage_a", "exp1", "exp2", "exp3", "exp3b", "exp4", "exp5"]


def passages_round(shared, results, a):
    """The same experiments with sentence search + neighbours (the setting the search tests may choose),
    so that merging, re-search and Stage A files also work with passages."""
    import core.context as cc
    original = cc.load_config

    def patched(dataset, overrides=None):
        o = {"retrieval": {"unit": "sentence", "neighbors": 1, "k_candidates": 12, "top_k": 32, "max_units": 8}}
        return original(dataset, o)

    cc.load_config = patched
    try:
        common = ["--split", "valid", "--mock", "--shared", shared, "--results", results, "--concurrency", "4"]
        if a.real:
            common += ["--limit_docs", str(a.limit_docs)]
        for ds in a.datasets.split(","):
            print(f"\n================ {ds} (sentence search + neighbours) ================")
            for exp in ORDER:
                for s in run.main(["--exp", exp, "--dataset", ds] + common):
                    assert s["errors_now"] == 0, f"{exp} had errors with passages"
            for _, _, f in raw_runs(os.path.join(results, "_mock"), ds, "valid"):
                for r in read_jsonl(f):
                    for key in ("retrieved_uids", "shown_uids"):
                        v = r["trace"].get(key)
                        if isinstance(v, list) and r["exp"] in ("exp3",):
                            assert len(v) <= 8, "sentence budget not respected in an experiment"
    finally:
        cc.load_config = original


def main(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument("--real", action="store_true")
    p.add_argument("--limit_docs", type=int, default=3)
    p.add_argument("--shared", default=run.SHARED)
    p.add_argument("--datasets", default="medical,legal")
    a = p.parse_args(argv)

    tmp = tempfile.mkdtemp(prefix="gp_smoke_")
    if a.real:
        shared = a.shared
    else:
        from tests.make_fixtures import make_all
        shared = make_all(os.path.join(tmp, "shared"))
    results = os.path.join(tmp, "results")
    common = ["--split", "valid", "--mock", "--shared", shared, "--results", results, "--concurrency", "4"]
    if a.real:
        common += ["--limit_docs", str(a.limit_docs)]

    for ds in a.datasets.split(","):
        print(f"\n================ {ds} ================")
        for exp in ORDER:
            summaries = run.main(["--exp", exp, "--dataset", ds] + common)
            for s in summaries:
                assert s["errors_now"] == 0, f"{exp} had errors"
        runs = raw_runs(os.path.join(results, "_mock"), ds, "valid")
        assert runs, "no predictions written"
        for _, _, f in runs:
            recs = read_jsonl(f)
            assert recs, f"empty {f}"
            missing = REQUIRED - set(recs[0])
            assert not missing, f"{f} misses fields {missing}"
        m = evaluate.main(["--dataset", ds, "--split", "valid", "--shared", shared, "--results", results, "--mock"])
        assert len(m) >= 7, f"expected >= 7 evaluated variants, got {len(m)}"
        report.main(["--dataset", ds, "--split", "valid", "--results", results, "--mock"])
        stats.main(["--dataset", ds, "--split", "valid", "--a", "exp3/qwen", "--b", "exp4/multi",
                    "--shared", shared, "--results", results, "--mock"])
        # resume: running again must not redo anything
        s = run.main(["--exp", "exp4", "--dataset", ds] + common)
        assert s[0]["ran_now"] == 0, "resume failed: tasks were run twice"
    passages_round(shared, os.path.join(tmp, "results_passages"), a)
    shutil.rmtree(tmp, ignore_errors=True)
    print("\nSMOKE TEST PASSED")


if __name__ == "__main__":
    main()
