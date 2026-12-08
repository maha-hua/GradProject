"""
One entry point for every experiment.

  python run.py --exp stage_a --dataset medical --split valid --limit_docs 5
  python run.py --exp exp4    --dataset legal   --split test

  --exp        stage_a | exp1 | exp2 | exp3 | exp3b | exp4 | exp5
  --dataset    medical | legal
  --split      train | valid | test   (train and valid = development; test = final results only)
  --model      qwen | glimmer | deepseek: the model of a single-agent experiment (stage_a, exp1, exp2, exp3,
               exp3b). Without it: stage_a and exp3 run both agents of base.yaml, the others run best_single.
  --limit_docs only the first N documents (pilot / quick tests)
  --mock       fake models, zero cost (tests the pipeline only)
  --shared     GradProject-shared folder, where the data is   (default: the Colab path)
  --results    GradProject-v1.1/results folder                 (default: the Colab path)
Run the same command again after a crash: finished tasks are skipped.
"""
import argparse
import importlib
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from core.context import build_context               # noqa: E402
from core.io import Runner, load_config, result_dir, stage_a_path  # noqa: E402

DRIVE = "/content/drive/MyDrive"
SHARED = os.path.join(DRIVE, "GradProject-shared")
RESULTS = os.path.join(DRIVE, "GradProject-v1.1", "results")
EXPS = {"stage_a": "experiments.stage_a", "exp1": "experiments.exp1_gold", "exp2": "experiments.exp2_full",
        "exp3": "experiments.exp3_single", "exp3b": "experiments.exp3b_research",
        "exp4": "experiments.exp4_multi", "exp5": "experiments.exp5_multi_research"}


SINGLE = ("stage_a", "exp1", "exp2", "exp3", "exp3b")


def model_overrides(exp, model):
    """The settings that make a single-agent experiment run with `model` (nothing else changes)."""
    if exp not in SINGLE:
        raise SystemExit(f"--model is for the single-agent experiments {SINGLE}; {exp} uses the agents of base.yaml")
    return {"best_single": model, "agents": [model]}


def main(argv=None, overrides=None):
    p = argparse.ArgumentParser()
    p.add_argument("--exp", required=True, choices=list(EXPS))
    p.add_argument("--dataset", required=True, choices=["medical", "legal"])
    p.add_argument("--split", default="valid", choices=["train", "valid", "test"])
    p.add_argument("--model", default=None, help="the model of a single-agent experiment (a name from base.yaml)")
    p.add_argument("--limit_docs", type=int, default=None)
    p.add_argument("--items", default=None, help="comma-separated item ids (debugging only)")
    p.add_argument("--mock", action="store_true")
    p.add_argument("--shared", default=SHARED)
    p.add_argument("--results", default=RESULTS)
    p.add_argument("--concurrency", type=int, default=None)
    a = p.parse_args(argv)

    if a.mock:                       # mock runs never touch the real results
        a.results = os.path.join(a.results, "_mock")
    overrides = dict(overrides or {})
    if a.model:
        overrides.update(model_overrides(a.exp, a.model))
        known = list(load_config(a.dataset)["models"])
        if a.model not in known:
            raise SystemExit(f"unknown model {a.model!r}: choose one of {known}")
    ctx = build_context(a.dataset, a.shared, a.results, mock=a.mock, overrides=overrides or None)
    tasks = ctx.loader.tasks(a.split, limit_docs=a.limit_docs, item_ids=a.items.split(",") if a.items else None)
    print(f"{a.exp} | {a.dataset} | {a.split} | {len(tasks)} tasks | version {ctx.cfg['version']} "
          f"| config {ctx.cfg['config_hash']}{' | MOCK' if a.mock else ''}")
    ctx.retriever.prepare({t.doc.doc_id: t.doc for t in tasks}.values())

    mod = importlib.import_module(EXPS[a.exp])
    meta = {"exp": a.exp, "dataset": a.dataset, "split": a.split, "limit_docs": a.limit_docs, "mock": a.mock}
    summaries = []
    if a.exp == "stage_a":
        for name in ctx.agent_names:
            out = stage_a_path(ctx.stage_root, a.dataset, a.split, name)
            summaries.append(Runner(out, ctx.cfg, a.concurrency, meta=meta | {"variant": name})
                             .run(tasks, mod.make_fn(ctx, name)))
    else:
        for variant, fn in mod.build(ctx, a.split):
            out = os.path.join(result_dir(a.results, a.dataset, a.exp, a.split, variant), "predictions.jsonl")
            summaries.append(Runner(out, ctx.cfg, a.concurrency, meta=meta | {"variant": variant}).run(tasks, fn))
    return summaries


if __name__ == "__main__":
    main()
