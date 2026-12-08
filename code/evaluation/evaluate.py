"""
Evaluate every experiment with the SAME metrics (judgment, evidence, cost).
Nobody evaluates their own run by hand: run this once on all results.

  python evaluation/evaluate.py --dataset medical --split test
  python evaluation/evaluate.py --dataset legal --split valid --exps exp3,exp4

Writes metrics.json next to each predictions.jsonl and prints a summary.
"""
import argparse
import json
import os
import sys
from collections import Counter

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from data.base import load_dataset        # noqa: E402
from core.io import load_config, raw_runs, read_jsonl     # noqa: E402
from evaluation import metrics as M               # noqa: E402

DRIVE = "/content/drive/MyDrive"
SHARED = os.path.join(DRIVE, "GradProject-shared")
RESULTS = os.path.join(DRIVE, "GradProject-v1.1", "results")


def judgment(dataset, rows):
    return M.medical_judgment(rows) if dataset == "medical" else M.legal_judgment(rows)


def evaluate_variant(dataset, loader, tasks, recs):
    rows, ev_rows, missing = [], [], 0
    for r in recs:
        t = tasks.get(f"{r['doc_id']}|{r['item_id']}")
        if t is None:
            missing += 1
            continue
        g = loader.gold_answer(t)
        if g is None:
            continue
        ok = M.is_correct(r["final_answer"], g, t.item)
        rows.append((t, r["final_answer"], g))
        ev_rows.append((t, r, ok))
    main, per_item = judgment(dataset, rows)
    out = {"n_tasks": len(rows), "judgment": main,
           "exact_match_accuracy": round(float(np.mean([ok for _, _, ok in ev_rows])), 4) if ev_rows else None,
           "unparsable_answers": sum(r["final_answer"] is None for r in recs),
           "evidence": M.evidence(ev_rows), "coverage_vs_correct": M.coverage_vs_correct(ev_rows),
           "paths": dict(Counter(r["path"] for r in recs)), "per_item": per_item}
    if missing:
        out["records_without_task"] = missing

    # ---- cost: what this experiment called + what it re-used from Stage A = cost of the whole system
    n = max(1, len(recs))
    own = {k: sum(r[k] for r in recs) for k in ("n_calls", "in_tokens", "out_tokens", "cost_usd")}
    rmap = {"n_calls": "reused_calls", "in_tokens": "reused_in_tokens", "out_tokens": "reused_out_tokens",
            "cost_usd": "reused_cost_usd"}
    reu = {k: sum(r[v] for r in recs) for k, v in rmap.items()}
    purposes = Counter(c["purpose"] for r in recs for c in r["trace"].get("calls", []))
    served = sorted({c.get("served_model") for r in recs for c in r["trace"].get("calls", []) if c.get("served_model")})
    out["cost"] = {"own": own, "reused_from_stage_a": reu,
                   "system_calls_per_task": round((own["n_calls"] + reu["n_calls"]) / n, 3),
                   "system_cost_usd_total": round(own["cost_usd"] + reu["cost_usd"], 4),
                   "system_cost_usd_per_task": round((own["cost_usd"] + reu["cost_usd"]) / n, 6),
                   "system_tokens_per_task": round((own["in_tokens"] + own["out_tokens"] + reu["in_tokens"]
                                                    + reu["out_tokens"]) / n, 1),
                   "calls_by_purpose": dict(purposes), "served_models": served,
                   "mean_coverage_ratio": round(float(np.nanmean([r["trace"].get("coverage_ratio") or np.nan
                                                                  for r in recs])), 4)}

    exp = recs[0]["exp"] if recs else ""
    if exp == "exp1":                      # case 1 reported twice: all items / items with gold evidence only
        sub = [x for x in rows if x[0].gold_units]
        out["judgment_gold_available_only"] = judgment(dataset, sub)[0]
    if exp in ("exp4", "exp5"):            # each agent alone (initial) + how well the arbiter chose
        names = list(recs[0]["trace"]["initial"].keys())
        for nm in names:
            r2 = [(t, r["trace"]["initial"][nm]["answer"], g) for (t, _, g), (_, r, _) in zip(rows, ev_rows)]
            out[f"judgment_initial_{nm}"] = judgment(dataset, r2)[0]
        arb = [(t, r, g) for (t, _, g), (_, r, _) in zip(rows, ev_rows) if r["path"] == "arbiter"]
        if arb:
            oracle = [any(M.is_correct(r["trace"]["revised"][nm]["answer"], g, t.item) for nm in names)
                      for t, r, g in arb]
            chose = [M.is_correct(r["final_answer"], g, t.item) for t, r, g in arb]
            out["arbiter"] = {"cases": len(arb), "at_least_one_agent_correct": round(float(np.mean(oracle)), 4),
                              "arbiter_correct": round(float(np.mean(chose)), 4)}
    return out


def main(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument("--dataset", required=True, choices=["medical", "legal"])
    p.add_argument("--split", default="valid", choices=["train", "valid", "test"])
    p.add_argument("--exps", default=None, help="comma-separated (default: everything found)")
    p.add_argument("--shared", default=SHARED)
    p.add_argument("--results", default=RESULTS)
    p.add_argument("--mock", action="store_true")
    a = p.parse_args(argv)
    if a.mock:
        a.results = os.path.join(a.results, "_mock")

    cfg = load_config(a.dataset)
    loader = load_dataset(cfg, a.shared)
    tasks = {t.key: t for t in loader.tasks(a.split)}
    runs = raw_runs(a.results, a.dataset, a.split)
    if a.exps:
        keep = set(a.exps.split(","))
        runs = [r for r in runs if r[0] in keep]
    if not runs:
        print("No predictions found in", a.results, "for", a.dataset, a.split)
        return {}
    allm = {}
    for exp, variant, f in runs:
        recs = read_jsonl(f)
        m = evaluate_variant(a.dataset, loader, tasks, recs)
        m["exp"], m["variant"], m["dataset"], m["split"] = exp, variant, a.dataset, a.split
        with open(os.path.join(os.path.dirname(f), "metrics.json"), "w") as fh:
            json.dump(m, fh, indent=2, default=float)
        allm[f"{exp}/{variant}"] = m
        main_key = "F1" if a.dataset == "medical" else "Accuracy"
        print(f"{exp:6s} {variant:8s} n={m['n_tasks']:5d}  {main_key}={m['judgment'].get(main_key, float('nan')):.3f}"
              f"  AC1={m['judgment'].get('Gwet_AC1', float('nan')):.3f}"
              f"  citedF1={m['evidence']['cited_F1'] or 0:.3f}  calls/task={m['cost']['system_calls_per_task']}"
              f"  ${m['cost']['system_cost_usd_total']:.3f}")
    return allm


if __name__ == "__main__":
    main()
