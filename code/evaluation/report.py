"""
Collect every metrics.json into one comparison table (CSV + Markdown) per dataset and split.
Written to results/comparison/.

  python evaluation/report.py --dataset medical --split test

OLD ENTRY POINT. Kept only because tests/test_smoke.py uses it. It copies whatever each metrics.json
holds, and a metrics.json is written by evaluation/evaluate.py from the answers as saved, WITHOUT the two
fixed rules of evaluation/rules.py. The tables of the steps are written by stepX.py and are the ones to
report; these are not comparable with them.
"""
import argparse
import json
import os
import sys

import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from core.io import raw_runs                      # noqa: E402

DRIVE = "/content/drive/MyDrive"
RESULTS = os.path.join(DRIVE, "GradProject-v1.1", "results")
ORDER = ["exp1", "exp2", "exp3", "exp3b", "exp4", "exp5"]


def build_table(results, dataset, split):
    rows = []
    for _, _, pred in raw_runs(results, dataset, split):
        f = os.path.join(os.path.dirname(pred), "metrics.json")
        if not os.path.exists(f):
            continue
        m = json.load(open(f))
        j, e, c = m["judgment"], m["evidence"], m["cost"]
        row = {"exp": m["exp"], "variant": m["variant"], "n": m["n_tasks"]}
        if dataset == "medical":
            row.update(F1=j.get("F1"), AC1=j.get("Gwet_AC1"), Sens=j.get("Sensitivity"), Spec=j.get("Specificity"))
        else:
            row.update(Accuracy=j.get("Accuracy"), MacroF1=j.get("Macro_F1"), AC1=j.get("Gwet_AC1"))
        row.update(ExactMatch=m.get("exact_match_accuracy"), RetrRecall=e.get("retrieval_recall"),
                   CitedF1=e.get("cited_F1"), Abstention=e.get("correct_abstention"), Joint=e.get("joint_accuracy_choice"),
                   CallsPerTask=c["system_calls_per_task"], TokensPerTask=c["system_tokens_per_task"],
                   CostTotalUSD=c["system_cost_usd_total"], Coverage=c.get("mean_coverage_ratio"))
        if "judgment_gold_available_only" in m:
            k = "F1" if dataset == "medical" else "Accuracy"
            row["GoldOnly"] = m["judgment_gold_available_only"].get(k)
        if "arbiter" in m:
            row["ArbiterOracle"] = m["arbiter"]["at_least_one_agent_correct"]
            row["ArbiterCorrect"] = m["arbiter"]["arbiter_correct"]
        rows.append(row)
    if not rows:
        return pd.DataFrame()
    df = pd.DataFrame(rows)
    df["o"] = df.exp.map({e: i for i, e in enumerate(ORDER)})
    return df.sort_values(["o", "variant"]).drop(columns="o").reset_index(drop=True)


def main(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument("--dataset", required=True)
    p.add_argument("--split", default="test")
    p.add_argument("--results", default=RESULTS)
    p.add_argument("--mock", action="store_true")
    a = p.parse_args(argv)
    if a.mock:
        a.results = os.path.join(a.results, "_mock")
    df = build_table(a.results, a.dataset, a.split)
    if df.empty:
        print("No metrics.json found — run evaluation/evaluate.py first.")
        return df
    os.makedirs(os.path.join(a.results, "comparison"), exist_ok=True)
    out = os.path.join(a.results, "comparison", f"report_{a.dataset}_{a.split}")
    df.to_csv(out + ".csv", index=False)
    with open(out + ".md", "w") as f:
        f.write(df.round(3).to_markdown(index=False) if hasattr(df, "to_markdown") else df.round(3).to_string())
    print(df.round(3).to_string(index=False))
    print("saved:", out + ".csv")
    return df


if __name__ == "__main__":
    main()
