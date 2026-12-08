"""
STEP 0 — is the foundation sound? (free: reads saved results, runs nothing)

  python evaluation/step0_check.py --old /content/drive/MyDrive/GradProject-results

1. Recomputes every v1.0 result with the v1.1 code and compares it, number by number, with the
   metrics v1.0 stored. Any difference stops the plan here.
2. Checks rule B (conditional questions) against the EXPERT answers of the train and validation splits.
3. Applies the two fixed rules to the saved v1.0 answers and reports every metric and the cost
   (total, per question, per document).
4. Writes one readable Excel workbook per experiment and dataset.

Output: results/step0_check/step0_summary.xlsx, excel/*.xlsx, plots/*.png
"""
import argparse
import glob
import json
import math
import os
import sys

import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from core.io import load_config, read_jsonl                       # noqa: E402
from data.base import load_dataset                               # noqa: E402
from evaluation.answers_excel import (EXP_TITLES, MAIN, SUMMARY_FORMATS, build_workbook,   # noqa: E402
                                      workbook_name)
from evaluation.evaluate import evaluate_variant                 # noqa: E402
from evaluation.excel import write_sheet                         # noqa: E402
from evaluation.rules import check_on_gold                       # noqa: E402

DRIVE = "/content/drive/MyDrive"
ORDER = ["exp1", "exp2", "exp3", "exp3b", "exp3c", "exp4", "exp5"]


def flat(d, pre=""):
    out = {}
    for k, v in d.items():
        if isinstance(v, dict):
            out.update(flat(v, pre + k + "."))
        elif isinstance(v, (int, float)) and not isinstance(v, bool):
            out[pre + k] = v
    return out


def same(a, b):
    if isinstance(a, float) and isinstance(b, float) and math.isnan(a) and math.isnan(b):
        return True
    return a == b or abs(float(a) - float(b)) < 1e-9


def old_runs(old, dataset, split):
    """v1.0 layout: {dataset}/{exp}/{split}/{variant}/predictions.jsonl"""
    out = []
    for f in glob.glob(os.path.join(old, dataset, "*", split, "*", "predictions.jsonl")):
        parts = f.split(os.sep)
        out.append((parts[-4], parts[-2], f))
    return sorted(out, key=lambda r: (ORDER.index(r[0]) if r[0] in ORDER else 99, r[1]))


def main(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument("--old", default=os.path.join(DRIVE, "GradProject-results"), help="the v1.0 results folder")
    p.add_argument("--shared", default=os.path.join(DRIVE, "GradProject-shared"))
    p.add_argument("--results", default=os.path.join(DRIVE, "GradProject-v1.1", "results"))
    p.add_argument("--splits", default="test", help="comma-separated: test,valid")
    p.add_argument("--no_excel", action="store_true", help="skip the answer workbooks (faster)")
    a = p.parse_args(argv)
    out = os.path.join(a.results, "step0_check")
    os.makedirs(os.path.join(out, "plots"), exist_ok=True)

    match, results, rule_b, differences = [], [], [], 0
    for dataset in ("medical", "legal"):
        cfg = load_config(dataset)
        loader = load_dataset(cfg, a.shared)
        if dataset == "medical":
            rule_b = [check_on_gold(loader, s) for s in ("train", "valid")]
        for split in a.splits.split(","):
            tasks = {t.key: t for t in loader.tasks(split)}
            by_exp = {}
            for exp, variant, f in old_runs(a.old, dataset, split):
                recs = read_jsonl(f)
                m_new = evaluate_variant(dataset, loader, tasks, recs)
                new = flat({k: v for k, v in m_new.items() if k != "per_item"})
                stored = os.path.join(os.path.dirname(f), "metrics.json")
                old = flat({k: v for k, v in json.load(open(stored)).items() if k != "per_item"}) \
                    if os.path.exists(stored) else {}
                diff = [k for k in sorted(set(old) | set(new)) if not (k in old and k in new and same(old[k], new[k]))]
                differences += len(diff)
                key = "judgment." + MAIN[dataset]
                match.append({"dataset": dataset, "split": split, "experiment": exp, "model": variant,
                              "questions": len(recs), f"{MAIN[dataset]} in v1.0": old.get(key),
                              f"{MAIN[dataset]} with the new code": new.get(key), "numbers compared": len(old),
                              "numbers different": len(diff), "result": "same" if not diff else "different: " + ", ".join(diff[:4])})
                by_exp.setdefault(exp, {})[variant] = (recs, m_new)
                print(f"check {dataset:8s}{split:6s}{exp:6s}{variant:8s} {len(old):3d} numbers, {len(diff)} different", flush=True)
            for exp, runs in by_exp.items():
                path = os.path.join(out, "excel", split, workbook_name(dataset, exp))
                rows = build_workbook(dataset, exp, cfg, loader, tasks, {v: r for v, (r, _) in runs.items()}, path,
                                      saved={v: m for v, (_, m) in runs.items()}, write=not a.no_excel)
                if not a.no_excel:
                    print("   wrote", path, flush=True)
                for r in rows:
                    results.append({"dataset": dataset, "split": split, "experiment": EXP_TITLES.get(exp, exp), **r})

    from openpyxl import Workbook
    wb = Workbook()
    wb.remove(wb.active)
    mdf, rdf = pd.DataFrame(match), pd.DataFrame(results)
    verdict = "Every v1.0 number matched the new code" if not differences else f"{differences} numbers differ from v1.0: do not go on before the cause is understood"
    write_sheet(wb, "match with v1.0", mdf, widths={"result": 40},
                formats={c: "0.0000" for c in mdf.columns if "v1.0" in c or "new code" in c}, note=verdict, rtl=False)
    for dataset in ("medical", "legal"):
        d = rdf[rdf["dataset"] == dataset].dropna(axis=1, how="all")
        if len(d):
            write_sheet(wb, f"results {dataset}", d, widths={"experiment": 36}, formats=SUMMARY_FORMATS,
                        note='v1.0 results after the two fixed rules. The "as saved" column is the original v1.0 number',
                        rtl=False)
    write_sheet(wb, "rule B and the expert", pd.DataFrame(rule_b).rename(columns={
        "split": "split", "questions": "questions", "rule_applies": "rule applies", "expert_agrees": "expert answer agrees",
        "share": "share"}), formats={"share": "0.0%"},
        note="Rule B (conditional questions) is built from the questions file. Here it is checked against the experts' answers",
        rtl=False)
    wb.save(os.path.join(out, "step0_summary.xlsx"))
    _plots(rdf, os.path.join(out, "plots"))
    print("\n" + verdict)
    print("saved:", os.path.join(out, "step0_summary.xlsx"))
    return {"differences": differences, "match": mdf, "results": rdf, "rule_b": rule_b}


def _plots(rdf, folder):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import numpy as np
    for dataset in rdf["dataset"].unique():
        d = rdf[(rdf["dataset"] == dataset) & (rdf["split"] == rdf["split"].iloc[0])]
        key, saved = MAIN[dataset], f"{MAIN[dataset]} as saved (without the rules)"
        labels = [f"{e.split(':')[0].replace('Experiment', 'exp').strip()}\n{m}" for e, m in zip(d["experiment"], d["model"])]
        x = np.arange(len(d))
        fig, ax = plt.subplots(figsize=(max(7, 1.1 * len(d) + 2), 4.4))
        ax.bar(x - 0.2, d[saved], 0.4, label="v1.0 as saved", color="#9aa7b4")
        ax.bar(x + 0.2, d[key], 0.4, label="with the two fixed rules", color="#2f7f7f")
        for xi, a, b in zip(x, d[saved], d[key]):
            ax.text(xi - 0.2, a + 0.01, f"{a:.2f}", ha="center", fontsize=8)
            ax.text(xi + 0.2, b + 0.01, f"{b:.2f}", ha="center", fontsize=8)
        ax.set_xticks(x)
        ax.set_xticklabels(labels, fontsize=8)
        ax.set_ylim(0, 1.05)
        ax.set_ylabel(key)
        ax.set_title(f"{dataset}: v1.0 results before and after the fixed rules", pad=30)
        ax.legend(loc="lower center", bbox_to_anchor=(0.5, 1.0), ncol=2, frameon=False)
        for s in ("top", "right"):
            ax.spines[s].set_visible(False)
        fig.tight_layout()
        fig.savefig(os.path.join(folder, f"rules_effect_{dataset}.png"), dpi=300)
        plt.close(fig)
        fig, ax = plt.subplots(figsize=(max(7, 1.1 * len(d) + 2), 4.2))
        ax.bar(x, d["cost per question (cents)"], color="#b06a00")
        for xi, v in zip(x, d["cost per question (cents)"]):
            ax.text(xi, v, f"{v:.2f}", ha="center", va="bottom", fontsize=8)
        ax.set_xticks(x)
        ax.set_xticklabels(labels, fontsize=8)
        ax.set_ylabel("cost per question (US cents)")
        ax.set_title(f"{dataset}: cost per question")
        for s in ("top", "right"):
            ax.spines[s].set_visible(False)
        fig.tight_layout()
        fig.savefig(os.path.join(folder, f"cost_per_question_{dataset}.png"), dpi=300)
        plt.close(fig)


if __name__ == "__main__":
    main()
