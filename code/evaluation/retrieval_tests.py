"""
SEARCH TESTS (decision 7) — measure the search alone, on the train split, without any paid model:
how many of the expert's evidence sentences does each search setting bring back?

  python evaluation/retrieval_tests.py run    --dataset medical --split train
  python evaluation/retrieval_tests.py run    --dataset medical --split train --tests test0_current --limit_docs 2 --check_v10
  python evaluation/retrieval_tests.py report --dataset medical --split train

The tests are listed in configs/retrieval_tests.yaml. Results go to
  results/development/retrieval_tests/{dataset}/{split}/{test}/rows.jsonl + config_used.yaml   (raw)
  results/development/retrieval_tests/{dataset}/{split}/summary.xlsx, summary.csv, recall.png  (to read)
`report` only reads the raw files, so the tables and the plot can be rebuilt at any time for free.

Search test 3 with model-written queries needs the queries first (small cost, printed before it runs):
  python evaluation/retrieval_tests.py write-queries --dataset medical --split train --model qwen --limit_docs 20
"""
import argparse
import copy
import json
import os
import re
import sys
import time

import numpy as np
import pandas as pd
import yaml

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from core.io import CODE_ROOT, Runner, apply_overrides, load_config, read_jsonl, use_mock_models   # noqa: E402
from data.base import load_dataset                                                                # noqa: E402
from retrieval import Retriever, chunk_uids                                                       # noqa: E402

DRIVE = "/content/drive/MyDrive"
SHARED = os.path.join(DRIVE, "GradProject-shared")
RESULTS = os.path.join(DRIVE, "GradProject-v1.1", "results")
SIZES = [("1-2", 1, 2), ("3-8", 3, 8), ("9+", 9, 10 ** 9)]            # evidence size, in sentences


# ------------------------------------------------------------------ helpers
def load_tests():
    with open(os.path.join(CODE_ROOT, "configs", "retrieval_tests.yaml"), encoding="utf-8") as f:
        y = yaml.safe_load(f)
    return y["tests"], y["default"]


def tests_dir(results, dataset, split):
    return os.path.join(results, "development", "retrieval_tests", dataset, split)


def queries_path(results, dataset, split, model):
    return os.path.join(tests_dir(results, dataset, split), "_queries", f"{model}.jsonl")


def question_text(task):
    """The question alone: no numbering, no checklist item name."""
    q = str(task.item.question)
    if task.dataset == "legal":
        return q.replace("STATEMENT:", "", 1).strip().strip('"')
    return re.sub(r"^\s*\w+\.\s*(\[[^\]]*\]\s*)?", "", q)


def query_for(task, kind, saved):
    if kind == "item":
        return task.item.query
    if kind == "question":
        return question_text(task)
    return saved.get(task.key)                                        # model:<name>


def setup(dataset, split, shared, limit_docs=None, tfidf=False, all_tasks=False):
    cfg = load_config(dataset)
    if tfidf:
        use_mock_models(cfg)
    loader = load_dataset(cfg, shared)
    tasks = loader.tasks(split, limit_docs=limit_docs)
    if not all_tasks:
        tasks = [t for t in tasks if t.gold_units]                    # questions that have expert evidence
    return cfg, tasks


# ------------------------------------------------------------------ run
def check_v10(cfg, tasks, n=200):
    """Search test 0 must return exactly the v1.0 passages. Stops with an error if it does not."""
    from retrieval.legacy_v10 import Retriever as OldRetriever, chunk_uids as old_uids
    new, old = Retriever(cfg), OldRetriever(cfg)
    sample = tasks[:n]
    for t in sample:
        a = chunk_uids(new.retrieve(t.doc, t.item.query))
        b = old_uids(old.retrieve(t.doc, t.item.query))
        if a != b:
            raise AssertionError(f"search differs from v1.0 on {t.key}: new={a} v1.0={b}")
    print(f"check_v10: identical to the v1.0 retriever on {len(sample)} questions")


def run_test(name, spec, cfg, tasks, out_dir, extra_meta, saved_queries=None):
    cfg_t = copy.deepcopy(cfg)
    apply_overrides(cfg_t, {"retrieval": spec.get("retrieval") or {}})
    ret = Retriever(cfg_t)
    os.makedirs(out_dir, exist_ok=True)
    path = os.path.join(out_dir, "rows.jsonl")
    done = {f"{r['doc_id']}|{r['item_id']}" for r in read_jsonl(path)}
    todo = [t for t in tasks if t.key not in done]
    with open(os.path.join(out_dir, "config_used.yaml"), "w", encoding="utf-8") as f:
        yaml.safe_dump({"test": name, "about": spec.get("about", ""),
                        "query": spec.get("query", "item"), "retrieval": dict(ret.settings), **extra_meta},
                       f, sort_keys=False, allow_unicode=True)
    print(f"{name}: {len(tasks)} questions | already done {len(done)} | to run {len(todo)}")
    if not todo:
        return
    t0 = time.time()
    ret.prepare({t.doc.doc_id: t.doc for t in todo}.values())
    skipped = 0
    with open(path, "a", encoding="utf-8") as f:
        for i, t in enumerate(todo, 1):
            q = query_for(t, spec.get("query", "item"), saved_queries or {})
            if not q:
                skipped += 1
                continue
            d = ret.retrieve_detailed(t.doc, q)
            row = {"doc_id": t.doc.doc_id, "item_id": t.item.item_id, "query": q, "gold": sorted(t.gold_units),
                   "retrieved": chunk_uids(d["chunks"]), "n_blocks": len(d["chunks"]), "n_seeds": len(d["seeds"]),
                   "top_score": d["top_score"], "n_doc_units": len(t.doc.units)}
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
            if i % 500 == 0:
                f.flush()
                print(f"   {i}/{len(todo)} | {(time.time() - t0) / 60:.1f} min")
    if skipped:
        print(f"   ! {skipped} questions skipped: no saved query (run write-queries for them)")
    print(f"   done in {(time.time() - t0) / 60:.1f} min")


def cmd_run(a):
    tests, default = load_tests()
    names = a.tests.split(",") if a.tests else default
    unknown = [n for n in names if n not in tests]
    if unknown:
        raise SystemExit(f"unknown tests {unknown}; available: {list(tests)}")
    cfg, tasks = setup(a.dataset, a.split, a.shared, a.limit_docs, a.tfidf, a.all_tasks)
    print(f"search tests | {a.dataset} | {a.split} | {len(tasks)} questions "
          f"| {len({t.doc.doc_id for t in tasks})} documents{' | TFIDF (test mode)' if a.tfidf else ''}")
    if a.check_v10:
        check_v10(cfg, tasks)
    meta = {"dataset": a.dataset, "split": a.split, "limit_docs": a.limit_docs, "tfidf": a.tfidf,
            "all_tasks": a.all_tasks}
    base = tests_dir(a.results, a.dataset, a.split)
    for name in names:
        kind, saved = tests[name].get("query", "item"), None
        if kind.startswith("model:"):
            qp = queries_path(a.results, a.dataset, a.split, kind.split(":", 1)[1])
            saved = {f"{r['doc_id']}|{r['item_id']}": r["query"] for r in read_jsonl(qp)}
            if not saved:
                print(f"{name}: no saved queries at {qp} -> run write-queries first. Skipped.")
                continue
        run_test(name, tests[name], cfg, tasks, os.path.join(base, name), meta, saved)
    return cmd_report(a)


# ------------------------------------------------------------------ score
def budget_of(settings):
    """How many sentences this test may show the model."""
    if settings.get("max_units"):
        return int(settings["max_units"])
    size = 1 if settings.get("unit") == "sentence" else int(settings.get("chunk_size", 4))
    return int(settings["top_k"]) * (size + 2 * int(settings.get("neighbors") or 0))


def auc(pos, neg):
    """Chance that a question WITH evidence gets a higher best score than one WITHOUT (0.5 = no signal)."""
    if not len(pos) or not len(neg):
        return None
    ranks = pd.Series(list(pos) + list(neg)).rank().to_numpy()
    return float((ranks[: len(pos)].sum() - len(pos) * (len(pos) + 1) / 2) / (len(pos) * len(neg)))


def score_rows(rows, budget, n_boot=1000, seed=42):
    df = pd.DataFrame(rows)
    df["n_gold"] = df["gold"].map(len)
    g = df[df.n_gold > 0].copy()
    if g.empty:
        return None, None
    g["found"] = [len(set(a) & set(b)) for a, b in zip(g["gold"], g["retrieved"])]
    g["recall"] = g["found"] / g["n_gold"]
    g["ceiling"] = np.minimum(g["n_gold"], budget) / g["n_gold"]
    g["shown"] = g["retrieved"].map(len)
    rng = np.random.default_rng(seed)
    docs = g["doc_id"].to_numpy()
    ud = np.unique(docs)
    by_doc = {d: g["recall"].to_numpy()[docs == d] for d in ud}
    boots = [np.concatenate([by_doc[d] for d in rng.choice(ud, len(ud), replace=True)]).mean() for _ in range(n_boot)]
    out = {"questions": len(g), "documents": len(ud),
           "recall": g["recall"].mean(), "recall_low": float(np.percentile(boots, 2.5)),
           "recall_high": float(np.percentile(boots, 97.5)),
           "recall_by_sentences": g["found"].sum() / g["n_gold"].sum(),
           "hit_rate": (g["found"] > 0).mean(), "full_coverage": (g["found"] == g["n_gold"]).mean(),
           "precision": g["found"].sum() / max(1, g["shown"].sum()),
           "shown": g["shown"].mean(), "share_of_doc": (g["shown"] / g["n_doc_units"]).mean(),
           "ceiling": g["ceiling"].mean()}
    ng = df[df.n_gold == 0]
    if len(ng) and g["top_score"].notna().all() and ng["top_score"].notna().all():
        out["evidence_signal_auc"] = auc(g["top_score"], ng["top_score"])
    sizes = {label: g[(g.n_gold >= lo) & (g.n_gold <= hi)]["recall"].mean() for label, lo, hi in SIZES}
    sizes["n"] = {label: int(((g.n_gold >= lo) & (g.n_gold <= hi)).sum()) for label, lo, hi in SIZES}
    return out, sizes


def evidence_layout(rows):
    """Where the expert evidence sits: together or scattered? (consecutive sentence numbers = one place)"""
    places, sizes, gaps = [], [], []
    for r in rows:
        g = sorted(r["gold"])
        if not g:
            continue
        cuts = [b - a for a, b in zip(g, g[1:]) if b - a > 1]
        places.append(len(cuts) + 1)
        sizes.append(len(g))
        gaps += cuts
    if not places:
        return pd.DataFrame()
    p, s = np.array(places), np.array(sizes)
    rows_out = [("questions with expert evidence", len(p), None),
                ("median evidence sentences per question", float(np.median(s)), None),
                ("median gap between places (sentences)", float(np.median(gaps)) if gaps else None, None),
                ("evidence of one or two sentences", None, float((s <= 2).mean())),
                ("evidence in one place", None, float((p == 1).mean())),
                ("evidence in two places", None, float((p == 2).mean())),
                ("evidence in three or more places", None, float((p >= 3).mean()))]
    return pd.DataFrame(rows_out, columns=["item", "count", "share of questions"])


COLS = {"test": "test", "about": "description", "query": "search query", "questions": "questions",
        "documents": "documents", "recall": "expert sentences found (per question)", "recall_low": "lower limit",
        "recall_high": "upper limit", "recall_by_sentences": "expert sentences found (by sentence count, v1.0 measure)",
        "hit_rate": "found at least one sentence", "full_coverage": "found all the evidence",
        "precision": "share of shown sentences that are evidence", "shown": "sentences shown (mean)",
        "share_of_doc": "share of the document shown", "ceiling": "ceiling",
        "evidence_signal_auc": "does the score separate questions without evidence (AUC)"}
EXPLAIN = [
    ("expert sentences found (per question)", "The main measure. For each question: how many of the expert's evidence sentences the search found, then the mean over the questions. Higher is better."),
    ("lower limit / upper limit", "The 95% confidence interval of the main measure (documents resampled). If two intervals overlap, the difference is not certain."),
    ("expert sentences found (by sentence count, v1.0 measure)", "The same as the RetrRecall column of v1.0: all sentences found over all evidence sentences. Long items weigh more in it."),
    ("found at least one sentence", "Share of the questions for which the search found at least one evidence sentence."),
    ("found all the evidence", "Share of the questions for which the search found all of their evidence sentences."),
    ("share of shown sentences that are evidence", "Of all the sentences the model saw, the share that are evidence sentences."),
    ("sentences shown (mean)", "How many sentences the model sees for one question. It affects the cost."),
    ("ceiling", "The best share possible with the allowed number of sentences (if the search always chose right)."),
    ("does the score separate questions without evidence (AUC)", "Shown only with --all_tasks. 0.5 means the score does not separate them, 1 means it separates them fully."),
    ("selection rule", "The winner is the highest on the main measure, and it must improve on both datasets. If two tie, the cheaper one is taken. The best combination is checked once on the validation split."),
]


def cmd_report(a):
    base = tests_dir(a.results, a.dataset, a.split)
    tests, default = load_tests()
    found = [d for d in sorted(os.listdir(base)) if os.path.exists(os.path.join(base, d, "rows.jsonl"))] \
        if os.path.isdir(base) else []
    order = [n for n in list(tests) if n in found] + [n for n in found if n not in tests]
    if not order:
        print("No search-test results in", base)
        return pd.DataFrame()
    summary, by_size, layout, settings_rows = [], [], None, []
    for name in order:
        rows = read_jsonl(os.path.join(base, name, "rows.jsonl"))
        with open(os.path.join(base, name, "config_used.yaml"), encoding="utf-8") as f:
            used = yaml.safe_load(f)
        m, sizes = score_rows(rows, budget_of(used["retrieval"]))
        if m is None:
            continue
        summary.append({"test": name, "about": used.get("about") or used.get("about_ar", ""),
                        "query": used.get("query", "item"), **m})
        by_size.append({"test": name, **{f"evidence {k} sentences": sizes[k] for k, _, _ in SIZES},
                        **{f"questions ({k})": sizes["n"][k] for k, _, _ in SIZES}})
        settings_rows.append({"test": name, **{k: ("" if v is None else v) for k, v in used["retrieval"].items()}})
        if layout is None:
            layout = evidence_layout(rows)
    df = pd.DataFrame(summary)
    df.to_csv(os.path.join(base, "summary.csv"), index=False)

    from openpyxl import Workbook
    from evaluation.excel import write_sheet
    wb = Workbook()
    wb.remove(wb.active)
    pct, num = "0.0%", "0.0"
    shown = df.rename(columns=COLS)
    fm = {COLS[k]: pct for k in ("recall", "recall_low", "recall_high", "recall_by_sentences", "hit_rate",
                                 "full_coverage", "precision", "share_of_doc", "ceiling")}
    fm[COLS["shown"]] = num
    fm[COLS["evidence_signal_auc"]] = "0.00"
    write_sheet(wb, "summary", shown, widths={COLS["test"]: 28, COLS["about"]: 60}, formats=fm,
                note=f"Search tests | {a.dataset} | {a.split} | no paid model", rtl=False)
    bs = pd.DataFrame(by_size)
    write_sheet(wb, "by evidence size", bs, widths={"test": 28},
                formats={c: pct for c in bs.columns if c.startswith("evidence")},
                note="The main measure, split by the number of expert evidence sentences per question", rtl=False)
    if layout is not None and not layout.empty:
        write_sheet(wb, "evidence layout", layout, widths={"item": 40, "share of questions": 20},
                    formats={"share of questions": pct, "count": "0.#"},
                    note="Where the expert evidence sits in the document: together or scattered? (consecutive sentence numbers = one place)", rtl=False)
    write_sheet(wb, "settings", pd.DataFrame(settings_rows), widths={"test": 28}, rtl=False,
                note="The retrieval settings each test ran with (copied from its config_used.yaml)")
    write_sheet(wb, "column guide", pd.DataFrame(EXPLAIN, columns=["column", "explanation"]),
                widths={"column": 42, "explanation": 110}, rtl=False)
    wb.save(os.path.join(base, "summary.xlsx"))
    _plot(df, os.path.join(base, "recall.png"), f"{a.dataset} / {a.split}")
    with pd.option_context("display.width", 200):
        print(df[["test", "questions", "recall", "recall_low", "recall_high", "hit_rate", "shown", "ceiling"]]
              .round(3).to_string(index=False))
    print("saved:", os.path.join(base, "summary.xlsx"))
    return df


def _plot(df, path, title):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(max(7, 1.1 * len(df) + 3), 4.6))
    x = np.arange(len(df))
    err = [df["recall"] - df["recall_low"], df["recall_high"] - df["recall"]]
    ax.bar(x, df["recall"], yerr=err, capsize=4, color="#2f7f7f", label="expert evidence found (per question)")
    ax.scatter(x, df["ceiling"], marker="_", s=900, color="#b06a00", label="ceiling for the sentence budget", zorder=3)
    for xi, v in zip(x, df["recall"]):
        ax.text(xi, v + 0.02, f"{v:.2f}", ha="center", fontsize=9)
    ax.set_xticks(x)
    ax.set_xticklabels(df["test"], rotation=30, ha="right")
    ax.set_ylim(0, 1.1)
    ax.set_ylabel("share of expert evidence sentences found")
    ax.set_title(f"Search tests: {title}", pad=34)
    ax.legend(loc="lower center", bbox_to_anchor=(0.5, 1.0), ncol=2, frameon=False)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    fig.tight_layout()
    fig.savefig(path, dpi=160)
    plt.close(fig)


# ------------------------------------------------------------------ model-written queries (paid, small)
def cmd_write_queries(a):
    from agents.agent import Agent
    from core.context import build_context
    results = os.path.join(a.results, "_mock") if a.mock else a.results
    ctx = build_context(a.dataset, a.shared, results, mock=a.mock)
    if a.model not in ctx.llms:
        raise SystemExit(f"unknown model {a.model}; available: {list(ctx.llms)}")
    tasks = ctx.loader.tasks(a.split, limit_docs=a.limit_docs)
    if not a.all_tasks:
        tasks = [t for t in tasks if t.gold_units]
    agent = Agent(a.model, ctx.llms[a.model], ctx.cfg, ctx.retriever)
    llm = ctx.llms[a.model]
    import prompts
    sample = tasks[:50]
    chars = np.mean([len(prompts.load("query").format(doc_type=t.doc.doc_type, question=t.item.question,
                                                      instruction=t.item.instruction or "None")) for t in sample])
    est = len(tasks) * ((chars / 4 + 80) * llm.price_in + 30 * llm.price_out) / 1e6
    print(f"write-queries | {a.dataset} | {a.split} | model {a.model} | {len(tasks)} questions "
          f"| estimated cost ${est:.2f} (rough: about {chars / 4 + 80:.0f} tokens in, 30 out, per question)")
    if not a.yes:
        print("Nothing was run. Add --yes to run it.")
        return None

    def fn(task):
        q, use, written = agent.formulate_query(task)
        return {"doc_id": task.doc.doc_id, "item_id": task.item.item_id, "query": q, "model": a.model,
                "query_source": "written_now" if written else "fallback_fixed_query",
                "cost_usd": round(use.cost_usd, 6), "in_tokens": use.in_tokens, "out_tokens": use.out_tokens}

    out = queries_path(results, a.dataset, a.split, a.model)
    return Runner(out, ctx.cfg, meta={"what": "queries for the search tests", "model": a.model}).run(tasks, fn)


# ------------------------------------------------------------------ cli
def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)

    def common(sp):
        sp.add_argument("--dataset", required=True, choices=["medical", "legal"])
        sp.add_argument("--split", default="train", choices=["train", "valid", "test"])
        sp.add_argument("--shared", default=SHARED)
        sp.add_argument("--results", default=RESULTS)

    r = sub.add_parser("run", help="run the search tests, then build the report")
    common(r)
    r.add_argument("--tests", default=None, help="comma-separated test names (default: the `default` list)")
    r.add_argument("--limit_docs", type=int, default=None, help="only the first N documents")
    r.add_argument("--all_tasks", action="store_true", help="also questions WITHOUT expert evidence (slower)")
    r.add_argument("--check_v10", action="store_true", help="first prove that test 0 equals the v1.0 retriever")
    r.add_argument("--tfidf", action="store_true", help="tests only: no model download, numbers are meaningless")
    rp = sub.add_parser("report", help="rebuild summary.xlsx and recall.png from the raw files (free)")
    common(rp)
    w = sub.add_parser("write-queries", help="let a model write the search queries (paid, small)")
    common(w)
    w.add_argument("--model", required=True)
    w.add_argument("--limit_docs", type=int, default=None)
    w.add_argument("--all_tasks", action="store_true")
    w.add_argument("--mock", action="store_true")
    w.add_argument("--yes", action="store_true", help="really run it (without this, only the cost estimate)")
    a = p.parse_args(argv)
    if a.split == "test" and a.cmd != "report":
        print("NOTE: the test split is for final results only. Search settings are chosen on train/valid.")
    return {"run": cmd_run, "report": cmd_report, "write-queries": cmd_write_queries}[a.cmd](a)


if __name__ == "__main__":
    main()
