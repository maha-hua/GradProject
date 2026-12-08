"""
STEP 1 — Qwen thinking: with the right evidence in front of it, does Qwen judge better with thinking on?
(The code is general: it runs whatever model settings and prompts the step file lists.)

The design (variants, sample, deciding metric, selection rule) is in configs/steps/step1_qwen_thinking.yaml
and is read from there; nothing about the design is decided in this file.

  setup()      config, data, search, the development sample                    (free)
  estimate()   a rough cost per variant before anything runs                     (free)
  run()        the paid run: resumable, stops at the cost cap, needs confirm=True
  evaluate()   every metric of every variant, as two numbers (model_decides / like_paper), with intervals
  decide()     applies the selection rule and writes configs/decisions.yaml
  plots(), write_summary(), write_answers()   what a person reads

The notebook notebooks/step1_qwen_thinking.ipynb only calls these functions.
"""
import copy
import csv
import datetime
import json
import os
import shutil
import sys
from types import SimpleNamespace

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import prompts                                                    # noqa: E402
from agents.llm import LLM, Cache                                 # noqa: E402
from core import decisions as D                                   # noqa: E402
from core import dev_sample                                       # noqa: E402
from core.io import Runner, load_config, local_work_dir, read_jsonl, use_mock_models   # noqa: E402
from data.base import load_dataset                                # noqa: E402
from evaluation import paired, rules                              # noqa: E402
from evaluation.evaluate import evaluate_variant                  # noqa: E402
from experiments import step1_reasoning                           # noqa: E402
from retrieval import Retriever                                   # noqa: E402

STEP = "step1_qwen_thinking"
DRIVE = "/content/drive/MyDrive"
SHARED = os.path.join(DRIVE, "GradProject-shared")
OUT = os.path.join(DRIVE, "GradProject-v1.1", "results", "step1_qwen_thinking")
MAIN = {"medical": "F1", "legal": "Accuracy"}
OTHER = {"medical": "Accuracy", "legal": "Macro_F1"}   # shown next to the deciding metric; never used to decide


# ------------------------------------------------------------------ design -> variants
def variants(design):
    """{variant name: its model setting and prompt}, in the order of the step file (current prompt first)."""
    out = {}
    for s_name, s in design["model_settings"].items():
        for p_name in s.get("prompts") or list(design["prompts"]):     # a setting may be tested with one prompt only
            p = design["prompts"][p_name]
            out[f"{s_name}_{p_name}"] = {"setting": s_name, "prompt": p_name, "model": s["model"], "label": s["label"],
                                         "spec": s.get("spec") or {}, "file": p["file"],
                                         "min_max_tokens": p.get("min_max_tokens")}
    return out


def _merge(a, b):
    for k, v in b.items():
        if isinstance(v, dict) and isinstance(a.get(k), dict):
            _merge(a[k], v)
        else:
            a[k] = copy.deepcopy(v)
    return a


def variant_cfg(cfg, v):
    """The settings one variant runs with (saved next to its results)."""
    c = copy.deepcopy(cfg)
    spec = _merge(copy.deepcopy(c["models"][v["model"]]), v["spec"])
    if v["min_max_tokens"]:
        spec["max_tokens"] = max(spec.get("max_tokens", c.get("max_output_tokens", 400)), v["min_max_tokens"])
    c["judge_prompt"], c["step1_model"] = v["file"], spec
    return c


def make_llm(vcfg, v, cache):
    return LLM(v["setting"], vcfg["step1_model"], vcfg.get("temperature", 0.0), vcfg.get("seed", 42),
               vcfg.get("max_output_tokens", 400), cache)


# ------------------------------------------------------------------ setup
def setup(dataset, shared=SHARED, mock=False, sample_path=None, sizes=None, limit_docs=None, decisions_path=None):
    """Everything one dataset needs. Refuses to start unless Step 0 has passed."""
    D.require("step0_check_basics", decisions_path)
    cfg = load_config(dataset)
    if mock:
        use_mock_models(cfg)
    loader = load_dataset(cfg, shared)
    tasks = dev_sample.tasks_of(dataset, loader, cfg.get("seed", 42), sample_path, sizes, limit_docs)
    return SimpleNamespace(dataset=dataset, cfg=cfg, loader=loader, tasks=tasks, mock=mock,
                           by_key={t.key: t for t in tasks}, retriever=Retriever(cfg),
                           docs=sorted({t.doc.doc_id for t in tasks}))


def describe(env):
    with_gold = sum(bool(t.gold_units) for t in env.tasks)
    return {"dataset": env.dataset, "documents": len(env.docs), "questions": len(env.tasks),
            "with_expert_evidence": with_gold, "without_expert_evidence": len(env.tasks) - with_gold}


# ------------------------------------------------------------------ cost before running
def estimate(env, design):
    """A ROUGH cost per variant (text length / 4 = tokens, assumed answer lengths). The pilot measures the real one."""
    a = design["assumed_output_tokens"]
    r = env.cfg["retrieval"]
    shown_no_gold = r["top_k"] * (r["chunk_size"] if r.get("unit", "chunk") == "chunk" else 1)
    rows = []
    for name, v in variants(design).items():
        vcfg = variant_cfg(env.cfg, v)
        fixed = len(prompts.load(v["file"])) + len(prompts.load("system")) + len(str(vcfg["domain"]))
        chars = 0
        for t in env.tasks:
            units = t.doc.unit_map()
            if t.gold_units:
                ctx = sum(len(units[u].text) + 8 for u in t.gold_units if u in units)
            else:
                ctx = shown_no_gold * (sum(len(u.text) for u in t.doc.units) / max(1, len(t.doc.units)) + 8)
            chars += fixed + ctx + len(t.item.question) + len(t.item.instruction or "") + sum(len(o) + 4 for o in t.item.options)
        out_tok = a[v["prompt"]] + (a["thinking_extra"] if v["spec"] else 0) + (a["glimmer_extra"] if v["model"] == "glimmer" else 0)
        price = vcfg["step1_model"].get("price_per_m", {})
        tin, tout = chars / 4, out_tok * len(env.tasks)
        rows.append({"dataset": env.dataset, "variant": name, "model": v["label"], "prompt": v["file"],
                     "questions": len(env.tasks), "est_input_tokens": int(tin), "est_output_tokens": int(tout),
                     "est_cost_usd": round((tin * price.get("input", 0) + tout * price.get("output", 0)) / 1e6, 2)})
    return pd.DataFrame(rows)


def spent_so_far(out_dir=OUT):
    """Money already recorded in this step's result files (so the cost cap covers every session)."""
    total = 0.0
    for root, _, files in os.walk(os.path.join(out_dir, "raw")):
        if "predictions.jsonl" in files:
            total += sum(r.get("cost_usd", 0.0) for r in read_jsonl(os.path.join(root, "predictions.jsonl")))
    return total


# ------------------------------------------------------------------ the paid run
def run_dir(out_dir, dataset, variant):
    return os.path.join(out_dir, "raw", dataset, variant)


def run(env, design, confirm=False, names=None, limit_docs=None, out_dir=OUT, concurrency=None):
    """Run the variants on the development sample (or its first `limit_docs` documents = the pilot).
    Finished questions are skipped, so the pilot is part of the full run and nothing is paid twice."""
    if not confirm:
        print("Nothing was run. Read the cost above, then call run(..., confirm=True).")
        return []
    tasks = env.tasks
    if limit_docs:
        keep = set(env.docs[:limit_docs])
        tasks = [t for t in tasks if t.doc.doc_id in keep]
    cap = design["cost_cap_usd"]
    spent = {"usd": spent_so_far(out_dir)}
    env.retriever.prepare({t.doc.doc_id: t.doc for t in tasks}.values())
    search = getattr(env, "search", None) or step1_reasoning.SharedSearch(env.retriever)
    env.search = search
    cache = None if env.mock else Cache(os.path.join(local_work_dir(), f"llm_cache_step1_{env.dataset}.sqlite"))
    summaries = []
    for name, v in variants(design).items():
        if names and name not in names:
            continue
        vcfg = variant_cfg(env.cfg, v)
        folder = run_dir(out_dir, env.dataset, name)
        os.makedirs(os.path.join(folder, "prompts_used"), exist_ok=True)
        for f in ("system", v["file"]):                            # the exact prompts this run used
            shutil.copy(os.path.join(os.path.dirname(prompts.__file__), f + ".txt"), os.path.join(folder, "prompts_used"))
        fn = step1_reasoning.make_fn(vcfg, make_llm(vcfg, v, cache), search, name, spent, cap)
        meta = {"step": STEP, "dataset": env.dataset, "variant": name, "model": v["label"], "prompt": v["file"],
                "documents": len({t.doc.doc_id for t in tasks}), "mock": env.mock}
        s = Runner(os.path.join(folder, "predictions.jsonl"), vcfg, concurrency, meta=meta).run(tasks, fn)
        summaries.append(s)
        _log_run(out_dir, meta, s)
        print(f"   spent in this step so far: ${spent['usd']:.2f} of the ${cap} cap\n")
    return summaries


def _log_run(out_dir, meta, s):
    """One line per run in results/run_log.csv (date, step, variant, questions, cost)."""
    path = os.path.join(os.path.dirname(out_dir.rstrip("/")), "run_log.csv")
    row = {"date": datetime.datetime.now().isoformat(timespec="seconds"), **{k: meta[k] for k in
           ("step", "dataset", "variant", "model", "prompt", "documents", "mock")},
           "questions_run_now": s.get("ran_now"), "errors_now": s.get("errors_now"), "cost_usd_now": s.get("cost_usd_now"),
           "minutes": s.get("minutes"), "config_hash": s.get("config_hash")}
    new = not os.path.exists(path)
    with open(path, "a", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(row))
        if new:
            w.writeheader()
        w.writerow(row)


def load_runs(env, design, out_dir=OUT):
    """{variant: saved records} for the variants that have results (only questions of the sample)."""
    out = {}
    for name in variants(design):
        recs = [r for r in read_jsonl(os.path.join(run_dir(out_dir, env.dataset, name), "predictions.jsonl"))
                if f"{r['doc_id']}|{r['item_id']}" in env.by_key]
        if recs:
            out[name] = recs
    return out


def projected_cost(env, design, runs):
    """After the pilot: measured cost per question x questions of the full sample."""
    rows = []
    for name, recs in runs.items():
        per_q = float(np.mean([r["cost_usd"] for r in recs]))
        calls = [c for r in recs for c in r["trace"].get("calls", [])]
        rows.append({"dataset": env.dataset, "variant": name, "questions_done": len(recs), "questions_total": len(env.tasks),
                     "cost_per_question_cents": round(100 * per_q, 4),
                     "output_tokens_per_call": round(float(np.mean([c["out"] for c in calls])), 1) if calls else None,
                     "unparsable": sum(r["final_answer"] is None for r in recs),
                     "hit_token_limit": sum(bool(r["trace"].get("hit_token_limit")) for r in recs),
                     "projected_full_cost_usd": round(per_q * len(env.tasks), 2)})
    return pd.DataFrame(rows)


# ------------------------------------------------------------------ evaluation
def evaluate(env, design, runs):
    """Every variant, as two numbers. Returns (table, {variant: Scores for model_decides}, bootstrap draws)."""
    main, conf, vs = MAIN[env.dataset], design["confidence"], variants(design)
    other = OTHER[env.dataset]                                     # reported next to the deciding metric, never decides
    W = paired.draws(len(env.docs), conf["n_boot"], env.cfg.get("seed", 42),
                     paired.clusters_of(env.loader, env.docs))
    items = list(dict.fromkeys(t.item.item_id for t in env.tasks))
    rows, scores = [], {}
    for name, recs in runs.items():
        decides = rules.apply_rules(env.dataset, env.loader, env.by_key, recs, exp="step1")   # the model answers everything
        paper = rules.apply_rules(env.dataset, env.loader, env.by_key, recs, exp="exp1")      # no expert evidence -> fixed answer
        m_d = evaluate_variant(env.dataset, env.loader, env.by_key, decides)
        m_p = evaluate_variant(env.dataset, env.loader, env.by_key, paper)
        complete = len(recs) == len(env.tasks)
        sc = paired.Scores(env.dataset, env.loader, env.by_key, decides, env.docs, items)
        paired.check_against_metrics(env.dataset, env.loader, env.by_key, decides, sc)
        scores[name] = sc
        lo, hi = paired.interval(sc.metric(W), conf["level"]) if complete else (None, None)
        calls = [c for r in recs for c in r["trace"].get("calls", [])]
        cost = sum(r["cost_usd"] + r.get("reused_cost_usd", 0.0) for r in recs)
        v = vs[name]
        rows.append({
            "dataset": env.dataset, "variant": name, "model": v["label"], "prompt": v["file"],
            "questions": len(recs), "complete": complete, "documents": len({r["doc_id"] for r in recs}),
            f"{main} model_decides": m_d["judgment"].get(main), "interval_low": lo, "interval_high": hi,
            f"{main} like_paper": m_p["judgment"].get(main),
            f"{other} model_decides": m_d["judgment"].get(other), f"{other} like_paper": m_p["judgment"].get(other),
            f"{main} questions_with_expert_evidence": (m_d.get("judgment_gold_available_only") or {}).get(main),
            "says_no_evidence_when_none": m_d["evidence"].get("correct_abstention"),
            "AC1 model_decides": m_d["judgment"].get("Gwet_AC1"), "cited_F1": m_d["evidence"].get("cited_F1"),
            "unparsable_answers": sum(r["final_answer"] is None for r in recs),
            "hit_token_limit": sum(bool(r["trace"].get("hit_token_limit")) for r in recs),
            "format_retries": sum(c["purpose"].endswith("_format_retry") for c in calls),
            "output_tokens_per_call": round(float(np.mean([c["out"] for c in calls])), 1) if calls else None,
            "cost_total_usd": round(cost, 4), "cost_per_question_cents": round(100 * cost / max(1, len(recs)), 4),
            "cost_per_document_usd": round(cost / max(1, len({r['doc_id'] for r in recs})), 4)})
    return pd.DataFrame(rows), scores, W


# ------------------------------------------------------------------ the decision
def _pick(verdicts, cost_a, cost_b, a, b, baseline):
    """The selection rule of the step file, for two options over the datasets. verdicts: 'a_better'|'b_better'|'same'."""
    a_wins, b_wins = "a_better" in verdicts, "b_better" in verdicts
    if a_wins and b_wins:
        return baseline, "conflict between the datasets -> the baseline"
    if b_wins:
        return b, "better in at least one dataset, not worse in the other"
    if a_wins:
        return a, "better in at least one dataset, not worse in the other"
    return (a if cost_a <= cost_b else b), "inside the margin of error in both datasets -> the cheaper"


def decide(evals, design, record=True, decisions_path=None):
    """evals: {dataset: (table, scores, W)} from evaluate(). Returns (decision, table of the comparisons)."""
    level, datasets = design["confidence"]["level"], list(evals)
    for ds, (tab, _, _) in evals.items():
        if len(tab) != len(variants(design)) or not tab["complete"].all():
            raise RuntimeError(f"{ds}: the step is decided only when all {len(variants(design))} variants are complete")
    cost = lambda name: sum(float(evals[ds][0].set_index("variant").loc[name, "cost_total_usd"]) for ds in datasets)  # noqa: E731
    comps, chosen = [], {}

    def compare(a, b, what):
        verdicts = []
        for ds in datasets:
            _, sc, W = evals[ds]
            c = paired.compare(sc[a], sc[b], W, level)
            verdicts.append(c["verdict"])
            comps.append({"comparison": what, "dataset": ds, "a": a, "b": b, f"{MAIN[ds]} a": c["a"], f"{MAIN[ds]} b": c["b"],
                          "b_minus_a": c["diff"], "interval_low": c["lo"], "interval_high": c["hi"],
                          "verdict": {"a_better": f"{a} better", "b_better": f"{b} better", "same": "inside the margin"}[c["verdict"]]})
        return verdicts

    for s in design["model_settings"]:                              # 1. the prompt of each model setting
        a, b = f"{s}_current", f"{s}_steps"
        if b not in variants(design):                               # tested with the current prompt only
            pick, why = a, "the only prompt tested for this setting"
        else:
            pick, why = _pick(compare(a, b, f"prompt for {s}"), cost(a), cost(b), a, b, baseline=a)
        chosen[s] = {"variant": pick, "prompt": variants(design)[pick]["file"], "why": why}
    a, b = chosen["qwen"]["variant"], chosen["qwenT"]["variant"]    # 2. Qwen: thinking off vs on
    pick, why = _pick(compare(a, b, "Qwen thinking off vs on"), cost(a), cost(b), a, b, baseline=a)
    thinking = {"thinking": pick == b, "variant": pick, "why": why}
    ranks = {}                                                      # 3. the two best settings
    for ds in datasets:
        tab = evals[ds][0].set_index("variant")
        order = sorted((c["variant"] for c in chosen.values()), key=lambda n: -tab.loc[n, f"{MAIN[ds]} model_decides"])
        for i, n in enumerate(order, 1):
            ranks.setdefault(n, []).append(i)
    best = sorted(ranks, key=lambda n: (np.mean(ranks[n]), cost(n)))
    decision = {"status": "passed", "deciding_number": design["deciding_number"],
                "prompt_per_model": chosen, "qwen": thinking,
                "ranking": [{"variant": n, "average_rank": float(np.mean(ranks[n])), "cost_usd": round(cost(n), 2)} for n in best],
                "best_two_settings": best[:2]}
    if record:
        D.record_decision(STEP, decision, decisions_path)
    return decision, pd.DataFrame(comps)


# ------------------------------------------------------------------ what a person reads
def plots(table, dataset, out_dir=None):
    """Two figures: both metrics side by side (the deciding one is marked, with its interval), and the cost per question."""
    import matplotlib.pyplot as plt
    main, other, x = MAIN[dataset], OTHER[dataset], np.arange(len(table))
    figs = []
    fig, axes = plt.subplots(1, 2, figsize=(max(11, 2.2 * len(table) + 7), 4.8), sharey=True)
    for ax, metric in zip(axes, sorted([main, other], key=lambda m: "F1" not in m)):   # F1 on the left, Accuracy on the right
        d, p = table[f"{metric} model_decides"].astype(float), table[f"{metric} like_paper"].astype(float)
        err = None
        if metric == main and table["interval_low"].notna().all():
            err = [d - table["interval_low"].astype(float), table["interval_high"].astype(float) - d]
        ax.bar(x - 0.2, d, 0.4, yerr=err, capsize=3, label="model decides", color="#2f7f7f")
        ax.bar(x + 0.2, p, 0.4, label="like the paper (no expert evidence -> fixed answer)", color="#9aa7b4")
        up = err[1] if err is not None else [0.0] * len(x)          # the number sits above the interval, not on it
        for xi, a, b, u in zip(x, d, p, up):
            ax.text(xi - 0.2, a + u + 0.02, f"{a:.3f}", ha="center", fontsize=8)
            ax.text(xi + 0.2, b + 0.02, f"{b:.3f}", ha="center", fontsize=8)
        ax.set_xticks(x)
        ax.set_xticklabels([v.replace("_", "\n") for v in table["variant"]], fontsize=9)
        ax.set_ylim(0, 1.1)
        ax.set_title(metric.replace("_", "-") + ("  (the deciding metric)" if metric == main else "  (reported only)"), fontsize=10)
        for s_ in ("top", "right"):
            ax.spines[s_].set_visible(False)
    axes[0].set_ylabel("score")
    h, l = axes[0].get_legend_handles_labels()
    fig.legend(h, l, loc="upper center", bbox_to_anchor=(0.5, 0.94), ncol=2, frameon=False, fontsize=9)
    fig.suptitle(f"Step 1, {dataset}: F1 and Accuracy of each variant (development sample)", y=1.0)
    fig.tight_layout(rect=(0, 0, 1, 0.9))
    figs.append(("step1_metric", fig))
    fig2, ax2 = plt.subplots(figsize=(max(8, 1.25 * len(table) + 2), 4.2))
    c = table["cost_per_question_cents"].astype(float)
    ax2.bar(x, c, color="#b06a00")
    for xi, v in zip(x, c):
        ax2.text(xi, v, f"{v:.3f}", ha="center", va="bottom", fontsize=8)
    ax2.set_xticks(x)
    ax2.set_xticklabels([v.replace("_", "\n") for v in table["variant"]], fontsize=9)
    ax2.set_ylabel("cost per question (US cents)")
    ax2.set_title(f"Step 1, {dataset}: cost per question")
    figs.append(("step1_cost_per_question", fig2))
    for name, f in figs:
        for s in ("top", "right"):
            f.axes[0].spines[s].set_visible(False)
        if name != "step1_metric":
            f.tight_layout()
        if out_dir:
            os.makedirs(os.path.join(out_dir, "plots"), exist_ok=True)
            f.savefig(os.path.join(out_dir, "plots", f"{name}_{dataset}.png"), dpi=300)
    return [f for _, f in figs]


def write_summary(tables, comparisons=None, decision=None, out_dir=OUT):
    """excel/step1_summary.xlsx: one sheet per dataset, the comparisons, and the decision with its rule."""
    from openpyxl import Workbook
    from evaluation.excel import write_sheet
    if not tables:
        return "(nothing saved yet: no results to summarize)"
    wb = Workbook()
    wb.remove(wb.active)
    num = {c: "0.000" for t in tables.values() for c in t.columns if t[c].dtype.kind == "f"}
    for ds, t in tables.items():
        write_sheet(wb, f"results {ds}", t, widths={"model": 26, "prompt": 22, "variant": 18}, formats=num, rtl=False,
                    note="model_decides = the model's answers + the fixed rules (decides). like_paper = no expert evidence -> fixed answer.")
    if comparisons is not None and len(comparisons):
        write_sheet(wb, "comparisons", comparisons, widths={"comparison": 26, "a": 18, "b": 18, "verdict": 26},
                    formats={c: "0.000" for c in comparisons.columns if comparisons[c].dtype.kind == "f"}, rtl=False,
                    note="b minus a on the deciding metric; interval from resampling clinical trials (medical) or contracts (legal), paired")
    if decision is not None:
        rows = [("deciding number", decision["deciding_number"])]
        rows += [(f"prompt for {s}", f"{c['prompt']}  ({c['why']})") for s, c in decision["prompt_per_model"].items()]
        rows += [("Qwen thinking", f"{'on' if decision['qwen']['thinking'] else 'off'}  ({decision['qwen']['why']})"),
                 ("best two settings", ", ".join(decision["best_two_settings"]))]
        write_sheet(wb, "decision", pd.DataFrame(rows, columns=["what", "decision"]), widths={"what": 26, "decision": 90}, rtl=False,
                    note="Rule: configs/steps/step1_qwen_thinking.yaml (written before the run)")
    os.makedirs(os.path.join(out_dir, "excel"), exist_ok=True)
    path = os.path.join(out_dir, "excel", "step1_summary.xlsx")
    wb.save(path)
    return path


def write_answers(env, runs, out_dir=OUT):
    """excel/<dataset>_step1_answers.xlsx: every question of every variant (answer, rule, evidence, cost). Slow."""
    from evaluation.answers_excel import build_workbook
    path = os.path.join(out_dir, "excel", f"{env.dataset}_step1_answers.xlsx")
    build_workbook(env.dataset, "step1", env.cfg, env.loader, env.by_key, runs, path)
    return path


def show_one(env, runs, variant, doc_id=None, item_id=None):
    """One saved question in full: what the model was shown and what it replied."""
    r = next((r for r in runs.get(variant, []) if (doc_id is None or r["doc_id"] == doc_id)
              and (item_id is None or r["item_id"] == item_id)), None)
    if r is None:
        return f"(no saved answer for {variant} yet)"
    return json.dumps(r, indent=2, ensure_ascii=False)
