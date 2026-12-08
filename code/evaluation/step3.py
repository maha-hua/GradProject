"""
STEP 3 — the effect of the search on the ANSWER: Qwen answers the same questions with the v1.0 search and with
the candidates of Step 2. The search is chosen here, on the answer, not on the sentence count.

The design (metric, selection rule) is in configs/steps/step3_search_effect.yaml. What is compared comes from
configs/decisions.yaml: the Qwen setting of Step 1 and the candidates of Step 2. Nothing is chosen in this file.

  setup()        refuses to start unless Steps 0, 1 and 2 have passed                         free
  estimate()     a rough cost before anything runs                                             free
  run()          PAID: resumable, stops at the cost cap, needs confirm=True
  evaluate()     the answers of every search (after the fixed rules), with intervals
  found_but_not_counted()   answers by how much of the expert evidence the search returned    free
  decide()       applies the selection rule and writes the chosen search to configs/decisions.yaml
  plots(), write_summary(), write_answers()   what a person reads

The notebook notebooks/step3_search_effect_on_answers.ipynb only calls these functions.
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
from core.io import Runner, apply_overrides, load_config, local_work_dir, read_jsonl, use_mock_models   # noqa: E402
from data.base import load_dataset                                # noqa: E402
from evaluation import metrics as M                               # noqa: E402
from evaluation import paired, rules, step2                       # noqa: E402
from evaluation.evaluate import evaluate_variant, judgment       # noqa: E402
from experiments import step3_answer                              # noqa: E402
from retrieval import Retriever                                   # noqa: E402

STEP = "step3_search_effect"
DRIVE = "/content/drive/MyDrive"
SHARED = os.path.join(DRIVE, "GradProject-shared")
OUT = os.path.join(DRIVE, "GradProject-v1.1", "results", "step3_search_effect")
MAIN = {"medical": "F1", "legal": "Accuracy"}
OTHER = {"medical": "Accuracy", "legal": "Macro_F1"}   # shown next to the deciding metric; never used to decide


# ------------------------------------------------------------------ what is compared (read, never chosen here)
def plan(decisions_path=None):
    """The Qwen setting (Step 1), the searches (v1.0 + the candidates of Step 2) and their definitions."""
    d1 = D.require("step1_qwen_thinking", decisions_path)
    d2 = D.require("step2_search", decisions_path)
    s2 = D.load_step("step2_search")
    qwen = "on" if (d1.get("qwen") or {}).get("thinking") else "off"
    if d2.get("qwen_setting") != qwen:
        raise RuntimeError(f"Step 2 ran Qwen with thinking {d2.get('qwen_setting')!r} but Step 1 chose {qwen!r}: rerun Step 2 with the same setting")
    w = s2["qwen_settings"][qwen]
    defs = {v["name"]: v for v in s2["variants"]}
    names = [s2["baseline"]] + [c for c in d2.get("candidates_for_step3") or [] if c != s2["baseline"]]
    return SimpleNamespace(qwen=qwen, writer=w["name"], model=w["model"], label=w["label"], spec=w.get("spec") or {},
                           baseline=s2["baseline"], names=names, defs=defs, query_prompts=s2["query_prompts"],
                           order=[v["name"] for v in s2["variants"]])


def variants(pl):
    return {n: pl.defs[n] for n in pl.names}


def _merge(a, b):
    for k, v in b.items():
        if isinstance(v, dict) and isinstance(a.get(k), dict):
            _merge(a[k], v)
        else:
            a[k] = copy.deepcopy(v)
    return a


def variant_cfg(cfg, pl, v):
    """The settings one run uses (saved next to its results)."""
    c = copy.deepcopy(cfg)
    apply_overrides(c, {"retrieval": copy.deepcopy(v.get("retrieval") or {})})
    c["step3_model"] = _merge(copy.deepcopy(c["models"][pl.model]), pl.spec)
    c["step3_search"] = {"variant": v["name"], "label": v["label"], "query_prompt": v["query_prompt"]}
    return c


# ------------------------------------------------------------------ setup
def setup(dataset, shared=SHARED, mock=False, sample_path=None, sizes=None, limit_docs=None, decisions_path=None,
          step2_out=None):
    """Everything one dataset needs. Refuses to start unless Steps 0, 1 and 2 have passed."""
    D.require("step0_check_basics", decisions_path)
    pl = plan(decisions_path)
    cfg = load_config(dataset)
    if mock:
        use_mock_models(cfg)
    loader = load_dataset(cfg, shared)
    tasks = dev_sample.tasks_of(dataset, loader, cfg.get("seed", 42), sample_path, sizes, limit_docs)
    env = SimpleNamespace(dataset=dataset, cfg=cfg, loader=loader, tasks=tasks, mock=mock, plan=pl,
                          by_key={t.key: t for t in tasks}, docs=sorted({t.doc.doc_id for t in tasks}),
                          step2_out=step2_out or step2.OUT)
    env.gold = {t.key: step2.clean_gold(t) for t in tasks if t.gold_units}
    return env


def describe(env):
    with_gold = sum(bool(t.gold_units) for t in env.tasks)
    return {"dataset": env.dataset, "documents": len(env.docs), "questions": len(env.tasks),
            "with_expert_evidence": with_gold, "without_expert_evidence": len(env.tasks) - with_gold,
            "model": env.plan.label, "searches": ", ".join(env.plan.names)}


def saved_queries(env, prompt_name):
    """Qwen's queries saved by Step 2 for one query prompt: {question key: saved line}."""
    path = os.path.join(step2.queries_dir(env.step2_out, env.dataset, env.plan.writer, prompt_name), "predictions.jsonl")
    return {f"{r['doc_id']}|{r['item_id']}": r for r in read_jsonl(path) if f"{r['doc_id']}|{r['item_id']}" in env.by_key}


# ------------------------------------------------------------------ cost before running
def estimate(env, design):
    """A ROUGH cost per search (text length / 4 = tokens, assumed answer lengths). The pilot measures the real one."""
    a, pl, rows = design["assumed"], env.plan, []
    spec = _merge(copy.deepcopy(env.cfg["models"][pl.model]), pl.spec)
    price = spec.get("price_per_m", {})
    fixed = len(prompts.load("judge")) + len(prompts.load("system")) + len(str(env.cfg["domain"]))
    out_tok = a["output_tokens"] + (a["thinking_extra"] if pl.spec else 0)
    for name, v in variants(pl).items():
        have = saved_queries(env, v["query_prompt"])
        chars = 0
        for t in env.tasks:
            mean_len = sum(len(u.text) for u in t.doc.units) / max(1, len(t.doc.units))
            chars += fixed + 32 * (mean_len + 8) + len(t.item.question) + len(t.item.instruction or "") + sum(len(o) + 4 for o in t.item.options)
        to_write = sum(t.key not in have for t in env.tasks)
        tin = chars / 4 + to_write * a["query_input_tokens"]
        tout = out_tok * len(env.tasks) + to_write * (a["query_output_tokens"] + (a["thinking_extra"] if pl.spec else 0))
        rows.append({"dataset": env.dataset, "search": v["label"], "variant": name, "questions": len(env.tasks),
                     "queries_from_step2": len(env.tasks) - to_write, "queries_to_write": to_write,
                     "est_input_tokens": int(tin), "est_output_tokens": int(tout),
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
    """Answer the sample (or its first `limit_docs` documents = the pilot) with every search.
    Finished questions are skipped, so the pilot is part of the full run and nothing is paid twice."""
    if not confirm:
        print("Nothing was run. Read the cost above, then call run(..., confirm=True).")
        return []
    tasks, pl = env.tasks, env.plan
    if limit_docs:
        keep = set(env.docs[:limit_docs])
        tasks = [t for t in tasks if t.doc.doc_id in keep]
    cap, spent = design["cost_cap_usd"], {"usd": spent_so_far(out_dir=out_dir)}
    cache = None if env.mock else Cache(os.path.join(local_work_dir(), f"llm_cache_step3_{env.dataset}.sqlite"))
    summaries = []
    for name, v in variants(pl).items():
        if names and name not in names:
            continue
        vcfg = variant_cfg(env.cfg, pl, v)
        llm = LLM(pl.writer, vcfg["step3_model"], vcfg.get("temperature", 0.0), vcfg.get("seed", 42),
                  vcfg.get("max_output_tokens", 400), cache)
        ret = Retriever(vcfg)
        ret.prepare({t.doc.doc_id: t.doc for t in tasks}.values())
        p = pl.query_prompts[v["query_prompt"]]
        folder = run_dir(out_dir, env.dataset, name)
        os.makedirs(os.path.join(folder, "prompts_used"), exist_ok=True)
        for f in ("system", "judge", p["file"]):                   # the exact prompts this run used
            shutil.copy(os.path.join(os.path.dirname(prompts.__file__), f + ".txt"), os.path.join(folder, "prompts_used"))
        fn = step3_answer.make_fn(vcfg, llm, ret, name, v["query_prompt"], p["kind"], p["file"],
                                  saved_queries(env, v["query_prompt"]), spent, cap)
        meta = {"step": STEP, "dataset": env.dataset, "variant": name, "model": pl.label, "prompt": "judge",
                "documents": len({t.doc.doc_id for t in tasks}), "mock": env.mock}
        s = Runner(os.path.join(folder, "predictions.jsonl"), vcfg, concurrency, meta=meta).run(tasks, fn)
        summaries.append(s)
        _log_run(out_dir, meta, s)
        print(f"   spent in this step so far: ${spent['usd']:.2f} of the ${cap} cap\n")
    return summaries


def _log_run(out_dir, meta, s):
    """One line per run in results/run_log.csv (same file and columns as Steps 1 and 2)."""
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


def load_runs(env, out_dir=OUT):
    """{search: saved records} for the searches that have results (only questions of the sample)."""
    out = {}
    for name in env.plan.names:
        recs = [r for r in read_jsonl(os.path.join(run_dir(out_dir, env.dataset, name), "predictions.jsonl"))
                if f"{r['doc_id']}|{r['item_id']}" in env.by_key]
        if recs:
            out[name] = recs
    return out


def _total(r):
    return r["cost_usd"] + r.get("reused_cost_usd", 0.0)


def projected_cost(env, runs):
    """After the pilot: measured cost per question x questions of the full sample, and the health of the output."""
    rows = []
    for name, recs in runs.items():
        per_q = float(np.mean([r["cost_usd"] for r in recs]))
        calls = [c for r in recs for c in r["trace"].get("calls", []) if c["purpose"].startswith("judge")]
        src = pd.Series([r["trace"].get("query_source") for r in recs]).value_counts().to_dict()
        rows.append({"dataset": env.dataset, "variant": name, "questions_done": len(recs), "questions_total": len(env.tasks),
                     "cost_per_question_cents": round(100 * per_q, 4),
                     "judge_output_tokens_per_call": round(float(np.mean([c["out"] for c in calls])), 1) if calls else None,
                     "sentences_shown": round(float(np.mean([len(r["trace"]["retrieved_uids"]) for r in recs])), 1),
                     "queries_from_step2": src.get("step2", 0), "queries_written_now": src.get("written_now", 0),
                     "fell_back_to_fixed_query": src.get("fallback_fixed_query", 0),
                     "unparsable": sum(r["final_answer"] is None for r in recs),
                     "hit_token_limit": sum(bool(r["trace"].get("hit_token_limit")) for r in recs),
                     "projected_full_cost_usd": round(per_q * len(env.tasks), 2)})
    return pd.DataFrame(rows)


# ------------------------------------------------------------------ evaluation
def evaluate(env, design, runs):
    """Every search, on the answer after the two fixed rules. Returns (table, {search: Scores}, bootstrap draws)."""
    main, other, conf, pl = MAIN[env.dataset], OTHER[env.dataset], design["confidence"], env.plan
    W = paired.draws(len(env.docs), conf["n_boot"], env.cfg.get("seed", 42),
                     paired.clusters_of(env.loader, env.docs))
    items = list(dict.fromkeys(t.item.item_id for t in env.tasks))
    rows, scores = [], {}
    for name, recs in runs.items():
        ruled = rules.apply_rules(env.dataset, env.loader, env.by_key, recs)
        m = evaluate_variant(env.dataset, env.loader, env.by_key, ruled)
        complete = len(recs) == len(env.tasks)
        sc = paired.Scores(env.dataset, env.loader, env.by_key, ruled, env.docs, items)
        paired.check_against_metrics(env.dataset, env.loader, env.by_key, ruled, sc)
        scores[name] = sc
        lo, hi = paired.interval(sc.metric(W), conf["level"]) if complete else (None, None)
        gold_recs = [r for r in recs if env.gold.get(f"{r['doc_id']}|{r['item_id']}")]
        rec_clean = [len(set(env.gold[f"{r['doc_id']}|{r['item_id']}"]) & set(r["trace"]["retrieved_uids"]))
                     / len(env.gold[f"{r['doc_id']}|{r['item_id']}"]) for r in gold_recs]
        docs = len({r["doc_id"] for r in recs})
        cost = sum(_total(r) for r in recs)
        # The questions the expert DID give evidence for, scored on the same ruled records as `m`.
        # evaluate_variant only reports this subset for experiment 1, so it is computed here.
        gold_rows = []
        for r in ruled:
            t = env.by_key.get(f"{r['doc_id']}|{r['item_id']}")
            if t is None or not t.gold_units:
                continue
            g = env.loader.gold_answer(t)
            if g is not None:
                gold_rows.append((t, r["final_answer"], g))
        gold_main = judgment(env.dataset, gold_rows)[0].get(main) if gold_rows else None
        rows.append({
            "dataset": env.dataset, "search": pl.defs[name]["label"], "variant": name, "model": pl.label,
            "query_prompt": pl.defs[name]["query_prompt"], "questions": len(recs), "complete": complete, "documents": docs,
            main: m["judgment"].get(main), "interval_low": lo, "interval_high": hi, other: m["judgment"].get(other),
            f"{main} questions_with_expert_evidence": gold_main,
            "n_questions_with_expert_evidence": len(gold_rows),
            "says_no_evidence_when_none": m["evidence"].get("correct_abstention"),
            "AC1": m["judgment"].get("Gwet_AC1"), "cited_F1": m["evidence"].get("cited_F1"),
            "expert_sentences_returned": float(np.mean(rec_clean)) if rec_clean else None,
            "sentences_shown": float(np.mean([len(r["trace"]["retrieved_uids"]) for r in recs])),
            "unparsable_answers": sum(r["final_answer"] is None for r in recs),
            "hit_token_limit": sum(bool(r["trace"].get("hit_token_limit")) for r in recs),
            "cost_total_usd": round(cost, 4), "cost_per_question_cents": round(100 * cost / max(1, len(recs)), 4),
            "cost_per_document_usd": round(cost / max(1, docs), 4)})
    return pd.DataFrame(rows), scores, W


def found_but_not_counted(env, runs):
    """Questions WITH expert evidence, grouped by how much of it (titles removed) the search returned: how often is
    the answer correct? A high share in the 'none' row means the sentence count underrates the search."""
    rows = []
    for name, recs in runs.items():
        ruled = rules.apply_rules(env.dataset, env.loader, env.by_key, recs)
        groups = {"none": [], "some": [], "all": []}
        for r in ruled:
            key = f"{r['doc_id']}|{r['item_id']}"
            g = env.gold.get(key)
            if not g:
                continue
            t = env.by_key[key]
            n = len(set(g) & set(r["trace"]["retrieved_uids"]))
            ok = bool(M.is_correct(r["final_answer"], env.loader.gold_answer(t), t.item))
            groups["none" if n == 0 else "all" if n == len(g) else "some"].append(ok)
        total = sum(len(x) for x in groups.values())
        for label, oks in groups.items():
            rows.append({"dataset": env.dataset, "search": env.plan.defs[name]["label"], "variant": name,
                         "expert_sentences_returned": label, "questions": len(oks),
                         "share_of_questions": len(oks) / total if total else None,
                         "answer_correct": float(np.mean(oks)) if oks else None})
    return pd.DataFrame(rows)


# ------------------------------------------------------------------ the decision
def _accepted(verdicts):
    """The rule of the step file for one candidate against the baseline, over the datasets."""
    return "b_better" in verdicts and "a_better" not in verdicts


def is_complete(evals, env_plan, design):
    return set(evals) == set(design["datasets"]) and all(
        len(t) == len(env_plan.names) and bool(t["complete"].all()) for t, _, _ in evals.values())


def decide(evals, pl, design, record=True, decisions_path=None):
    """evals: {dataset: (table, scores, W)} from evaluate(). Returns (decision, table of the comparisons)."""
    if not is_complete(evals, pl, design):
        raise RuntimeError(f"Step 3 is decided only when the {len(pl.names)} searches are complete in both datasets")
    level, comps = design["confidence"]["level"], []

    def compare(a, b, what):
        verdicts = []
        for ds, (_, sc, W) in evals.items():
            c = paired.compare(sc[a], sc[b], W, level)
            verdicts.append(c["verdict"])
            comps.append({"comparison": what, "dataset": ds, "metric": MAIN[ds], "a": a, "b": b, "a value": c["a"],
                          "b value": c["b"], "b_minus_a": c["diff"], "interval_low": c["lo"], "interval_high": c["hi"],
                          "verdict": {"a_better": f"{a} better", "b_better": f"{b} better", "same": "inside the margin"}[c["verdict"]]})
        return verdicts

    cands = [n for n in pl.names if n != pl.baseline]
    accepted = [c for c in cands if _accepted(compare(pl.baseline, c, f"{c} vs v1.0 search"))]
    if not accepted:
        chosen, why = pl.baseline, "no candidate was accepted: the v1.0 search stays" if cands else "Step 2 passed no candidate"
    elif len(accepted) == 1:
        chosen, why = accepted[0], "the only accepted candidate"
    else:
        if len(accepted) > 2:
            # the selection rule of step3_search_effect.yaml is written for at most two accepted candidates;
            # [:2] used to drop the rest without a word, which would decide the step on an incomplete comparison
            raise RuntimeError(
                f"{len(accepted)} candidates were accepted ({', '.join(accepted)}), but the selection rule of "
                f"this step compares two. Extend the rule in configs/steps/step3_search_effect.yaml first.")
        a, b = sorted(accepted, key=pl.order.index)[:2]
        v = compare(a, b, "the two accepted candidates")
        if "b_better" in v and "a_better" not in v:
            chosen, why = b, "both accepted; this one is better than the other"
        elif "a_better" in v and "b_better" not in v:
            chosen, why = a, "both accepted; this one is better than the other"
        else:
            chosen, why = a, "both accepted, neither better than the other: the one with fewer changes"
    v = pl.defs[chosen]
    decision = {"status": "passed", "qwen_setting": pl.qwen, "search": chosen, "search_label": v["label"], "why": why,
                "accepted": accepted, "retrieval": copy.deepcopy(v.get("retrieval") or {}),
                "query_prompt": v["query_prompt"], "query_prompt_file": pl.query_prompts[v["query_prompt"]]["file"],
                "source": "notebooks/step3_search_effect_on_answers.ipynb"}
    if record:
        D.record_decision(STEP, decision, decisions_path)
    return decision, pd.DataFrame(comps)


# ------------------------------------------------------------------ what a person reads
def plots(table, fbnc, dataset, out_dir=None):
    """Three figures: both metrics per search (the deciding one with its interval); answers by how much expert
    evidence the search returned; cost per question."""
    import matplotlib.pyplot as plt
    if table.empty:
        return []
    main, other, x, figs = MAIN[dataset], OTHER[dataset], np.arange(len(table)), []
    ticks = [s.replace(" + ", "\n+ ") for s in table["search"]]

    fig, axes = plt.subplots(1, 2, figsize=(max(10, 2.6 * len(table) + 4), 4.6), sharey=True)
    for ax, metric in zip(axes, sorted([main, other], key=lambda m: "F1" not in m)):   # F1 on the left
        y = table[metric].astype(float)
        err = None
        if metric == main and table["interval_low"].notna().all():
            err = [y - table["interval_low"].astype(float), table["interval_high"].astype(float) - y]
        ax.bar(x, y, 0.55, yerr=err, capsize=3, color="#2f7f7f")
        up = err[1] if err is not None else [0.0] * len(x)
        for xi, a, u in zip(x, y, up):
            ax.text(xi, a + u + 0.02, f"{a:.3f}", ha="center", fontsize=9)
        ax.set_xticks(x)
        ax.set_xticklabels(ticks, fontsize=8.5)
        ax.set_ylim(0, 1.1)
        ax.set_title(metric.replace("_", "-") + ("  (the deciding metric)" if metric == main else "  (reported only)"), fontsize=10)
        for s_ in ("top", "right"):
            ax.spines[s_].set_visible(False)
    axes[0].set_ylabel("score (answers after the fixed rules)")
    fig.suptitle(f"Step 3, {dataset}: answers of {table['model'].iloc[0]} with each search (development sample)", y=1.0)
    fig.tight_layout(rect=(0, 0, 1, 0.95))
    figs.append(("step3_metric", fig))

    if fbnc is not None and len(fbnc):
        fig2, ax2 = plt.subplots(figsize=(max(8, 2.2 * len(table) + 3), 4.4))
        cats, colors = ["none", "some", "all"], ["#b06a00", "#9aa7b4", "#2f7f7f"]
        for j, (cat, col) in enumerate(zip(cats, colors)):
            d = fbnc[fbnc["expert_sentences_returned"] == cat].set_index("variant")
            ys = [float(d.loc[v, "answer_correct"]) if v in d.index and d.loc[v, "answer_correct"] == d.loc[v, "answer_correct"] else np.nan for v in table["variant"]]
            ns = [int(d.loc[v, "questions"]) if v in d.index else 0 for v in table["variant"]]
            pos = x - 0.27 + 0.27 * j
            ax2.bar(pos, ys, 0.25, color=col, label=f"search returned {cat.upper()} of the expert's sentences")
            for xi, yv, n in zip(pos, ys, ns):
                if yv == yv:
                    ax2.text(xi, yv + 0.015, f"{yv:.2f}\nn={n}", ha="center", fontsize=7.5)
        ax2.set_xticks(x)
        ax2.set_xticklabels(ticks, fontsize=8.5)
        ax2.set_ylim(0, 1.18)
        ax2.set_ylabel("share of correct answers")
        ax2.set_title(f"Step 3, {dataset}: is the answer correct when the count says the evidence was missed?", pad=70, fontsize=10.5)
        ax2.legend(loc="lower center", bbox_to_anchor=(0.5, 1.0), ncol=1, frameon=False, fontsize=8.5)
        for s_ in ("top", "right"):
            ax2.spines[s_].set_visible(False)
        fig2.tight_layout()
        figs.append(("step3_found_but_not_counted", fig2))

    fig3, ax3 = plt.subplots(figsize=(max(7, 1.8 * len(table) + 3), 4.0))
    c = table["cost_per_question_cents"].astype(float)
    ax3.bar(x, c, 0.55, color="#b06a00")
    for xi, v in zip(x, c):
        ax3.text(xi, v, f"{v:.3f}", ha="center", va="bottom", fontsize=8.5)
    ax3.set_xticks(x)
    ax3.set_xticklabels(ticks, fontsize=8.5)
    ax3.set_ylabel("cost per question (US cents)")
    ax3.set_title(f"Step 3, {dataset}: cost per question (query + answer)")
    for s_ in ("top", "right"):
        ax3.spines[s_].set_visible(False)
    fig3.tight_layout()
    figs.append(("step3_cost_per_question", fig3))

    for name, f in figs:
        if out_dir:
            os.makedirs(os.path.join(out_dir, "plots"), exist_ok=True)
            f.savefig(os.path.join(out_dir, "plots", f"{name}_{dataset}.png"), dpi=300)
    return [f for _, f in figs]


def write_summary(tables, fbnc, design, comparisons=None, decision=None, out_dir=OUT):
    """excel/step3_summary.xlsx: one sheet per dataset, found-but-not-counted, the comparisons, the decision."""
    from openpyxl import Workbook
    from evaluation.excel import write_sheet
    if not tables:
        return "(nothing saved yet: no results to summarize)"
    wb = Workbook()
    wb.remove(wb.active)
    fmt = lambda df: {c: "0.000" for c in df.columns if df[c].dtype.kind == "f"}       # noqa: E731
    for ds, t in tables.items():
        write_sheet(wb, f"results {ds}", t, widths={"search": 30, "variant": 18, "model": 20}, formats=fmt(t), rtl=False,
                    note=f"Answers after the two fixed rules. Deciding metric: {MAIN[ds]} (with its 95% interval, resampling clinical trials in medical and contracts in legal).")
    if fbnc is not None and len(fbnc):
        write_sheet(wb, "found but not counted", fbnc, widths={"search": 30, "variant": 18, "expert_sentences_returned": 20},
                    formats=fmt(fbnc), rtl=False, note=" ".join(design["also_reported"].split()))
    if comparisons is not None and len(comparisons):
        write_sheet(wb, "comparisons", comparisons, widths={"comparison": 34, "a": 18, "b": 18, "verdict": 26},
                    formats=fmt(comparisons), rtl=False,
                    note="b minus a on the deciding metric; interval from resampling clinical trials (medical) or contracts (legal), paired")
    if decision is not None:
        rows = [("chosen search", f"{decision['search_label']}  ({decision['search']})"), ("why", decision["why"]),
                ("accepted candidates", ", ".join(decision["accepted"]) or "none"), ("query prompt", decision["query_prompt_file"]),
                ("search settings", json.dumps(decision["retrieval"])), ("Qwen setting", f"thinking {decision['qwen_setting']}")]
        write_sheet(wb, "decision", pd.DataFrame(rows, columns=["what", "decision"]), widths={"what": 26, "decision": 110}, rtl=False,
                    note="Rule: " + " ".join(design["selection_rule"].split()))
    os.makedirs(os.path.join(out_dir, "excel"), exist_ok=True)
    path = os.path.join(out_dir, "excel", "step3_summary.xlsx")
    wb.save(path)
    return path


def write_answers(env, runs, out_dir=OUT):
    """excel/<dataset>_step3_answers.xlsx: every question of every search (answer, rule, evidence, query, cost). Slow."""
    from evaluation.answers_excel import build_workbook
    path = os.path.join(out_dir, "excel", f"{env.dataset}_step3_answers.xlsx")
    build_workbook(env.dataset, "exp3", env.cfg, env.loader, env.by_key, runs, path)
    return path


def show_one(runs, variant, doc_id=None, item_id=None):
    """One saved question in full: the query, what the search returned and what the model replied."""
    r = next((r for r in runs.get(variant, []) if (doc_id is None or r["doc_id"] == doc_id)
              and (item_id is None or r["item_id"] == item_id)), None)
    if r is None:
        return f"(no saved answer for {variant} yet)"
    return json.dumps(r, indent=2, ensure_ascii=False)
