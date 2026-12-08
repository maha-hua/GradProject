"""
STEP 6 — the final test: every experiment on the TEST split, once, with the settings fixed in Steps 1 to 3.

The design (models, experiments, search, metrics, comparisons, the three notebooks) is in
configs/steps/step6_final_test.yaml, written before the run. Nothing is chosen in this file.

The work is cut into three PARTS, one notebook each:
  a   experiment 1 (expert evidence, three models), then experiment 2 (full document, the best of them)
  b   experiment 3 (one agent + search, three models) and 3b (the same agent searches again)
  c   experiments 4 and 5 (two agents + arbiter, without and with searching again)
a and b never read each other's files, so they can run at the same time in two sessions. c starts from the first
answers b saved for Qwen and Glimmer (the SAME answers as experiment 3), so "3 against 4" changes one thing only.

  setup()                  refuses to start unless Steps 0 to 3 have passed                     free
  plan()                   the runs of a part, in the order they must run
  estimate()               a rough cost per run, before anything runs                           free
  run()                    PAID: resumable, stops at the cost cap of its part, needs confirm=True
  projected_cost()         after the pilot: measured cost per question x the questions that are left
  choose_full_document()   applies the written rule once experiment 1 is complete, and saves the model
  results()                tables of a part (or of everything): four metrics, intervals, comparisons
  plots(), write_summary(), write_answers()   what a person reads

Where things are written (results/step6_final_test/):
  raw/      stage_a/<dataset>/test/<model>.jsonl, <experiment>/<dataset>/<model or multi>/predictions.jsonl
  excel/    one workbook per experiment and dataset, one summary per notebook, final_summary.xlsx
  plots/    every figure at 300 dpi
"""
import copy
import csv
import datetime
import importlib
import json
import os
import sys
import threading
from types import SimpleNamespace

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from core import decisions as D                                    # noqa: E402
from core.context import build_context                             # noqa: E402
from core.io import EXP_FOLDERS, Runner, load_config, read_jsonl, stage_a_path, use_mock_models   # noqa: E402
from data.base import load_dataset                                 # noqa: E402
from evaluation import metrics as M                                # noqa: E402
from evaluation import paired, rules                               # noqa: E402
from evaluation.evaluate import evaluate_variant, judgment         # noqa: E402
from retrieval import is_heading                                   # noqa: E402

STEP = "step6_final_test"
DRIVE = "/content/drive/MyDrive"
SHARED = os.path.join(DRIVE, "GradProject-shared")
OUT = os.path.join(DRIVE, "GradProject-v1.1", "results", "step6_final_test")
EXPS = {"stage_a": "experiments.stage_a", "exp1": "experiments.exp1_gold", "exp2": "experiments.exp2_full",
        "exp3": "experiments.exp3_single", "exp3b": "experiments.exp3b_research",
        "exp4": "experiments.exp4_multi", "exp5": "experiments.exp5_multi_research"}
PART_OF = {"exp1": "a", "exp2": "a", "stage_a": "b", "exp3": "b", "exp3b": "b", "exp4": "c", "exp5": "c"}
FOLDER_PART = {**{EXP_FOLDERS[e]: p for e, p in PART_OF.items() if e != "stage_a"}, "stage_a": "b"}
SEARCHES = ("exp3", "exp3b", "exp4", "exp5")                        # the experiments that search
KEY = {"F1": "F1", "Accuracy": "Accuracy", "Macro_F1": "Macro_F1", "Gwet_AC1": "AC1", "cited_F1": "cited_F1"}
BEST = "BEST"                                                       # placeholder: the model of the full document


def _key(r):
    return f"{r['doc_id']}|{r['item_id']}"


def raw_root(out_dir):
    return os.path.join(out_dir, "raw")


# ------------------------------------------------------------------ setup
def search_overrides(design):
    """The settings of the chosen search: its retrieval settings and its query prompt, read from the Step 2 design."""
    s2 = D.load_step("step2_search")
    v = next(x for x in s2["variants"] if x["name"] == design["search"]["variant"])
    qp = s2["query_prompts"][v["query_prompt"]]
    return {"retrieval": copy.deepcopy(v.get("retrieval") or {}),
            "query_prompt": {"name": v["query_prompt"], "file": qp["file"], "kind": qp["kind"]}}, v


def setup(dataset, design=None, shared=SHARED, out_dir=OUT, mock=False, decisions_path=None):
    """Everything one dataset needs. Refuses to start unless Steps 0 to 3 have passed."""
    design = design or D.load_step(STEP)
    for step in ("step0_check_basics", "step1_qwen_thinking", "step2_search", "step3_search_effect"):
        D.require(step, decisions_path)
    d1 = D.load_decisions(decisions_path)["step1_qwen_thinking"]
    if (d1.get("qwen") or {}).get("thinking"):
        raise RuntimeError("Step 1 chose Qwen with thinking ON, but configs/base.yaml runs Qwen with thinking off: "
                           "write the Step 1 setting into base.yaml before the final test")
    ov, variant = search_overrides(design)
    cfg = load_config(dataset, ov)
    if mock:
        use_mock_models(cfg)
    loader = load_dataset(cfg, shared)
    split = design["split"]
    tasks = loader.tasks(split)
    env = SimpleNamespace(dataset=dataset, design=design, cfg=cfg, loader=loader, split=split, tasks=tasks, mock=mock,
                          shared=shared, out_dir=out_dir, by_key={t.key: t for t in tasks},
                          docs=sorted({t.doc.doc_id for t in tasks}), search=variant, overrides=ov, contexts={})
    env.gold = {t.key: clean_gold(t) for t in tasks if t.gold_units}
    return env


def clean_gold(task):
    """The expert's evidence without section titles (a title is not evidence), as in Steps 2 and 3."""
    units = task.doc.unit_map()
    return sorted(u for u in task.gold_units if u in units and not is_heading(units[u]))


def describe(env):
    with_gold = sum(bool(t.gold_units) for t in env.tasks)
    return {"dataset": env.dataset, "split": env.split, "documents": len(env.docs), "questions": len(env.tasks),
            "with_expert_evidence": with_gold, "without_expert_evidence": len(env.tasks) - with_gold,
            "search": env.search["label"], "query_prompt": env.overrides["query_prompt"]["file"]}


def context(env, run):
    """The settings one run uses: the chosen search for everyone + the model of this run (or the two agents)."""
    name = run.model or "multi"
    if name not in env.contexts:
        ov = copy.deepcopy(env.overrides)
        if run.model:
            ov.update({"best_single": run.model, "agents": [run.model]})
        else:
            two = env.design["two_agents"]
            ov.update({"agents": list(two["agents"]), "arbiter": two["arbiter"]})
        env.contexts[name] = build_context(env.dataset, env.shared, raw_root(env.out_dir), mock=env.mock, overrides=ov)
    return env.contexts[name]


# ------------------------------------------------------------------ the runs
def _run(exp, variant, model, needs=(), paid=True):
    return SimpleNamespace(id=f"{exp}/{variant}", exp=exp, variant=variant, model=model, needs=list(needs), paid=paid,
                           part=PART_OF[exp], pending=variant == BEST)


def plan(env, part=None):
    """The runs in the order they must run (all three parts, or one). A run = (experiment, model or 'multi').
    Experiment 2 has one run: the model chosen by the rule; until it is chosen the run is 'exp2/BEST' and waits."""
    design, models, two = env.design, env.design["single_models"], env.design["two_agents"]
    best = full_document_model(env)
    runs = [_run("exp1", m, m) for m in models]
    runs.append(_run("exp2", best or BEST, best))
    runs += [_run("stage_a", m, m) for m in models]
    runs += [_run("exp3", m, m, needs=[m], paid=False) for m in models]
    runs += [_run("exp3b", m, m, needs=[m]) for m in models]
    runs += [_run(exp, "multi", None, needs=two["agents"]) for exp in ("exp4", "exp5")]
    assert {r.exp for r in runs if r.exp != "stage_a"} == {e for p in design["parts"].values() for e in p["experiments"]}
    return [r for r in runs if part is None or r.part == part]


def reported(env, part=None):
    """The runs that appear in the tables (the first answers are shown as experiment 3)."""
    return [r for r in plan(env, part) if r.exp != "stage_a" and not r.pending]


def run_file(env, run):
    if run.exp == "stage_a":
        return stage_a_path(raw_root(env.out_dir), env.dataset, env.split, run.variant)
    return os.path.join(raw_root(env.out_dir), EXP_FOLDERS[run.exp], env.dataset, run.variant, "predictions.jsonl")


def saved(env, run):
    """The saved answers of one run (only questions of this split)."""
    if run.pending:
        return []
    return [r for r in read_jsonl(run_file(env, run)) if _key(r) in env.by_key]


def status(env, part=None):
    """One line per run: how many questions are saved, and what it has cost so far."""
    rows = []
    for run in plan(env, part):
        recs = saved(env, run)
        rows.append({"dataset": env.dataset, "notebook": "step6" + run.part, "run": run.id, "questions_saved": len(recs),
                     "questions_total": len(env.tasks), "complete": len(recs) == len(env.tasks),
                     "note": "waits for the rule (experiment 1 must be complete)" if run.pending
                     else ("free: the first answers, copied" if not run.paid else ""),
                     "spent_usd": round(sum(r.get("cost_usd", 0.0) for r in recs), 4)})
    return pd.DataFrame(rows)


def spent_so_far(out_dir=OUT, part=None):
    """Money recorded in the files of one part (or of all), both datasets, every session."""
    total, root0 = 0.0, raw_root(out_dir)
    for root, _, files in os.walk(root0):
        top = os.path.relpath(root, root0).split(os.sep)[0]
        if part is not None and FOLDER_PART.get(top) != part:
            continue
        for f in files:
            if f.endswith(".jsonl") and f != "errors.jsonl":
                total += sum(r.get("cost_usd", 0.0) for r in read_jsonl(os.path.join(root, f)))
    return total


# ------------------------------------------------------------------ cost before running
def estimate(env, part=None):
    """The ROUGH cost table of the design file (v1.0 test costs scaled; not a measurement)."""
    rough = env.design["rough_cost_usd"][env.dataset]
    rows = []
    for run in plan(env, part):
        done = len(saved(env, run))
        if run.pending:
            options = [rough[f"exp2/{m}"] for m in env.design["single_models"]]
            cost, note = max(options), f"model not chosen yet: between {min(options)} and {max(options)}"
        elif not run.paid:
            cost, note = 0.0, "free: the first answers, copied"
        else:
            cost, note = float(rough.get(run.id, 0.0)) * (1 - done / max(1, len(env.tasks))), "paid"
        rows.append({"dataset": env.dataset, "run": run.id, "questions": len(env.tasks), "already_saved": done,
                     "rough_cost_usd": round(cost, 2), "note": note})
    return pd.DataFrame(rows)


# ------------------------------------------------------------------ the model of the full document (a written rule)
def _chosen_path(env):
    return os.path.join(raw_root(env.out_dir), EXP_FOLDERS["exp2"], env.dataset, "full_document_model.json")


def full_document_model(env):
    """The model chosen for experiment 2 in this dataset, or None when the rule has not been applied yet."""
    p = _chosen_path(env)
    if not os.path.exists(p):
        return None
    with open(p, encoding="utf-8") as f:
        return json.load(f)["model"]


def choose_full_document(env):
    """Apply the rule of the design file: the model with the highest main metric in experiment 1 (model_decides,
    after the fixed rules, whole test split); on an exact tie the cheaper one. Chosen once, saved, never re-chosen."""
    p = _chosen_path(env)
    if os.path.exists(p):
        with open(p, encoding="utf-8") as f:
            return json.load(f)
    main, numbers = env.design["main_metric"][env.dataset], {}
    for m in env.design["single_models"]:
        recs = saved(env, _run("exp1", m, m))
        if len(recs) != len(env.tasks):
            raise RuntimeError(f"{env.dataset}: experiment 1 of {m} has {len(recs)} of {len(env.tasks)} questions. "
                               "The model of the full document is chosen only when experiment 1 is complete for the three models.")
        ruled = rules.apply_rules(env.dataset, env.loader, env.by_key, recs, exp="model_decides")
        numbers[m] = {main: judgment(env.dataset, _rows(env, ruled))[0][main],
                      "cost_per_question_cents": 100 * sum(r["cost_usd"] for r in recs) / len(recs)}
    best = max(numbers, key=lambda m: (numbers[m][main], -numbers[m]["cost_per_question_cents"]))
    out = {"dataset": env.dataset, "model": best, "main_metric": main,
           "metric": f"{main} (model_decides, after the fixed rules)",
           "experiment_1": numbers, "rule": " ".join(env.design["full_document"]["rule"].split()),
           "chosen_on": datetime.date.today().isoformat()}
    os.makedirs(os.path.dirname(p), exist_ok=True)
    with open(p, "w", encoding="utf-8") as f:
        json.dump(out, f, indent=2)
    return out


def full_document_table(envs):
    """What the rule saw and what it chose, one line per dataset and model (only datasets already chosen)."""
    rows = []
    for env in envs:
        p = _chosen_path(env)
        if not os.path.exists(p):
            continue
        with open(p, encoding="utf-8") as f:
            c = json.load(f)
        for m, n in c["experiment_1"].items():
            rows.append({"dataset": env.dataset, "model": m, f"{c['main_metric']} in experiment 1": n[c["main_metric"]],
                         "cost_per_question_cents": n["cost_per_question_cents"], "reads_the_full_document": m == c["model"]})
    return pd.DataFrame(rows)


# ------------------------------------------------------------------ the paid run
def _stage_a_ready(env, run, tasks):
    """The first answers of every model this run needs must cover the questions it is about to answer."""
    keys = {t.key for t in tasks}
    for m in run.needs:
        have = {_key(r) for r in read_jsonl(stage_a_path(raw_root(env.out_dir), env.dataset, env.split, m))}
        if keys - have:
            return f"the first answers of {m} cover {len(keys & have)} of {len(keys)} questions"
    return None


def ready(env, part):
    """What a part still waits for, as text ('' = nothing). Part c waits for the first answers of the two agents."""
    waits = []
    for r in plan(env, part):
        if r.part != "b":
            w = _stage_a_ready(env, r, env.tasks)
            if w and w not in waits:
                waits.append(w)
    return "; ".join(waits)


def run(env, part, confirm=False, only=None, limit_docs=None, concurrency=None):
    """Run one part on the test split (or on its first `limit_docs` documents = the pilot). Finished questions are
    skipped, so the pilot is part of the full run and nothing is paid twice. `only` = a list of run ids."""
    if not confirm:
        print("Nothing was run. Read the cost above, then set the confirm switch to True.")
        return []
    design, tasks = env.design, env.tasks
    if limit_docs:
        keep = {t.doc.doc_id for t in env.loader.tasks(env.split, limit_docs=limit_docs)}
        tasks = [t for t in tasks if t.doc.doc_id in keep]
    cap = design["parts"][part]["cost_cap_usd"]
    spent = {"usd": spent_so_far(env.out_dir, part)}
    two = design["two_agents"]
    summaries = []
    for r in plan(env, part):
        if only and r.id not in only:
            continue
        if r.pending:
            print(f"-- {env.dataset} experiment 2: waits. Its model is chosen by the rule after experiment 1 is complete.")
            continue
        if spent["usd"] >= cap:
            print(f"STOPPED: notebook step6{part} has spent ${spent['usd']:.2f}, its cap is ${cap}. "
                  f"Raise parts.{part}.cost_cap_usd in configs/steps/step6_final_test.yaml to continue.")
            break
        wait = _stage_a_ready(env, r, tasks)
        if wait:
            print(f"-- {env.dataset} {r.id}: skipped, {wait}. "
                  + ("Run notebook step6b first." if part == "c" else "Run this cell again when they are complete."))
            continue
        ctx = context(env, r)
        ctx.retriever.prepare({t.doc.doc_id: t.doc for t in tasks}.values())
        mod = importlib.import_module(EXPS[r.exp])
        fn = mod.make_fn(ctx, r.variant) if r.exp == "stage_a" else dict(mod.build(ctx, env.split))[r.variant]
        meta = {"step": STEP, "part": part, "exp": r.exp, "dataset": env.dataset, "split": env.split, "variant": r.variant,
                "model": r.model or "+".join(two["agents"]) + " | arbiter " + two["arbiter"],
                "search": env.search["name"], "documents": len({t.doc.doc_id for t in tasks}), "mock": env.mock}
        print(f"== {env.dataset} {r.id}")
        s = Runner(run_file(env, r), ctx.cfg, concurrency, meta=meta).run(tasks, _capped(fn, spent, cap))
        summaries.append(s)
        _log_run(env.out_dir, meta, s)
        print(f"   spent in notebook step6{part} so far: ${spent['usd']:.2f} of its ${cap} cap\n")
    return summaries


def _capped(fn, spent, cap):
    budget = threading.Lock()    # every worker thread shares `spent`: += is not atomic, so the cap could be passed

    def g(task):
        with budget:
            over = spent["usd"] >= cap
        if over:
            raise RuntimeError(f"cost cap reached (${cap}): raise the cap of this part in the step file to continue")
        rec = fn(task)
        with budget:
            spent["usd"] += rec.get("cost_usd", 0.0)
        return rec
    return g


def _log_run(out_dir, meta, s):
    """One line per run. Each notebook has its own log file, so two sessions never write the same file."""
    path = os.path.join(out_dir, f"run_log_step6{meta['part']}.csv")
    row = {"date": datetime.datetime.now().isoformat(timespec="seconds"), "step": STEP, "dataset": meta["dataset"],
           "variant": f"{meta['exp']}/{meta['variant']}", "model": meta["model"], "prompt": "judge",
           "documents": meta["documents"], "mock": meta["mock"], "questions_run_now": s.get("ran_now"),
           "errors_now": s.get("errors_now"), "cost_usd_now": s.get("cost_usd_now"), "minutes": s.get("minutes"),
           "config_hash": s.get("config_hash")}
    new = not os.path.exists(path)
    with open(path, "a", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(row))
        if new:
            w.writeheader()
        w.writerow(row)


def _hit_limit(env, recs):
    """Answers where a call used all its output tokens (the reply may be cut)."""
    limit = {k: spec.get("max_tokens", env.cfg.get("max_output_tokens", 400)) for k, spec in env.cfg["models"].items()}
    return sum(any(c["out"] >= limit.get(c["model"], 10 ** 9) for c in r["trace"].get("calls", [])) for r in recs)


def _shown(recs):
    n = [len(s) for s in (M.retrieved_set(r) for r in recs) if s is not None]
    return round(float(np.mean(n)), 1) if n else None


def projected_cost(env, part):
    """After the pilot: measured cost per question x the questions that are left, and the health of the output."""
    rows = []
    for r in plan(env, part):
        recs = saved(env, r)
        if not recs or not r.paid:
            continue
        per_q = float(np.mean([x["cost_usd"] for x in recs]))
        calls = [c for x in recs for c in x["trace"].get("calls", [])]
        rows.append({"dataset": env.dataset, "run": r.id, "questions_done": len(recs), "questions_total": len(env.tasks),
                     "cost_per_question_cents": round(100 * per_q, 4),
                     "output_tokens_per_call": round(float(np.mean([c["out"] for c in calls])), 1) if calls else None,
                     "sentences_shown": _shown(recs), "unparsable": sum(x["final_answer"] is None for x in recs),
                     "hit_token_limit": _hit_limit(env, recs),
                     "fell_back_to_fixed_query": sum(x["trace"].get("query_source") == "fallback_fixed_query" for x in recs),
                     "spent_usd": round(per_q * len(recs), 3),
                     "projected_left_usd": round(per_q * (len(env.tasks) - len(recs)), 2)})
    return pd.DataFrame(rows)


# ------------------------------------------------------------------ evaluation
def load_runs(env, part=None):
    """{run id: saved records} for the reported runs that have answers, in the order of the plan."""
    out = {}
    for r in reported(env, part):
        recs = saved(env, r)
        if recs:
            out[r.id] = recs
    return out


def _rows(env, recs):
    out = []
    for r in recs:
        t = env.by_key[_key(r)]
        g = env.loader.gold_answer(t)
        if g is not None:
            out.append((t, r["final_answer"], g))
    return out


def _model_label(env, r):
    if r.model:
        return env.design["models"].get(r.model, r.model)
    two = env.design["two_agents"]
    name = lambda m: env.design["models"].get(m, m).split(" (")[0]      # noqa: E731
    return " + ".join(name(m) for m in two["agents"]) + ", arbiter " + name(two["arbiter"])


def evaluate(env, runs):
    """Every run on the answer after the two fixed rules. Returns (table, {run id: Scores}, bootstrap draws)."""
    design, ds = env.design, env.dataset
    main, conf = design["main_metric"][ds], design["confidence"]
    W = paired.draws(len(env.docs), conf["n_boot"], env.cfg.get("seed", 42),
                     paired.clusters_of(env.loader, env.docs))
    items = list(dict.fromkeys(t.item.item_id for t in env.tasks))
    by_id = {r.id: r for r in reported(env)}
    rows, scores = [], {}
    for rid, recs in runs.items():
        r = by_id[rid]
        # the model answers every question, then the two rules (for experiment 1 too: comparable with the others)
        ruled = rules.apply_rules(ds, env.loader, env.by_key, recs, exp="model_decides")
        m = evaluate_variant(ds, env.loader, env.by_key, ruled)
        before = judgment(ds, _rows(env, recs))[0]
        with_gold = judgment(ds, [x for x in _rows(env, ruled) if x[0].gold_units])[0]
        complete = len(recs) == len(env.tasks)
        sc = paired.Scores(ds, env.loader, env.by_key, ruled, env.docs, items)
        paired.check_against_metrics(ds, env.loader, env.by_key, ruled, sc)
        scores[rid] = sc
        lo, hi = paired.interval(sc.metric(W), conf["level"]) if complete else (None, None)
        row = {"dataset": ds, "notebook": "step6" + r.part, "experiment": design["experiments"][r.exp], "run": rid,
               "model": _model_label(env, r), "questions": len(recs), "complete": complete,
               "documents": len({x["doc_id"] for x in recs})}
        for k in design["metrics"][ds]:
            row[KEY[k]] = m["evidence"].get("cited_F1") if k == "cited_F1" else m["judgment"].get(k)
            if k == main:
                row["interval_low"], row["interval_high"] = lo, hi
        row[f"{main} before the rules"] = before.get(main)
        row[f"{main} questions_with_expert_evidence"] = with_gold.get(main)
        row[f"{main} like_paper (exp 1 only)"] = None
        if r.exp == "exp1":                                       # the number comparable with the dataset paper
            paper = rules.apply_rules(ds, env.loader, env.by_key, recs, exp="exp1")
            row[f"{main} like_paper (exp 1 only)"] = evaluate_variant(ds, env.loader, env.by_key, paper)["judgment"].get(main)
        row["changed_by_rule_A"] = sum(x["rule"].startswith("A") for x in ruled)
        row["changed_by_rule_B"] = sum(x["rule"].startswith("B") for x in ruled)
        row["expert_sentences_returned"], row["sentences_shown"] = None, None
        if r.exp in SEARCHES:
            rec_clean = [len(set(env.gold[_key(x)]) & (M.retrieved_set(x) or set())) / len(env.gold[_key(x)])
                         for x in recs if env.gold.get(_key(x))]
            row["expert_sentences_returned"] = float(np.mean(rec_clean)) if rec_clean else None
            row["sentences_shown"] = _shown(recs)
        cost = sum(x["cost_usd"] + x.get("reused_cost_usd", 0.0) for x in recs)
        calls = sum(x["n_calls"] + x.get("reused_calls", 0) for x in recs)
        row.update({"calls_per_question": round(calls / max(1, len(recs)), 3),
                    "unparsable_answers": sum(x["final_answer"] is None for x in recs),
                    "hit_token_limit": _hit_limit(env, recs),
                    "cost_total_usd": round(cost, 4), "cost_per_question_cents": round(100 * cost / max(1, len(recs)), 4),
                    "cost_per_document_usd": round(cost / max(1, row["documents"]), 4)})
        rows.append(row)
    return pd.DataFrame(rows), scores, W


def compare(env, scores, W, complete_ids, part=None):
    """The comparisons of the design file for one dataset: b minus a on the main metric, paired, with its interval.
    With `part`, only the comparisons that involve an experiment of that notebook."""
    design, level = env.design, env.design["confidence"]["level"]
    words = {"a_better": "a better", "b_better": "b better", "same": "inside the margin"}
    best = full_document_model(env)
    rows = []
    for c in design["comparisons"]:
        if part is not None and part not in (PART_OF[c["a"].split("/")[0]], PART_OF[c["b"].split("/")[0]]):
            continue
        a, b = (x.replace(BEST, best) if best else x for x in (c["a"], c["b"]))
        row = {"comparison": c["what"], "dataset": env.dataset, "metric": design["main_metric"][env.dataset], "a": a, "b": b}
        if a in complete_ids and b in complete_ids:
            x = paired.compare(scores[a], scores[b], W, level)
            row.update({"a value": x["a"], "b value": x["b"], "b_minus_a": x["diff"], "interval_low": x["lo"],
                        "interval_high": x["hi"], "verdict": words[x["verdict"]]})
        else:
            missing = [x for x in (a, b) if x not in complete_ids]
            row.update({"a value": None, "b value": None, "b_minus_a": None, "interval_low": None,
                        "interval_high": None, "verdict": "waits for " + ", ".join(missing)})
        rows.append(row)
    return pd.DataFrame(rows)


def two_agents(env, runs):
    """Experiments 4 and 5: how each question was settled, and how well the arbiter chose."""
    rows = []
    for rid, recs in runs.items():
        if not rid.endswith("/multi"):
            continue
        # The main table (write_summary) scores the records AFTER the two fixed rules; this sheet used
        # to score them before, so its arbiter column was not comparable with the accuracy of
        # experiments 4 and 5. Both are now reported, each one labelled.
        ruled = rules.apply_rules(env.dataset, env.loader, env.by_key, recs)
        m = evaluate_variant(env.dataset, env.loader, env.by_key, ruled)
        m_raw = evaluate_variant(env.dataset, env.loader, env.by_key, recs)
        n, paths = max(1, len(recs)), m["paths"]
        arb, arb_raw = m.get("arbiter") or {}, m_raw.get("arbiter") or {}
        row = {"dataset": env.dataset, "run": rid, "questions": len(recs),
               "agreed_at_once": paths.get("agreed", 0) / n, "agreed_after_revision": paths.get("revised", 0) / n,
               "sent_to_arbiter": paths.get("arbiter", 0) / n, "arbiter_cases": arb.get("cases"),
               # the oracle reads the agents' revised answers, which no rule touches: always before the rules
               "one_agent_was_right (before the rules)": arb_raw.get("at_least_one_agent_correct"),
               "arbiter_was_right (before the rules)": arb_raw.get("arbiter_correct"),
               "arbiter_was_right (after the rules)": arb.get("arbiter_correct")}
        main = env.design["main_metric"][env.dataset]
        for k, v in m.items():
            if k.startswith("judgment_initial_"):
                row[f"{main} first answer of {k[len('judgment_initial_'):]} (before the rules)"] = v.get(main)
        rows.append(row)
    return pd.DataFrame(rows)


def found_but_not_counted(env, runs):
    """Experiment 3, questions WITH expert evidence, grouped by how much of it (titles removed) the search returned:
    how often is the answer correct? Shows how much the sentence count underrates the search."""
    rows = []
    for rid, recs in runs.items():
        if not rid.startswith("exp3/"):
            continue
        ruled = rules.apply_rules(env.dataset, env.loader, env.by_key, recs)
        groups = {"none": [], "some": [], "all": []}
        for r in ruled:
            g = env.gold.get(_key(r))
            if not g:
                continue
            t = env.by_key[_key(r)]
            n = len(set(g) & (M.retrieved_set(r) or set()))
            ok = bool(M.is_correct(r["final_answer"], env.loader.gold_answer(t), t.item))
            groups["none" if n == 0 else "all" if n == len(g) else "some"].append(ok)
        total = sum(len(x) for x in groups.values())
        for label, oks in groups.items():
            rows.append({"dataset": env.dataset, "run": rid, "expert_sentences_returned": label, "questions": len(oks),
                         "share_of_questions": len(oks) / total if total else None,
                         "answer_correct": float(np.mean(oks)) if oks else None})
    return pd.DataFrame(rows)


def results(env, part=None):
    """Everything a notebook shows for one dataset. part = 'a' / 'b' / 'c', or None for all the experiments.
    The comparisons use every finished run on disk, also the ones of the other notebooks."""
    runs_all = load_runs(env)
    table, scores, W = evaluate(env, runs_all) if runs_all else (pd.DataFrame(), {}, None)
    ids = [r.id for r in reported(env, part)]
    mine = {k: v for k, v in runs_all.items() if k in ids}
    done = set(table.loc[table["complete"], "run"]) if len(table) else set()
    return SimpleNamespace(
        dataset=env.dataset, runs=mine,
        table=table[table["run"].isin(ids)].reset_index(drop=True) if len(table) else table,
        comparisons=compare(env, scores, W, done, part),
        agents=two_agents(env, mine), fbnc=found_but_not_counted(env, mine),
        complete=bool(ids) and set(ids) <= done and not any(r.pending for r in plan(env, part)))


# ------------------------------------------------------------------ what a person reads
COLORS = {"exp1": "#9aa7b4", "exp2": "#6f7f8f", "exp3": "#2f7f7f", "exp3b": "#6fb3a8", "exp4": "#b06a00", "exp5": "#d99a3d"}


def plots(table, dataset, design, part=None, out_dir=None):
    """Two figures: the four metrics of every run (the main one with its interval), and the cost per question.
    Returned to be shown in the notebook, and saved at 300 dpi in plots/."""
    import matplotlib.pyplot as plt
    from matplotlib.patches import Patch
    if table is None or not len(table):
        return []
    main = design["main_metric"][dataset]
    cols = [KEY[k] for k in design["metrics"][dataset]]
    exps = [r.split("/")[0] for r in table["run"]]
    ticks = [f"{e}\n{r.split('/')[1]}" for e, r in zip(exps, table["run"])]
    col = [COLORS[e] for e in exps]
    x = np.arange(len(table))
    width = max(7.5, 0.8 * len(table) + 2.5)
    handles = [Patch(color=COLORS[e], label=design["experiments"][e]) for e in dict.fromkeys(exps)]
    tag = f"step6{part}" if part else "step6_all"
    figs = []

    fig, axes = plt.subplots(2, 2, figsize=(2 * width, 8.6))
    for ax, metric in zip(axes.ravel(), cols):
        y = table[metric].astype(float)
        err = None
        if metric == KEY[main] and table["interval_low"].notna().all():
            err = [y - table["interval_low"].astype(float), table["interval_high"].astype(float) - y]
        ax.bar(x, y, 0.62, yerr=err, capsize=3, color=col)
        up = err[1] if err is not None else [0.0] * len(x)
        for xi, a, u in zip(x, y, up):
            if a == a:
                ax.text(xi, max(a, 0.0) + u + 0.015, f"{a:.3f}", ha="center", fontsize=8)
        ax.set_xticks(x)
        ax.set_xticklabels(ticks, fontsize=8)
        low = float(np.nanmin(y)) if len(y) and np.isfinite(np.nanmin(y)) else 0.0
        ax.set_ylim(min(0.0, low - 0.05), 1.12)                  # AC1 can be below zero
        ax.axhline(0, color="#333333", linewidth=0.8)
        ax.set_title(metric.replace("_", " ") + ("  (main metric, 95% interval)" if metric == KEY[main] else ""), fontsize=10)
        for s_ in ("top", "right"):
            ax.spines[s_].set_visible(False)
    fig.suptitle(f"Final test, {dataset} (test split): answers after the two fixed rules", y=0.995, fontsize=12)
    fig.legend(handles=handles, loc="upper center", bbox_to_anchor=(0.5, 0.965), ncol=len(handles), frameon=False, fontsize=9)
    fig.tight_layout(rect=(0, 0, 1, 0.93))
    figs.append((f"{tag}_metrics", fig))

    fig2, ax2 = plt.subplots(figsize=(width, 4.4))
    c = table["cost_per_question_cents"].astype(float)
    ax2.bar(x, c, 0.62, color=col)
    for xi, v in zip(x, c):
        ax2.text(xi, v, f"{v:.3f}", ha="center", va="bottom", fontsize=8)
    ax2.set_xticks(x)
    ax2.set_xticklabels(ticks, fontsize=8)
    ax2.set_ylabel("cost per question (US cents)")
    ax2.set_title(f"Final test, {dataset}: cost per question (every call of the system, first answers included)",
                  fontsize=10.5, pad=26)
    ax2.legend(handles=handles, loc="lower center", bbox_to_anchor=(0.5, 1.0), ncol=len(handles), frameon=False, fontsize=8.5)
    for s_ in ("top", "right"):
        ax2.spines[s_].set_visible(False)
    fig2.tight_layout()
    figs.append((f"{tag}_cost_per_question", fig2))

    for name, f in figs:
        if out_dir:
            os.makedirs(os.path.join(out_dir, "plots"), exist_ok=True)
            f.savefig(os.path.join(out_dir, "plots", f"{name}_{dataset}.png"), dpi=300)
    return [f for _, f in figs]


def _cat(frames):
    frames = [f for f in frames if f is not None and len(f)]
    return pd.concat(frames, ignore_index=True) if frames else pd.DataFrame()


def write_summary(res, envs, design, part=None, out_dir=OUT):
    """One workbook: a sheet per dataset, the comparisons, the two agents, found-but-not-counted, the model of the
    full document, the design. res = {dataset: results(...)}. part=None writes final_summary.xlsx (everything)."""
    from openpyxl import Workbook
    from evaluation.excel import write_sheet
    tables = {ds: r.table for ds, r in res.items() if len(r.table)}
    if not tables:
        return "(nothing saved yet: no results to summarize)"
    wb = Workbook()
    wb.remove(wb.active)
    fmt = lambda df: {c: "0.000" for c in df.columns if df[c].dtype.kind == "f"}       # noqa: E731
    for ds, t in tables.items():
        write_sheet(wb, f"results {ds}", t, widths={"experiment": 34, "run": 16, "model": 32, "notebook": 10},
                    formats=fmt(t), rtl=False,
                    note=f"Test split. Answers after the two fixed rules. Main metric: {design['main_metric'][ds]} (with its 95% "
                         "interval, resampling clinical trials in medical and contracts in legal). Cost = every call of the system, first answers included.")
    comps, agents, fbnc = (_cat([getattr(r, k) for r in res.values()]) for k in ("comparisons", "agents", "fbnc"))
    if len(comps):
        write_sheet(wb, "comparisons", comps, widths={"comparison": 56, "a": 16, "b": 16, "verdict": 26}, formats=fmt(comps),
                    rtl=False, note="b minus a on the main metric; interval from resampling clinical trials (medical) or contracts (legal), paired. "
                                    "'inside the margin' = the difference could be zero. Listed in the design file before the run.")
    if len(agents):
        write_sheet(wb, "two agents", agents, widths={"run": 14}, formats=fmt(agents), rtl=False,
                    note="How each question was settled (shares of all questions), and how often the arbiter chose the correct "
                         "answer in the cases it decided.")
    if len(fbnc):
        write_sheet(wb, "found but not counted", fbnc, widths={"run": 16, "expert_sentences_returned": 20}, formats=fmt(fbnc),
                    rtl=False, note="Experiment 3: is the answer correct when the search returned NONE, SOME or ALL of the "
                                    "expert's sentences (titles removed)?")
    fd = full_document_table(envs)
    if len(fd) and part in (None, "a"):
        write_sheet(wb, "full document model", fd, widths={"model": 14}, formats=fmt(fd), rtl=False,
                    note="Rule (written before the run): " + " ".join(design["full_document"]["rule"].split()))
    s, two = design["search"], design["two_agents"]
    rows = [("split", design["split"]), ("answers", design["fresh_run"]), ("search", s["variant"]),
            ("search decided by", s["decided_by"]), ("the Step 3 rule said", s["step3_rule_said"]),
            ("why this search", " ".join(s["why"].split())), ("single-agent models", ", ".join(design["single_models"])),
            ("two agents", " + ".join(two["agents"]) + ", arbiter " + two["arbiter"]),
            ("full document", " ".join(design["full_document"]["rule"].split())),
            ("full document, note", " ".join(design["full_document"]["note"].split())),
            ("experiment 1", " ".join(design["exp1_note"].split()))]
    write_sheet(wb, "design", pd.DataFrame(rows, columns=["what", "value"]), widths={"what": 24, "value": 120}, rtl=False,
                note="From configs/steps/step6_final_test.yaml (written before the run)")
    os.makedirs(os.path.join(out_dir, "excel"), exist_ok=True)
    path = os.path.join(out_dir, "excel", f"step6{part}_summary.xlsx" if part else "final_summary.xlsx")
    wb.save(path)
    return path


def write_answers(env, runs):
    """One workbook per experiment and dataset: every question of every model (answer, rule, evidence, cost). Slow."""
    from evaluation.answers_excel import build_workbook, workbook_name
    by_exp, out = {}, []
    for rid, recs in runs.items():
        exp, variant = rid.split("/")
        by_exp.setdefault(exp, {})[variant] = recs
    for exp, variants in by_exp.items():
        path = os.path.join(env.out_dir, "excel", workbook_name(env.dataset, exp))
        build_workbook(env.dataset, exp, env.cfg, env.loader, env.by_key, variants, path)
        out.append(path)
    return out


def files(out_dir=OUT):
    """What is in excel/ and plots/, so the results are easy to find."""
    rows = []
    for sub in ("excel", "plots"):
        folder = os.path.join(out_dir, sub)
        for name in sorted(os.listdir(folder)) if os.path.isdir(folder) else []:
            rows.append({"folder": sub, "file": name, "path": os.path.join(folder, name)})
    return pd.DataFrame(rows)


def show_one(runs, run_id, doc_id=None, item_id=None):
    """One saved question in full: the query, what the search returned and what the model replied."""
    r = next((r for r in runs.get(run_id, []) if (doc_id is None or r["doc_id"] == doc_id)
              and (item_id is None or r["item_id"] == item_id)), None)
    if r is None:
        return f"(no saved answer for {run_id} yet)"
    return json.dumps(r, indent=2, ensure_ascii=False)


def record(design, res, envs, decisions_path=None):
    """Write that the final test is complete (search, model of the full document) to configs/decisions.yaml."""
    if set(res) != set(design["datasets"]) or not all(r.complete for r in res.values()):
        raise RuntimeError("the final test is recorded only when every run is complete in both datasets")
    s = design["search"]
    return D.record_decision(STEP, {"status": "passed", "split": design["split"], "search": s["variant"],
                                    "search_decided_by": s["decided_by"], "step3_rule_said": s["step3_rule_said"],
                                    "full_document_model": {e.dataset: full_document_model(e) for e in envs},
                                    "source": "notebooks/step6_results_to_excel.ipynb"}, decisions_path)
