"""
STEP 2 — the search: which search method brings back the sentences the expert marked as evidence?

The design (writers, query prompts, the ordered search methods, the metric, the selection rule) is in
configs/steps/step2_search.yaml and is read from there; nothing about the design is decided in this file.

This step is a FILTER, not a judge: counting the expert's sentences is unfair to the search in known ways
(see `known_limits` in the step file). It passes the best two methods to Step 3, which decides on the answer.

  setup()           config, data, the development sample (questions with expert evidence)      free
  heading_report()  how many "evidence sentences" are section titles                            free
  estimate()        a rough cost of the query writing, before anything runs                      free
  write_queries()   PAID: each writer writes its queries (resumable, cost cap, needs confirm)
  search()          FREE: every search method on the saved queries (GPU, resumable)
  evaluate()        recall per method and writer, paired differences with intervals
  decide()          applies the selection rule and writes configs/decisions.yaml
  plots(), write_summary()   what a person reads

The notebook notebooks/step2_search.ipynb only calls these functions.
"""
import copy
import csv
import datetime
import json
import os
import shutil
import sys
import time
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
from evaluation import paired                                     # noqa: E402
from experiments import step2_queries as Q                        # noqa: E402
from retrieval import Retriever, chunk_uids, is_heading           # noqa: E402

STEP = "step2_search"
DRIVE = "/content/drive/MyDrive"
SHARED = os.path.join(DRIVE, "GradProject-shared")
OUT = os.path.join(DRIVE, "GradProject-v1.1", "results", "step2_search")
SIZES = [("1-2", 1, 2), ("3-8", 3, 8), ("9+", 9, 10 ** 9)]            # evidence size, in sentences


# ------------------------------------------------------------------ design
def writers(design, qwen=None):
    """{writer name: model, label, spec}. Qwen joins only when the notebook says which setting Step 1 chose."""
    out = {name: {"model": w["model"], "label": w["label"], "spec": w.get("spec") or {}}
           for name, w in design["writers"].items()}
    if qwen is not None:
        if qwen not in design["qwen_settings"]:
            raise ValueError(f"QWEN must be None, 'off' or 'on' (got {qwen!r})")
        w = design["qwen_settings"][qwen]
        out[w["name"]] = {"model": w["model"], "label": w["label"], "spec": w.get("spec") or {}}
    return out


def variants(design):
    return {v["name"]: v for v in design["variants"]}


def check_qwen(qwen, decisions_path=None):
    """Compare the QWEN line of the notebook with what Step 1 recorded. Returns a message to print."""
    d = D.load_decisions(decisions_path).get("step1_qwen_thinking") or {}
    if d.get("status") != "passed":
        return ("Step 1 is not decided yet -> Qwen must wait (keep QWEN = None)." if qwen is None else
                f"WARNING: QWEN = {qwen!r} but Step 1 has no recorded decision yet. Decide Step 1 first.")
    chosen = "on" if (d.get("qwen") or {}).get("thinking") else "off"
    if qwen is None:
        return f"Step 1 chose thinking {chosen.upper()} -> set QWEN = '{chosen}' to add Qwen."
    if qwen != chosen:
        return f"WARNING: QWEN = {qwen!r} but Step 1 chose thinking {chosen.upper()}. Use the same setting everywhere."
    return f"QWEN = {qwen!r} matches the decision of Step 1."


def _merge(a, b):
    for k, v in b.items():
        if isinstance(v, dict) and isinstance(a.get(k), dict):
            _merge(a[k], v)
        else:
            a[k] = copy.deepcopy(v)
    return a


def writer_spec(cfg, w):
    return _merge(copy.deepcopy(cfg["models"][w["model"]]), w["spec"])


# ------------------------------------------------------------------ setup
def clean_gold(task):
    """The expert's evidence without section titles (a title is not evidence; captions are kept)."""
    units = task.doc.unit_map()
    return sorted(u for u in task.gold_units if u in units and not is_heading(units[u]))


def setup(dataset, shared=SHARED, mock=False, sample_path=None, sizes=None, limit_docs=None, decisions_path=None):
    """Everything one dataset needs. Refuses to start unless Step 0 has passed."""
    D.require("step0_check_basics", decisions_path)
    cfg = load_config(dataset)
    if mock:
        use_mock_models(cfg)
    loader = load_dataset(cfg, shared)
    sample = dev_sample.tasks_of(dataset, loader, cfg.get("seed", 42), sample_path, sizes, limit_docs)
    tasks = [t for t in sample if t.gold_units]
    gold = {t.key: clean_gold(t) for t in tasks}
    return SimpleNamespace(dataset=dataset, cfg=cfg, loader=loader, mock=mock, sample_size=len(sample),
                           tasks=tasks, by_key={t.key: t for t in tasks}, gold=gold,
                           docs=sorted({t.doc.doc_id for t in tasks}), decisions_path=decisions_path)


def describe(env):
    only_titles = sum(not g for g in env.gold.values())
    return {"dataset": env.dataset, "documents": len(env.docs), "questions_in_sample": env.sample_size,
            "with_expert_evidence": len(env.tasks), "evidence_is_only_titles": only_titles,
            "counted": len(env.tasks) - only_titles}


def heading_report(env):
    """How much of the 'expert evidence' is section titles. Free; read it before the numbers."""
    docs = {t.doc.doc_id: t.doc for t in env.tasks}
    units = [u for d in docs.values() for u in d.units]
    flagged = [u for u in units if getattr(u, "heading", False)]
    skipped = [u for u in units if is_heading(u)]
    gold_all = sum(len(t.gold_units) for t in env.tasks)
    gold_titles = sum(len(t.gold_units) - len(env.gold[t.key]) for t in env.tasks)
    q_with_title = sum(len(t.gold_units) != len(env.gold[t.key]) for t in env.tasks)
    rows = [("sentences in the documents of the sample", len(units), None),
            ("marked as a section title in the data", len(flagged), len(flagged) / max(1, len(units))),
            ("  of these, kept because they are table or figure captions", len(flagged) - len(skipped), None),
            ("  removed from the search (methods 2 to 7)", len(skipped), len(skipped) / max(1, len(units))),
            ("expert evidence sentences (all questions)", gold_all, None),
            ("  of these, section titles (not counted)", gold_titles, gold_titles / max(1, gold_all)),
            ("questions with expert evidence", len(env.tasks), None),
            ("  questions whose evidence contains a title", q_with_title, q_with_title / max(1, len(env.tasks))),
            ("  questions whose evidence is ONLY titles (left out)", sum(not g for g in env.gold.values()), None)]
    return pd.DataFrame(rows, columns=["what", "count", "share"]).assign(dataset=env.dataset)[["dataset", "what", "count", "share"]]


# ------------------------------------------------------------------ cost before running
def estimate(env, design, qwen=None):
    """A ROUGH cost of the query writing (text length / 4 = tokens, assumed answer lengths). The pilot measures it."""
    a, rows = design["assumed_output_tokens"], []
    fixed = len(prompts.load("system")) + len(str(env.cfg["domain"]["persona"]))
    for wname, w in writers(design, qwen).items():
        spec = writer_spec(env.cfg, w)
        price = spec.get("price_per_m", {})
        extra = a.get(f"{w['model']}_extra", 0) + (a["thinking_extra"] if w["spec"] else 0)
        for pname, p in design["query_prompts"].items():
            chars = sum(fixed + len(Q.build_prompt(p["kind"], p["file"], t)) for t in env.tasks)
            tin, tout = chars / 4, (a[pname] + extra) * len(env.tasks)
            rows.append({"dataset": env.dataset, "writer": wname, "model": w["label"], "query_prompt": pname,
                         "questions": len(env.tasks), "est_input_tokens": int(tin), "est_output_tokens": int(tout),
                         "est_cost_usd": round((tin * price.get("input", 0) + tout * price.get("output", 0)) / 1e6, 2)})
    return pd.DataFrame(rows)


def spent_so_far(out_dir=OUT):
    """Money already recorded in this step's files (so the cost cap covers every session)."""
    total = 0.0
    for root, _, files in os.walk(os.path.join(out_dir, "raw")):
        if "predictions.jsonl" in files:
            total += sum(r.get("cost_usd", 0.0) for r in read_jsonl(os.path.join(root, "predictions.jsonl")))
    return total


# ------------------------------------------------------------------ files
def queries_dir(out_dir, dataset, writer, prompt):
    return os.path.join(out_dir, "raw", dataset, "queries", writer, prompt)


def search_dir(out_dir, dataset, writer, variant):
    return os.path.join(out_dir, "raw", dataset, "search", writer, variant)


def load_queries(env, writer, prompt, out_dir=OUT):
    """{question key: saved line} of one writer and one query prompt (only questions of the sample)."""
    path = os.path.join(queries_dir(out_dir, env.dataset, writer, prompt), "predictions.jsonl")
    return {f"{r['doc_id']}|{r['item_id']}": r for r in read_jsonl(path) if f"{r['doc_id']}|{r['item_id']}" in env.by_key}


# ------------------------------------------------------------------ the paid part: writing the queries
def write_queries(env, design, qwen=None, confirm=False, limit_docs=None, only_writers=None, out_dir=OUT,
                  concurrency=None):
    """Each writer writes its queries with each query prompt, on the sample (or its first `limit_docs` documents =
    the pilot). Finished questions are skipped, so the pilot is part of the full run and nothing is paid twice."""
    if not confirm:
        print("Nothing was run. Read the cost above, then call write_queries(..., confirm=True).")
        return []
    tasks = env.tasks
    if limit_docs:
        keep = set(env.docs[:limit_docs])
        tasks = [t for t in tasks if t.doc.doc_id in keep]
    cap, spent = design["cost_cap_usd"], {"usd": spent_so_far(out_dir=out_dir)}
    cache = None if env.mock else Cache(os.path.join(local_work_dir(), f"llm_cache_step2_{env.dataset}.sqlite"))
    summaries = []
    for wname, w in writers(design, qwen).items():
        if only_writers and wname not in only_writers:
            continue
        cfg = copy.deepcopy(env.cfg)
        cfg["step2_writer"] = writer_spec(env.cfg, w)
        llm = LLM(wname, cfg["step2_writer"], cfg.get("temperature", 0.0), cfg.get("seed", 42),
                  cfg.get("max_output_tokens", 400), cache)
        for pname, p in design["query_prompts"].items():
            folder = queries_dir(out_dir, env.dataset, wname, pname)
            os.makedirs(os.path.join(folder, "prompts_used"), exist_ok=True)
            for f in ("system", p["file"]):                        # the exact prompts this run used
                shutil.copy(os.path.join(os.path.dirname(prompts.__file__), f + ".txt"), os.path.join(folder, "prompts_used"))
            fn = Q.make_fn(cfg, llm, wname, pname, p["kind"], p["file"], spent, cap)
            meta = {"step": STEP, "dataset": env.dataset, "variant": f"queries_{wname}_{pname}", "model": w["label"],
                    "prompt": p["file"], "documents": len({t.doc.doc_id for t in tasks}), "mock": env.mock}
            s = Runner(os.path.join(folder, "predictions.jsonl"), cfg, concurrency, meta=meta).run(tasks, fn)
            summaries.append(s)
            _log_run(out_dir, meta, s)
        print(f"   spent in this step so far: ${spent['usd']:.2f} of the ${cap} cap\n")
    return summaries


def _log_run(out_dir, meta, s):
    """One line per run in results/run_log.csv (same file and columns as Step 1)."""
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


def projected_cost(env, design, qwen=None, out_dir=OUT):
    """After the pilot: measured cost per question x questions of the full sample, and the health of the output."""
    rows = []
    for wname in writers(design, qwen):
        for pname in design["query_prompts"]:
            recs = list(load_queries(env, wname, pname, out_dir).values())
            if not recs:
                continue
            per_q = float(np.mean([r["cost_usd"] for r in recs]))
            rows.append({"dataset": env.dataset, "writer": wname, "query_prompt": pname, "questions_done": len(recs),
                         "questions_total": len(env.tasks), "cost_per_question_cents": round(100 * per_q, 4),
                         "output_tokens_per_call": round(float(np.mean([r["out_tokens"] for r in recs])), 1),
                         "queries_per_question": round(float(np.mean([len(r["queries"]) for r in recs])), 2),
                         "fell_back_to_fixed_query": sum(bool(r["fallback"]) for r in recs),
                         "fewer_queries_than_options": sum(len(r["queries"]) < r["n_expected"] for r in recs),
                         "hit_token_limit": sum(bool(r["hit_token_limit"]) for r in recs),
                         "projected_full_cost_usd": round(per_q * len(env.tasks), 2)})
    return pd.DataFrame(rows)


# ------------------------------------------------------------------ the free part: searching
def _retriever(env, v, kept):
    cfg = copy.deepcopy(env.cfg)
    apply_overrides(cfg, {"retrieval": copy.deepcopy(v.get("retrieval") or {})})
    key = json.dumps(cfg["retrieval"], sort_keys=True, default=str)
    if key not in kept:                                            # methods 5, 6, 7 share one search
        kept[key] = Retriever(cfg)
    return kept[key]


def _rows(path, repair=False):
    """Saved search rows. A line cut in the middle (disconnect, runtime change) is dropped; with repair=True
    the file is rewritten without it, so new rows are never glued to a broken line."""
    if not os.path.exists(path):
        return []
    text = open(path, encoding="utf-8").read()
    rows, bad = [], False
    for line in text.split("\n"):
        if not line.strip():
            continue
        try:
            rows.append(json.loads(line))
        except json.JSONDecodeError:
            bad = True
    if repair and (bad or (text and not text.endswith("\n"))):
        with open(path, "w", encoding="utf-8") as f:
            f.writelines(json.dumps(r, ensure_ascii=False) + "\n" for r in rows)
        print(f"   repaired {path}: kept {len(rows)} complete rows")
    return rows


def search(env, design, qwen=None, only_variants=None, out_dir=OUT):
    """Run every search method on the saved queries. No paid model. Finished questions are skipped."""
    kept, done_now = {}, 0
    for v in design["variants"]:
        if only_variants and v["name"] not in only_variants:
            continue
        ret = None
        for wname in writers(design, qwen):
            saved = load_queries(env, wname, v["query_prompt"], out_dir)
            folder = search_dir(out_dir, env.dataset, wname, v["name"])
            path = os.path.join(folder, "rows.jsonl")
            have = {f"{r['doc_id']}|{r['item_id']}" for r in _rows(path, repair=True)}
            todo = [t for t in env.tasks if t.key in saved and t.key not in have]
            print(f"{env.dataset} | {v['name']} | {wname}: queries saved {len(saved)} | searched {len(have)} | to search {len(todo)}")
            if not todo:
                continue
            if ret is None:
                ret = _retriever(env, v, kept)
                ret.prepare({t.doc.doc_id: t.doc for t in env.tasks}.values())
            os.makedirs(folder, exist_ok=True)
            settings = {"step": STEP, "variant": v["name"], "label": v["label"], "change": v["change"],
                        "query_prompt": v["query_prompt"], "writer": wname, "retrieval": dict(ret.settings)}
            # rows.jsonl carries no fingerprint and is resumed on doc_id|item_id alone, so the rows already
            # in it must have been searched with these very settings. settings_used.json is that fingerprint.
            marker = os.path.join(folder, "settings_used.json")
            if have and os.path.exists(marker):
                with open(marker, encoding="utf-8") as f:
                    old = json.load(f)
                differs = {k for k in ("variant", "query_prompt", "retrieval") if old.get(k) != settings[k]}
                if differs:
                    raise RuntimeError(
                        f"{path} holds {len(have)} rows searched with other settings (differ in: "
                        f"{', '.join(sorted(differs))}). Resuming would mix two searches in one file. "
                        f"Move or delete that folder to search again.")
            with open(marker, "w", encoding="utf-8") as f:
                json.dump(settings, f, indent=2)
            t0 = time.time()
            with open(path, "a", encoding="utf-8") as f:
                for i, t in enumerate(todo, 1):
                    queries = saved[t.key]["queries"]
                    d = ret.retrieve_multi(t.doc, queries)
                    f.write(json.dumps({"doc_id": t.doc.doc_id, "item_id": t.item.item_id, "queries": queries,
                                        "gold": sorted(t.gold_units), "gold_clean": env.gold[t.key],
                                        "retrieved": chunk_uids(d["chunks"]), "n_doc_units": len(t.doc.units)},
                                       ensure_ascii=False) + "\n")
                    if i % 250 == 0:
                        f.flush()
                        print(f"   {i}/{len(todo)} | {(time.time() - t0) / 60:.1f} min")
            done_now += len(todo)
            print(f"   done in {(time.time() - t0) / 60:.1f} min")
    return done_now


def load_rows(env, design, qwen=None, out_dir=OUT):
    """{(variant, writer): {question key: saved search row}}."""
    out = {}
    for v in design["variants"]:
        for wname in writers(design, qwen):
            rows = {f"{r['doc_id']}|{r['item_id']}": r for r in
                    _rows(os.path.join(search_dir(out_dir, env.dataset, wname, v["name"]), "rows.jsonl"))}
            rows = {k: r for k, r in rows.items() if k in env.by_key}
            if rows:
                out[(v["name"], wname)] = rows
    return out


# ------------------------------------------------------------------ evaluation
def _recall(row, gold_key="gold_clean"):
    g = set(row[gold_key])
    return len(g & set(row["retrieved"])) / len(g) if g else None


def _boot(values, env, W):
    """values: {question key: number}. Returns (mean, bootstrap means) with whole clinical trials (medical) or
    contracts (legal) resampled (the draws W)."""
    idx = {d: i for i, d in enumerate(env.docs)}
    s, n = np.zeros(len(env.docs)), np.zeros(len(env.docs))
    for k, x in values.items():
        i = idx[k.split("|", 1)[0]]
        s[i] += x
        n[i] += 1
    with np.errstate(invalid="ignore", divide="ignore"):
        return float(s.sum() / n.sum()), (W @ s) / (W @ n)


def evaluate(env, design, qwen=None, out_dir=OUT):
    """Returns (detail, summary, by_size, keep): per method and writer; per method (mean of the writers, paired
    differences); recall by evidence size; `keep` holds what decide() needs."""
    conf, ws = design["confidence"], list(writers(design, qwen))
    counted = [t.key for t in env.tasks if env.gold[t.key]]          # questions whose evidence is not only titles
    W = paired.draws(len(env.docs), conf["n_boot"], env.cfg.get("seed", 42),
                     paired.clusters_of(env.loader, env.docs))
    rows = load_rows(env, design, qwen, out_dir)
    labels = {v["name"]: v["label"] for v in design["variants"]}
    detail, per = [], {}
    for (vname, wname), rs in rows.items():
        vals = {k: _recall(rs[k]) for k in counted if k in rs}
        if not vals:
            continue
        complete = len(vals) == len(counted)
        mean, boots = _boot(vals, env, W)
        lo, hi = paired.interval(boots, conf["level"]) if complete else (None, None)
        full = float(np.mean([v == 1.0 for v in vals.values()]))
        hit = float(np.mean([v > 0 for v in vals.values()]))
        raw = [x for x in (_recall(rs[k], "gold") for k in vals) if x is not None]
        per[(vname, wname)] = vals
        detail.append({"dataset": env.dataset, "method": labels[vname], "variant": vname, "writer": wname,
                       "questions": len(vals), "complete": complete, "recall": mean, "interval_low": lo,
                       "interval_high": hi, "full_coverage": full, "hit_rate": hit,
                       "recall_with_titles": float(np.mean(raw)) if raw else None,
                       "sentences_shown": float(np.mean([len(rs[k]["retrieved"]) for k in vals])),
                       "queries_per_question": float(np.mean([len(rs[k]["queries"]) for k in vals]))})
    detail = pd.DataFrame(detail)

    # per method: the mean of the writers on the questions all of them have
    summary, mean_of, base, prev = [], {}, design["baseline"], None
    for v in design["variants"]:
        have = [w for w in ws if (v["name"], w) in per]
        if not have:
            continue
        keys = [k for k in counted if all(k in per[(v["name"], w)] for w in have)]
        mean_of[v["name"]] = {k: float(np.mean([per[(v["name"], w)][k] for w in have])) for k in keys}
        complete = len(have) == len(ws) and len(keys) == len(counted)
        m, boots = _boot(mean_of[v["name"]], env, W)
        lo, hi = paired.interval(boots, conf["level"]) if complete else (None, None)
        row = {"dataset": env.dataset, "method": v["label"], "variant": v["name"], "writers": ", ".join(have),
               "questions": len(keys), "complete": complete,
               **{f"recall {w}": float(np.mean(list(per[(v["name"], w)].values()))) if (v["name"], w) in per else None for w in ws},
               "recall (mean of writers)": m, "interval_low": lo, "interval_high": hi}
        for tag, other in (("previous", prev), ("v1.0", base if v["name"] != base else None)):
            d = _paired(mean_of.get(other), mean_of[v["name"]], env, W, conf["level"]) if other in mean_of else None
            row[f"change vs {tag}"] = d and d["diff"]
            row[f"vs {tag} low"] = d and d["lo"]
            row[f"vs {tag} high"] = d and d["hi"]
            row[f"vs {tag}"] = d and d["verdict"]
        summary.append(row)
        prev = v["name"]
    summary = pd.DataFrame(summary)

    by_size = []
    for vname, vals in mean_of.items():
        r = {"dataset": env.dataset, "method": labels[vname]}
        for label, lo, hi in SIZES:
            xs = [x for k, x in vals.items() if lo <= len(env.gold[k]) <= hi]
            r[f"evidence {label} sentences"], r[f"n {label}"] = (float(np.mean(xs)) if xs else None), len(xs)
        by_size.append(r)
    return detail, summary, pd.DataFrame(by_size), {"mean_of": mean_of, "W": W, "writers": ws}


def _paired(a, b, env, W, level):
    """b minus a on the questions both have, with the interval of the difference (clinical trials / contracts resampled)."""
    keys = [k for k in b if k in a]
    if not keys:
        return None
    diff, boots = _boot({k: b[k] - a[k] for k in keys}, env, W)
    lo, hi = paired.interval(boots, level)
    return {"diff": diff, "lo": lo, "hi": hi, "verdict": "better" if lo > 0 else "worse" if hi < 0 else "inside the margin"}


# ------------------------------------------------------------------ the decision
def is_complete(summaries, design, qwen):
    """The step is decided only with the three writers (Qwen included) complete in every dataset."""
    if qwen is None or set(summaries) != set(design["datasets"]):
        return False
    return all(len(s) == len(design["variants"]) and bool(s["complete"].all()) for s in summaries.values())


def decide(summaries, design, qwen, record=True, decisions_path=None):
    """summaries: {dataset: summary table of evaluate()}. Returns (decision, ranking table)."""
    if not is_complete(summaries, design, qwen):
        raise RuntimeError("Step 2 is decided only when Glimmer, DeepSeek and Qwen are complete in both datasets")
    base, order = design["baseline"], [v["name"] for v in design["variants"]]
    rank, rows = {}, []
    for ds, s in summaries.items():
        s = s.set_index("variant")
        r = s["recall (mean of writers)"].rank(ascending=False, method="min")
        for name in order:
            rank.setdefault(name, {})[ds] = int(r[name])
    for name in order:
        worse = [ds for ds, s in summaries.items() if name != base and s.set_index("variant").loc[name, "vs v1.0"] == "worse"]
        rows.append({"variant": name, **{f"rank {ds}": rank[name][ds] for ds in summaries},
                     "rank sum": sum(rank[name].values()),
                     **{f"recall {ds}": float(summaries[ds].set_index("variant").loc[name, "recall (mean of writers)"]) for ds in summaries},
                     "qualifies": name != base and not worse,
                     "note": "the baseline" if name == base else (f"worse than v1.0 in {', '.join(worse)}" if worse else "")})
    table = pd.DataFrame(rows)
    q = table[table["qualifies"]].copy()
    q["pos"] = q["variant"].map(order.index)
    chosen = list(q.sort_values(["rank sum", "pos"])["variant"].head(2))
    decision = {"status": "passed", "qwen_setting": qwen, "baseline": base, "candidates_for_step3": chosen,
                "ranking": {r["variant"]: int(r["rank sum"]) for r in rows},
                "note": "A filter only: Step 3 decides on the answer." if chosen else
                        "No method qualified: the v1.0 search stays and Step 3 is not needed.",
                "source": "notebooks/step2_search.ipynb"}
    if record:
        D.record_decision(STEP, decision, decisions_path)
    return decision, table


# ------------------------------------------------------------------ what a person reads
COLORS = ["#2f7f7f", "#b06a00", "#5b6c8f", "#8a4f7d"]


def plots(detail, summary, dataset, out_dir=None):
    """Two figures: recall of every method per writer (and the mean), and 'all the evidence found'."""
    import matplotlib.pyplot as plt
    if detail.empty:
        return []
    order = [v for v in summary["variant"]]
    ws = list(dict.fromkeys(detail["writer"]))
    x, width, figs = np.arange(len(order)), 0.8 / max(1, len(ws)), []
    for metric, title, fname in (("recall", "share of the expert's sentences returned (titles removed)", "step2_recall"),
                                 ("full_coverage", "share of questions with ALL the expert's sentences returned", "step2_full_coverage")):
        fig, ax = plt.subplots(figsize=(max(9, 1.5 * len(order) + 2), 4.8))
        for j, w in enumerate(ws):
            d = detail[detail["writer"] == w].set_index("variant")
            ys = [float(d.loc[v, metric]) if v in d.index else np.nan for v in order]
            pos = x - 0.4 + width * (j + 0.5)
            ax.bar(pos, ys, width * 0.92, label=w, color=COLORS[j % len(COLORS)])
            for xi, y in zip(pos, ys):
                if y == y:
                    ax.text(xi, y + 0.012, f"{y:.2f}", ha="center", fontsize=7)
        if metric == "recall":
            m = summary.set_index("variant")["recall (mean of writers)"].astype(float)
            ax.plot(x, [m.get(v, np.nan) for v in order], color="#222222", marker="o", lw=1.2, label="mean of the writers")
        ax.set_xticks(x)
        ax.set_xticklabels([summary.set_index("variant").loc[v, "method"].replace(" + ", "\n+ ") for v in order], fontsize=8)
        ax.set_ylim(0, 1.08)
        ax.set_ylabel(metric.replace("_", " "))
        ax.set_title(f"Step 2, {dataset}: {title}", pad=30, fontsize=11)
        ax.legend(loc="lower center", bbox_to_anchor=(0.5, 1.0), ncol=len(ws) + 1, frameon=False, fontsize=9)
        for s_ in ("top", "right"):
            ax.spines[s_].set_visible(False)
        fig.tight_layout()
        if out_dir:
            os.makedirs(os.path.join(out_dir, "plots"), exist_ok=True)
            fig.savefig(os.path.join(out_dir, "plots", f"{fname}_{dataset}.png"), dpi=300)
        figs.append(fig)
    return figs


def query_examples(env, design, qwen=None, out_dir=OUT, n=40):
    """The same questions with the queries each writer wrote under each query prompt (to read, not to score)."""
    ws, ps = list(writers(design, qwen)), list(design["query_prompts"])
    saved = {(w, p): load_queries(env, w, p, out_dir) for w in ws for p in ps}
    keys = [t.key for t in env.tasks if all(t.key in saved[(w, p)] for w in ws for p in ps)]
    step = max(1, len(keys) // n)
    rows = []
    for k in keys[::step][:n]:
        t = env.by_key[k]
        r = {"document": t.doc.doc_id, "question id": t.item.item_id, "question": t.item.question,
             "options": " | ".join(t.item.options), "fixed query (v1.0 fallback)": t.item.query}
        for w in ws:
            for p in ps:
                r[f"{w} / {p}"] = "\n".join(saved[(w, p)][k]["queries"])
        rows.append(r)
    return pd.DataFrame(rows)


def write_summary(envs, design, results, headings, costs=None, decision=None, ranking=None, qwen=None, out_dir=OUT):
    """excel/step2_summary.xlsx. results: {dataset: (detail, summary, by_size, keep)}."""
    from openpyxl import Workbook
    from evaluation.excel import write_sheet
    if not any(len(r[0]) for r in results.values()):
        return "(nothing saved yet: no search results to summarize)"
    wb = Workbook()
    wb.remove(wb.active)
    pct = lambda df: {c: "0.000" for c in df.columns if df[c].dtype.kind == "f"}       # noqa: E731
    limits = pd.DataFrame({"read this first": [design["role"]] + [" ".join(str(x).split()) for x in design["known_limits"]]})
    write_sheet(wb, "read first", limits, widths={"read this first": 150}, rtl=False,
                note="What this step can and cannot say (written before the run, configs/steps/step2_search.yaml)")
    for ds, (detail, summary, by_size, _) in results.items():
        if summary.empty:
            continue
        write_sheet(wb, f"methods {ds}", summary, widths={"method": 30, "variant": 18, "writers": 24}, formats=pct(summary), rtl=False,
                    note="recall = share of the expert's sentences returned, titles removed. 'change vs previous' = the effect of ONE change (paired, resampling clinical trials in medical and contracts in legal).")
        write_sheet(wb, f"per writer {ds}", detail, widths={"method": 30, "variant": 18}, formats=pct(detail), rtl=False,
                    note="Each model writes its own queries. recall_with_titles = the same count when titles are left in the evidence (for comparison only).")
        write_sheet(wb, f"by size {ds}", by_size, widths={"method": 30}, formats=pct(by_size), rtl=False,
                    note="Recall (mean of the writers) by how many sentences the expert marked.")
    methods = pd.DataFrame([{"method": v["label"], "variant": v["name"], "the one change": v["change"],
                             "query prompt": v["query_prompt"], "search settings": json.dumps(v.get("retrieval") or {})}
                            for v in design["variants"]])
    write_sheet(wb, "the methods", methods, widths={"method": 30, "variant": 18, "the one change": 80, "query prompt": 14, "search settings": 90}, rtl=False)
    write_sheet(wb, "titles check", headings, widths={"what": 62}, formats={"share": "0.0%"}, rtl=False,
                note="Section titles marked as expert evidence. They are removed from the evidence for every method.")
    if costs is not None and len(costs):
        write_sheet(wb, "query writing cost", costs, widths={"writer": 12, "query_prompt": 14}, rtl=False,
                    note="Measured from the saved files. The search itself costs nothing.")
    for ds, env in envs.items():
        ex = query_examples(env, design, qwen, out_dir=out_dir)
        if len(ex):
            write_sheet(wb, f"queries {ds}", ex, widths={c: 46 for c in ex.columns} | {"document": 10, "question id": 10, "question": 60}, rtl=False,
                        note="Read before moving on: the same question, the query of each writer under each query prompt.")
    if ranking is not None:
        write_sheet(wb, "ranking", ranking, widths={"variant": 18, "note": 40}, formats=pct(ranking), rtl=False,
                    note=" ".join(design["selection_rule"].split()))
    if decision is not None:
        rows = [("status", decision["status"]), ("Qwen setting", decision["qwen_setting"]), ("baseline", decision["baseline"]),
                ("candidates for Step 3", ", ".join(decision["candidates_for_step3"]) or "none"), ("note", decision["note"])]
        write_sheet(wb, "decision", pd.DataFrame(rows, columns=["what", "decision"]), widths={"what": 26, "decision": 90}, rtl=False,
                    note="Rule: configs/steps/step2_search.yaml (written before the run)")
    os.makedirs(os.path.join(out_dir, "excel"), exist_ok=True)
    path = os.path.join(out_dir, "excel", "step2_summary.xlsx")
    wb.save(path)
    return path
