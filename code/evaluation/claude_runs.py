"""
STEP 6, addition (2026-12-01): Claude as a fourth single model and as an alternative arbiter.

Nothing in the step 6 design, its runs or its results is changed. Everything here writes to its OWN results folder.

  1. single models   Claude runs exactly what DeepSeek ran as a single model: experiment 1 (expert evidence),
                     the first answers = experiment 3 (one agent + the chosen search), and 3b (searches again).
                     Same code (evaluation/step6.py), same prompts, same search, same split.
  2. arbiter swap    experiments 4 and 5 are NOT re-run. The saved records of Qwen + Glimmer are read; where the
                     question went to the arbiter, the SAME two revised answers and the SAME passages are given to
                     Claude instead of DeepSeek. Every other question keeps its saved answer (no call).
                     So the arbiter is the only thing that changes.

The two models (fixed snapshots: a dateless Claude 5.5 id always points to the same model):
  haiku   claude-haiku-5-5    thinking off  ({"type": "disabled"})
  sonnet  claude-sonnet-5-5   no up-front thinking ({"type": "between_tools"}; Sonnet 5.5 refuses "disabled")
Claude 5.5 refuses every temperature value, so these runs use the API default sampling (a limit, report it).

  pilot_single()    the single-model runs on the first `limit_docs` documents (the pilot is kept: the full run
                    continues from it and never pays twice)
  arbiter_swap()    the arbiter swap; `limit_cases` = only the first N arbiter questions (the pilot)
  pilot_costs()     measured cost per question x questions left = the projected cost of everything
"""
import copy
import os
import sys
import time

import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from core import decisions as D                                          # noqa: E402
from core.context import build_context                                   # noqa: E402
from core.io import EXP_FOLDERS, Runner, read_jsonl                      # noqa: E402
from agents.arbiter import arbitrate                                     # noqa: E402
from agents.stage_a_utils import judgment_from_dict                      # noqa: E402
from evaluation import step6                                             # noqa: E402
from retrieval import chunk_uids, passages_from_uids                     # noqa: E402

# ---------------------------------------------------------------- the models
ANTHROPIC = {"backend": "anthropic", "base_url": "https://api.anthropic.com", "api_key_env": "ANTHROPIC_API_KEY",
             "anthropic_version": "2023-06-01", "max_concurrency": 8}
CLAUDE_MODELS = {
    "haiku": dict(ANTHROPIC, model="claude-haiku-5-5",
                  extra_body={"thinking": {"type": "disabled"}},
                  price_per_m={"input": 0.10, "output": 0.50}),         # Anthropic list price, prompts <= 100k tokens
    "sonnet": dict(ANTHROPIC, model="claude-sonnet-5-5",
                   extra_body={"thinking": {"type": "between_tools"}},
                   price_per_m={"input": 2.00, "output": 10.00}),
}
LABELS = {"haiku": "Claude Haiku 5.5 (thinking off)", "sonnet": "Claude Sonnet 5.5 (no up-front thinking)"}


def via_deepinfra(name, price_in, price_out):
    """The SAME model through DeepInfra's Anthropic-compatible endpoint (only if the Anthropic credit runs out).
    Use it for a WHOLE run, never for half of one. Prices: read them on the DeepInfra model page."""
    spec = copy.deepcopy(CLAUDE_MODELS[name])
    spec.update(base_url="https://api.deepinfra.com/anthropic", api_key_env="DEEPINFRA_API_KEY",
                model="anthropic/" + spec["model"], price_per_m={"input": price_in, "output": price_out})
    return spec


def _placeholder_keys():
    """build_context creates a client for EVERY model of base.yaml. Qwen, Glimmer and DeepSeek are never called
    here, so a missing DeepInfra key only needs a placeholder (a real key, if set, is left alone)."""
    os.environ.setdefault("DEEPINFRA_API_KEY", "not-used-by-the-claude-runs")


# ---------------------------------------------------------------- 1. single models
SINGLE_RUNS = {"a": ["exp1"], "b": ["stage_a", "exp3", "exp3b"]}


def single_env(dataset, models, out_dir, shared=step6.SHARED, specs=None, cap_usd=10.0):
    """The step 6 setup with Claude as the single models, writing to `out_dir` (NOT the step 6 results folder)."""
    _placeholder_keys()
    design = copy.deepcopy(D.load_step(step6.STEP))
    design["single_models"] = list(models)
    design["models"].update({m: LABELS.get(m, m) for m in models})
    for p in design["parts"].values():
        p["cost_cap_usd"] = cap_usd
    env = step6.setup(dataset, design=design, shared=shared, out_dir=out_dir)
    env.overrides["models"] = {m: copy.deepcopy((specs or CLAUDE_MODELS)[m]) for m in models}
    env.cfg["models"].update(copy.deepcopy(env.overrides["models"]))      # so the reports know their token limit
    return env


def pilot_single(env, limit_docs=2, confirm=False, models=None):
    """Experiments 1, 3 and 3b for the Claude models. limit_docs=None = the whole test split."""
    models = models or env.design["single_models"]
    out = []
    for part, exps in SINGLE_RUNS.items():
        only = [f"{e}/{m}" for e in exps for m in models]
        out += step6.run(env, part, confirm=confirm, only=only, limit_docs=limit_docs)
    return out


# ---------------------------------------------------------------- 2. arbiter swap
def _rebuild_passages(retriever, doc, uids):
    """The exact text blocks the arbiter saw, from the saved `shared_uids` (same view of the document, same cutting)."""
    want = sorted(set(uids))
    with retriever.lock:
        view = retriever._view(doc)
        if retriever.passage_mode:
            blocks = passages_from_uids(view, want)
        else:
            s = set(want)
            blocks = [c for c in retriever.chunks(view) if set(c["ids"]) <= s]
    got = chunk_uids(blocks)
    if got != want:
        raise RuntimeError(f"{doc.doc_id}: rebuilt passages hold {len(got)} sentences, the saved ones {len(want)}")
    return blocks


def swap_file(out_dir, exp, dataset, arbiter):
    return os.path.join(step6.raw_root(out_dir), EXP_FOLDERS[exp], dataset, f"multi_arbiter_{arbiter}",
                        "predictions.jsonl")


def arbiter_swap(dataset, exp, arbiter, orig_out, out_dir, shared=step6.SHARED, limit_cases=None, confirm=False,
                 specs=None, concurrency=None):
    """Experiments 4/5 with `arbiter` instead of DeepSeek, from the saved records (no agent is called again)."""
    if not confirm:
        print("Nothing was run. Set confirm=True.")
        return None
    _placeholder_keys()
    env = step6.setup(dataset, shared=shared, out_dir=orig_out)              # the step 6 design, untouched
    two = env.design["two_agents"]
    src = os.path.join(step6.raw_root(orig_out), EXP_FOLDERS[exp], dataset, "multi", "predictions.jsonl")
    orig = {step6._key(r): r for r in read_jsonl(src) if step6._key(r) in env.by_key}
    if len(orig) != len(env.tasks):
        raise RuntimeError(f"{src}: {len(orig)} of {len(env.tasks)} questions. The step 6 run must be complete.")
    old_arb = two["arbiter"]
    a, b = two["agents"]

    ov = copy.deepcopy(env.overrides)
    ov.update({"models": {arbiter: copy.deepcopy((specs or CLAUDE_MODELS)[arbiter])},
               "agents": [a, b], "arbiter": arbiter})
    ctx = build_context(dataset, shared, step6.raw_root(out_dir), overrides=ov)
    llm = ctx.llms[arbiter]

    tasks = [t for t in env.tasks if t.key in orig]
    if limit_cases:                                                        # pilot: only questions that need the arbiter
        tasks = [t for t in tasks if orig[t.key]["path"] == "arbiter"][:limit_cases]

    def fn(task):
        r = copy.deepcopy(orig[task.key])
        tr = r["trace"]
        old_calls = tr.get("calls", [])
        old_arb_cost = sum(c["cost"] for c in old_calls if c["model"] == old_arb and c["purpose"].startswith("arbiter"))
        old_arb_calls = [c for c in old_calls if c["model"] == old_arb and c["purpose"].startswith("arbiter")]
        old_arb_n = len(old_arb_calls)
        old_arb_in, old_arb_out = sum(c["in"] for c in old_arb_calls), sum(c["out"] for c in old_arb_calls)
        rec = dict(r, models={"agent_a": a, "agent_b": b, "arbiter": arbiter},
                   config_hash=ctx.cfg["config_hash"], version=ctx.cfg["version"])
        rec.update(reused_calls=r["n_calls"] - old_arb_n + r["reused_calls"],
                   reused_cost_usd=round(r["cost_usd"] - old_arb_cost + r["reused_cost_usd"], 6),
                   reused_in_tokens=r["in_tokens"] - old_arb_in + r["reused_in_tokens"],
                   reused_out_tokens=r["out_tokens"] - old_arb_out + r["reused_out_tokens"],
                   n_calls=0, in_tokens=0, out_tokens=0, cost_usd=0.0)
        swap = {"from": old_arb, "to": arbiter, "source_config_hash": r["config_hash"], "called": False}
        if r["path"] == "arbiter":
            t0 = time.time()
            ja = judgment_from_dict(tr["revised"][a])
            jb = judgment_from_dict(tr["revised"][b])
            shared_blocks = _rebuild_passages(ctx.retriever, task.doc, tr["shared_uids"])
            jr, use = arbitrate(llm, ctx.cfg, task, ja, jb, shared_blocks)
            final = jr.answer if jr.answer is not None else (ja.answer if ja.answer is not None else jb.answer)
            rec.update(final_answer=final, cited_units=sorted(jr.cited or []), n_calls=use.calls,
                       in_tokens=use.in_tokens, out_tokens=use.out_tokens, cost_usd=round(use.cost_usd, 6),
                       latency_s=round(time.time() - t0, 2))
            swap.update(called=True, old_arbiter=tr.get("arbiter"), old_final_answer=r["final_answer"])
            tr = dict(tr, arbiter={"answer": jr.answer, "cited": jr.cited, "rationale": jr.rationale},
                      calls=[c for c in old_calls if not (c["model"] == old_arb and c["purpose"].startswith("arbiter"))]
                      + use.log)
        rec["trace"] = dict(tr, arbiter_swap=swap)
        return rec

    meta = {"step": step6.STEP, "part": "d", "exp": exp, "dataset": dataset, "split": env.split,
            "variant": f"multi_arbiter_{arbiter}", "model": f"{a}+{b} | arbiter {arbiter}",
            "documents": len({t.doc.doc_id for t in tasks}), "mock": False}
    print(f"== {dataset} {exp}: arbiter {old_arb} -> {arbiter} | questions {len(tasks)} | "
          f"sent to the arbiter {sum(orig[t.key]['path'] == 'arbiter' for t in tasks)}")
    s = Runner(swap_file(out_dir, exp, dataset, arbiter), ctx.cfg, concurrency, meta=meta).run(tasks, fn)
    step6._log_run(out_dir, meta, s)
    return s


def arbiter_cases(orig_out, dataset, exp):
    src = os.path.join(step6.raw_root(orig_out), EXP_FOLDERS[exp], dataset, "multi", "predictions.jsonl")
    return sum(r["path"] == "arbiter" for r in read_jsonl(src))


# ---------------------------------------------------------------- 3. the cost
def pilot_costs(envs, orig_out, out_dir, arbiters=("haiku", "sonnet")):
    """One row per run: measured cost per question (pilot) x every question = projected full cost."""
    rows = []
    for env in envs:
        for part in ("a", "b"):
            df = step6.projected_cost(env, part)
            for _, x in df.iterrows():
                rows.append({"dataset": env.dataset, "run": x["run"], "measured_on": x["questions_done"],
                             "cents_per_question": x["cost_per_question_cents"],
                             "hit_token_limit": x["hit_token_limit"], "unparsable": x["unparsable"],
                             "spent_usd": x["spent_usd"],
                             "projected_full_usd": round(x["spent_usd"] + x["projected_left_usd"], 2)})
        for exp in ("exp4", "exp5"):
            n_arb = arbiter_cases(orig_out, env.dataset, exp)
            for arb in arbiters:
                recs = [r for r in read_jsonl(swap_file(out_dir, exp, env.dataset, arb))
                        if r["trace"]["arbiter_swap"]["called"]]
                if not recs:
                    continue
                per = sum(r["cost_usd"] for r in recs) / len(recs)
                rows.append({"dataset": env.dataset, "run": f"{exp}/arbiter_{arb}", "measured_on": len(recs),
                             "cents_per_question": round(100 * per, 4), "hit_token_limit": None,
                             "unparsable": sum(r["trace"]["arbiter"]["answer"] is None for r in recs),
                             "spent_usd": round(per * len(recs), 3), "projected_full_usd": round(per * n_arb, 2)})
    df = pd.DataFrame(rows)
    if len(df):
        df["model"] = df["run"].str.extract(r"(haiku|sonnet)")[0]
        print(df.groupby("model")["projected_full_usd"].sum().round(2).to_string())
        print(f"TOTAL projected: ${df['projected_full_usd'].sum():.2f}")
    return df


# ---------------------------------------------------------------- 4. stability (Claude has no temperature 0)
def stability_rerun(dataset, model, out_dir, shared=step6.SHARED, n=100, confirm=False, specs=None, seed=42):
    """Experiment 1 asked AGAIN on n random questions (fixed seed) of the saved Claude run, WITHOUT the answer cache
    (with the cache the same prompt returns the saved answer and the test would show a false 100%).
    Written to exp1_gold/<dataset>/<model>_rerun. Compare with diagnostics.stability()."""
    import importlib
    import random
    if not confirm:
        print("Nothing was run. Set confirm=True.")
        return None
    env = single_env(dataset, [model], out_dir, shared=shared, specs=specs)
    src = os.path.join(step6.raw_root(out_dir), EXP_FOLDERS["exp1"], dataset, model, "predictions.jsonl")
    done = sorted({step6._key(r) for r in read_jsonl(src)} & set(env.by_key))
    if len(done) < len(env.tasks):
        raise RuntimeError(f"{src}: {len(done)} of {len(env.tasks)} questions. Run experiment 1 completely first.")
    pick = random.Random(seed).sample(done, n)
    tasks = [env.by_key[k] for k in pick]
    ov = copy.deepcopy(env.overrides)
    ov.update({"best_single": model, "agents": [model]})
    ctx = build_context(dataset, shared, step6.raw_root(out_dir), overrides=ov, use_cache=False)   # NO cache
    ctx.retriever.prepare({t.doc.doc_id: t.doc for t in tasks}.values())
    fn = dict(importlib.import_module("experiments.exp1_gold").build(ctx, env.split))[model]
    path = os.path.join(step6.raw_root(out_dir), EXP_FOLDERS["exp1"], dataset, f"{model}_rerun", "predictions.jsonl")
    meta = {"step": step6.STEP, "part": "d", "exp": "exp1", "dataset": dataset, "split": env.split,
            "variant": f"{model}_rerun", "model": model, "documents": len({t.doc.doc_id for t in tasks}), "mock": False}
    print(f"== {dataset} exp1/{model}: asked again on {n} questions, without the cache")
    s = Runner(path, ctx.cfg, meta=meta).run(tasks, fn)
    step6._log_run(out_dir, meta, s)
    return s
