"""
STEP 2b — the search results of Step 2, measured by MEANING (RAGAS context recall) instead of by exact sentence.

The design (judge model, prompt, metric, selection rule) is in configs/steps/step2b_semantic.yaml.
Nothing is searched again: this step reads the saved search rows of Step 2 (results/step2_search/raw/...).

  setup()            the Step 2 environment of one dataset + the judge model                     free
  self_check()       the parser and the score on made-up answers                                  free
  estimate()         a rough cost before anything runs                                            free
  judge()            PAID: the judge reads each question's returned sentences (resumable, cost cap)
  pilot_report()     after the pilot: real cost, parse errors, judge on word-for-word sentences   free
  evaluate()         semantic recall next to exact recall, per method and writer, with intervals
  decide()           the selection rule; recorded next to Step 2 in configs/decisions.yaml
  where_found()      where the "found elsewhere" information came from (abstract, methods, ...)
  manual_check()     a random sample of verdicts for a person to check by hand, and the agreement
  plots(), write_summary()

The notebook notebooks/step2b_semantic.ipynb only calls these functions.
"""
import hashlib
import json
import os
import random
import re
import sys
import time
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import prompts                                                    # noqa: E402
from agents.llm import LLM, Cache                                 # noqa: E402
from core import decisions as D                                   # noqa: E402
from core.io import local_work_dir                                # noqa: E402
from evaluation import paired                                     # noqa: E402
from evaluation import step2 as S2                                # noqa: E402

STEP = "step2b_semantic"
OUT = os.path.join(S2.DRIVE, "GradProject-v1.1", "results", "step2b_semantic")
BATCH = 15          # statements per judge call (71 statements in one call ran out of output tokens in the pilot)
LINE = re.compile(r"^\s*\**\s*E\s*(\d+)\s*\**\s*[|:\-]\s*([01]|yes|no)\b\s*(?:[|:\-]\s*([^|]*))?(?:\|\s*(.*))?$",
                  re.I | re.M)


# ------------------------------------------------------------------ setup
def step2_design():
    return D.load_step(S2.STEP)


def qwen_setting(decisions_path=None):
    """The Qwen setting Step 2 ran with (read from decisions.yaml, never typed by hand)."""
    return D.require(S2.STEP, decisions_path).get("qwen_setting", "off")


def setup(dataset, design, decisions_path=None):
    """Step 2's environment (same sample, same questions, titles removed) + the judge model."""
    D.require(S2.STEP, decisions_path)
    env = S2.setup(dataset, decisions_path=decisions_path)
    j = design["judge"]
    spec = S2._merge(dict(env.cfg["models"][j["model"]]), j.get("spec") or {})
    spec["max_tokens"] = j.get("max_tokens", spec.get("max_tokens", 1500))
    cache = Cache(os.path.join(local_work_dir(), "step2b_judge_cache.sqlite"))
    env.judge = LLM(j["model"], spec, env.cfg.get("temperature", 0.0), env.cfg.get("seed", 42),
                    spec["max_tokens"], cache)
    env.judge_name = j["model"]
    return env


def rows_dir(out_dir, dataset, writer, variant):
    return os.path.join(out_dir, "raw", dataset, writer, variant)


# ------------------------------------------------------------------ one question
def statements(env, row, judge_exact=False):
    """(all statements, statements sent to the judge). A statement = one sentence of the expert's evidence."""
    gold = list(row["gold_clean"])
    hit = set(row["retrieved"])
    ask = gold if judge_exact else [u for u in gold if u not in hit]
    return gold, ask


def build_prompt(env, row, ask):
    t = env.by_key[f"{row['doc_id']}|{row['item_id']}"]
    m = t.doc.unit_map()
    context = "\n".join(f"[S{u}] {m[u].text}" for u in sorted(row["retrieved"]) if u in m)
    stmts = "\n".join(f"E{i} {m[u].text}" for i, u in enumerate(ask, 1))
    return (prompts.load("context_recall").replace("{question}", t.item.question)
            .replace("{context}", context or "(nothing)").replace("{statements}", stmts))


def parse(text, n):
    """{statement number: (found 0/1, support uid or None, reason)}. Missing numbers are left out."""
    out = {}
    for m in LINE.finditer(text or ""):
        i = int(m.group(1))
        if not 1 <= i <= n or i in out:
            continue
        found = 1 if m.group(2).lower() in ("1", "yes") else 0
        sup = re.search(r"S\s*(\d+)", m.group(3) or "")
        out[i] = (found, int(sup.group(1)) if sup and found else None, (m.group(4) or "").strip())
    return out


def score(row, verdicts):
    """Semantic recall of one question: word-for-word hits count as found; the rest is the judge's verdict."""
    gold, hit = row["gold_clean"], set(row["retrieved"])
    if not gold:
        return None
    found = sum(1 for u in gold if u in hit or verdicts.get(str(u), {}).get("found") == 1)
    return found / len(gold)


def judge_one(env, row, judge_exact=False):
    """One saved search row -> one scored row (one call, or none when every statement was returned word for word)."""
    gold, ask = statements(env, row, judge_exact)
    out = {k: row[k] for k in ("doc_id", "item_id", "gold_clean", "retrieved")}
    out.update(judged_exact=judge_exact, verdicts={}, parse_errors=0, cost_usd=0.0, in_tokens=0, out_tokens=0,
               cached=False, raw="")
    raws = []
    for b in range(0, len(ask), BATCH):                 # long evidence is judged in batches, so no answer is cut
        part = ask[b:b + BATCH]
        msg = [{"role": "user", "content": build_prompt(env, row, part)}]
        text, u = env.judge.chat(msg, "context_recall")
        got = parse(text, len(part))
        for i, uid in enumerate(part, 1):
            if i in got:
                f, s, r = got[i]
                out["verdicts"][str(uid)] = {"found": f, "support": s, "reason": r}
            else:
                out["parse_errors"] += 1
        out["cost_usd"] += u.cost_usd
        out["in_tokens"] += u.in_tokens
        out["out_tokens"] += u.out_tokens
        out["cached"] = u.log[0]["cached"]
        raws.append(text)
    out["raw"] = "\n---\n".join(raws)
    hit = set(row["retrieved"])
    out["exact_recall"] = len(set(gold) & hit) / len(gold) if gold else None
    out["semantic_recall"] = score(row, out["verdicts"])
    return out


# ------------------------------------------------------------------ free checks
def self_check():
    """The parser and the score on made-up answers. Raises if anything is off."""
    txt = ("E1 | 1 | S12 | same sample size in the abstract\n"
           "**E2** | 0 | none | number differs\n"
           "E3: yes | [S40] | reworded")
    p = parse(txt, 3)
    assert p[1] == (1, 12, "same sample size in the abstract"), p[1]
    assert p[2][0] == 0 and p[2][1] is None, p[2]
    assert p[3][0] == 1 and p[3][1] == 40, p[3]
    assert parse("E4 | 1 | S1 | out of range", 3) == {}
    row = {"gold_clean": [5, 6, 7, 8], "retrieved": [5, 12]}
    v = {"6": {"found": 1}, "7": {"found": 0}}               # 8 not parsed -> counted as not found
    assert score(row, v) == 0.5
    assert score({"gold_clean": [], "retrieved": []}, {}) is None
    return "STEP 2b SELF CHECK PASSED"


def estimate(env, design, qwen):
    """Rough cost from text length, before anything runs."""
    a, price = design["assumed_tokens"], env.judge
    rows = S2.load_rows(env, step2_design(), qwen)
    out = []
    for (v, w), rs in rows.items():
        calls = tin = tout = 0
        for r in rs.values():
            _, ask = statements(env, r)
            if not ask:
                continue
            calls += 1
            tin += a["prompt"] + a["per_context_sentence"] * len(r["retrieved"]) + a["per_statement_in"] * len(ask)
            tout += a["per_statement_out"] * len(ask)
        out.append({"dataset": env.dataset, "variant": v, "writer": w, "questions": len(rs), "calls": calls,
                    "est_cost_usd": round((tin * price.price_in + tout * price.price_out) / 1e6, 2)})
    return pd.DataFrame(out)


def spent_so_far(out_dir=OUT):
    total = 0.0
    for root, _, files in os.walk(os.path.join(out_dir, "raw")):
        if "rows.jsonl" in files:
            total += sum(r.get("cost_usd", 0.0) for r in S2._rows(os.path.join(root, "rows.jsonl")))
    return total


# ------------------------------------------------------------------ the paid part
def judge(env, design, qwen, confirm=False, limit_docs=None, out_dir=OUT):
    """Judge every saved search row of Step 2. Finished questions are skipped; stops at the cost cap."""
    if not confirm:
        print("Not run: set the switch to True.")
        return
    d2 = step2_design()
    rows = S2.load_rows(env, d2, qwen)
    keep_docs = set(env.docs[:limit_docs]) if limit_docs else None
    judge_exact = bool(limit_docs) and design.get("pilot_judges_exact_hits", False)
    cap, spent = design["cost_cap_usd"], spent_so_far(out_dir)
    for v in d2["variants"]:
        for w in S2.writers(d2, qwen):
            rs = rows.get((v["name"], w))
            if not rs:
                continue
            folder = rows_dir(out_dir, env.dataset, w, v["name"])
            path = os.path.join(folder, "rows.jsonl")
            # a question with parse errors is judged again (its new line replaces the old one when read)
            have = {f"{r['doc_id']}|{r['item_id']}" for r in S2._rows(path, repair=True) if not r.get("parse_errors")}
            todo = [r for k, r in rs.items() if k not in have and r["gold_clean"]
                    and (keep_docs is None or r["doc_id"] in keep_docs)]
            print(f"{env.dataset} | {v['name']} | {w}: saved {len(rs)} | judged {len(have)} | to judge {len(todo)}")
            if not todo:
                continue
            if spent >= cap:
                print(f"   STOP: the cost cap (${cap}) is reached (spent ${spent:.2f}).")
                return
            os.makedirs(folder, exist_ok=True)
            with open(os.path.join(folder, "settings_used.json"), "w", encoding="utf-8") as f:
                json.dump({"step": STEP, "variant": v["name"], "writer": w, "judge": env.judge_name,
                           "judge_model": env.judge.model, "prompt": design["judge"]["prompt"],
                           "prompt_sha": hashlib.sha256(prompts.load(design["judge"]["prompt"]).encode()).hexdigest()[:12],
                           "judged_exact_hits": judge_exact}, f, indent=2)
            t0, now, errors, done, stop = time.time(), 0.0, 0, 0, False
            workers = int(design["judge"].get("spec", {}).get("max_concurrency", 8))
            with open(path, "a", encoding="utf-8") as f, ThreadPoolExecutor(workers) as ex:
                for b in range(0, len(todo), 250):                     # the cost cap is checked after every batch
                    for out in ex.map(lambda r: _safe(env, r, judge_exact), todo[b:b + 250]):
                        if out is None:
                            errors += 1
                            continue
                        f.write(json.dumps(out, ensure_ascii=False) + "\n")
                        now += out["cost_usd"]
                        done += 1
                    f.flush()
                    print(f"   {done}/{len(todo)} | {(time.time() - t0) / 60:.1f} min | ${now:.3f} | errors {errors}")
                    if spent + now >= cap:
                        print(f"   STOP: cost cap ${cap} reached. Run the cell again later to continue.")
                        stop = True
                        break
            spent += now
            S2._log_run(out_dir, {"step": STEP, "dataset": env.dataset, "variant": v["name"], "model": env.judge_name,
                                  "prompt": design["judge"]["prompt"], "documents": limit_docs or "all", "mock": False},
                        {"ran_now": len(todo), "errors_now": errors, "cost_usd_now": round(now, 4),
                         "minutes": round((time.time() - t0) / 60, 1), "config_hash": env.cfg.get("config_hash")})
            print(f"   done: ${now:.3f}, errors {errors}, {(time.time() - t0) / 60:.1f} min | step total ${spent:.2f}")
            if stop:
                return


def _safe(env, row, judge_exact):
    try:
        return judge_one(env, row, judge_exact)
    except Exception as e:                                         # one failed call never stops the run
        print(f"   ! {row['doc_id']}|{row['item_id']}: {str(e)[:120]}")
        return None


def load_judged(env, qwen, out_dir=OUT):
    """{(variant, writer): {question key: judged row}}."""
    d2, out = step2_design(), {}
    for v in d2["variants"]:
        for w in S2.writers(d2, qwen):
            rs = {f"{r['doc_id']}|{r['item_id']}": r for r in S2._rows(os.path.join(rows_dir(out_dir, env.dataset, w, v["name"]), "rows.jsonl"))}
            rs = {k: r for k, r in rs.items() if k in env.by_key}
            if rs:
                out[(v["name"], w)] = rs
    return out


def pilot_report(env, design, qwen, out_dir=OUT):
    """Real cost per question, parse errors, and the judge on word-for-word sentences (known answer: found)."""
    judged = load_judged(env, qwen, out_dir)
    if not judged:
        return pd.DataFrame()
    n_total = {k: len(v) for k, v in S2.load_rows(env, step2_design(), qwen).items()}
    rows = []
    for (v, w), rs in judged.items():
        recs = list(rs.values())
        exact_checked = [(u, r["verdicts"].get(str(u))) for r in recs if r.get("judged_exact")
                         for u in r["gold_clean"] if u in set(r["retrieved"])]
        exact_ok = [x for _, x in exact_checked if x is not None]
        per_q = float(np.mean([r["cost_usd"] for r in recs]))
        rows.append({"dataset": env.dataset, "variant": v, "writer": w, "questions_done": len(recs),
                     "questions_total": n_total.get((v, w), 0), "calls": sum(bool(r["raw"]) for r in recs),
                     "parse_errors": sum(r["parse_errors"] for r in recs),
                     "word_for_word_checked": len(exact_checked),
                     "judge_says_found_on_word_for_word": (np.mean([x["found"] for x in exact_ok]) if exact_ok else None),
                     "cost_per_question_cents": round(100 * per_q, 4),
                     "projected_full_cost_usd": round(per_q * n_total.get((v, w), 0), 2)})
    return pd.DataFrame(rows)


# ------------------------------------------------------------------ evaluation
def evaluate(env, design, qwen, out_dir=OUT):
    """(detail, summary, keep): semantic recall next to exact recall, same intervals and paired tests as Step 2."""
    d2, conf = step2_design(), design["confidence"]
    ws = list(S2.writers(d2, qwen))
    counted = [t.key for t in env.tasks if env.gold[t.key]]
    W = paired.draws(len(env.docs), conf["n_boot"], env.cfg.get("seed", 42),
                     paired.clusters_of(env.loader, env.docs))
    judged = load_judged(env, qwen, out_dir)
    labels = {v["name"]: v["label"] for v in d2["variants"]}
    detail, per = [], {}
    for (v, w), rs in judged.items():
        sem = {k: rs[k]["semantic_recall"] for k in counted if k in rs}
        exa = {k: rs[k]["exact_recall"] for k in sem}
        if not sem:
            continue
        complete = len(sem) == len(counted)
        m, boots = S2._boot(sem, env, W)
        lo, hi = paired.interval(boots, conf["level"]) if complete else (None, None)
        per[(v, w)] = (sem, exa)
        detail.append({"dataset": env.dataset, "method": labels[v], "variant": v, "writer": w, "questions": len(sem),
                       "complete": complete, "exact recall": float(np.mean(list(exa.values()))),
                       "semantic recall": m, "interval_low": lo, "interval_high": hi,
                       "found elsewhere": m - float(np.mean(list(exa.values()))),
                       "full coverage (semantic)": float(np.mean([x == 1.0 for x in sem.values()])),
                       "parse errors": sum(rs[k]["parse_errors"] for k in sem)})
    detail = pd.DataFrame(detail)

    summary, mean_of, base, prev = [], {}, d2["baseline"], None
    for v in d2["variants"]:
        have = [w for w in ws if (v["name"], w) in per]
        if not have:
            continue
        keys = [k for k in counted if all(k in per[(v["name"], w)][0] for w in have)]
        mean_of[v["name"]] = {k: float(np.mean([per[(v["name"], w)][0][k] for w in have])) for k in keys}
        exact_mean = float(np.mean([np.mean([per[(v["name"], w)][1][k] for w in have]) for k in keys])) if keys else None
        complete = len(have) == len(ws) and len(keys) == len(counted)
        m, boots = S2._boot(mean_of[v["name"]], env, W)
        lo, hi = paired.interval(boots, conf["level"]) if complete else (None, None)
        row = {"dataset": env.dataset, "method": v["label"], "variant": v["name"], "writers": ", ".join(have),
               "questions": len(keys), "complete": complete, "exact recall (mean of writers)": exact_mean,
               "semantic recall (mean of writers)": m, "interval_low": lo, "interval_high": hi}
        for tag, other in (("previous", prev), ("v1.0", base if v["name"] != base else None)):
            dd = S2._paired(mean_of.get(other), mean_of[v["name"]], env, W, conf["level"]) if other in mean_of else None
            row[f"change vs {tag}"] = dd and dd["diff"]
            row[f"vs {tag} low"] = dd and dd["lo"]
            row[f"vs {tag} high"] = dd and dd["hi"]
            row[f"vs {tag}"] = dd and dd["verdict"]
        summary.append(row)
        prev = v["name"]
    return detail, pd.DataFrame(summary), {"mean_of": mean_of, "W": W, "writers": ws}


def is_complete(summaries, qwen):
    d2 = step2_design()
    if set(summaries) != set(d2["datasets"]):
        return False
    return all(len(s) == len(d2["variants"]) and bool(s["complete"].all()) for s in summaries.values())


def decide(summaries, qwen, record=True, decisions_path=None):
    """The Step 2 rule on semantic recall. Recorded as its own entry; Step 2's entry is not touched."""
    if not is_complete(summaries, qwen):
        raise RuntimeError("Step 2b is decided only when every writer is complete in both datasets")
    d2 = step2_design()
    renamed = {ds: s.rename(columns={"semantic recall (mean of writers)": "recall (mean of writers)"})
               for ds, s in summaries.items()}
    decision, table = S2.decide(renamed, d2, qwen, record=False)
    table = table.rename(columns={c: c.replace("recall", "semantic recall") for c in table.columns if c.startswith("recall")})
    old = D.load_decisions(decisions_path).get(S2.STEP) or {}
    exact_rank = old.get("ranking") or {}
    new_rank = decision["ranking"]
    names = [v["name"] for v in d2["variants"]]
    agree_top2 = set(old.get("candidates_for_step3") or []) == set(decision["candidates_for_step3"])
    tau = _kendall([exact_rank.get(n) for n in names], [new_rank.get(n) for n in names])
    rec = {"status": "passed", "qwen_setting": qwen, "measure": "RAGAS context recall (semantic)",
           "judge": step2b_judge_label(), "baseline": decision["baseline"],
           "candidates": decision["candidates_for_step3"], "ranking": new_rank,
           "exact_count_candidates": old.get("candidates_for_step3"),
           "same_two_candidates_as_exact_count": agree_top2,
           "kendall_tau_vs_exact_ranking": None if tau is None else round(float(tau), 3),
           "note": "Filter for the redo of the experiments. Step 2's entry is kept as it was.",
           "source": "notebooks/step2b_semantic.ipynb"}
    if record:
        D.record_decision(STEP, rec, decisions_path)
    return rec, table


def exact_matches_step2(env, summary, qwen):
    """The exact count recomputed here must equal Step 2's numbers (same saved rows). Returns the largest gap."""
    _, s2, _, _ = S2.evaluate(env, step2_design(), qwen)
    a = s2.set_index("variant")["recall (mean of writers)"]
    b = summary.set_index("variant")["exact recall (mean of writers)"]
    common = [v for v in b.index if v in a.index]
    return float(max(abs(float(a[v]) - float(b[v])) for v in common)) if common else None


def step2b_judge_label():
    return D.load_step(STEP)["judge"]["model"]


def _kendall(a, b):
    pairs = [(x, y) for x, y in zip(a, b) if x is not None and y is not None]
    if len(pairs) < 3:
        return None
    c = d = 0
    for i in range(len(pairs)):
        for j in range(i + 1, len(pairs)):
            s = np.sign(pairs[i][0] - pairs[j][0]) * np.sign(pairs[i][1] - pairs[j][1])
            c, d = c + (s > 0), d + (s < 0)
    return (c - d) / (c + d) if c + d else None


# ------------------------------------------------------------------ what a person reads
def where_found(env, qwen, out_dir=OUT):
    """For the information found in ANOTHER sentence: the section of the expert's sentence and of the sentence
    the judge pointed to. This is the evidence that the exact count was unfair (e.g. abstract vs methods)."""
    rows = []
    for (v, w), rs in load_judged(env, qwen, out_dir).items():
        for r in rs.values():
            m = env.by_key[f"{r['doc_id']}|{r['item_id']}"].doc.unit_map()
            for uid, x in r["verdicts"].items():
                uid = int(uid)
                if x["found"] != 1 or uid in set(r["retrieved"]):
                    continue
                s = x.get("support")
                rows.append({"variant": v, "writer": w, "expert section": (m[uid].section if uid in m else None) or "(none)",
                             "found in section": (m[s].section if s in m else None) or "(not named)"})
    if not rows:
        return pd.DataFrame()
    df = pd.DataFrame(rows)
    t = df.groupby(["expert section", "found in section"]).size().reset_index(name="statements")
    t["share"] = t["statements"] / t["statements"].sum()
    return t.sort_values("statements", ascending=False).reset_index(drop=True)


def examples(env, qwen, n=30, out_dir=OUT, seed=42):
    """Statements the exact count called 'missed' but the judge found elsewhere, with both sentences."""
    rows = []
    for (v, w), rs in load_judged(env, qwen, out_dir).items():
        for r in rs.values():
            t = env.by_key[f"{r['doc_id']}|{r['item_id']}"]
            m = t.doc.unit_map()
            for uid, x in r["verdicts"].items():
                uid, s = int(uid), x.get("support")
                if x["found"] == 1 and uid not in set(r["retrieved"]) and uid in m:
                    rows.append({"dataset": env.dataset, "variant": v, "writer": w, "document": r["doc_id"],
                                 "question id": r["item_id"], "question": t.item.question,
                                 "expert sentence": m[uid].text, "expert section": m[uid].section,
                                 "returned sentence (judge)": m[s].text if s in m else "", "its section": m[s].section if s in m else "",
                                 "judge reason": x.get("reason", "")})
    random.Random(seed).shuffle(rows)
    return pd.DataFrame(rows[:n])


def manual_check(envs, design, qwen, out_dir=OUT, seed=42):
    """A random sample of judge verdicts (half found, half not found) for a person to check. Written once to
    excel/step2b_manual_check.xlsx; fill the column 'person (1/0)' and run agreement()."""
    path = os.path.join(out_dir, "excel", "step2b_manual_check.xlsx")
    if os.path.exists(path):
        return path, "exists already (not overwritten, so your marks are safe)"
    pool = {0: [], 1: []}
    for env in envs.values():
        for (v, w), rs in load_judged(env, qwen, out_dir).items():
            for r in rs.values():
                t = env.by_key[f"{r['doc_id']}|{r['item_id']}"]
                m = t.doc.unit_map()
                for uid, x in r["verdicts"].items():
                    uid = int(uid)
                    if uid in set(r["retrieved"]) or uid not in m:
                        continue                                    # only verdicts the exact count could not give
                    pool[x["found"]].append({"dataset": env.dataset, "variant": v, "writer": w, "document": r["doc_id"],
                                             "question id": r["item_id"], "question": t.item.question,
                                             "expert sentence": m[uid].text,
                                             "returned sentences": "\n".join(f"[S{u}] {m[u].text}" for u in sorted(r["retrieved"]) if u in m),
                                             "judge (1/0)": x["found"], "judge points to": x.get("support"),
                                             "judge reason": x.get("reason", ""), "person (1/0)": None})
    rnd, half = random.Random(seed), design["manual_check_size"] // 2
    sample = rnd.sample(pool[1], min(half, len(pool[1]))) + rnd.sample(pool[0], min(half, len(pool[0])))
    rnd.shuffle(sample)
    if not sample:
        return None, "nothing judged yet"
    from openpyxl import Workbook
    from evaluation.excel import write_sheet
    wb = Workbook()
    wb.remove(wb.active)
    df = pd.DataFrame(sample)
    write_sheet(wb, "manual check", df, rtl=False,
                widths={"question": 50, "expert sentence": 60, "returned sentences": 110, "judge reason": 40},
                note="For each row: is the information of the expert sentence in the returned sentences? Write 1 or 0 in 'person (1/0)'. "
                     "Do not look at the judge columns before deciding.")
    os.makedirs(os.path.dirname(path), exist_ok=True)
    wb.save(path)
    return path, f"written: {len(df)} rows"


def agreement(out_dir=OUT):
    """Agreement between the person and the judge on the manual sample (share and Cohen's kappa)."""
    path = os.path.join(out_dir, "excel", "step2b_manual_check.xlsx")
    if not os.path.exists(path):
        return None
    df = pd.read_excel(path, header=2)
    df = df[pd.to_numeric(df["person (1/0)"], errors="coerce").isin([0, 1])]
    if df.empty:
        return {"rows marked": 0}
    a, b = df["judge (1/0)"].astype(int).to_numpy(), df["person (1/0)"].astype(int).to_numpy()
    po = float((a == b).mean())
    pe = float(a.mean() * b.mean() + (1 - a.mean()) * (1 - b.mean()))
    return {"rows marked": len(df), "agreement": round(po, 3), "cohen kappa": round((po - pe) / (1 - pe), 3) if pe < 1 else None,
            "judge found, person not": int(((a == 1) & (b == 0)).sum()), "person found, judge not": int(((a == 0) & (b == 1)).sum())}


COLORS = {"exact": "#9aa7b4", "semantic": "#2f7f7f"}


def plots(summary, dataset, out_dir=OUT):
    """Exact recall next to semantic recall for every method (mean of the writers)."""
    import matplotlib.pyplot as plt
    if summary.empty:
        return []
    x = np.arange(len(summary))
    fig, ax = plt.subplots(figsize=(max(9, 1.5 * len(summary) + 2), 4.8))
    for j, (col, key, lab) in enumerate((("exact recall (mean of writers)", "exact", "exact sentence (Step 2)"),
                                         ("semantic recall (mean of writers)", "semantic", "by meaning (RAGAS context recall)"))):
        ys = summary[col].astype(float).to_numpy()
        pos = x - 0.2 + 0.4 * j
        ax.bar(pos, ys, 0.38, label=lab, color=COLORS[key])
        for xi, y in zip(pos, ys):
            if y == y:
                ax.text(xi, y + 0.012, f"{y:.2f}", ha="center", fontsize=7)
    lo, hi = summary["interval_low"].astype(float), summary["interval_high"].astype(float)
    ys = summary["semantic recall (mean of writers)"].astype(float)
    ax.errorbar(x + 0.2, ys, yerr=[ys - lo, hi - ys], fmt="none", ecolor="#222222", capsize=3, lw=1)
    ax.set_xticks(x)
    ax.set_xticklabels([m.replace(" + ", "\n+ ") for m in summary["method"]], fontsize=8)
    ax.set_ylim(0, 1.08)
    ax.set_ylabel("share of the expert's evidence found")
    ax.set_title(f"Step 2b, {dataset}: exact count vs by meaning (mean of the writers, 95% interval)", pad=30, fontsize=11)
    ax.legend(loc="lower center", bbox_to_anchor=(0.5, 1.0), ncol=2, frameon=False, fontsize=9)
    for s_ in ("top", "right"):
        ax.spines[s_].set_visible(False)
    fig.tight_layout()
    os.makedirs(os.path.join(out_dir, "plots"), exist_ok=True)
    fig.savefig(os.path.join(out_dir, "plots", f"step2b_exact_vs_semantic_{dataset}.png"), dpi=300)
    return [fig]


def write_summary(envs, design, results, qwen, decision=None, ranking=None, pilot=None, out_dir=OUT):
    """excel/step2b_summary.xlsx. results: {dataset: (detail, summary, keep)}."""
    from openpyxl import Workbook
    from evaluation.excel import write_sheet
    if not any(len(r[0]) for r in results.values()):
        return "(nothing judged yet)"
    wb = Workbook()
    wb.remove(wb.active)
    fmt = lambda df: {c: "0.000" for c in df.columns if df[c].dtype.kind == "f"}      # noqa: E731
    first = pd.DataFrame({"read this first": [" ".join(design["method"].split()), " ".join(design["role"].split())]
                          + [" ".join(str(x).split()) for x in design["known_limits"]]})
    write_sheet(wb, "read first", first, widths={"read this first": 150}, rtl=False,
                note="Written before the run: configs/steps/step2b_semantic.yaml")
    for ds, (detail, summary, _) in results.items():
        if summary.empty:
            continue
        write_sheet(wb, f"methods {ds}", summary, widths={"method": 30, "variant": 18, "writers": 24}, formats=fmt(summary), rtl=False,
                    note="semantic recall = share of the expert's evidence whose information was found (RAGAS context recall). Exact = Step 2's count.")
        write_sheet(wb, f"per writer {ds}", detail, widths={"method": 30, "variant": 18}, formats=fmt(detail), rtl=False)
        wf = where_found(envs[ds], qwen, out_dir)
        if len(wf):
            write_sheet(wb, f"where found {ds}", wf, widths={"expert section": 40, "found in section": 40}, formats={"share": "0.0%"}, rtl=False,
                        note="Information the exact count called 'missed' but the judge found in another sentence: which section each came from.")
        ex = examples(envs[ds], qwen, out_dir=out_dir)
        if len(ex):
            write_sheet(wb, f"examples {ds}", ex, rtl=False,
                        widths={"question": 45, "expert sentence": 60, "returned sentence (judge)": 60, "judge reason": 40})
    if pilot is not None and len(pilot):
        write_sheet(wb, "pilot", pilot, rtl=False, note="Pilot: real cost, parse errors, and the judge on sentences returned word for word (should be close to 1).")
    agr = agreement(out_dir)
    if agr:
        write_sheet(wb, "manual agreement", pd.DataFrame([agr]), rtl=False, note="Person vs judge on the manual sample.")
    if ranking is not None:
        write_sheet(wb, "ranking", ranking, widths={"variant": 18, "note": 40}, formats=fmt(ranking), rtl=False,
                    note=" ".join(design["selection_rule"].split()))
    if decision is not None:
        write_sheet(wb, "decision", pd.DataFrame([(k, json.dumps(v) if isinstance(v, (dict, list)) else v) for k, v in decision.items()],
                                                 columns=["what", "decision"]), widths={"what": 34, "decision": 90}, rtl=False)
    os.makedirs(os.path.join(out_dir, "excel"), exist_ok=True)
    path = os.path.join(out_dir, "excel", "step2b_summary.xlsx")
    wb.save(path)
    return path
