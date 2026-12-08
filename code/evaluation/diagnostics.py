"""
Diagnostic analysis of the step 6 results (free: reads saved files only, calls no model).

A diagnostic analysis AFTER the final test, not a pre-registered hypothesis test: report it as such.

  where_lost()        1. where the two-agent system loses accuracy: agreed / revised / arbiter, the arbiter's
                         choice when exactly one agent was right, the perfect-arbiter ceiling
  revision_effect()   3. the revision round: right->wrong, wrong->right, and "took the other agent's answer"
  search_or_reading() 5. errors split by what the model saw: the expert's evidence shown in full / in part /
                         not at all / question without expert evidence; and experiment 1 against experiment 3
  show()              prints real cases for the report (fixed seed: the same cases every time)

Correct = exact match with the expert's answer (the "correct?" column of the answer workbooks), on BOTH datasets.

The two fixed rules (evaluation/rules.py) are part of the system and the official answer is the answer AFTER them.
But they run after the system has finished: when a rule replaces an answer, the rule decided that question, not
the agents or the arbiter. So analyses 1 and 3, which look INSIDE the system, leave those questions out and say how
many. Analysis 5 is about the final answer and uses every question, after the rules.

Adding a run later (e.g. Claude as arbiter) = one more entry in the `runs` argument, nothing else.
"""
import os
import random
import sys
from collections import Counter, defaultdict

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from core.io import EXP_FOLDERS, read_jsonl                         # noqa: E402
from evaluation import rules                                       # noqa: E402

SEED, N_BOOT = 42, 2000


# ---------------------------------------------------------------- basics
def key(r):
    return f"{r['doc_id']}|{r['item_id']}"


def same(a, b):
    if a is None or b is None:
        return False
    if isinstance(a, list) or isinstance(b, list):
        a = a if isinstance(a, list) else [a]
        b = b if isinstance(b, list) else [b]
        return sorted(a) == sorted(b)
    return a == b


def run_path(out_dir, exp, dataset, variant):
    return os.path.join(out_dir, "raw", EXP_FOLDERS[exp], dataset, variant, "predictions.jsonl")


def load(env, out_dir, exp, variant):
    """Saved records of one run, only questions of the test split, with the fixed rules applied.
    Adds: gold, correct (after the rules), correct_raw (before), ruled (a rule replaced the answer)."""
    recs = [r for r in read_jsonl(run_path(out_dir, exp, env.dataset, variant)) if key(r) in env.by_key]
    if not recs:
        raise FileNotFoundError(run_path(out_dir, exp, env.dataset, variant))
    ruled = rules.apply_rules(env.dataset, env.loader, env.by_key, recs, exp="model_decides")
    out = []
    for r in ruled:
        t = env.by_key[key(r)]
        g = env.loader.gold_answer(t)
        r = dict(r, gold=g, correct=same(r["final_answer"], g), correct_raw=same(r["answer_before_rules"], g),
                 ruled=bool(r["rule"]))
        out.append(r)
    if len(out) != len(env.tasks):
        print(f"   ! {env.dataset} {exp}/{variant}: {len(out)} of {len(env.tasks)} questions")
    return out


def cluster_ci(env, recs, hit, base=lambda r: True):
    """share = #hit / #base, with a 95% interval resampling the independent units
    (the clinical trial in medical, the contract in legal: loader.cluster_of)."""
    num, den = defaultdict(int), defaultdict(int)
    for r in recs:
        if base(r):
            c = env.loader.cluster_of(r["doc_id"])
            den[c] += 1
            num[c] += bool(hit(r))
    cl = sorted(den)
    n, d = np.array([num[c] for c in cl]), np.array([den[c] for c in cl])
    if d.sum() == 0:
        return {"n": 0, "share": None, "low": None, "high": None}
    rng = np.random.default_rng(SEED)
    idx = rng.integers(0, len(cl), size=(N_BOOT, len(cl)))
    boot = n[idx].sum(1) / np.maximum(1, d[idx].sum(1))
    return {"n": int(d.sum()), "share": round(n.sum() / d.sum(), 4),
            "low": round(float(np.percentile(boot, 2.5)), 4), "high": round(float(np.percentile(boot, 97.5)), 4)}


def _row(name, env, recs, hit, base=lambda r: True, **extra):
    c = cluster_ci(env, recs, hit, base)
    return {"dataset": env.dataset, **extra, "what": name, "count": sum(1 for r in recs if base(r) and hit(r)),
            "out_of": c["n"], "share": c["share"], "ci_low": c["low"], "ci_high": c["high"]}


# ---------------------------------------------------------------- 1. where the two-agent system loses accuracy
def _agents(r):
    a, b = r["models"]["agent_a"], r["models"]["agent_b"]
    return a, b


def _cat1(r):
    tr = r["trace"]
    a, b = _agents(r)
    g = r["gold"]
    if r["path"] == "agreed":
        return "agreed, right" if r["correct_raw"] else "agreed, wrong"
    if r["path"] == "revised":
        return "agreed after revision, right" if r["correct_raw"] else "agreed after revision, wrong"
    ra, rb = same(tr["revised"][a]["answer"], g), same(tr["revised"][b]["answer"], g)
    if ra or rb:
        return "arbiter, one agent right: arbiter chose RIGHT" if r["correct_raw"] else \
               "arbiter, one agent right: arbiter chose WRONG"
    return "arbiter, both agents wrong"


ORDER1 = ["agreed, right", "agreed, wrong", "agreed after revision, right", "agreed after revision, wrong",
          "arbiter, one agent right: arbiter chose RIGHT", "arbiter, one agent right: arbiter chose WRONG",
          "arbiter, both agents wrong"]


def where_lost(env, runs):
    """runs = {label: (out_dir, exp, variant)} of two-agent runs, e.g.
    {"exp4": (ORIG_OUT, "exp4", "multi"), "exp5": (ORIG_OUT, "exp5", "multi")}.
    Returns (paths table, arbiter table). Questions a fixed rule decided are left out (counted)."""
    paths, arb = [], []
    for lab, (out_dir, exp, variant) in runs.items():
        recs = load(env, out_dir, exp, variant)
        kept = [r for r in recs if not r["ruled"]]
        for r in kept:
            r["cat1"] = _cat1(r)
        n = len(kept)
        for c in ORDER1:
            m = sum(r["cat1"] == c for r in kept)
            paths.append({"dataset": env.dataset, "run": lab, "path": c, "questions": m,
                          "share_of_questions": round(m / n, 4) if n else None})
        paths.append({"dataset": env.dataset, "run": lab, "path": "(left out: a fixed rule decided)",
                      "questions": len(recs) - n, "share_of_questions": None})
        a, b = _agents(kept[0])
        one = lambda r: r["cat1"].startswith("arbiter, one agent right")          # noqa: E731
        arb.append(_row("arbiter chose the right answer | exactly one agent right", env, kept,
                        lambda r: r["cat1"].endswith("RIGHT"), one, run=lab, arbiter=kept[0]["models"]["arbiter"]))
        for who in (a, b):
            arb.append(_row(f"baseline: always take {who} | exactly one agent right", env, kept,
                            lambda r, w=who: same(r["trace"]["revised"][w]["answer"], r["gold"]), one,
                            run=lab, arbiter="(rule)"))
        arb.append({"dataset": env.dataset, "run": lab, "arbiter": "(rule)", "what": "baseline: pick at random",
                    "share": 0.5})
        acc = sum(r["correct_raw"] for r in kept) / max(1, n)
        ceiling = sum(r["correct_raw"] or one(r) for r in kept) / max(1, n)
        arb.append({"dataset": env.dataset, "run": lab, "arbiter": kept[0]["models"]["arbiter"],
                    "what": "accuracy now  ->  with a perfect arbiter (same questions)",
                    "share": f"{acc:.4f} -> {ceiling:.4f}  (+{ceiling - acc:.4f})", "out_of": n})
    return pd.DataFrame(paths), pd.DataFrame(arb)


# ---------------------------------------------------------------- 3. the revision round
def revision_effect(env, runs):
    """For every question that went to the revision round (path revised or arbiter), each agent before -> after.
    'took the other's answer' = the agent changed its answer to exactly the other agent's first answer."""
    rows, per_q = [], []
    for lab, (out_dir, exp, variant) in runs.items():
        recs = [r for r in load(env, out_dir, exp, variant) if not r["ruled"] and r["path"] in ("revised", "arbiter")]
        for r in recs:
            tr, g = r["trace"], r["gold"]
            a, b = _agents(r)
            for me, other in ((a, b), (b, a)):
                before, after = tr["initial"][me]["answer"], tr["revised"][me]["answer"]
                changed = not same(before, after)
                per_q.append({"dataset": env.dataset, "run": lab, "agent": me, "doc_id": r["doc_id"],
                              "item_id": r["item_id"], "right_before": same(before, g), "right_after": same(after, g),
                              "changed": changed,
                              "took_other": changed and same(after, tr["initial"][other]["answer"])})
    df = pd.DataFrame(per_q)
    for (lab, agent), d in df.groupby(["run", "agent"], sort=False):
        n = len(d)
        def cnt(m): return int(m.sum())                                    # noqa: E306,E704
        rr, wr = cnt(d.right_before & d.right_after), cnt(~d.right_before & d.right_after)
        rw, ww = cnt(d.right_before & ~d.right_after), cnt(~d.right_before & ~d.right_after)
        rows.append({"dataset": env.dataset, "run": lab, "agent": agent, "questions": n,
                     "right -> right": rr, "wrong -> RIGHT (fixed)": wr, "right -> WRONG (broken)": rw,
                     "wrong -> wrong": ww, "net (fixed - broken)": wr - rw,
                     "changed its answer": cnt(d.changed), "took the other's answer": cnt(d.took_other),
                     "broken AND took the other's answer": cnt(d.right_before & ~d.right_after & d.took_other)})
    return pd.DataFrame(rows), df


# ---------------------------------------------------------------- 5. search or reading
def _shown(r):
    tr = r["trace"]
    if isinstance(tr.get("final_uids"), list):    # one agent that searched again (experiment 3b): all it judged with
        return set(tr["final_uids"])
    if "shared_uids" in tr:                       # two agents, revision round: what both saw
        return set(tr["shared_uids"])
    if "union_uids" in tr:                        # two agents who agreed at once: each saw its own search
        return set(tr["union_uids"])
    if "retrieved_uids" in tr:                    # one agent (experiment 3)
        ids = tr["retrieved_uids"]
        return set(ids if isinstance(ids, list) else [])
    return set(tr.get("shown_uids", []))          # experiment 1


SEEN = ["no expert evidence for this question", "expert evidence shown in FULL",
        "expert evidence shown in PART", "expert evidence NOT shown"]


def _seen(env, r):
    from evaluation.step6 import clean_gold
    gold = set(clean_gold(env.by_key[key(r)]))
    if not gold:
        return SEEN[0]
    s = _shown(r)
    return SEEN[1] if gold <= s else (SEEN[2] if gold & s else SEEN[3])


def search_or_reading(env, runs, exp1_runs=None):
    """runs = {label: (out_dir, exp, variant)} of runs that search (exp3/<model>, exp5/multi, ...).
    exp1_runs = {label: (out_dir, "exp1", model)} with the SAME labels, for the comparison with expert evidence.
    Every question, after the fixed rules."""
    seen_rows, cmp_rows = [], []
    for lab, (out_dir, exp, variant) in runs.items():
        recs = load(env, out_dir, exp, variant)
        for r in recs:
            r["seen"] = _seen(env, r)
        n_err = sum(not r["correct"] for r in recs)
        for s in SEEN:
            grp = [r for r in recs if r["seen"] == s]
            e = sum(not r["correct"] for r in grp)
            c = cluster_ci(env, grp, lambda r: not r["correct"])
            seen_rows.append({"dataset": env.dataset, "run": lab, "what the model saw": s, "questions": len(grp),
                              "wrong": e, "error_rate": c["share"], "ci_low": c["low"], "ci_high": c["high"],
                              "share_of_all_errors": round(e / n_err, 4) if n_err else None})
        if exp1_runs and lab in exp1_runs:
            o, e1, v1 = exp1_runs[lab]
            g1 = {key(r): r for r in load(env, o, e1, v1)}
            both = [(g1[key(r)], r) for r in recs if key(r) in g1 and r["seen"] != SEEN[0]]
            cells = Counter(("right" if x["correct"] else "wrong", "right" if y["correct"] else "wrong") for x, y in both)
            for (with_gold, with_search), m in sorted(cells.items()):
                meaning = {("right", "wrong"): "lost by the SEARCH (right with the expert's evidence)",
                           ("wrong", "wrong"): "wrong even with the expert's evidence (reading / question)",
                           ("wrong", "right"): "right with the search only",
                           ("right", "right"): "right both ways"}[(with_gold, with_search)]
                cmp_rows.append({"dataset": env.dataset, "run": lab, "with expert evidence (exp1)": with_gold,
                                 "with the search": with_search, "questions": m,
                                 "share": round(m / len(both), 4), "meaning": meaning})
    return pd.DataFrame(seen_rows), pd.DataFrame(cmp_rows)


# ---------------------------------------------------------------- examples for the report
def _label(item, ans):
    if ans is None:
        return "unparsable"
    xs = ans if isinstance(ans, list) else [ans]
    return " | ".join(f"{x}. {item.options[x - 1]}" if isinstance(x, int) and 1 <= x <= len(item.options) else str(x)
                      for x in xs)


def _sentences(task, uids, limit=6, width=220):
    m = task.doc.unit_map()
    out = []
    for u in sorted(uids)[:limit]:
        if u in m:
            t = m[u].text.replace("\n", " ")
            out.append(f"      [S{u}] {t[:width]}{'...' if len(t) > width else ''}")
    if len(uids) > limit:
        out.append(f"      ... (+{len(uids) - limit} more)")
    return "\n".join(out) or "      (none)"


def show(env, recs, where, n=3, seed=SEED):
    """Print n real cases of `recs` that satisfy `where(r)` (same cases every time for the same seed)."""
    from evaluation.step6 import clean_gold
    pool = [r for r in recs if where(r)]
    pick = random.Random(seed).sample(pool, min(n, len(pool)))
    print(f"{len(pool)} cases, showing {len(pick)}\n")
    for r in pick:
        t = env.by_key[key(r)]
        tr = r["trace"]
        print("=" * 100)
        print(f"{env.dataset} | document {r['doc_id']} | question {r['item_id']} | path {r['path']}")
        print(f"QUESTION: {t.item.question[:400]}")
        print(f"EXPERT ANSWER: {_label(t.item, r['gold'])}")
        if "initial" in tr:
            for ag in tr["initial"]:
                print(f"  {ag:8s} first : {_label(t.item, tr['initial'][ag]['answer'])}")
                if "revised" in tr:
                    rv = tr["revised"][ag]
                    print(f"  {ag:8s} after : {_label(t.item, rv['answer'])}   -- {str(rv.get('rationale', ''))[:250]}")
            if tr.get("arbiter"):
                ar = tr["arbiter"]
                print(f"  ARBITER ({r['models'].get('arbiter')}): {_label(t.item, ar['answer'])}   -- "
                      f"{str(ar.get('rationale', ''))[:300]}")
        else:
            j = tr.get("judgment", {})
            print(f"  MODEL ({r['models'].get('single')}): {_label(t.item, r['answer_before_rules'])}   -- "
                  f"{str(j.get('rationale', ''))[:300]}")
        print(f"SYSTEM ANSWER (after the rules): {_label(t.item, r['final_answer'])}"
              + (f"   [rule {r['rule']}]" if r.get("rule") else "") + f"   -> {'RIGHT' if r['correct'] else 'WRONG'}")
        gold = clean_gold(t)
        print(f"  expert's evidence ({len(gold)} sentences):\n{_sentences(t, gold)}")
        cited = r.get("cited_units") or []
        print(f"  sentences the system cited ({len(cited)}):\n{_sentences(t, cited)}")
        print()


def save(tables, path):
    """Write {sheet name: DataFrame} to one Excel file."""
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with pd.ExcelWriter(path) as w:
        for name, df in tables.items():
            df.to_excel(w, sheet_name=name[:31], index=False)
    print("saved:", path)


# ================================================================ the other analyses (2, 4, 6, 7, 8) and the manual sample
def _absent(item, ans):
    """The answer says 'not reported / not mentioned' (the question's empty option)."""
    e = item.empty_option
    if not e or ans is None:
        return False
    return ans == e or (isinstance(ans, list) and e in ans)


# ---------------------------------------------------------------- 2. do two models make the same mistakes?
def error_overlap(env, singles):
    """singles = {name: (out_dir, exp, variant)} of single-model runs on the SAME questions (e.g. exp3 of each model).
    For every pair: how often both are wrong, against what independent mistakes would give (= wrong A x wrong B).
    ratio > 1: the two models fail on the same questions, so a second model can fix less.
    Questions a fixed rule decided for either model are left out."""
    data = {n: {key(r): r for r in load(env, *src)} for n, src in singles.items()}
    names, rows = list(data), []
    for i, a in enumerate(names):
        for b in names[i + 1:]:
            keys = [k for k in data[a] if k in data[b] and not data[a][k]["ruled"] and not data[b][k]["ruled"]]
            n = len(keys)
            wa = sum(not data[a][k]["correct_raw"] for k in keys)
            wb = sum(not data[b][k]["correct_raw"] for k in keys)
            both = [k for k in keys if not data[a][k]["correct_raw"] and not data[b][k]["correct_raw"]]
            same_wrong = sum(same(data[a][k]["answer_before_rules"], data[b][k]["answer_before_rules"]) for k in both)
            pa, pb, pab = wa / n, wb / n, len(both) / n
            ratio = pab / (pa * pb) if pa * pb else None
            # interval of the ratio, resampling the independent units
            by_c = defaultdict(list)
            for k in keys:
                by_c[env.loader.cluster_of(k.split("|")[0])].append(k)
            cl = list(by_c)
            rng = np.random.default_rng(SEED)
            boots = []
            for _ in range(N_BOOT):
                ks = [k for c in rng.choice(cl, len(cl)) for k in by_c[c]]
                m = len(ks)
                xa = sum(not data[a][k]["correct_raw"] for k in ks) / m
                xb = sum(not data[b][k]["correct_raw"] for k in ks) / m
                xab = sum(not data[a][k]["correct_raw"] and not data[b][k]["correct_raw"] for k in ks) / m
                if xa * xb:
                    boots.append(xab / (xa * xb))
            rows.append({"dataset": env.dataset, "pair": f"{a} + {b}", "questions": n,
                         "wrong: first": round(pa, 4), "wrong: second": round(pb, 4),
                         "both wrong (observed)": round(pab, 4), "both wrong if independent": round(pa * pb, 4),
                         "ratio observed / independent": round(ratio, 2) if ratio else None,
                         "ratio ci_low": round(float(np.percentile(boots, 2.5)), 2) if boots else None,
                         "ratio ci_high": round(float(np.percentile(boots, 97.5)), 2) if boots else None,
                         "both wrong with the SAME answer": same_wrong,
                         "share of both-wrong with the same answer": round(same_wrong / len(both), 4) if both else None})
    return pd.DataFrame(rows)


# ---------------------------------------------------------------- 4. is agreement a sign of a right answer?
def agreement_signal(env, runs):
    """Two-agent runs. The first answers of the two agents:
      agreed and stopped           -> the system answered at once
      agreed but sent to revision  -> same answer, but one agent said the evidence was not enough / cited nothing /
                                      said 'not reported' (the 'needs more evidence' check)
      disagreed
    For each group: accuracy of the first (common) answer and of the final answer. Shows (a) how reliable agreement
    is, (b) whether the 'needs more evidence' check sends the right questions to the revision round.
    Questions a fixed rule decided are left out."""
    rows = []
    for lab, src in runs.items():
        recs = [r for r in load(env, *src) if not r["ruled"]]
        n = len(recs)
        for r in recs:
            tr = r["trace"]
            a, b = _agents(r)
            ia, ib = tr["initial"][a]["answer"], tr["initial"][b]["answer"]
            r["grp4"] = ("disagreed" if not same(ia, ib) else
                         "agreed and stopped" if r["path"] == "agreed" else "agreed but sent to revision")
            r["first_right"] = same(ia, r["gold"]) if same(ia, ib) else None
        for g in ("agreed and stopped", "agreed but sent to revision", "disagreed"):
            grp = [r for r in recs if r["grp4"] == g]
            c = cluster_ci(env, grp, lambda r: r["correct_raw"])
            row = {"dataset": env.dataset, "run": lab, "group": g, "questions": len(grp),
                   "share_of_questions": round(len(grp) / n, 4) if n else None,
                   "final answer right": c["share"], "ci_low": c["low"], "ci_high": c["high"]}
            if g != "disagreed":
                row["common first answer right"] = round(sum(r["first_right"] for r in grp) / len(grp), 4) if grp else None
            if g == "agreed but sent to revision":
                row["revision fixed (first wrong -> final right)"] = sum((not r["first_right"]) and r["correct_raw"] for r in grp)
                row["revision broke (first right -> final wrong)"] = sum(r["first_right"] and not r["correct_raw"] for r in grp)
            rows.append(row)
    return pd.DataFrame(rows)


# ---------------------------------------------------------------- 6. the wrong 'not reported'
def false_absence(env, runs, pairs=None):
    """runs = {name: src}. Among the wrong answers (after the rules):
      false absence  = the system said 'not reported / not mentioned', the expert says it is there
      false presence = the system gave an answer, the expert says 'not reported'
    split by what the system saw (analysis 5) and by whether rule A (no evidence cited) made the answer.
    pairs = {label: (name_without_research, name_with_research)}: how many false absences of the first run the
    second run (searching again) fixed. That is exactly what searching again was added for."""
    rows, got = [], {}
    for name, src in runs.items():
        recs = load(env, *src)
        got[name] = {key(r): r for r in recs}
        for r in recs:
            it = env.by_key[key(r)].item
            r["seen"] = _seen(env, r)
            r["kind6"] = (None if r["correct"] else
                          "false absence" if _absent(it, r["final_answer"]) and not _absent(it, r["gold"]) else
                          "false presence" if _absent(it, r["gold"]) and not _absent(it, r["final_answer"]) else
                          "other wrong answer")
        wrong = [r for r in recs if not r["correct"]]
        for k in ("false absence", "false presence", "other wrong answer"):
            grp = [r for r in wrong if r["kind6"] == k]
            row = {"dataset": env.dataset, "run": name, "kind of error": k, "count": len(grp),
                   "share_of_errors": round(len(grp) / len(wrong), 4) if wrong else None,
                   "made by rule A (no evidence cited)": sum(r["rule"].startswith("A") for r in grp)}
            for s in SEEN[1:]:
                row[s] = sum(r["seen"] == s for r in grp)
            rows.append(row)
    fix_rows = []
    for lab, (a, b) in (pairs or {}).items():
        fa = [k for k, r in got[a].items() if r["kind6"] == "false absence"]
        fixed = sum(got[b][k]["correct"] for k in fa if k in got[b])
        still = sum(got[b][k]["kind6"] == "false absence" for k in fa if k in got[b])
        fix_rows.append({"dataset": env.dataset, "comparison": lab, f"false absences in {a}": len(fa),
                         f"fixed in {b}": fixed, f"still 'not reported' in {b}": still,
                         "share fixed": round(fixed / len(fa), 4) if fa else None})
    return pd.DataFrame(rows), pd.DataFrame(fix_rows)


# ---------------------------------------------------------------- 7. errors by question
def by_question(env, src, top=10):
    """One run. Error rate per checklist item, by question type, and (legal) the confusion matrix.
    Every question, after the rules."""
    recs = load(env, *src)
    per = defaultdict(list)
    for r in recs:
        per[r["item_id"]].append(r)
    items = []
    for iid, rs in per.items():
        it = env.by_key[key(rs[0])].item
        items.append({"dataset": env.dataset, "item": iid, "question": it.question[:160], "type": it.qtype,
                      "conditional": bool(rules.CONDITION.search(str(it.question))) or rules.number_of(it.question) == "14d",
                      "documents": len(rs), "wrong": sum(not r["correct"] for r in rs),
                      "error_rate": round(sum(not r["correct"] for r in rs) / len(rs), 4)})
    items = pd.DataFrame(items).sort_values(["error_rate", "documents"], ascending=[False, False])
    kinds = []
    for col in ("type", "conditional"):
        for v, d in items.groupby(col):
            kinds.append({"dataset": env.dataset, "split by": col, "value": v, "items": len(d),
                          "questions": int(d.documents.sum()), "error_rate": round(d.wrong.sum() / d.documents.sum(), 4)})
    conf = None
    if env.dataset == "legal":
        opts = env.by_key[key(recs[0])].item.options
        lab = lambda a: opts[a - 1] if isinstance(a, int) and 1 <= a <= len(opts) else "unparsable"   # noqa: E731
        conf = pd.crosstab(pd.Series([lab(r["gold"]) for r in recs], name="expert"),
                           pd.Series([lab(r["final_answer"]) for r in recs], name="system"))
    return items.head(top), pd.DataFrame(kinds), conf


# ---------------------------------------------------------------- 8. what each system costs for what it gets
def cost_vs_accuracy(env, runs, reference=None):
    """runs = {name: src}. Exact-match accuracy (after the rules) and the cost per question of the WHOLE system
    (this run + the answers it re-used, e.g. the first answers in experiments 4 and 5).
    reference = a run name: the extra cost per extra right answer of every other run against it.
    The official metrics (F1 / Accuracy, with their intervals) stay those of final_summary.xlsx."""
    rows = []
    for name, src in runs.items():
        recs = load(env, *src)
        n = len(recs)
        cost = sum(r.get("cost_usd", 0) + r.get("reused_cost_usd", 0) for r in recs)
        c = cluster_ci(env, recs, lambda r: r["correct"])
        rows.append({"dataset": env.dataset, "run": name, "questions": n, "exact-match accuracy": c["share"],
                     "ci_low": c["low"], "ci_high": c["high"], "right answers": sum(r["correct"] for r in recs),
                     "total cost $": round(cost, 3), "cents per question": round(100 * cost / n, 4) if n else None})
    df = pd.DataFrame(rows)
    if reference is not None and reference in set(df.run):
        ref = df[df.run == reference].iloc[0]
        extra_right = df["right answers"] - ref["right answers"]
        extra_cost = df["total cost $"] - ref["total cost $"]
        df[f"extra right answers vs {reference}"] = extra_right
        df[f"extra $ vs {reference}"] = extra_cost.round(3)
        df["extra cents per extra right answer"] = [round(100 * c / e, 2) if e > 0 else None
                                                    for c, e in zip(extra_cost, extra_right)]
    return df


# ---------------------------------------------------------------- 9. the manual sample
CATEGORIES = ["1 Search missed the evidence", "2 Evidence shown but misread", "3 Ambiguous question",
              "4 Expert answer debatable", "5 Format or other"]


def _seen_manual(env, r):
    """What the system saw, for the manual sample. Two agents who agreed at once each read ONLY their own search,
    so the union of the two searches overstates what one reader saw: use the agent that saw the most of the
    expert's evidence. Every other path: same as analysis 5 (_seen)."""
    tr = r["trace"]
    if r.get("path") != "agreed" or not isinstance(tr.get("retrieved_uids"), dict):
        return _seen(env, r)
    from evaluation.step6 import clean_gold
    gold = set(clean_gold(env.by_key[key(r)]))
    if not gold:
        return SEEN[0]
    best = max((set(v) for v in tr["retrieved_uids"].values()), key=lambda s: len(gold & s))
    return SEEN[1] if gold <= best else (SEEN[2] if gold & best else SEEN[3])


def _stage_a_reasons(env, out_dir):
    """{(question key, model): rationale of that model's first answer (Stage A)}, read once per dataset.
    Two agents who agreed at once keep no rationale in their own trace: it lives in the Stage A files."""
    cache = getattr(env, "_stage_a_why", None)
    if cache is None:
        cache = {}
        base = os.path.join(out_dir, "raw", "stage_a", env.dataset, env.split)
        if os.path.isdir(base):
            for f in sorted(os.listdir(base)):
                if f.endswith(".jsonl"):
                    for r in read_jsonl(os.path.join(base, f)):
                        cache[(key(r), f[:-6])] = (r["trace"].get("judgment") or {}).get("rationale", "")
        env._stage_a_why = cache
    return cache


def _reason(env, r, out_dir):
    """The system's reason, with the agents named A and B only (no model name)."""
    tr = r["trace"]
    if (tr.get("arbiter") or {}).get("rationale"):
        return tr["arbiter"]["rationale"]
    if (tr.get("judgment") or {}).get("rationale"):
        return tr["judgment"]["rationale"]
    if tr.get("revised"):
        return " / ".join(f"Agent {'AB'[j]}: {v.get('rationale', '')}" for j, v in enumerate(tr["revised"].values()))
    names = list(tr.get("initial") or {})                         # agreed at once: the Stage A rationales
    if names:
        why = _stage_a_reasons(env, out_dir)
        return " / ".join(f"Agent {'AB'[j]}: {why.get((key(r), n), '')}" for j, n in enumerate(names))
    return ""


def second_rater_frames(frames, n_per_dataset=6, seed=SEED):
    """The re-check file: n random cases of each dataset, in a NEW random order (not the order of the first file),
    so the rater cannot lean on memory of the sequence. Cases keep their IDs: kappa() matches them by 'case'."""
    rng = random.Random(seed + 1)
    picked = [f.iloc[sorted(rng.sample(range(len(f)), min(n_per_dataset, len(f))))] for f in frames]
    df = pd.concat(picked, ignore_index=True)
    return [df.sample(frac=1, random_state=seed + 1).reset_index(drop=True)]


def manual_sample(env, src, n=30, seed=SEED):
    """n wrong answers of one run, spread over what the system saw (analysis 5) in proportion, fixed seed.
    Questions a fixed rule decided are left out: their cause is already known. No model or experiment name is shown."""
    from evaluation.step6 import clean_gold
    recs = [r for r in load(env, *src) if not r["correct"] and not r["ruled"]]
    for r in recs:
        r["seen"] = _seen_manual(env, r)
    rng = random.Random(seed)
    by = defaultdict(list)
    for r in recs:
        by[r["seen"]].append(r)
    total = len(recs)
    quota = {s: round(n * len(v) / total) for s, v in by.items()}
    while sum(quota.values()) > n:
        quota[max(quota, key=quota.get)] -= 1
    while sum(quota.values()) < n:
        quota[max(by, key=lambda s: len(by[s]) - quota[s])] += 1
    pick = []
    for s, v in by.items():
        pick += rng.sample(v, min(quota[s], len(v)))
    rng.shuffle(pick)
    rows = []
    for i, r in enumerate(pick, 1):
        t = env.by_key[key(r)]
        m = t.doc.unit_map()
        txt = lambda ids: "\n".join(f"[S{u}] {m[u].text}" for u in sorted(ids) if u in m) or "(none)"   # noqa: E731
        why = _reason(env, r, src[0])
        rows.append({"case": f"{env.dataset[:3].upper()}-{i:02d}", "document": r["doc_id"], "item": r["item_id"],
                     "question": t.item.question, "instruction": t.item.instruction or "",
                     "options": "\n".join(f"{j}. {o}" for j, o in enumerate(t.item.options, 1)),
                     "expert answer": _label(t.item, r["gold"]), "system answer": _label(t.item, r["final_answer"]),
                     "expert evidence shown to the system": r["seen"],
                     "expert evidence": txt(clean_gold(t)), "sentences the system cited": txt(r.get("cited_units") or []),
                     "system's reason": why, "category": "", "notes": ""})
    return pd.DataFrame(rows)


def write_manual_sheet(frames, path, codebook_rows, overwrite=False):
    """frames = [DataFrame, ...] of manual_sample. One sheet of cases (a drop-down list in 'category') + the guide.
    Never overwrites a file that exists (it may already hold someone's labels) unless overwrite=True."""
    if os.path.exists(path) and not overwrite:
        print(f"NOT written: {path} exists and may hold labels. Pass overwrite=True only if it is empty.")
        return None
    from openpyxl.styles import Alignment
    from openpyxl.worksheet.datavalidation import DataValidation
    df = pd.concat(frames, ignore_index=True)
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with pd.ExcelWriter(path, engine="openpyxl") as w:
        df.to_excel(w, sheet_name="cases", index=False)
        pd.DataFrame(codebook_rows).to_excel(w, sheet_name="guide", index=False)
        ws = w.sheets["cases"]
        col = df.columns.get_loc("category") + 1
        letter = ws.cell(1, col).column_letter
        dv = DataValidation(type="list", formula1='"' + ",".join(CATEGORIES) + '"', allow_blank=True)
        ws.add_data_validation(dv)
        dv.add(f"{letter}2:{letter}{len(df) + 1}")
        widths = {"question": 50, "options": 30, "expert evidence": 70, "sentences the system cited": 70,
                  "system's reason": 50, "category": 28, "notes": 40}
        for j, c in enumerate(df.columns, 1):
            ws.column_dimensions[ws.cell(1, j).column_letter].width = widths.get(c, 16)
            for i in range(2, len(df) + 2):
                ws.cell(i, j).alignment = Alignment(wrap_text=True, vertical="top")
        ws.freeze_panes = "B2"
        wg = w.sheets["guide"]
        for j, wd in enumerate((28, 60, 60, 50), 1):
            wg.column_dimensions[wg.cell(1, j).column_letter].width = wd
            for i in range(2, len(codebook_rows) + 2):
                wg.cell(i, j).alignment = Alignment(wrap_text=True, vertical="top")
    print("saved:", path, "|", len(df), "cases")
    return df


def kappa(path_a, path_b):
    """Cohen's kappa between two people who labelled the same cases (column 'category', matched by 'case')."""
    a = pd.read_excel(path_a, sheet_name="cases")[["case", "category"]]
    b = pd.read_excel(path_b, sheet_name="cases")[["case", "category"]]
    m = a.merge(b, on="case", suffixes=("_a", "_b")).dropna()
    m = m[(m.category_a.astype(str).str.strip() != "") & (m.category_b.astype(str).str.strip() != "")]
    n = len(m)
    po = (m.category_a == m.category_b).mean()
    pa, pb = m.category_a.value_counts(normalize=True), m.category_b.value_counts(normalize=True)
    pe = sum(pa.get(c, 0) * pb.get(c, 0) for c in set(pa.index) | set(pb.index))
    k = (po - pe) / (1 - pe) if pe < 1 else 1.0
    print(f"cases labelled by both: {n} | agreement {po:.3f} | Cohen's kappa {k:.3f}")
    return m[m.category_a != m.category_b], k


# ---------------------------------------------------------------- stability of a model without temperature 0
def stability(env, out_dir, model):
    """The same questions asked twice (exp1/<model> and exp1/<model>_rerun): how often the answer changed, and
    accuracy on the first and on the second asking, on the same questions."""
    first = {key(r): r for r in load(env, out_dir, "exp1", model)}
    again = [r for r in read_jsonl(run_path(out_dir, "exp1", env.dataset, f"{model}_rerun")) if key(r) in first]
    if not again:
        raise FileNotFoundError(run_path(out_dir, "exp1", env.dataset, f"{model}_rerun"))
    again = {key(r): r for r in load(env, out_dir, "exp1", f"{model}_rerun")}
    ks = sorted(again)
    pairs = [dict(again[k], first_answer=first[k]["answer_before_rules"], first_correct=first[k]["correct"]) for k in ks]
    ch = cluster_ci(env, pairs, lambda r: not same(r["answer_before_rules"], r["first_answer"]))
    a1 = sum(r["first_correct"] for r in pairs) / len(pairs)
    a2 = sum(r["correct"] for r in pairs) / len(pairs)
    return pd.DataFrame([{"dataset": env.dataset, "model": model, "questions asked twice": len(pairs),
                          "answer changed": sum(not same(r["answer_before_rules"], r["first_answer"]) for r in pairs),
                          "share changed": ch["share"], "ci_low": ch["low"], "ci_high": ch["high"],
                          "accuracy first time": round(a1, 4), "accuracy second time": round(a2, 4),
                          "difference": round(a2 - a1, 4)}])


# ================================================================ results: one table + two figures (all runs, both studies)
# Fixed colors: the color follows the model, never its rank (validated categorical palette, light mode).
PALETTE = {"qwen": "#257de0", "glimmer": "#f47230", "deepseek": "#00b894", "haiku": "#f2a600", "sonnet": "#ee7fac"}
GROUPS = {"open model, one agent": "#257de0", "Claude, one agent": "#f47230", "two agents + arbiter": "#00b894"}
INK, INK2, GRID = "#191919", "#666666", "#e6e6e6"
MAIN = {"medical": "F1", "legal": "Accuracy"}
SINGLE_MODELS = ("qwen", "glimmer", "deepseek", "haiku", "sonnet")
ARBITERS = {"deepseek": ("multi", "orig"), "haiku": ("multi_arbiter_haiku", "claude"),
            "sonnet": ("multi_arbiter_sonnet", "claude")}


def all_runs(dataset, orig_out, claude_out):
    """Every run that has a saved file: {label: (out_dir, exp, variant, model, kind)}."""
    runs = {}
    for m in SINGLE_MODELS:
        out = claude_out if m in ("haiku", "sonnet") else orig_out
        for exp in ("exp1", "exp3", "exp3b"):
            if os.path.exists(run_path(out, exp, dataset, m)):
                runs[f"{exp}/{m}"] = (out, exp, m, m, "single")
    for arb, (variant, where) in ARBITERS.items():
        out = orig_out if where == "orig" else claude_out
        for exp in ("exp4", "exp5"):
            if os.path.exists(run_path(out, exp, dataset, variant)):
                runs[f"{exp}/arbiter {arb}"] = (out, exp, variant, arb, "multi")
    return runs


def results_table(env, runs):
    """One row per run, after the two fixed rules: the official metrics (same functions as final_summary.xlsx),
    exact-match accuracy, and the cost per question of the whole system. Point estimates: the intervals of the
    comparisons are those of step 6 (paired, clustered)."""
    from evaluation.evaluate import judgment
    rows = []
    for lab, (out, exp, variant, model, kind) in runs.items():
        recs = load(env, out, exp, variant)
        trip = [(env.by_key[key(r)], r["final_answer"], r["gold"]) for r in recs if r["gold"] is not None]
        main = judgment(env.dataset, trip)[0]
        n = len(recs)
        cost = sum(r.get("cost_usd", 0) + r.get("reused_cost_usd", 0) for r in recs)
        row = {"dataset": env.dataset, "run": lab, "experiment": exp, "model": model,
               "kind": "two agents + arbiter" if kind == "multi" else
                       ("Claude, one agent" if model in ("haiku", "sonnet") else "open model, one agent"),
               "questions": n, "complete": n == len(env.tasks)}
        for k in ("F1", "Accuracy", "Macro_F1", "Gwet_AC1"):
            if k in main:
                row[k] = round(float(main[k]), 4)
        row["exact-match accuracy"] = round(sum(r["correct"] for r in recs) / n, 4) if n else None
        row["cents per question"] = round(100 * cost / n, 4) if n else None
        row["total cost $"] = round(cost, 2)
        rows.append(row)
    return pd.DataFrame(rows)


def _style(ax):
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color(GRID)
    ax.tick_params(which="both", colors=INK2, labelsize=9)
    ax.yaxis.grid(True, color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)


def plot_metric_by_experiment(table, dataset, path=None):
    """Two panels: one agent (exp1, exp3, exp3b) by model | two agents (exp4, exp5) by arbiter.
    The dashed line = the best single agent with the search (exp3), the bar the two-agent system has to beat."""
    import matplotlib.pyplot as plt
    t = table[table.dataset == dataset]
    metric = MAIN[dataset]
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(12, 4.6), gridspec_kw={"width_ratios": [3, 2]})
    lo = max(0.0, t[metric].min() - 0.08)
    hi = min(1.0, t[metric].max() + 0.03)
    for ax, kind, exps, who in ((a1, "single", ["exp1", "exp3", "exp3b"], SINGLE_MODELS),
                                (a2, "multi", ["exp4", "exp5"], list(ARBITERS))):
        sub = t[t.run.str.contains("arbiter") == (kind == "multi")]
        who = [m for m in who if m in set(sub.model)]
        w = 0.8 / max(1, len(who))
        for i, m in enumerate(who):
            xs, ys = [], []
            for j, e in enumerate(exps):
                v = sub[(sub.model == m) & (sub.experiment == e)][metric]
                if len(v):
                    xs.append(j - 0.4 + w * (i + 0.5))
                    ys.append(float(v.iloc[0]))
            ax.bar(xs, [y - lo for y in ys], bottom=lo, width=w * 0.9, color=PALETTE[m],
                   label=m if kind == "single" else f"arbiter {m}", edgecolor="white", linewidth=1)
        ax.set_xticks(range(len(exps)))
        ax.set_xticklabels({"exp1": "1. expert evidence", "exp3": "3. one search", "exp3b": "3b. searches again",
                            "exp4": "4. two agents", "exp5": "5. two agents,\nsearch again"}[e] for e in exps)
        ax.set_ylim(lo, hi)
        _style(ax)
        ax.legend(frameon=False, fontsize=9, labelcolor=INK, loc="lower left", bbox_to_anchor=(0, 1.0),
                  ncol=len(who), handlelength=1, columnspacing=1.2)
    e3 = t[t.experiment == "exp3"]
    if len(e3):
        b = e3.loc[e3[metric].idxmax()]
        a2.axhline(b[metric], color=INK2, linestyle="--", linewidth=1.2)
        a2.annotate(f"best single agent with search ({b.model}): {b[metric]:.3f}", (0.0, b[metric]),
                    xycoords=("axes fraction", "data"), xytext=(2, 4), textcoords="offset points",
                    color=INK2, fontsize=8)
    a1.set_ylabel(f"{metric} (after the two fixed rules)", color=INK, fontsize=10)
    a1.set_title("One agent", color=INK, fontsize=11, loc="left", pad=26)
    a2.set_title("Two agents + arbiter", color=INK, fontsize=11, loc="left", pad=26)
    fig.suptitle(f"{dataset}: {metric} by experiment", color=INK, fontsize=13, x=0.01, ha="left")
    fig.tight_layout()
    if path:
        os.makedirs(os.path.dirname(path), exist_ok=True)
        fig.savefig(path, dpi=300, bbox_inches="tight")
    return fig


def plot_cost_vs_metric(table, dataset, path=None):
    """Every system that searches (exp3, exp3b, exp4, exp5): cost per question (log scale) against the main metric.
    Up and to the left is better. Experiment 1 is left out: it is given the expert's evidence, it is not a system."""
    import matplotlib.pyplot as plt
    t = table[(table.dataset == dataset) & table.experiment.isin(["exp3", "exp3b", "exp4", "exp5"])]
    metric = MAIN[dataset]
    fig, ax = plt.subplots(figsize=(9, 5.5))
    for g, col in GROUPS.items():
        s = t[t.kind == g]
        ax.scatter(s["cents per question"], s[metric], s=70, color=col, label=g, edgecolor="white", linewidth=1.5,
                   zorder=3)
    ax.set_xscale("log")
    from matplotlib.ticker import FuncFormatter
    ax.xaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:g}"))
    ax.xaxis.set_minor_formatter(FuncFormatter(
        lambda v, _: f"{v:g}" if round(v / 10 ** np.floor(np.log10(v)), 6) in (2.0, 5.0) else ""))
    fig.tight_layout()
    fig.canvas.draw()
    pt = 72.0 / fig.dpi                            # display pixels -> points (the unit of the label offsets)
    placed = []                                    # label boxes already drawn (display pixels): no two overlap
    for _, r in t.sort_values(metric, ascending=False).iterrows():
        name = r.run.replace("exp3b/", "3b ").replace("exp3/", "3 ").replace("exp4/", "4 ").replace("exp5/", "5 ")
        x, y = (v * pt for v in ax.transData.transform((r["cents per question"], r[metric])))
        dy = 4
        while any(abs(x - px) < 95 and abs(y + dy - py) < 11 for px, py in placed):
            dy -= 11
        placed.append((x, y + dy))
        ax.annotate(name, (r["cents per question"], r[metric]), xytext=(7, dy), textcoords="offset points",
                    fontsize=8, color=INK2, va="bottom")
    ax.set_xlabel("cost per question (US cents, log scale)", color=INK, fontsize=10)
    ax.set_ylabel(f"{metric} (after the two fixed rules)", color=INK, fontsize=10)
    _style(ax)
    ax.xaxis.grid(True, color=GRID, linewidth=0.8)
    ax.legend(frameon=False, fontsize=9, labelcolor=INK, loc="lower right")
    ax.set_title(f"{dataset}: what each system costs for what it gets", color=INK, fontsize=12, loc="left")
    fig.tight_layout()
    if path:
        os.makedirs(os.path.dirname(path), exist_ok=True)
        fig.savefig(path, dpi=300, bbox_inches="tight")
    return fig
