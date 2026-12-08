"""
SEARCH ANALYSIS — understand WHERE and WHY the search misses expert evidence, before changing anything.
It reads the raw files of the search tests (no new search needed), except `stages`.

  python evaluation/retrieval_analysis.py tables --dataset medical --split train
  python evaluation/retrieval_analysis.py stages --dataset medical --split train --limit_docs 20

tables (free, no GPU)
  Compares two search tests on the same questions: --base (default: the v1.0 search) and --best.
  Writes  results/development/retrieval_analysis/{dataset}/{split}/analysis.xlsx, summary.md, plots/*.png

    1. Is the evidence itself sound?   expert text vs. labelled sentences, per checklist item
    2. The overall picture             complete miss / partial / everything found
    3. By checklist item               which questions are the hard ones
    4. By amount and layout            1-2 sentences vs. many; one place vs. scattered
    5. By section, position, length    where in the document the missed sentences sit
    6. By wording                      do the query and the evidence share words?
    7. Near misses                     how far the missed sentence is from what was returned
    8. By document                     documents where the search fails most
    9. Examples to read                questions the search missed, with the text it returned instead

stages (needs the GPU; no paid model)
  For every expert sentence, follows it through the pipeline of one test and records where it is lost:
  first search (meaning / keywords / fused) -> candidate pool -> re-ranking -> final selection.
  With --full_rerank the re-ranker also scores EVERY sentence: what it could do with a perfect first search.
  Run `tables` again afterwards: the stage sheets are added to analysis.xlsx.
"""
import argparse
import json
import os
import re
import sys
from collections import Counter, defaultdict

import numpy as np
import pandas as pd
import yaml

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from core.io import apply_overrides, load_config, read_jsonl, use_mock_models          # noqa: E402
from data.base import load_dataset                                                    # noqa: E402
from evaluation.retrieval_tests import (RESULTS, SHARED, load_tests, queries_path,     # noqa: E402
                                        query_for, tests_dir)
from retrieval import Retriever, chunk_uids                                           # noqa: E402
from retrieval.fusion import rrf                                                      # noqa: E402
from retrieval.keyword import tokenize                                                # noqa: E402

STOP = set("a an the of to in on for and or is are was were be been by with as at from that this these those it its "
           "does do did not no yes any which what how whether if into than then there their they them we our you your "
           "can may will shall should would could has have had".split())
PCT = "0.0%"


# ------------------------------------------------------------------ small helpers
def out_dir(results, dataset, split):
    d = os.path.join(results, "development", "retrieval_analysis", dataset, split)
    os.makedirs(os.path.join(d, "plots"), exist_ok=True)
    return d


def top_section(section):
    """'["Methods", "Randomisation"]' -> 'Methods'."""
    s = re.sub(r"[\[\]'\"]", "", str(section or "")).strip()
    s = s.split(",")[0].strip()
    return s if s and s.lower() not in ("none", "nan") else "(no section)"


def content_words(text):
    return {w for w in tokenize(text) if len(w) > 2 and w not in STOP}


def bucket(v, edges, labels):
    for e, l in zip(edges, labels):
        if v <= e:
            return l
    return labels[-1]


def item_name(task):
    """Checklist item (medical: the part of the fixed query before ':'; legal: the hypothesis id)."""
    if task.dataset == "medical" and ":" in task.item.query:
        return task.item.query.split(":", 1)[0].strip()
    return task.item.item_id


def places(positions):
    p = sorted(positions)
    return 1 + sum(1 for a, b in zip(p, p[1:]) if b - a > 1) if p else 0


def norm(text):
    return re.sub(r"[^a-z0-9]+", " ", str(text).lower()).strip()


def load_rows(results, dataset, split, test):
    path = os.path.join(tests_dir(results, dataset, split), test, "rows.jsonl")
    return {(r["doc_id"], r["item_id"]): r for r in read_jsonl(path)}


# ------------------------------------------------------------------ 1. is the evidence itself sound?
def label_check(loader, tasks, dataset):
    """Medical: expert text (Dataset.csv) and labelled sentences (sentences.csv) must tell the same story.
    Legal: an Entailment / Contradiction answer should come with evidence spans, NotMentioned without."""
    rows = []
    if dataset == "medical":
        seen = {}
        for t in tasks:                                             # one row per document x checklist item
            seen.setdefault((t.doc.doc_id, item_name(t)), t)
        per = defaultdict(lambda: Counter())
        for (doc_id, name), t in seen.items():
            text, gold = t.meta.get("expert_text"), t.gold_units
            c = per[name]
            c["n"] += 1
            c["both" if text and gold else "text_only" if text else "sent_only" if gold else "neither"] += 1
            if text and gold:
                et, m = norm(text), t.doc.unit_map()
                inside = [norm(m[u].text)[:60] in et for u in gold if u in m and len(norm(m[u].text)) >= 15]
                if inside:
                    c["inside_sum"] += float(np.mean(inside))
                    c["inside_n"] += 1
        for name, c in per.items():
            rows.append({"item": name, "documents": c["n"], "expert text and labelled sentences": c["both"],
                         "expert text without sentences": c["text_only"], "sentences without expert text": c["sent_only"],
                         "neither text nor sentences": c["neither"],
                         "share of labelled sentences found in the expert text": (c["inside_sum"] / c["inside_n"]) if c["inside_n"] else None})
        df = pd.DataFrame(rows)
        if not df.empty:
            df["doubtful"] = df["expert text without sentences"] + df["sentences without expert text"]
            df = df.sort_values("doubtful", ascending=False)
        return df
    names = {i + 1: o for i, o in enumerate(tasks[0].item.options)} if tasks else {}
    c = Counter()
    for t in tasks:
        c[(names.get(loader.gold_answer(t), "?"), "yes" if t.gold_units else "no")] += 1
    return pd.DataFrame([{"expert answer": a, "has evidence": e, "questions": n} for (a, e), n in sorted(c.items())])


# ------------------------------------------------------------------ per-question and per-sentence tables
def question_table(tasks, base, best):
    """One row per question that has expert evidence and exists in both tests."""
    rows = []
    for t in tasks:
        k = (t.doc.doc_id, t.item.item_id)
        if not t.gold_units or k not in base or k not in best:
            continue
        pos = {u.uid: i for i, u in enumerate(t.doc.units)}
        gold = set(t.gold_units)
        fb, fn = gold & set(base[k]["retrieved"]), gold & set(best[k]["retrieved"])
        rows.append({"doc_id": t.doc.doc_id, "item_id": t.item.item_id, "item": item_name(t),
                     "doc_type": t.doc.doc_type, "n_gold": len(gold), "n_places": places([pos[u] for u in gold if u in pos]),
                     "n_doc": len(t.doc.units), "recall_base": len(fb) / len(gold), "recall_best": len(fn) / len(gold),
                     "shown_best": len(best[k]["retrieved"]), "top_score": best[k].get("top_score")})
    return pd.DataFrame(rows)


def sentence_table(tasks, best):
    """One row per expert sentence of each question: was it returned by the best search, and what is it like?"""
    rows = []
    for t in tasks:
        k = (t.doc.doc_id, t.item.item_id)
        if not t.gold_units or k not in best:
            continue
        pos = {u.uid: i for i, u in enumerate(t.doc.units)}
        m = t.doc.unit_map()
        got = set(best[k]["retrieved"])
        got_pos = sorted(pos[u] for u in got if u in pos)
        qw = content_words(best[k].get("query") or t.item.query)
        for u in t.gold_units:
            if u not in m:
                continue
            p, text = pos[u], m[u].text
            found = u in got
            dist = 0 if found else (min(abs(p - g) for g in got_pos) if got_pos else None)
            rows.append({"found": found, "section": top_section(m[u].section),
                         "position": min(9, int(10 * p / max(1, len(t.doc.units)))),
                         "words": len(text.split()), "shared": len(qw & content_words(text)), "distance": dist})
    return pd.DataFrame(rows)


def share(df, by, order=None, min_n=1):
    g = df.groupby(by)["found"].agg(["size", "mean"]).reset_index()
    g.columns = [by, "sentences", "share found"]
    g = g[g["sentences"] >= min_n]
    if order is not None:
        g[by] = pd.Categorical(g[by], order, ordered=True)
        g = g.sort_values(by)
    return g


def by_group(q, col, sort_by_worst=True, min_n=1):
    g = q.groupby(col).agg(n=("recall_best", "size"), gold=("n_gold", "median"), base=("recall_base", "mean"),
                           best=("recall_best", "mean"), miss=("recall_best", lambda s: (s == 0).mean()),
                           full=("recall_best", lambda s: (s == 1).mean())).reset_index()
    g["gain"] = g["best"] - g["base"]
    g = g[g["n"] >= min_n]
    if sort_by_worst:
        g = g.sort_values("best")
    g.columns = [col, "questions", "median evidence sentences", "old", "best", "found none", "found all", "gain"]
    return g


def examples(tasks, best, n=60, seed=42):
    """Questions to READ: half complete misses, half partial, chosen at random."""
    rng = np.random.default_rng(seed)
    miss, part = [], []
    for t in tasks:
        k = (t.doc.doc_id, t.item.item_id)
        if not t.gold_units or k not in best:
            continue
        r = len(set(t.gold_units) & set(best[k]["retrieved"])) / len(t.gold_units)
        (miss if r == 0 else part if r < 1 else []).append(t)
    pick = lambda pool: [pool[i] for i in rng.choice(len(pool), min(n // 2, len(pool)), replace=False)] if pool else []
    picked = [("found none", t) for t in pick(miss)] + [("found part", t) for t in pick(part)]
    rows = []
    for kind, t in picked:
        k = (t.doc.doc_id, t.item.item_id)
        m, got = t.doc.unit_map(), set(best[k]["retrieved"])
        gold_txt = "\n".join(f"{'✓' if u in got else '✗'} [S{u}] ({top_section(m[u].section)}) {m[u].text[:300]}"
                             for u in t.gold_units[:6] if u in m)
        ret_txt = "\n".join(f"[S{u}] ({top_section(m[u].section)}) {m[u].text[:200]}"
                            for u in best[k]["retrieved"][:8] if u in m)
        rows.append({"kind": kind, "document": t.doc.doc_id, "question": t.item.item_id,
                     "question text": str(t.item.question)[:400], "search query": best[k].get("query", ""),
                     "evidence sentences": len(t.gold_units), "evidence sentences (✓ found, ✗ missed)": gold_txt,
                     "first 8 sentences the search returned": ret_txt, "sentences returned": len(best[k]["retrieved"])})
    return pd.DataFrame(rows)


# ------------------------------------------------------------------ stages: where is a sentence lost?
def stage_rows(ret, task, query, full_rerank=False):
    doc = task.doc
    allc = ret.chunks(doc)
    piece_of = {uid: i for i, c in enumerate(allc) for uid in c["ids"]}
    with ret.lock:
        sc = ret._scores(doc, query)
        dense_order = np.argsort(-sc)
        kw = ret._keywords(doc).scores(query)
        kw_order = [int(i) for i in np.argsort(-kw, kind="stable") if kw[i] > 0]
        fused = rrf([dense_order, kw_order], k=ret.rrf_k) if ret.keyword_search else [int(i) for i in dense_order]
        pool = fused[: ret.k_candidates]
        ranked, _ = ret._rerank(query, [allc[i] for i in pool])
        rer = {c["cid"]: r + 1 for r, c in enumerate(ranked)}
        full = {}
        if full_rerank and ret.reranker is not None:
            s = np.asarray(ret.reranker.predict([(query, c["text"]) for c in allc]))
            full = {int(i): r + 1 for r, i in enumerate(np.argsort(-s))}
    d_rank = {int(i): r + 1 for r, i in enumerate(dense_order)}
    k_rank = {i: r + 1 for r, i in enumerate(kw_order)}
    f_rank = {i: r + 1 for r, i in enumerate(fused)}
    final = set(chunk_uids(ret.retrieve(doc, query)))
    rows = []
    for u in task.gold_units:
        i = piece_of.get(u)
        if i is None:
            continue
        rows.append({"doc_id": doc.doc_id, "item_id": task.item.item_id, "uid": u, "pieces": len(allc),
                     "dense": d_rank.get(i), "keyword": k_rank.get(i), "fused": f_rank.get(i),
                     "in_pool": i in set(pool), "rerank": rer.get(i), "full_rerank": full.get(i), "found": u in final})
    return rows


def cmd_stages(a):
    tests, _ = load_tests()
    spec = tests[a.test]
    cfg = load_config(a.dataset)
    if a.tfidf:
        use_mock_models(cfg)
    apply_overrides(cfg, {"retrieval": spec.get("retrieval") or {}})
    loader = load_dataset(cfg, a.shared)
    tasks = [t for t in loader.tasks(a.split, limit_docs=a.limit_docs) if t.gold_units]
    kind, saved = spec.get("query", "item"), {}
    if kind.startswith("model:"):
        saved = {f"{r['doc_id']}|{r['item_id']}": r["query"]
                 for r in read_jsonl(queries_path(a.results, a.dataset, a.split, kind.split(":", 1)[1]))}
    ret = Retriever(cfg)
    ret.prepare({t.doc.doc_id: t.doc for t in tasks}.values())
    path = os.path.join(out_dir(a.results, a.dataset, a.split), f"stages_{a.test}.jsonl")
    done = {(r["doc_id"], r["item_id"]) for r in read_jsonl(path)}
    todo = [t for t in tasks if (t.doc.doc_id, t.item.item_id) not in done]
    print(f"stages | {a.test} | {a.dataset} | {a.split} | {len(tasks)} questions | to run {len(todo)}"
          f"{' | full re-rank' if a.full_rerank else ''}")
    with open(path, "a", encoding="utf-8") as f:
        for n, t in enumerate(todo, 1):
            q = query_for(t, kind, saved)
            if not q:
                continue
            for r in stage_rows(ret, t, q, a.full_rerank):
                f.write(json.dumps(r) + "\n")
            if n % 250 == 0:
                f.flush()
                print(f"   {n}/{len(todo)}")
    print("saved:", path, "\nNow run `tables` again: the stage sheets are added to analysis.xlsx")


def stage_tables(rows, k_pool):
    df = pd.DataFrame(rows)
    if df.empty:
        return None, None, None

    def where(r):
        if r["found"]:
            return "1. reached the model"
        if r["in_pool"]:
            return "2. entered the candidates, then dropped by re-ranking or the sentence limit"
        f = r["fused"] or 10 ** 9
        return ("3. not in the candidates: rank up to 100" if f <= 100 else
                "4. not in the candidates: rank up to 200" if f <= 200 else "5. not in the candidates: rank beyond 200")

    df["where"] = df.apply(where, axis=1)
    lost = df["where"].value_counts(normalize=True).sort_index().reset_index()
    lost.columns = ["where the evidence sentence ended up", "share of evidence sentences"]
    cuts = [8, 16, 32, k_pool, 100, 200]
    cuts = sorted(set(cuts))
    first = pd.DataFrame([{"up to rank": c,
                           "meaning search": (df["dense"].fillna(10 ** 9) <= c).mean(),
                           "keyword search": (df["keyword"].fillna(10 ** 9) <= c).mean(),
                           "both fused": (df["fused"].fillna(10 ** 9) <= c).mean()} for c in cuts])
    full = None
    if df["full_rerank"].notna().any():
        full = pd.DataFrame([{"up to rank": c, "re-ranking all sentences": (df["full_rerank"].fillna(10 ** 9) <= c).mean()}
                             for c in [8, 16, 32, 64]])
    return lost, first, full


# ------------------------------------------------------------------ the tables command
def _bar(df, label, value, path, title, n=25, xlabel="share of expert sentences found"):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    d = df.head(n).iloc[::-1]
    if d.empty:
        return
    fig, ax = plt.subplots(figsize=(8, max(3, 0.32 * len(d) + 1.2)))
    ax.barh([str(x)[:45] for x in d[label]], d[value], color="#2f7f7f")
    ax.set_xlim(0, 1)
    ax.set_xlabel(xlabel)
    ax.set_title(title)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def cmd_tables(a):
    from openpyxl import Workbook
    from evaluation.excel import write_sheet
    cfg = load_config(a.dataset)
    loader = load_dataset(cfg, a.shared)
    tasks = loader.tasks(a.split)
    base, best = load_rows(a.results, a.dataset, a.split, a.base), load_rows(a.results, a.dataset, a.split, a.best)
    if not base or not best:
        raise SystemExit(f"no rows for {a.base} or {a.best}: run the search tests first")
    q = question_table(tasks, base, best)
    s = sentence_table(tasks, best)
    if q.empty:
        raise SystemExit("no common questions with expert evidence")
    out = out_dir(a.results, a.dataset, a.split)
    wb = Workbook()
    wb.remove(wb.active)
    head = f"{a.dataset} | {a.split} | old = {a.base} | best = {a.best} | {len(q)} questions with evidence"

    # 2. overall
    def kinds(col):
        return [(q[col] == 0).mean(), ((q[col] > 0) & (q[col] < 1)).mean(), (q[col] == 1).mean()]
    overall = pd.DataFrame({"result": ["found no evidence sentence", "found part of the evidence", "found all the evidence"],
                            "old": kinds("recall_base"), "best": kinds("recall_best")})
    moved = pd.DataFrame({"each question compared": ["better", "unchanged", "worse"],
                          "share of questions": [(q.recall_best > q.recall_base).mean(), (q.recall_best == q.recall_base).mean(),
                                          (q.recall_best < q.recall_base).mean()]})
    write_sheet(wb, "overall picture", overall, widths={"result": 30}, formats={"old": PCT, "best": PCT}, note=head, rtl=False)
    write_sheet(wb, "better or worse", moved, widths={"each question compared": 22, "share of questions": 16}, formats={"share of questions": PCT},
                note="Each question: did the best search find more evidence than the old one, the same, or less?", rtl=False)

    # 1. label check
    lab = label_check(loader, tasks, a.dataset)
    if a.dataset == "medical":
        write_sheet(wb, "evidence check", lab, widths={"item": 34},
                    formats={"share of labelled sentences found in the expert text": PCT},
                    note="Do the expert text (Dataset.csv) and the labelled sentences (sentences.csv) agree? If the 'doubtful' column is large, the evidence itself has a problem for this item", rtl=False)
    else:
        write_sheet(wb, "evidence check", lab, widths={"expert answer": 20},
                    note="Expected: Entailment and Contradiction have evidence, NotMentioned has none", rtl=False)

    fm = {c: PCT for c in ("old", "best", "found none", "found all", "gain")}
    items = by_group(q, "item")
    write_sheet(wb, "by item", items, widths={"item": 36}, formats=fm,
                note="Sorted from the worst. 'old' and 'best' = share of the expert sentences found", rtl=False)
    if a.dataset == "medical":
        write_sheet(wb, "by question", by_group(q, "item_id"), widths={"item_id": 18}, formats=fm,
                    note="The same table, for each question separately", rtl=False)
        write_sheet(wb, "by document type", by_group(q, "doc_type", False), widths={"doc_type": 24}, formats=fm, rtl=False)
    q["size"] = q["n_gold"].map(lambda v: bucket(v, [1, 2, 4, 8, 16], ["1", "2", "3-4", "5-8", "9-16", "17+"]))
    q["place"] = q["n_places"].map(lambda v: bucket(v, [1, 2], ["one place", "two places", "3 or more places"]))
    for col, title, order in (("size", "by evidence size", ["1", "2", "3-4", "5-8", "9-16", "17+"]),
                              ("place", "by evidence layout", ["one place", "two places", "3 or more places"])):
        g = by_group(q, col, False)
        g[col] = pd.Categorical(g[col], order, ordered=True)
        write_sheet(wb, title, g.sort_values(col), widths={col: 22}, formats=fm, rtl=False)

    # sentence level
    sf = {"share found": PCT}
    sec = share(s, "section", min_n=max(5, len(s) // 400)).sort_values("share found")
    write_sheet(wb, "by section", sec, widths={"section": 40}, formats=sf,
                note="Each evidence sentence: in which section of the document is it, and did the best search find it? (small sections left out)", rtl=False)
    s["pos"] = s["position"].map(lambda v: f"{v * 10}-{v * 10 + 10}%")
    write_sheet(wb, "by position in document", share(s, "pos", [f"{v * 10}-{v * 10 + 10}%" for v in range(10)]),
                widths={"pos": 18}, formats=sf, note="0% = start of the document, 100% = its end", rtl=False)
    s["len"] = s["words"].map(lambda v: bucket(v, [5, 12, 25, 40], ["1-5 words", "6-12", "13-25", "26-40", "41+"]))
    write_sheet(wb, "by sentence length", share(s, "len", ["1-5 words", "6-12", "13-25", "26-40", "41+"]),
                widths={"len": 18}, formats=sf, rtl=False)
    s["sh"] = s["shared"].map(lambda v: bucket(v, [0, 1, 3], ["zero words", "one word", "2-3 words", "4 or more words"]))
    write_sheet(wb, "shared words", share(s, "sh", ["zero words", "one word", "2-3 words", "4 or more words"]),
                widths={"sh": 22}, formats=sf, note="How many important words the search query and the evidence sentence share", rtl=False)
    missed = s[~s["found"] & s["distance"].notna()].copy()
    near = pd.DataFrame()
    if len(missed):
        missed["d"] = missed["distance"].map(lambda v: bucket(v, [1, 2, 5, 20], ["one sentence", "two sentences", "3-5 sentences", "6-20 sentences", "more than 20"]))
        near = missed["d"].value_counts(normalize=True).reindex(["one sentence", "two sentences", "3-5 sentences", "6-20 sentences", "more than 20"]).fillna(0).reset_index()
        near.columns = ["distance of the missed sentence from the nearest returned one", "share of missed sentences"]
        write_sheet(wb, "near misses", near, widths={near.columns[0]: 40, near.columns[1]: 24},
                    formats={near.columns[1]: PCT},
                    note="If most missed sentences are close to what was returned, widening the 'context around the sentence' helps. If they are far, the problem is in the search itself", rtl=False)

    docs = by_group(q, "doc_id").head(25)
    write_sheet(wb, "worst documents", docs, widths={"doc_id": 16}, formats=fm, note="The 25 worst documents in the best search", rtl=False)

    # stages, if they were run
    stage_note = "The stage analysis was not run. Run: retrieval_analysis.py stages"
    lost = None
    sp = os.path.join(out, f"stages_{a.best}.jsonl")
    if os.path.exists(sp):
        used = yaml.safe_load(open(os.path.join(tests_dir(a.results, a.dataset, a.split), a.best, "config_used.yaml"),
                                   encoding="utf-8"))
        lost, first, full = stage_tables(read_jsonl(sp), int(used["retrieval"]["k_candidates"]))
        if lost is not None:
            stage_note = f"Stage analysis for test {a.best}"
            write_sheet(wb, "where sentences are lost", lost, widths={lost.columns[0]: 62, lost.columns[1]: 22},
                        formats={lost.columns[1]: PCT}, note=stage_note, rtl=False)
            write_sheet(wb, "first search", first, widths={"up to rank": 14},
                        formats={c: PCT for c in first.columns[1:]},
                        note="Share of evidence sentences ranked within the first N pieces by the first search (before re-ranking)", rtl=False)
            if full is not None:
                write_sheet(wb, "re-ranking ceiling", full, widths={"up to rank": 14, full.columns[1]: 30},
                            formats={full.columns[1]: PCT},
                            note="If the reranker got every sentence of the document: share of evidence sentences within the first N sentences", rtl=False)

    ex = examples(tasks, best, a.examples)
    write_sheet(wb, "examples to read", ex, widths={"question text": 50, "search query": 40,
                                                     "evidence sentences (✓ found, ✗ missed)": 90, "first 8 sentences the search returned": 90},
                     rtl=False, note="Read these: what was asked, what the expert marked, and what the search returned instead")
    wb.save(os.path.join(out, "analysis.xlsx"))

    # plots
    _bar(items.rename(columns={"best": "v"}), "item", "v", os.path.join(out, "plots", "by_item.png"),
         f"Hardest checklist items ({a.dataset})")
    _bar(sec.rename(columns={"share found": "v"}), "section", "v", os.path.join(out, "plots", "by_section.png"),
         f"Sections where evidence is missed ({a.dataset})")

    # short text summary
    L = [f"# Search analysis: {a.dataset} / {a.split}", "", f"- Old: `{a.base}`, best: `{a.best}`, questions: {len(q)}",
         f"- Expert sentences found per question: old {q.recall_base.mean():.1%}, best {q.recall_best.mean():.1%}",
         f"- Best: found none {overall['best'][0]:.1%}, found part {overall['best'][1]:.1%}, found all {overall['best'][2]:.1%}",
         f"- Compared with the old: better {moved['share of questions'][0]:.1%}, unchanged {moved['share of questions'][1]:.1%}, worse {moved['share of questions'][2]:.1%}",
         "", "## Worst 10 items (best)"]
    L += [f"- {r['item']}: {r['best']:.1%} ({int(r['questions'])} questions, median evidence {r['median evidence sentences']:.0f} sentences)"
          for _, r in items.head(10).iterrows()]
    L += ["", "## By evidence size"]
    g = by_group(q, "size", False)
    L += [f"- {r['size']} sentence(s): {r['best']:.1%} ({int(r['questions'])} questions)" for _, r in g.iterrows()]
    L += ["", "## By evidence layout"]
    g = by_group(q, "place", False)
    L += [f"- {r['place']}: {r['best']:.1%} ({int(r['questions'])} questions)" for _, r in g.iterrows()]
    L += ["", "## Worst 8 sections"] + [f"- {r['section']}: {r['share found']:.1%} ({int(r['sentences'])} sentences)"
                                   for _, r in sec.head(8).iterrows()]
    for title, col, order in (("By position in the document", "pos", None), ("By sentence length", "len", None),
                              ("Words shared by the search query and the evidence sentence", "sh", None)):
        L += ["", f"## {title}"] + [f"- {r[col]}: {r['share found']:.1%} ({int(r['sentences'])} sentences)"
                                    for _, r in share(s, col).iterrows()]
    if len(near):
        L += ["", "## Missed sentences: distance from the nearest returned sentence"] + [f"- {r.iloc[0]}: {r.iloc[1]:.1%}" for _, r in near.iterrows()]
    if a.dataset == "medical" and not lab.empty:
        L += ["", "## Evidence check",
              f"- Document × item pairs: {int(lab['documents'].sum())}, expert text without labelled sentences: {int(lab['expert text without sentences'].sum())}, "
              f"labelled sentences without expert text: {int(lab['sentences without expert text'].sum())}"]
        v = lab["share of labelled sentences found in the expert text"].dropna()
        if len(v):
            L += [f"- Mean share of labelled sentences found word for word in the expert text: {v.mean():.1%}"]
    L += ["", "## " + stage_note]
    if lost is not None:
        L += [f"- {r.iloc[0]}: {r.iloc[1]:.1%}" for _, r in lost.iterrows()]
    with open(os.path.join(out, "summary.md"), "w", encoding="utf-8") as f:
        f.write("\n".join(L) + "\n")
    print("\n".join(L[:14]))
    print("\nsaved:", os.path.join(out, "analysis.xlsx"), "and summary.md")
    return q


# ------------------------------------------------------------------ cli
def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)

    def common(sp):
        sp.add_argument("--dataset", required=True, choices=["medical", "legal"])
        sp.add_argument("--split", default="train", choices=["train", "valid", "test"])
        sp.add_argument("--shared", default=SHARED)
        sp.add_argument("--results", default=RESULTS)

    t = sub.add_parser("tables", help="analysis tables, examples and plots from the saved search tests (free)")
    common(t)
    t.add_argument("--base", default="test0_current")
    t.add_argument("--best", default="test2_keywords_w1_mxbai")
    t.add_argument("--examples", type=int, default=60)
    s = sub.add_parser("stages", help="follow every expert sentence through the pipeline (needs the GPU)")
    common(s)
    s.add_argument("--test", default="test2_keywords_w1_mxbai")
    s.add_argument("--limit_docs", type=int, default=20)
    s.add_argument("--full_rerank", action="store_true", help="also re-rank every sentence of the document (slower)")
    s.add_argument("--tfidf", action="store_true", help="tests only")
    a = p.parse_args(argv)
    return {"tables": cmd_tables, "stages": cmd_stages}[a.cmd](a)


if __name__ == "__main__":
    main()
