"""
Turn the raw answer files (predictions.jsonl) into Excel workbooks a person can read.
Reading only: nothing is run and nothing is paid, so the workbooks can be rebuilt at any time.

One workbook per experiment and dataset, e.g. medical_exp3_single_agent_answers.xlsx:

  summary            one row per model: main metric, AC1, evidence, cost (total, per question, per document)
  model comparison   one row per question: the expert's answer next to every model's answer (2+ models)
  answers <model>    one row per question: question, expert answer, model answer, correct?, which fixed rule
                     changed it, the sentences the model cited, the expert's sentences, whether the expert's
                     evidence was in front of the model, rationale, path, cost
  documents          one row per document and model: questions, correct, cost
  prompt             the prompt template and one real example exactly as it was sent, with the model's reply

All answers shown are AFTER the two fixed rules (evaluation/rules.py); the column "answer before the rule"
keeps what the model itself said.
"""
import os

import pandas as pd

from agents.agent import judge_messages
from evaluation.evaluate import evaluate_variant
from evaluation.excel import write_sheet
from evaluation.metrics import is_correct, retrieved_set
from evaluation.rules import apply_rules
from retrieval import render_document, render_units

EXP_NAMES = {"exp1": "exp1_expert_evidence", "exp2": "exp2_full_document", "exp3": "exp3_single_agent",
             "exp3b": "exp3b_single_agent_research", "exp3c": "exp3c_merged_passages",
             "exp4": "exp4_two_agents", "exp5": "exp5_two_agents_research"}
EXP_TITLES = {"exp1": "Experiment 1: expert evidence", "exp2": "Experiment 2: full document",
              "exp3": "Experiment 3: one agent + search", "exp3b": "Experiment 3b: one agent, searches again",
              "exp3c": "Experiment 3c: one agent with the passages of both agents",
              "exp4": "Experiment 4: two agents + arbiter", "exp5": "Experiment 5: two agents + arbiter, search again"}
PATHS = {"gold": "expert evidence", "no_gold_retrieved": "no expert evidence: text from the search",
         "fulldoc": "full document", "single": "one agent", "research": "searched again",
         "no_research": "no second search", "agreed": "agents agreed", "revised": "agreed after revision",
         "arbiter": "arbiter decided"}
MAIN = {"medical": "F1", "legal": "Accuracy"}
PCT, MAX_SENT, MAX_CHARS = "0.0%", 6, 300


# ------------------------------------------------------------------ small helpers
def answer_text(item, ans):
    if ans is None:
        return "(no answer)"
    nums = ans if isinstance(ans, list) else [ans]
    return "; ".join(f"{n}. {item.options[n - 1]}" if isinstance(n, int) and 1 <= n <= len(item.options) else str(n)
                     for n in nums)


def sentences(doc_map, uids):
    uids = [u for u in uids if u in doc_map]
    txt = "\n".join(f"[S{u}] {doc_map[u].text[:MAX_CHARS]}" for u in uids[:MAX_SENT])
    return txt + (f"\n… (+{len(uids) - MAX_SENT})" if len(uids) > MAX_SENT else "")


def evidence_status(gold, shown, path):
    if not gold:
        return "no expert evidence"
    if path == "fulldoc" or shown is None:
        return "in full (full document)"
    n = len(set(gold) & set(shown))
    return "in full" if n == len(gold) else ("in part" if n else "not shown")


def rationale(tr):
    for key in ("arbiter", "final", "judgment", "initial"):
        v = tr.get(key)
        if isinstance(v, dict) and v.get("rationale"):
            return v["rationale"]
    return ""


def cost_of(rec):
    return float(rec.get("cost_usd", 0) or 0) + float(rec.get("reused_cost_usd", 0) or 0)


def stage_text(item, d):
    return answer_text(item, d.get("answer")) if isinstance(d, dict) else ""


# ------------------------------------------------------------------ sheets
def answers_frame(loader, tasks, recs):
    rows = []
    for r in recs:
        t = tasks[f"{r['doc_id']}|{r['item_id']}"]
        gold, tr, dm = loader.gold_answer(t), r["trace"], t.doc.unit_map()
        row = {"document": r["doc_id"], "question": r["item_id"], "question text": str(t.item.question)[:500],
               "expert answer": answer_text(t.item, gold), "system answer": answer_text(t.item, r["final_answer"]),
               "correct?": "correct" if is_correct(r["final_answer"], gold, t.item) else "wrong",
               "fixed rule": r.get("rule", ""),
               "answer before the rule": answer_text(t.item, r["answer_before_rules"]) if r.get("rule") else ""}
        init = tr.get("initial")
        if isinstance(init, dict) and init and all(isinstance(v, dict) for v in init.values()) and "answer" not in init:
            for name, d in init.items():                                  # two agents: first answers side by side
                row[f"first answer: {name}"] = stage_text(t.item, d)
            for name, d in (tr.get("revised") or {}).items():
                row[f"after revision: {name}"] = stage_text(t.item, d)
            row["arbiter"] = stage_text(t.item, tr.get("arbiter"))
        elif isinstance(init, dict) and "answer" in init:                 # re-search: answer before the 2nd search
            row["answer before the second search"] = stage_text(t.item, init)
        row.update({"path": PATHS.get(r.get("path"), r.get("path", "")),
                    "cited sentences": sentences(dm, r.get("cited_units") or []),
                    "expert evidence sentences": sentences(dm, t.gold_units),
                    "expert sentences (count)": len(t.gold_units),
                    "expert evidence shown to the model": evidence_status(t.gold_units, retrieved_set(r), r.get("path")),
                    "rationale": rationale(tr)[:600],
                    "cost per question (cents)": round(100 * cost_of(r), 4)})
        q = tr.get("query") or tr.get("queries")
        if q:
            row["search query"] = q if isinstance(q, str) else " | ".join(f"{k}: {v}" for k, v in q.items())
        rows.append(row)
    return pd.DataFrame(rows)


def documents_frame(df, variant):
    g = df.groupby("document").agg(**{"questions": ("question", "size"), "correct": ("correct?", lambda s: (s == "correct").sum()),
                                     "cost per document (USD)": ("cost per question (cents)", lambda s: s.sum() / 100)}).reset_index()
    g["share correct"] = g["correct"] / g["questions"]
    g.insert(0, "model", variant)
    return g


def summary_row(dataset, variant, m, df, n_docs, m_saved=None):
    j, e, c = m["judgment"], m["evidence"], m["cost"]
    row = {"model": variant, "questions": m["n_tasks"], "documents": n_docs}
    if dataset == "medical":
        row.update({"F1": j.get("F1"), "Accuracy": j.get("Accuracy"), "AC1": j.get("Gwet_AC1"),
                    "Sensitivity": j.get("Sensitivity"), "Specificity": j.get("Specificity")})
    else:
        row.update({"Accuracy": j.get("Accuracy"), "Macro-F1": j.get("Macro_F1"), "AC1": j.get("Gwet_AC1"),
                    "F1 Entailment": j.get("F1_Entailment"), "F1 Contradiction": j.get("F1_Contradiction"),
                    "F1 NotMentioned": j.get("F1_NotMentioned")})
    row["exact match with the expert"] = m.get("exact_match_accuracy")
    if m_saved is not None:
        row[f"{MAIN[dataset]} as saved (without the rules)"] = m_saved["judgment"].get(MAIN[dataset])
    row.update({"evidence: cited precision": e.get("cited_precision"), "evidence: cited recall": e.get("cited_recall"),
                "evidence: cited F1": e.get("cited_F1"),
                "answers changed by rule A (no evidence)": int((df["fixed rule"].str.startswith("A")).sum()),
                "answers changed by rule B (conditional)": int((df["fixed rule"].str.startswith("B")).sum()),
                "total cost (USD)": c.get("system_cost_usd_total"),
                "cost per question (cents)": 100 * (c.get("system_cost_usd_per_task") or 0),
                "cost per document (USD)": (c.get("system_cost_usd_total") or 0) / max(1, n_docs),
                "calls per question": c.get("system_calls_per_task")})
    return row


SUMMARY_FORMATS = {**{k: "0.000" for k in ("F1", "Accuracy", "AC1", "Sensitivity", "Specificity", "Macro-F1",
                                           "F1 Entailment", "F1 Contradiction", "F1 NotMentioned",
                                           "exact match with the expert", "F1 as saved (without the rules)",
                                           "Accuracy as saved (without the rules)", "evidence: cited precision",
                                           "evidence: cited recall", "evidence: cited F1")},
                   "total cost (USD)": "0.00", "cost per question (cents)": "0.000",
                   "cost per document (USD)": "0.000", "calls per question": "0.0"}
WIDTHS = {"question text": 55, "expert answer": 26, "system answer": 26, "answer before the rule": 24, "fixed rule": 30,
          "cited sentences": 70, "expert evidence sentences": 70, "rationale": 60, "search query": 45, "path": 20,
          "expert evidence shown to the model": 18, "model": 12}


def prompt_frame(cfg, tasks, recs):
    """The prompt template, and one real question exactly as the judge model received it."""
    import prompts
    rows = [("prompt template (prompts/judge.txt)", prompts.load("judge"))]
    for r in recs:
        t, tr = tasks[f"{r['doc_id']}|{r['item_id']}"], r["trace"]
        raw = next((tr[k].get("raw") for k in ("judgment", "final", "initial")
                    if isinstance(tr.get(k), dict) and tr[k].get("raw")), None)
        shown = retrieved_set(r)
        if not raw or not t.gold_units or not r.get("cited_units"):
            continue
        context = render_document(t.doc) if r.get("path") == "fulldoc" else render_units(t.doc, shown or [])
        msgs = judge_messages(cfg, t, context)
        rows += [("real example", f"document {r['doc_id']}, question {r['item_id']}"),
                 ("system message", msgs[0]["content"]),
                 ("the prompt as the model received it", msgs[1]["content"][:32000]),
                 ("the model's reply, verbatim", raw),
                 ("note", "Rebuilt from the template and the saved sentences. In the experiments that search again "
                          "and in the two-agent experiments this is the first call only.")]
        break
    return pd.DataFrame(rows, columns=["part", "text"])


# ------------------------------------------------------------------ one workbook
def build_workbook(dataset, exp, cfg, loader, tasks, runs, out_path, saved=None, write=True,
                   rule="model_decides"):
    """runs: {variant: list of records as saved}. saved: {variant: metrics of the answers as saved} (optional,
    adds the "as saved" column). write=False only computes the summary rows. Returns the summary rows.

    `exp` names the experiment (the file name and the title). `rule` is the RULE VARIANT handed to
    apply_rules and is deliberately separate: the workbook of experiment 1 must show the headline
    "model_decides" answers, not the "like_paper" ones. Never pass exp as the rule."""
    from openpyxl import Workbook
    wb = Workbook()
    wb.remove(wb.active)
    summary, frames, docs, first = [], {}, [], None
    for variant, recs in runs.items():
        ruled = apply_rules(dataset, loader, tasks, recs, rule)
        df = answers_frame(loader, tasks, ruled)
        m = evaluate_variant(dataset, loader, tasks, ruled)
        m_saved = (saved or {}).get(variant)
        n_docs = df["document"].nunique()
        summary.append(summary_row(dataset, variant, m, df, n_docs, m_saved))
        frames[variant] = df
        docs.append(documents_frame(df, variant))
        first = first or recs
    if not write:
        return summary
    title = (f"{EXP_TITLES.get(exp, exp)} | {dataset} | answers after the two fixed rules"
             f" (rule variant: {rule})")
    sdf = pd.DataFrame(summary)
    write_sheet(wb, "summary", sdf, widths={"model": 14}, formats=SUMMARY_FORMATS, note=title, rtl=False)
    if len(frames) > 1:
        # Joined on (document, question), never by row position: predictions.jsonl is written in the
        # order the parallel workers finish, so two models' files are not in the same order.
        keys = ["document", "question"]
        base = (pd.concat([df[keys + ["question text", "expert answer"]] for df in frames.values()])
                .drop_duplicates(subset=keys).reset_index(drop=True))
        for v, df in frames.items():
            base = base.merge(df[keys + ["system answer", "correct?"]]
                              .rename(columns={"system answer": f"{v} answer", "correct?": f"{v}: correct?"}),
                              on=keys, how="left", validate="one_to_one")
        write_sheet(wb, "model comparison", base, widths=WIDTHS, note="Every question: the expert's answer and the answer of each model",
                    rtl=False)
    for v, df in frames.items():
        write_sheet(wb, f"answers {v}", df, widths=WIDTHS, formats={"cost per question (cents)": "0.000"},
                    note='One row per question. "system answer" is after the two fixed rules', rtl=False)
    write_sheet(wb, "documents", pd.concat(docs), widths={"document": 14},
                formats={"share correct": PCT, "cost per document (USD)": "0.000"}, rtl=False)
    write_sheet(wb, "prompt", prompt_frame(cfg, tasks, first), widths={"part": 34, "text": 150}, rtl=False)
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    wb.save(out_path)
    return summary


def workbook_name(dataset, exp):
    return f"{dataset}_{EXP_NAMES.get(exp, exp)}_answers.xlsx"
