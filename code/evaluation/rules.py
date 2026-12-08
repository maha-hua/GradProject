"""
The two fixed rules of the system (decisions 1 and 5). They are part of the system, not an option:
every result of v1.1 is computed with them. They work on the saved answers, so they cost nothing
and never need a new run.

Rule A — no evidence (decision 5), both datasets
    A question whose answer cites no sentence gets the fixed "empty" answer of that question
    (medical: the EmptyOption column of Questions.csv; legal: NotMentioned).
    Experiment 1 only: a question the expert gave no evidence for gets the empty answer directly.
    Source: the dataset paper fills these answers in automatically (Jiang et al., 2026, Methods).

Rule B — conditional questions (decision 1), medical only
    "32b. [If 32a=No] ..." depends on the answer to 32a. When the parent's answer does not meet the
    condition, the child is not judged; it gets a fixed answer from Questions.csv:
        parent says the item is not reported / has no text   -> the child's EmptyOption
        parent gives the other explicit answer (Yes vs. No)   -> the child's ConditionOption
        parent is "Cannot tell", or the parent is missing     -> the child keeps the model's answer
    14d ("if No to at least one of 14a, 14b, 14c"): all three "Yes" -> ConditionOption.
    Source: same paper. Built from Questions.csv only and checked on the train split
    (python evaluation/rules.py check --dataset medical).

Rule A runs first, then rule B in question order, so a parent corrected by a rule drives its children.
"""
import copy
import re
from collections import defaultdict

NUMBER = re.compile(r"\s*(\d+[a-z]\d?)\.")
CONDITION = re.compile(r"\[(?:[A-Za-z]+,\s*)?[Ii]f\s+(\d+[a-z])\s*=\s*(Yes|No)\]")
NOT_REPORTED = {"Not reported", "None reported", "No text to assess"}
P14D_PARENTS = ("14a", "14b", "14c")


def number_of(question):
    """'32b. [If 32a=No] Does ...' -> '32b'."""
    m = NUMBER.match(str(question))
    return m.group(1) if m else None


def label(item, answer):
    """The text of a single answer (None for a multi-option answer or an unusable one)."""
    if isinstance(answer, list):
        answer = answer[0] if len(answer) == 1 else None
    if isinstance(answer, int) and 1 <= answer <= len(item.options):
        return item.options[answer - 1]
    return None


def as_answer(item, option_number):
    return [option_number] if item.qtype == "multilabel" else option_number


def empty_answer(item):
    return as_answer(item, item.empty_option) if item.empty_option else None


def condition_answer(loader, item):
    """The ConditionOption of a medical question as an answer, or None."""
    row = getattr(loader, "_q", {}).get(item.item_id)
    if row is None or str(row.get("ConditionOption")) in ("nan", "None", ""):
        return None
    text = str(row["ConditionOption"])
    return as_answer(item, item.options.index(text) + 1) if text in item.options else None


def decide_child(loader, task, parent_label_of):
    """What rule B says for one conditional question, given a function number -> parent answer text.
    Returns (answer or None, reason)."""
    item, num = task.item, number_of(task.item.question)
    if num == "14d":
        labels = [parent_label_of(p) for p in P14D_PARENTS]
        if any(l == "No" for l in labels):
            return None, "condition met"
        if all(l == "Yes" for l in labels):
            return condition_answer(loader, item), "condition not met (all parents Yes)"
        return None, "parent unclear"
    m = CONDITION.search(str(item.question))
    if not m:
        return None, "not conditional"
    parent, wanted = parent_label_of(m.group(1)), m.group(2)
    if parent is None or parent == "Cannot tell":
        return None, "parent unclear"
    if parent == wanted:
        return None, "condition met"
    if parent in NOT_REPORTED:
        return empty_answer(item), f"condition not met (parent {m.group(1)}: {parent})"
    return condition_answer(loader, item), f"condition not met (parent {m.group(1)}: {parent})"


def apply_rules(dataset, loader, tasks, recs, exp="model_decides"):
    """Returns new records: final_answer after the rules, plus
    'answer_before_rules' and 'rule' (which rule changed the answer, '' if none).

    `exp` is the RULE VARIANT, not the name of the experiment the records come from:
        "model_decides" (the default, and every headline number of v1.1) — rule A fires only on a
                        question whose answer cites no sentence.
        "exp1"          ("like_paper") — rule A ALSO fires on a question the expert gave no evidence
                        for, as the dataset paper does. Only the clearly labelled "like_paper" columns
                        use this; pass it explicitly and never for any other reason.
    It is never read from the records themselves: a record of experiment 1 evaluated as
    "model_decides" must keep the model's own answer."""
    out = [copy.copy(r) for r in recs]
    for r in out:
        t = tasks[f"{r['doc_id']}|{r['item_id']}"]
        r["answer_before_rules"], r["rule"] = r["final_answer"], ""
        no_expert_evidence = exp == "exp1" and not t.gold_units
        if (no_expert_evidence or not r.get("cited_units")) and t.item.empty_option:
            new = empty_answer(t.item)
            if new != r["final_answer"]:
                r["final_answer"], r["rule"] = new, "A: no evidence"
            if no_expert_evidence:
                r["cited_units"] = []
    if dataset != "medical":
        return out
    by_doc = defaultdict(dict)
    for r in out:
        t = tasks[f"{r['doc_id']}|{r['item_id']}"]
        by_doc[r["doc_id"]].setdefault(number_of(t.item.question), (t, r))
    for r in out:
        t = tasks[f"{r['doc_id']}|{r['item_id']}"]

        def parent_label_of(num, doc=r["doc_id"]):
            hit = by_doc[doc].get(num)
            return label(hit[0].item, hit[1]["final_answer"]) if hit else None

        new, why = decide_child(loader, t, parent_label_of)
        if new is not None:
            if new != r["final_answer"]:
                r["final_answer"], r["rule"] = new, "B: " + why
            r["cited_units"] = []
    return out


def check_on_gold(loader, split="train"):
    """How often do the EXPERT answers follow rule B? (the rule is built from Questions.csv, checked here)"""
    tasks = loader.tasks(split)
    by_doc = defaultdict(dict)
    for t in tasks:
        by_doc[t.doc.doc_id].setdefault(number_of(t.item.question), t)
    fired = agree = 0
    for t in tasks:
        def parent_label_of(num, doc=t.doc.doc_id):
            p = by_doc[doc].get(num)
            return label(p.item, loader.gold_answer(p)) if p else None

        new, _ = decide_child(loader, t, parent_label_of)
        if new is not None:
            fired += 1
            gold = loader.gold_answer(t)
            agree += (sorted(new) == sorted(gold)) if isinstance(new, list) and isinstance(gold, list) else (new == gold)
    return {"split": split, "questions": len(tasks), "rule_applies": fired, "expert_agrees": agree,
            "share": round(agree / fired, 4) if fired else None}


if __name__ == "__main__":
    import argparse
    import os
    import sys
    sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    from core.io import load_config
    from data.base import load_dataset
    p = argparse.ArgumentParser()
    p.add_argument("cmd", choices=["check"])
    p.add_argument("--dataset", default="medical")
    p.add_argument("--split", default="train")
    p.add_argument("--shared", default="/content/drive/MyDrive/GradProject-shared")
    a = p.parse_args()
    print(check_on_gold(load_dataset(load_config(a.dataset), a.shared), a.split))
