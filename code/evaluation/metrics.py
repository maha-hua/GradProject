"""
All metric functions (one implementation for every experiment).

Judgment
  medical : the dataset's own protocol (Jiang et al., Evaluation.ipynb) — per question: choice ->
            micro-F1 / accuracy / Gwet's AC1 / micro sensitivity & specificity; multilabel -> micro-F1 over
            one-hot options + per-option metrics; sub-questions grouped by the prefix before "__",
            averaged per group, then over groups.
  legal   : accuracy (the published ContractNLI metric), macro-F1, per-class F1, Gwet's AC1.
  both    : exact-match accuracy per task (used for the paired statistical tests).
Evidence  (vs expert units)
  retrieval hit rate / recall / full coverage, cited precision / recall / F1,
  correct abstention (no gold evidence -> cites nothing), joint accuracy (correct AND cites >=1 gold unit).
"""
from collections import defaultdict

import numpy as np
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score, multilabel_confusion_matrix


def gwet_ac1(a, b):
    a, b = list(a), list(b)
    cats = sorted(set(a) | set(b))
    n = len(a)
    if n == 0:
        return float("nan")
    pa = sum(x == y for x, y in zip(a, b)) / n
    if len(cats) < 2:
        return 1.0 if pa == 1 else float("nan")
    pi = {k: (a.count(k) + b.count(k)) / (2 * n) for k in cats}
    pe = sum(p * (1 - p) for p in pi.values()) / (len(cats) - 1)
    return (pa - pe) / (1 - pe) if pe != 1 else float("nan")


def normalise(pred, item):
    """Unparsable answer (None) -> the item's empty option, as in the original pipeline."""
    if pred is None:
        e = item.empty_option or 1
        return e if item.qtype == "choice" else [e]
    if item.qtype == "choice":
        return pred[0] if isinstance(pred, list) else int(pred)
    return sorted(pred) if isinstance(pred, list) else [int(pred)]


def is_correct(pred, gold, item):
    p = normalise(pred, item)
    if item.qtype == "choice":
        return int(p) == int(gold)
    return sorted(p) == sorted(gold)


# ------------------------------------------------------------------ judgment
def medical_judgment(rows):
    """rows: list of (task, pred, gold). Jiang et al. protocol."""
    by_q = defaultdict(list)
    for t, p, g in rows:
        if g is not None:
            by_q[t.item.item_id].append((t, p, g))
    f1, acc, gw, sens, spec = (defaultdict(list) for _ in range(5))
    for qi, rs in by_q.items():
        if len(rs) <= 1:
            continue
        item = rs[0][0].item
        grp = item.group
        if item.qtype == "choice":
            truth = np.array([int(g) for _, _, g in rs])
            pred = np.array([int(normalise(p, item)) for _, p, _ in rs])
            f1[grp].append(f1_score(truth, pred, average="micro"))
            acc[grp].append(accuracy_score(truth, pred))
            gw[grp].append(gwet_ac1(truth, pred))
            mcm = multilabel_confusion_matrix(truth, pred)
            TN, FP, FN, TP = mcm[:, 0, 0].sum(), mcm[:, 0, 1].sum(), mcm[:, 1, 0].sum(), mcm[:, 1, 1].sum()
            sens[grp].append(TP / (TP + FN) if TP + FN else np.nan)
            spec[grp].append(TN / (TN + FP) if TN + FP else np.nan)
        else:
            k = len(item.options)
            truth = np.zeros((len(rs), k), int)
            prd = np.zeros((len(rs), k), int)
            for i, (_, p, g) in enumerate(rs):
                for o in g:
                    if 1 <= o <= k:
                        truth[i, o - 1] = 1
                for o in normalise(p, item):
                    if 1 <= o <= k:
                        prd[i, o - 1] = 1
            f1[grp].append(f1_score(truth, prd, average="micro", zero_division=0))
            for c in range(k):
                acc[grp].append(accuracy_score(truth[:, c], prd[:, c]))
                gw[grp].append(gwet_ac1(truth[:, c], prd[:, c]))
                tn, fp, fn, tp = confusion_matrix(truth[:, c], prd[:, c], labels=[0, 1]).ravel()
                # A column with positives but tp == 0 scores 0.0; it is not dropped. Dropping it
                # (the old "and tp") deleted the worst cases and pushed the mean up.
                if tp + fn:
                    sens[grp].append(tp / (tp + fn))
                if tn + fp:
                    spec[grp].append(tn / (tn + fp))
    m = lambda d: float(np.nanmean([np.nanmean(v) for v in d.values()])) if d else float("nan")
    return {"F1": m(f1), "Accuracy": m(acc), "Gwet_AC1": m(gw), "Sensitivity": m(sens), "Specificity": m(spec),
            "n_item_groups": len(f1)}, {k: float(np.mean(v)) for k, v in f1.items()}


def legal_judgment(rows):
    truth = [int(g) for t, p, g in rows]
    pred = [int(normalise(p, t.item)) for t, p, g in rows]
    if not truth:
        return {}, {}
    labels = [1, 2, 3]
    per = f1_score(truth, pred, labels=labels, average=None, zero_division=0)
    per_hyp = defaultdict(list)
    for (t, _, _), a, b in zip(rows, truth, pred):
        per_hyp[t.item.item_id].append(a == b)
    return {"Accuracy": accuracy_score(truth, pred), "Macro_F1": f1_score(truth, pred, labels=labels, average="macro",
                                                                          zero_division=0),
            "F1_Entailment": per[0], "F1_Contradiction": per[1], "F1_NotMentioned": per[2],
            "Gwet_AC1": gwet_ac1(truth, pred)}, {k: float(np.mean(v)) for k, v in per_hyp.items()}


# ------------------------------------------------------------------ evidence
def retrieved_set(rec):
    tr = rec["trace"]
    for key in ("final_uids", "shared_uids", "union_uids", "retrieved_uids", "shown_uids"):
        v = tr.get(key)
        if isinstance(v, list):
            return set(v)
    return None


def evidence(rows):
    """rows: list of (task, record, correct)."""
    tp = fp = fn = 0
    hits, recall_num, recall_den, full, abst, joint = [], 0, 0, [], [], []
    for t, r, ok in rows:
        gold, cited = set(t.gold_units), set(r["cited_units"])
        ret = retrieved_set(r) if r["exp"] not in ("exp1", "exp2") else None
        if gold:
            tp += len(gold & cited); fp += len(cited - gold); fn += len(gold - cited)
            if ret is not None:
                hits.append(bool(gold & ret)); full.append(gold <= ret)
                recall_num += len(gold & ret); recall_den += len(gold)
            if t.item.qtype == "choice":
                joint.append(ok and bool(gold & cited))
        else:
            fp += len(cited)
            abst.append(len(cited) == 0)
    P = tp / (tp + fp) if tp + fp else float("nan")
    R = tp / (tp + fn) if tp + fn else float("nan")
    rnd = lambda x: None if x is None else round(float(x), 4)
    return {"retrieval_hit_rate": rnd(np.mean(hits)) if hits else None,
            "retrieval_recall": rnd(recall_num / recall_den) if recall_den else None,
            "retrieval_full_coverage": rnd(np.mean(full)) if full else None,
            "cited_precision": rnd(P), "cited_recall": rnd(R),
            "cited_F1": rnd(2 * P * R / (P + R)) if P == P and R == R and P + R else 0.0,
            "correct_abstention": rnd(np.mean(abst)) if abst else None,
            "joint_accuracy_choice": rnd(np.mean(joint)) if joint else None}


def coverage_vs_correct(rows):
    """2x2: did the search bring ALL the expert evidence? x was the answer correct? (items with gold only)"""
    table = {"full_correct": 0, "full_wrong": 0, "partial_correct": 0, "partial_wrong": 0}
    for t, r, ok in rows:
        gold, ret = set(t.gold_units), retrieved_set(r)
        if not gold or ret is None or r["exp"] in ("exp1", "exp2"):
            continue
        k = ("full" if gold <= ret else "partial") + ("_correct" if ok else "_wrong")
        table[k] += 1
    return table
