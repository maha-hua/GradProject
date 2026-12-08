"""
Paired comparison of two runs on the SAME questions, with a confidence interval that resamples the
INDEPENDENT UNIT of the dataset.

Questions of one document are not independent, so the bootstrap draws whole documents (with replacement)
and uses the same draw for both runs. Nor are two documents of one subject independent: the medical data
gives every clinical trial a protocol and a results paper, so the unit drawn there is the trial and both
its documents come together (`loader.cluster_of`, `draws(clusters=...)`). In the legal data every contract
is its own unit, and the draw is exactly what it was. The deciding metric is recomputed on every draw:
  medical : F1 of the dataset paper (per question, then per question group, then over groups)
  legal   : accuracy
The medical F1 is re-implemented here with matrices so that thousands of draws take seconds. It is checked
against evaluation/metrics.py on the full sample (see check_against_metrics) before any interval is trusted.
"""
import numpy as np

from evaluation import metrics as M


class Scores:
    """Per (document, question) counts of one run, as documents x questions matrices."""

    def __init__(self, dataset, loader, tasks, recs, docs=None, items=None):
        rows = []
        for r in recs:
            t = tasks.get(f"{r['doc_id']}|{r['item_id']}")
            g = loader.gold_answer(t) if t is not None else None
            if g is not None:
                rows.append((t, r["final_answer"], g))
        self.dataset = dataset
        self.docs = docs or sorted({t.doc.doc_id for t, _, _ in rows})
        self.items = items or list(dict.fromkeys(t.item.item_id for t, _, _ in rows))
        di, qi = {d: i for i, d in enumerate(self.docs)}, {q: i for i, q in enumerate(self.items)}
        shape = (len(self.docs), len(self.items))
        self.A = np.zeros(shape)                 # 1 where the question applies to the document and was answered
        self.TP, self.FP, self.FN = np.zeros(shape), np.zeros(shape), np.zeros(shape)
        self.kind, self.group = {}, {}
        for t, p, g in rows:
            if t.doc.doc_id not in di or t.item.item_id not in qi:
                continue
            i, j, it = di[t.doc.doc_id], qi[t.item.item_id], t.item
            self.A[i, j], self.kind[j], self.group[j] = 1, it.qtype, it.group or it.item_id
            pred = M.normalise(p, it)
            if it.qtype == "choice":             # micro-F1 of one answer per document = share of correct answers
                self.TP[i, j] = float(int(pred) == int(g))
            else:
                k = len(it.options)
                ps, gs = {o for o in pred if 1 <= o <= k}, {o for o in g if 1 <= o <= k}
                self.TP[i, j], self.FP[i, j], self.FN[i, j] = len(ps & gs), len(ps - gs), len(gs - ps)

    def metric(self, W):
        """The deciding metric for every row of W (draws x documents = how often each document was drawn)."""
        W = np.atleast_2d(np.asarray(W, float))
        n, tp = W @ self.A, W @ self.TP
        if self.dataset != "medical":            # accuracy over all questions
            return tp.sum(1) / n.sum(1)
        fp, fn = W @ self.FP, W @ self.FN
        with np.errstate(divide="ignore", invalid="ignore"):
            f1 = np.full(tp.shape, np.nan)
            for j, kind in self.kind.items():
                if self.A[:, j].sum() <= 1:      # the paper's code skips questions answered in one document only
                    continue
                if kind == "choice":
                    f1[:, j] = np.where(n[:, j] > 0, tp[:, j] / n[:, j], np.nan)
                else:
                    den = 2 * tp[:, j] + fp[:, j] + fn[:, j]
                    f1[:, j] = np.where(n[:, j] > 0, np.where(den > 0, 2 * tp[:, j] / den, 0.0), np.nan)
            groups = {}
            for j, g in self.group.items():
                groups.setdefault(g, []).append(j)
            per_group = np.column_stack([np.nanmean(f1[:, js], axis=1) for js in groups.values()])
            return np.nanmean(per_group, axis=1)

    def full(self):
        return float(self.metric(np.ones(len(self.docs)))[0])


def check_against_metrics(dataset, loader, tasks, recs, scores, tol=1e-9):
    """The fast metric must equal the official one on the full sample. Raises if it does not."""
    rows = [(tasks[f"{r['doc_id']}|{r['item_id']}"], r["final_answer"]) for r in recs
            if f"{r['doc_id']}|{r['item_id']}" in tasks]
    rows = [(t, p, loader.gold_answer(t)) for t, p in rows]
    rows = [x for x in rows if x[2] is not None]
    main = (M.medical_judgment(rows)[0]["F1"] if dataset == "medical" else M.legal_judgment(rows)[0]["Accuracy"])
    if abs(main - scores.full()) > tol:
        raise AssertionError(f"fast metric {scores.full():.10f} != official metric {main:.10f} ({dataset})")
    return main


def draws(n_docs, n_boot, seed, clusters=None):
    """n_boot bootstrap draws, as a matrix of counts with one column per document.

    `clusters` = one label per document, in the SAME order as the documents the Scores were built with
    (loader.cluster_of(doc_id) gives it). The draw then resamples whole clusters with replacement, and
    every document of a drawn cluster comes with it, so a cluster is never split. The bootstrap assumes
    the units it draws are independent: in the medical data a clinical trial contributes two documents
    (its protocol and its results paper) which are strongly correlated, so drawing the 40 documents
    independently treats 20 trials as 40 sources of evidence and returns an interval that is too narrow.

    Without `clusters` every document is its own cluster, which is right for a dataset of independent
    documents such as the legal one, and is what this function did before."""
    rng = np.random.default_rng(seed)
    if clusters is None:
        groups = [[i] for i in range(n_docs)]
    else:
        if len(clusters) != n_docs:
            raise ValueError(f"clusters has {len(clusters)} labels for {n_docs} documents")
        by = {}
        for i, c in enumerate(clusters):
            by.setdefault(c, []).append(i)
        groups = list(by.values())                 # dicts keep insertion order, so the draw is reproducible
    W = np.zeros((n_boot, n_docs))
    idx = rng.integers(0, len(groups), size=(n_boot, len(groups)))
    for b in range(n_boot):
        for g in idx[b]:
            for j in groups[g]:
                W[b, j] += 1
    return W


def clusters_of(loader, docs):
    """The independent unit of every document, for draws(). None when they are all independent already,
    so that the interval of such a dataset is bit-for-bit what it was before."""
    labels = [loader.cluster_of(d) for d in docs]
    return None if len(set(labels)) == len(labels) else labels


def interval(values, level=0.95):
    lo, hi = np.nanpercentile(values, [100 * (1 - level) / 2, 100 * (1 + level) / 2])
    return float(lo), float(hi)


def compare(a, b, W, level=0.95):
    """b minus a on the deciding metric, with its interval. a and b must share documents and questions."""
    d = b.metric(W) - a.metric(W)
    lo, hi = interval(d, level)
    diff = b.full() - a.full()
    verdict = "b_better" if lo > 0 else "a_better" if hi < 0 else "same"
    return {"a": a.full(), "b": b.full(), "diff": diff, "lo": lo, "hi": hi, "verdict": verdict}
