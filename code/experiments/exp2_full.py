"""
CASE 2 — Single agent + the FULL document (no RAG).
Question: do we need RAG at all, or is the whole document enough?
Every document fits in the context window (longest medical paper ~22k tokens, longest contract ~13.5k),
so nothing is ever truncated.  Model: cfg.best_single.
"""
import time

from agents.agent import call_judge, judgment_dict
from core.context import make_record
from retrieval import render_document

EXP = "exp2"
NEEDS_STAGE_A = False


def build(ctx, split):
    name = ctx.best
    llm = ctx.llms[name]

    def fn(task):
        t0 = time.time()
        uids = {u.uid for u in task.doc.units}
        j, use = call_judge(llm, ctx.cfg, task, render_document(task.doc), uids)
        trace = {"judgment": judgment_dict(j), "coverage_ratio": 1.0}
        return make_record(ctx, task, EXP, {"single": name}, j.answer, j.cited, "fulldoc", trace, use, t0=t0)

    return [(name, fn)]
