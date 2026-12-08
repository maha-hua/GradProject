"""
CASE 3b — Single agent that can search again.
Starts from the agent's Stage A answer. If the answer needs more evidence (the SAME rule as 4 and 5,
agents/stage_a_utils.needs_more_evidence: unparsable, model says insufficient, no evidence cited, or the
item is claimed absent), it writes a new query, searches once more, and judges again with all its chunks.
Otherwise its Stage A answer is kept.
Question: does a second search help, WITHOUT a second agent?   Model: cfg.best_single.
"""
import time

from agents.agent import judgment_dict
from core.context import make_record, usage_from_json
from core.io import load_stage_a
from agents.llm import Usage
from agents.research import research
from retrieval import chunk_uids
from agents.stage_a_utils import needs_more_evidence, stage_a_view

EXP = "exp3b"
NEEDS_STAGE_A = True


def build(ctx, split):
    name = ctx.best
    agent = ctx.agents[name]
    sa = load_stage_a(ctx.stage_root, ctx.cfg["dataset"], split, name)

    def fn(task):
        t0 = time.time()
        rec = sa[task.key]
        j, chunks, q = stage_a_view(ctx, rec, task)
        reason = needs_more_evidence(j, task.item)
        trace = {"query": q, "initial": judgment_dict(j), "retrieved_uids": chunk_uids(chunks), "trigger": reason}
        if reason is None:
            trace["coverage_ratio"] = round(len(trace["retrieved_uids"]) / max(1, len(task.doc.units)), 3)
            return make_record(ctx, task, EXP, {"single": name}, j.answer, j.cited, "sufficient_kept", trace,
                               Usage(), reused=usage_from_json(rec), t0=t0)
        r = research(agent, task, j, chunks)
        jf = r["judgment"]
        trace.update({"research_query": r["query"], "new_uids": chunk_uids(r["new_chunks"]),
                      "final_uids": chunk_uids(r["chunks"]), "final": judgment_dict(jf),
                      "coverage_ratio": round(len(chunk_uids(r["chunks"])) / max(1, len(task.doc.units)), 3)})
        return make_record(ctx, task, EXP, {"single": name}, jf.answer, jf.cited, "research", trace,
                           r["usage"], reused=usage_from_json(rec), t0=t0)

    return [(name, fn)]
