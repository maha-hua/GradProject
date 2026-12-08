"""
CASE 4 — Two agents, one search each (no re-search).
Stage A answers of both agents -> if they disagree or one says "insufficient": one revision round
with the passages both collected -> still disagree: the arbiter.   (logic: agents/multi_agent.py)
"""
import time

from core.context import make_record, usage_from_json
from core.io import load_stage_a
from agents.multi_agent import run_multi

EXP = "exp4"
NEEDS_STAGE_A = True
ALLOW_RESEARCH = False


def build(ctx, split):
    a, b = ctx.agent_names
    sa = {n: load_stage_a(ctx.stage_root, ctx.cfg["dataset"], split, n) for n in (a, b)}
    models = {"agent_a": a, "agent_b": b, "arbiter": ctx.cfg["arbiter"]}

    def fn(task):
        t0 = time.time()
        ra, rb = sa[a][task.key], sa[b][task.key]
        final, cited, path, trace, use = run_multi(ctx, task, ra, rb, ALLOW_RESEARCH)
        reused = usage_from_json(ra).add(usage_from_json(rb))
        return make_record(ctx, task, EXP, models, final, cited, path, trace, use, reused=reused, t0=t0)

    return [("multi", fn)]
