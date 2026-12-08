"""
CASE 3 — Single agent + RAG (one search).
This IS Stage A: each agent's own query -> search -> judge. No new model calls here:
the Stage A records are copied as the case-3 results, one variant per agent (both models).
"""
from core.context import make_record, usage_from_json
from core.io import load_stage_a
from agents.llm import Usage
from agents.stage_a_utils import judgment_from_dict

EXP = "exp3"
NEEDS_STAGE_A = True


def build(ctx, split):
    out = []
    for name in ctx.agent_names:
        sa = load_stage_a(ctx.stage_root, ctx.cfg["dataset"], split, name)

        def fn(task, sa=sa, name=name):
            rec = sa[task.key]
            j = judgment_from_dict(rec["trace"]["judgment"])
            return make_record(ctx, task, EXP, {"single": name}, j.answer, j.cited, "single",
                               rec["trace"], Usage(), reused=usage_from_json(rec), t0=None)
        out.append((name, fn))
    return out
