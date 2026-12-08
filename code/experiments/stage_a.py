"""
STAGE A — the initial answers of each agent (run ONCE, saved, re-used by 3, 3b, 4 and 5).
For every task, each agent independently: writes its own query -> searches -> judges.
Output: results/stage_a/{dataset}/{split}/{agent}.jsonl
"""
import time

from agents.agent import judgment_dict
from core.context import make_record
from core.io import chunks_to_json
from retrieval import chunk_uids

EXP = "stage_a"


def make_fn(ctx, agent_name):
    agent = ctx.agents[agent_name]

    def fn(task):
        t0 = time.time()
        r = agent.initial(task)
        j = r["judgment"]
        uids = chunk_uids(r["chunks"])
        trace = {"agent": agent_name, "query": r["query"], "query_list": r["queries"],
                 "query_source": r["query_source"],
                 "query_prompt": (ctx.cfg.get("query_prompt") or {}).get("file", "query"),
                 "chunks": chunks_to_json(r["chunks"]),
                 "retrieved_uids": uids, "judgment": judgment_dict(j),
                 "coverage_ratio": round(len(uids) / max(1, len(task.doc.units)), 3)}
        return make_record(ctx, task, EXP, {"single": agent_name}, j.answer, j.cited, "single", trace,
                           r["usage"], t0=t0)
    return fn
