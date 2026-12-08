"""
STEP 3 — one question answered with one search method: query -> search -> judge.

The query is Qwen's own. When Step 2 already saved it (questions with expert evidence), it is re-used and its
cost is counted as re-used; otherwise it is written now with the same query prompt.
Records are saved as experiment "exp3" (single agent + search), so the usual evaluation, the fixed rules and the
Excel code read them unchanged.
"""
import threading
import time
from types import SimpleNamespace

from agents.agent import call_judge, judgment_dict, system_message
from agents.llm import Usage
from core.context import make_record
from core.io import chunks_to_json
from experiments import step2_queries as Q
from retrieval import chunk_uids, render_chunks

EXP = "exp3"


def make_fn(cfg, llm, retriever, variant, prompt_name, kind, file, saved_queries, spent=None, cap=None):
    """fn(task) -> record. `saved_queries` = {question key: line saved by Step 2}. The run stops at `cap`."""
    ctx = SimpleNamespace(cfg=cfg)
    budget = threading.Lock()    # every worker thread shares `spent`: += is not atomic, so the cap could be passed

    def fn(task):
        if cap is not None and spent is not None:
            with budget:
                over = spent["usd"] >= cap
            if over:
                raise RuntimeError(f"cost cap reached (${cap}): raise cost_cap_usd in the step file to continue")
        t0, use, reused = time.time(), Usage(), Usage()
        old = saved_queries.get(task.key)
        if old:
            queries, source = list(old["queries"]), "step2"
            reused = Usage(calls=1, in_tokens=old["in_tokens"], out_tokens=old["out_tokens"], cost_usd=old["cost_usd"])
        else:
            text, u = llm.chat([system_message(cfg), {"role": "user", "content": Q.build_prompt(kind, file, task)}], "query")
            use.add(u)
            n = len(Q.search_options(task.item)) if kind == "per_option" else 1
            queries, source = Q.parse_queries(text, n), "written_now"
            if not queries:                                           # same fallback as v1.0: the fixed item query
                queries, source = [task.item.query], "fallback_fixed_query"
        chunks = retriever.retrieve_multi(task.doc, queries)["chunks"]
        shown = chunk_uids(chunks)
        j, u = call_judge(llm, cfg, task, render_chunks(chunks), set(shown))
        use.add(u)
        if spent is not None:
            with budget:
                spent["usd"] += use.cost_usd
        limit = llm.spec.get("max_tokens", llm.max_tokens)
        trace = {"variant": variant, "query": " | ".join(queries), "query_list": queries, "query_prompt": prompt_name,
                 "query_source": source, "chunks": chunks_to_json(chunks), "retrieved_uids": shown,
                 "judgment": judgment_dict(j), "coverage_ratio": round(len(shown) / max(1, len(task.doc.units)), 3),
                 "judge_prompt": cfg.get("judge_prompt", "judge"),
                 "hit_token_limit": any(c["out"] >= limit for c in use.log)}
        return make_record(ctx, task, EXP, {"single": llm.key}, j.answer, j.cited, "single", trace, use,
                           reused=reused, t0=t0)

    return fn
