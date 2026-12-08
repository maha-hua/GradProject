"""
STEP 2 — writing the search queries. One model ("writer") writes the query of one question with one query prompt.
Nothing is searched here and no question is answered: the output is the query text and its cost.

  current     prompts/query.txt             one query, the model sees the question only (v1.0)
  options     prompts/query_options.txt     one query, the model also sees the answer options
  per_option  prompts/query_per_option.txt  one query per answer option (the "absent" option is left out)
"""
import re
import threading
import time

import prompts
from agents.agent import system_message

_QUERY_LINE = re.compile(r"^\s*Query\s*\d*\s*:\s*(.+?)\s*$", re.I | re.M)


def search_options(item):
    """The options a per-option query is written for: all of them except the one that means 'not reported'."""
    opts = [(i, o) for i, o in enumerate(item.options, 1) if i != item.empty_option]
    return opts or list(enumerate(item.options, 1))


def build_prompt(kind, file, task):
    it = task.item
    common = {"doc_type": task.doc.doc_type, "question": it.question, "instruction": it.instruction or "None"}
    if kind == "current":
        return prompts.load(file).format(**common)
    if kind == "options":
        return prompts.load(file).format(options="\n".join(f"{i}. {o}" for i, o in enumerate(it.options, 1)), **common)
    if kind == "per_option":
        opts = search_options(it)
        return prompts.load(file).format(
            options="\n".join(f"{n}. {o}" for n, (_, o) in enumerate(opts, 1)),
            reply_lines="\n".join(f"Query {n}: <search query for option {n}>" for n in range(1, len(opts) + 1)), **common)
    raise ValueError(f"unknown query prompt kind: {kind}")


def parse_queries(text, max_queries):
    """Every 'Query: ...' / 'Query 2: ...' line, without quotes, without repeats, at most `max_queries`."""
    out = []
    for q in _QUERY_LINE.findall(text or ""):
        q = q.strip().strip('"').strip()
        if q and not q.startswith("<") and q not in out:
            out.append(q[:300])
    return out[:max_queries]


def make_fn(cfg, llm, writer, prompt_name, kind, file, spent=None, cap=None):
    """fn(task) -> one saved line. `spent` = {"usd": float} shared by the whole step; the run stops at `cap`."""
    budget = threading.Lock()    # every worker thread shares `spent`: += is not atomic, so the cap could be passed

    def fn(task):
        if cap is not None and spent is not None:
            with budget:
                over = spent["usd"] >= cap
            if over:
                raise RuntimeError(f"cost cap reached (${cap}): raise cost_cap_usd in the step file to continue")
        t0 = time.time()
        text, use = llm.chat([system_message(cfg), {"role": "user", "content": build_prompt(kind, file, task)}], "query")
        if spent is not None:
            with budget:
                spent["usd"] += use.cost_usd
        n = len(search_options(task.item)) if kind == "per_option" else 1
        queries = parse_queries(text, n)
        fallback = not queries
        if fallback:                                              # same fallback as v1.0: the fixed item query
            queries = [task.item.query]
        limit = llm.spec.get("max_tokens", llm.max_tokens)
        return {"dataset": task.dataset, "doc_id": task.doc.doc_id, "item_id": task.item.item_id, "writer": writer,
                "query_prompt": prompt_name, "queries": queries, "n_expected": n, "fallback": fallback, "raw": text,
                "in_tokens": use.in_tokens, "out_tokens": use.out_tokens, "cost_usd": use.cost_usd,
                "hit_token_limit": any(c["out"] >= limit for c in use.log), "calls": use.log,
                "latency_s": round(time.time() - t0, 2), "version": cfg.get("version"), "config_hash": cfg.get("config_hash")}

    return fn
