"""
STEP 1 — the judging task of experiment 1 (expert evidence), for one model setting and one prompt.

- A question WITH expert evidence    : the model sees the expert's sentences only.
- A question WITHOUT expert evidence : the model sees the passages of the v1.0 search (fixed question query).
  The passages are the same for every variant (searched once and kept), so the variants differ only in
  the model and the prompt.
Records are saved as experiment "exp1", so the usual evaluation and Excel code read them unchanged.
"""
import threading
import time
from types import SimpleNamespace

from agents.agent import call_judge, judgment_dict
from core.context import make_record
from retrieval import chunk_uids, render_chunks, render_units

EXP = "exp1"


class SharedSearch:
    """The search result of each question without expert evidence, computed once and re-used by all variants."""

    def __init__(self, retriever):
        self.retriever, self.kept, self.lock = retriever, {}, threading.Lock()

    def get(self, task):
        with self.lock:
            if task.key not in self.kept:
                self.kept[task.key] = self.retriever.retrieve(task.doc, task.item.query)
            return self.kept[task.key]


def make_fn(cfg, llm, search, variant, spent=None, cap=None):
    """fn(task) -> record. `spent` = {"usd": float} shared by the whole run; the run stops at `cap`."""
    ctx = SimpleNamespace(cfg=cfg)
    budget = threading.Lock()    # every worker thread shares `spent`: += is not atomic, so the cap could be passed

    def fn(task):
        if cap is not None and spent is not None:
            with budget:
                over = spent["usd"] >= cap
            if over:
                raise RuntimeError(f"cost cap reached (${cap}): raise cost_cap_usd in the step file to continue")
        t0 = time.time()
        if task.gold_units:
            shown = sorted(task.gold_units)
            context, path = render_units(task.doc, shown), "gold"
        else:
            chunks = search.get(task)
            shown = chunk_uids(chunks)
            context, path = render_chunks(chunks), "no_gold_retrieved"
        j, use = call_judge(llm, cfg, task, context, set(shown))
        if spent is not None:
            with budget:
                spent["usd"] += use.cost_usd
        limit = llm.spec.get("max_tokens", llm.max_tokens)
        trace = {"gold_available": bool(task.gold_units), "shown_uids": shown, "judgment": judgment_dict(j),
                 "coverage_ratio": round(len(shown) / max(1, len(task.doc.units)), 3),
                 "variant": variant, "judge_prompt": cfg.get("judge_prompt", "judge"),
                 "hit_token_limit": any(c["out"] >= limit for c in use.log)}
        return make_record(ctx, task, EXP, {"single": llm.key}, j.answer, j.cited, path, trace, use, t0=t0)

    return fn
