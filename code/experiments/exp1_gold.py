"""
CASE 1 — Single agent + expert (gold) evidence.
Question: can the model judge correctly when it is GIVEN the right evidence? (upper bound of judging)
Expert evidence = the annotated units (medical: SPIRIT-CONSORT-TM sentence labels; legal: ContractNLI spans),
i.e. the SAME definition used to score retrieval and citations, so cases 1 and 3 are directly comparable.

- Items WITH expert evidence  : the model sees only the gold units.
- Items WITHOUT expert evidence (Not reported / NotMentioned): an empty text would leak the answer,
  so the model sees the top-k chunks retrieved with the FIXED item query (not evidence).
  evaluate.py reports this case twice: all items, and items with gold evidence only.
Model: cfg.best_single.
"""
import time

from agents.agent import call_judge, judgment_dict
from core.context import make_record
from retrieval import chunk_uids, render_chunks, render_units

EXP = "exp1"
NEEDS_STAGE_A = False


def build(ctx, split):
    name = ctx.best
    llm = ctx.llms[name]

    def fn(task):
        t0 = time.time()
        if task.gold_units:
            shown = sorted(task.gold_units)
            context, path = render_units(task.doc, shown), "gold"
        else:
            chunks = ctx.retriever.retrieve(task.doc, task.item.query)
            shown = chunk_uids(chunks)
            context, path = render_chunks(chunks), "no_gold_retrieved"
        j, use = call_judge(llm, ctx.cfg, task, context, set(shown))
        trace = {"gold_available": bool(task.gold_units), "shown_uids": shown, "judgment": judgment_dict(j),
                 "coverage_ratio": round(len(shown) / max(1, len(task.doc.units)), 3)}
        return make_record(ctx, task, EXP, {"single": name}, j.answer, j.cited, path, trace, use, t0=t0)

    return [(name, fn)]
