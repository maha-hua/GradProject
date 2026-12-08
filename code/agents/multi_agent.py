"""
The two-agent procedure shared by case 4 (allow_research=False) and case 5 (allow_research=True).
Both start from the SAME Stage A answers, so the only difference between 4 and 5 is the extra search.

  1. Stage A answers of agent A and agent B (re-used, not re-run)
  2. If they agree AND neither needs more evidence (stage_a_utils.needs_more_evidence) -> done ("agreed")
  3. Otherwise one revision round, with the passages BOTH agents collected
     (case 5: each agent first searches once more)
  4. Still disagree -> the arbiter decides ("arbiter")
"""
from .arbiter import arbitrate
from .llm import Usage
from .research import merge_chunks
from .revision import revision_round
from retrieval import chunk_uids
from .stage_a_utils import needs_more_evidence, same_answer, stage_a_view


def run_multi(ctx, task, rec_a, rec_b, allow_research):
    names = ctx.agent_names
    agents = [ctx.agents[n] for n in names]
    jA, cA, qA = stage_a_view(ctx, rec_a, task)
    jB, cB, qB = stage_a_view(ctx, rec_b, task)
    use = Usage()
    trace = {"queries": {names[0]: qA, names[1]: qB},
             "retrieved_uids": {names[0]: chunk_uids(cA), names[1]: chunk_uids(cB)},
             "initial": {names[0]: {"answer": jA.answer, "cited": jA.cited, "sufficient": jA.sufficient},
                         names[1]: {"answer": jB.answer, "cited": jB.cited, "sufficient": jB.sufficient}}}
    union = merge_chunks(cA, cB)
    trace["union_uids"] = chunk_uids(union)
    trace["coverage_ratio"] = round(len(trace["union_uids"]) / max(1, len(task.doc.units)), 3)

    need = [needs_more_evidence(jA, task.item), needs_more_evidence(jB, task.item)]
    disagree = not same_answer(jA.answer, jB.answer)
    trace["trigger"] = "disagree" if disagree else (need[0] or need[1])
    if not trace["trigger"]:
        return jA.answer, sorted(set(jA.cited) | set(jB.cited)), "agreed", trace, use

    (nA, nB), rtrace, u, shared = revision_round(agents, task, [jA, jB], [cA, cB], allow_research)
    use.add(u)
    trace.update(rtrace)
    trace["revised"] = {names[0]: {"answer": nA.answer, "cited": nA.cited, "rationale": nA.rationale},
                        names[1]: {"answer": nB.answer, "cited": nB.cited, "rationale": nB.rationale}}
    trace["shared_uids"] = chunk_uids(shared)
    trace["coverage_ratio"] = round(len(trace["shared_uids"]) / max(1, len(task.doc.units)), 3)
    if same_answer(nA.answer, nB.answer):
        return nA.answer, sorted(set(nA.cited) | set(nB.cited)), "revised", trace, use

    jr, u = arbitrate(ctx.llms[ctx.cfg["arbiter"]], ctx.cfg, task, nA, nB, shared)
    use.add(u)
    trace["arbiter"] = {"answer": jr.answer, "cited": jr.cited, "rationale": jr.rationale}
    final = jr.answer if jr.answer is not None else (nA.answer if nA.answer is not None else nB.answer)
    return final, jr.cited, "arbiter", trace, use
