"""
Revision round (cases 4 and 5): each agent sees the other agent's answer, evidence and
rationale, and re-judges using the passages BOTH agents collected.
Case 5 sets allow_research=True: before revising, each agent may search once more.
"""
import prompts
from .agent import fmt_answer, fmt_cited
from .llm import Usage
from .research import merge_chunks, research_search


def revise(agent, task, own, other, shared_chunks, research_note=""):
    review = prompts.load("review_revision").format(
        own_answer=fmt_answer(own.answer), own_cited=fmt_cited(own.cited),
        other_answer=fmt_answer(other.answer), other_cited=fmt_cited(other.cited),
        other_rationale=other.rationale or "none", research_note=research_note)
    return agent.judge_chunks(task, shared_chunks, review=review, purpose="revise")


def revision_round(agents, task, js, chunks_by_agent, allow_research=False):
    """agents=[A,B], js=[jA,jB], chunks_by_agent=[cA,cB]. Returns (new judgments, trace, usage, shared chunks)."""
    use, trace = Usage(), {}
    shared = merge_chunks(*chunks_by_agent)
    per_agent_chunks = [shared, shared]
    if allow_research:
        per_agent_chunks = []
        for i, ag in enumerate(agents):
            q, new_only, _, u = research_search(ag, task, js[i], chunks_by_agent[i], other=js[1 - i])
            use.add(u)
            trace[f"{ag.name}_research_query"] = q
            trace[f"{ag.name}_research_new_uids"] = sorted({x for c in new_only for x in c["ids"]})
            per_agent_chunks.append(merge_chunks(shared, new_only))
    new = []
    for i, ag in enumerate(agents):
        note = " plus the passages from your new search" if allow_research else ""
        j, u = revise(ag, task, js[i], js[1 - i], per_agent_chunks[i], note)
        use.add(u)
        new.append(j)
    shared_all = merge_chunks(*per_agent_chunks)
    return new, trace, use, shared_all
