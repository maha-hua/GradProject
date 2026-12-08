"""
Re-search when the evidence is insufficient (used by 3b and 5, so both search the SAME way):
the agent writes a NEW query from what it said was missing, searches again, and the new
chunks are added to the ones it already had.
"""
import prompts
from .agent import fmt_answer, fmt_cited, system_message
from .llm import Usage
from .parsing import parse_query
from retrieval import merge_chunks, new_chunks_only


def research_search(agent, task, prev, prev_chunks, other=None):
    """Returns (new_query, new_chunks_only, merged_chunks, usage)."""
    other_view = ""
    if other is not None:
        other_view = (f"ANOTHER AGENT ANSWERED: {fmt_answer(other.answer)} (evidence: {fmt_cited(other.cited)})\n"
                      f"ITS RATIONALE: {other.rationale or 'none'}\n")
    msg = prompts.load("research_query").format(
        question=task.item.question, answer=fmt_answer(prev.answer), rationale=prev.rationale or "none",
        missing=prev.missing or "not specified", other_view=other_view, doc_type=task.doc.doc_type)
    text, use = agent.llm.chat([system_message(agent.cfg), {"role": "user", "content": msg}], "research_query")
    q = parse_query(text) or prev.missing or task.item.query
    new = agent.search(task, q)
    return q, new_chunks_only(new, prev_chunks), merge_chunks(prev_chunks, new), use


def research(agent, task, prev, prev_chunks):
    """Case 3b: one agent, one extra search, then judges again with all its chunks."""
    use = Usage()
    q, new_only, merged, u = research_search(agent, task, prev, prev_chunks)
    use.add(u)
    review = prompts.load("review_research").format(own_answer=fmt_answer(prev.answer), own_cited=fmt_cited(prev.cited))
    j, u = agent.judge_chunks(task, merged, review=review, purpose="judge_after_research")
    use.add(u)
    return {"query": q, "new_chunks": new_only, "chunks": merged, "judgment": j, "usage": use}
