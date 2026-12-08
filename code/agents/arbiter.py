"""The arbiter (a third model family) resolves what the revision round did not."""
import prompts
from .agent import call_judge, fmt_answer, fmt_cited
from retrieval import chunk_uids, render_chunks


def arbitrate(llm, cfg, task, ja, jb, chunks):
    review = prompts.load("review_arbiter").format(
        a=fmt_answer(ja.answer), ca=fmt_cited(ja.cited), ra=ja.rationale or "none",
        b=fmt_answer(jb.answer), cb=fmt_cited(jb.cited), rb=jb.rationale or "none")
    return call_judge(llm, cfg, task, render_chunks(chunks), set(chunk_uids(chunks)), review, "arbiter")
