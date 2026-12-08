"""
An agent = one model + the shared prompts + the shared retriever.

  formulate_queries(task)      -> the agent writes its OWN search query (independent search)
  search(task, query)          -> top-k chunks from the shared retriever
  judge(task, context, ...)    -> answer + evidence + sufficient + missing  (SAME prompt in every case;
                                  only the TEXT given to the model changes between experiments)
"""
import prompts
from .llm import Usage
from .parsing import parse_judgment, parse_query
from retrieval import chunk_uids, render_chunks


def response_format(item):
    if item.qtype == "choice":
        return "one number from the OPTIONS"
    return "a Python list with the number(s) from the OPTIONS, e.g. [1, 3]"


def fmt_answer(a):
    return "unparsable" if a is None else str(a)


def fmt_cited(c):
    return "[" + ", ".join(f"S{i}" for i in c) + "]" if c else "[none]"


def system_message(cfg):
    return {"role": "system", "content": prompts.load("system").format(persona=cfg["domain"]["persona"].strip())}


def judge_messages(cfg, task, context, review=""):
    it = task.item
    user = prompts.load(cfg.get("judge_prompt", "judge")).format(      # which judge prompt: set per run, default judge.txt
        general_instruction=cfg["domain"]["general_instruction"].strip(), doc_type=task.doc.doc_type,
        context=context, question=it.question, instruction=it.instruction or "None",
        options="\n".join(f"{i}. {o}" for i, o in enumerate(it.options, 1)),
        review=review, response_format=response_format(it))
    return [system_message(cfg), {"role": "user", "content": user}]


def call_judge(llm, cfg, task, context, valid_uids, review="", purpose="judge"):
    """One judge call; if the answer line cannot be parsed, ask once more for the format."""
    msgs = judge_messages(cfg, task, context, review)
    text, use = llm.chat(msgs, purpose)
    j = parse_judgment(text, task.item, valid_uids)
    if j.answer is None:
        retry = msgs + [{"role": "assistant", "content": text},
                        {"role": "user", "content": "Your reply was not in the required format. Reply again with "
                                                    "exactly the five lines: Rationale, Evidence, Sufficient, Missing, Answer."}]
        text2, use2 = llm.chat(retry, purpose + "_format_retry")
        use.add(use2)
        j2 = parse_judgment(text2, task.item, valid_uids)
        if j2.answer is not None:
            j = j2
        j.raw = text + "\n[format retry]\n" + text2
    return j, use


def judgment_dict(j):
    return {"answer": j.answer, "cited": j.cited, "sufficient": j.sufficient, "missing": j.missing,
            "rationale": j.rationale, "raw": j.raw}


class Agent:
    def __init__(self, name, llm, cfg, retriever):
        self.name, self.llm, self.cfg, self.retriever = name, llm, cfg, retriever

    def formulate_query(self, task):
        """The v1.0 query: the model sees the question only (prompts/query.txt).
        Returns (query, usage, written) where `written` is False when the reply gave nothing usable and the
        fixed item query was used instead. The parsing itself is left exactly as v1.0 wrote it, so that the
        frozen v1.0 comparison of Step 0 keeps reproducing: only the reporting of the fallback is new."""
        it = task.item
        text, use = self.llm.chat([system_message(self.cfg), {"role": "user", "content": prompts.load("query").format(
            doc_type=task.doc.doc_type, question=it.question, instruction=it.instruction or "None")}], "query")
        parsed = parse_query(text)
        return (parsed or it.query), use, bool(parsed)   # fallback: the fixed item query

    def formulate_queries(self, task):
        """The agent's own search query, as a list. Which query prompt is used is a setting (`query_prompt` =
        {file, kind}, written by the final test from the chosen search). Without that setting it is the v1.0
        prompt, unchanged. With it, the query is written exactly as in Steps 2 and 3 (experiments/step2_queries.py).
        Returns (queries, usage, source)."""
        qp = self.cfg.get("query_prompt") or {}
        kind, file = qp.get("kind", "current"), qp.get("file", "query")
        if kind == "current" and file == "query":
            q, use, written = self.formulate_query(task)
            # the old path used to report "written_now" even when it had fallen back to the fixed query
            return [q], use, "written_now" if written else "fallback_fixed_query"
        from experiments import step2_queries as Q      # imported here: that file imports this one
        text, use = self.llm.chat([system_message(self.cfg),
                                   {"role": "user", "content": Q.build_prompt(kind, file, task)}], "query")
        n = len(Q.search_options(task.item)) if kind == "per_option" else 1
        queries = Q.parse_queries(text, n)
        if queries:
            return queries, use, "written_now"
        return [task.item.query], use, "fallback_fixed_query"   # same fallback as v1.0: the fixed item query

    def search(self, task, query, k=None):
        return self.retriever.retrieve(task.doc, query, k)

    def judge_chunks(self, task, chunks, review="", purpose="judge"):
        return call_judge(self.llm, self.cfg, task, render_chunks(chunks), set(chunk_uids(chunks)), review, purpose)

    def initial(self, task):
        """Stage A for one task: own query -> own search -> judge."""
        use = Usage()
        queries, u, source = self.formulate_queries(task)
        use.add(u)
        if len(queries) == 1:
            chunks = self.search(task, queries[0])
        else:                                       # one query per answer option: the rankings are fused
            chunks = self.retriever.retrieve_multi(task.doc, queries)["chunks"]
        j, u = self.judge_chunks(task, chunks)
        use.add(u)
        return {"query": " | ".join(queries), "queries": queries, "query_source": source, "chunks": chunks,
                "judgment": j, "usage": use}
