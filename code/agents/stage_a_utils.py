"""Small helpers shared by the experiment files (reading Stage A back)."""
from core.io import chunks_from_json
from core.schema import Judgment


def judgment_from_dict(d):
    return Judgment(answer=d["answer"], cited=d.get("cited", []), sufficient=d.get("sufficient"),
                    missing=d.get("missing", ""), rationale=d.get("rationale", ""), raw=d.get("raw", ""))


def stage_a_view(ctx, rec, task):
    """(judgment, chunks, query) of one agent for one task, from its Stage A record."""
    tr = rec["trace"]
    return judgment_from_dict(tr["judgment"]), chunks_from_json(ctx.retriever, task.doc, tr["chunks"]), tr["query"]


def same_answer(a, b):
    return a is not None and b is not None and a == b


def needs_more_evidence(j, item):
    """ONE rule, used by 3b, 4 and 5: when does an answer need another look at the document?
      - the answer could not be parsed, or
      - the model itself says the evidence is not sufficient, or
      - it cites NO evidence, or
      - it concludes the item is ABSENT (the "not reported / not mentioned" option):
        an absence claim is exactly what a missed passage produces, so it is checked by a second search.
    Returns the reason (str) or None."""
    if j.answer is None:
        return "unparsable"
    if j.sufficient is False:
        return "model_says_insufficient"
    if not j.cited:
        return "no_evidence_cited"
    e = item.empty_option
    if e and (j.answer == e or (isinstance(j.answer, list) and e in j.answer)):
        return "claims_absent"
    return None
