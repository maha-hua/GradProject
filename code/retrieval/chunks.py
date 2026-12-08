"""
Cutting a document and showing text to the model.

Two kinds of text blocks, both plain dicts with the same keys, so the agents never care which one they get:
  fixed chunk : consecutive units of the same section, at most `chunk_size` units (v1.0)
  passage     : a run of chosen units (a found sentence + its neighbours); has an extra "members" key

  {"cid": order in the document, "ids": [uids], "text": "...", "render": "[S12] ...\n[S13] ..."}
"""


import re

_CAPTION = re.compile(r"\s*#*\s*(table|tab\.|figure|fig\.?|box|appendix|supplementary)\b", re.I)


def is_heading(unit):
    """A section title that the search may skip. A table or figure caption is kept: it is content."""
    return bool(getattr(unit, "heading", False)) and not _CAPTION.match(unit.text or "")


def _block(cid, units):
    return {"cid": cid, "ids": [u.uid for u in units], "text": " ".join(u.text for u in units),
            "render": "\n".join(f"[S{u.uid}] {u.text}" for u in units)}


def make_chunks(doc, chunk_size=4):
    """Fixed chunks: consecutive units, never across a section, at most `chunk_size` units each."""
    chunks, cur, cur_sec = [], [], object()
    for u in doc.units:
        if cur and (u.section != cur_sec or len(cur) >= chunk_size):
            chunks.append(cur)
            cur = []
        cur.append(u)
        cur_sec = u.section
    if cur:
        chunks.append(cur)
    return [_block(i, c) for i, c in enumerate(chunks)]


def _passages(members):
    """members: {position: Unit}. Consecutive positions of the same section become one passage."""
    runs, cur = [], []
    for p in sorted(members):
        if cur and (p != cur[-1] + 1 or members[p].section != members[cur[-1]].section):
            runs.append(cur)
            cur = []
        cur.append(p)
    if cur:
        runs.append(cur)
    out = []
    for run in runs:
        b = _block(run[0], [members[p] for p in run])
        b["members"] = [(p, members[p]) for p in run]
        out.append(b)
    return out


def passages_from_positions(doc, positions):
    return _passages({p: doc.units[p] for p in positions})


def passages_from_uids(doc, uids):
    pos = {u.uid: i for i, u in enumerate(doc.units)}
    return passages_from_positions(doc, [pos[i] for i in uids if i in pos])


def _is_passage(c):
    return "members" in c


def merge_chunks(*lists):
    """Put together the text several searches found, without repeating anything, in document order."""
    blocks = [c for l in lists for c in l]
    if not any(_is_passage(c) for c in blocks):                       # fixed chunks (v1.0 behaviour)
        return sorted({c["cid"]: c for c in blocks}.values(), key=lambda c: c["cid"])
    if not all(_is_passage(c) for c in blocks):
        raise ValueError("cannot merge fixed chunks with passages: use ONE retrieval setting per run")
    return _passages({p: u for c in blocks for p, u in c["members"]})


def new_chunks_only(new, old):
    """The part of `new` that was not already in `old` (used after a second search)."""
    if not any(_is_passage(c) for c in list(new) + list(old)):
        old_ids = {c["cid"] for c in old}
        return [c for c in new if c["cid"] not in old_ids]
    seen = {p for c in old for p, _ in c["members"]}
    return _passages({p: u for c in new for p, u in c["members"] if p not in seen})


def render_chunks(chunks):
    return "\n---\n".join(c["render"] for c in sorted(chunks, key=lambda c: c["cid"]))


def render_units(doc, uids):
    m = doc.unit_map()
    return "\n".join(f"[S{i}] {m[i].text}" for i in sorted(uids) if i in m)


def render_document(doc):
    return "\n".join(f"[S{u.uid}] {u.text}" for u in doc.units)


def chunk_uids(chunks):
    return sorted({i for c in chunks for i in c["ids"]})
