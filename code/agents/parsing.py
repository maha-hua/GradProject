"""Turn a model reply into a Judgment (answer, evidence, sufficient, missing, rationale)."""
import re

from core.schema import Judgment


def _last(pattern, text):
    m = list(re.finditer(pattern, text, flags=re.I | re.M))
    return m[-1] if m else None


def parse_answer(text, qtype, n_options):
    m = _last(r"Answer\W{0,3}[:：][\s*<\"']*(\[[^\]]*\]|\d+)", text)
    if not m:
        return None
    nums = [int(x) for x in re.findall(r"\d+", m.group(1)) if 1 <= int(x) <= n_options]
    if not nums:
        return None
    return nums[0] if qtype == "choice" else sorted(set(nums))


def parse_evidence(text, valid_uids=None):
    m = _last(r"^\W*Evidence\s*[:：]\s*(.*)$", text)
    if not m:
        return []
    ids = sorted({int(x) for x in re.findall(r"S\s*(\d+)", m.group(1))})
    if valid_uids is not None:                 # drop IDs that were not in the text shown
        ids = [i for i in ids if i in valid_uids]
    return ids


def parse_sufficient(text):
    m = _last(r"^\W*Sufficient\W{0,3}[:：][\s*<\"']*(yes|no)", text)
    return None if not m else m.group(1).lower() == "yes"


def parse_line(text, name):
    m = _last(rf"^\W*{name}\s*[:：]\s*(.*)$", text)
    return m.group(1).strip() if m else ""


def parse_judgment(text, item, valid_uids=None):
    missing = parse_line(text, "Missing")
    if missing.lower().strip(" .") in ("none", "nothing", "n/a", "-"):
        missing = ""
    return Judgment(answer=parse_answer(text, item.qtype, len(item.options)),
                    cited=parse_evidence(text, valid_uids),
                    sufficient=parse_sufficient(text), missing=missing,
                    rationale=parse_line(text, "Rationale")[:600], raw=text)


def parse_query(text):
    q = parse_line(text, "Query")
    return q.strip().strip('"').strip() if q else text.strip().splitlines()[0][:300] if text.strip() else ""
