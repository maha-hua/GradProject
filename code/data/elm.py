"""
SPIRIT-CONSORT-ELM loader (medical).

  Dataset.csv   : one row per paper (pairid, report_type 1=Protocol 2=Results, Split),
                  expert answers (column = question_index, or question_index___k one-hot for
                  multilabel) and the expert evidence TEXT per item (column = Questions.context).
  Questions.csv : question_index, question_text, task_instruction, choices_text, type,
                  applicability, context, EmptyOption.
  sentences.csv : SPIRIT-CONSORT-TM full texts split into sentences, each labelled with the
                  checklist item(s) it reports -> the units and the GOLD evidence uids.
"""
import ast
import os
import re
import warnings

import pandas as pd

from core.schema import Document, Item, Task, Unit
from .base import DatasetLoader


def context_from_item(item):
    """'22_Harms_non-systematic' -> 'text22_harms_non_systematic' (column name in Dataset.csv)."""
    return ("text" + item.lower().replace("-", "_"))[:32]


def build_query(question_text, context):
    """Fixed query = checklist item name + question text (without the '1a. [Results]' prefix)."""
    q = re.sub(r"^\s*\w+\.\s*(\[[^\]]*\]\s*)?", "", str(question_text))
    item = context.replace("text", "", 1)
    item = re.sub(r"^\d+[a-z]?_", "", item).replace("_", " ")
    return f"{item}: {q}"


def _is_header_row(r):
    """A section title. The dataset marks them (IsSectionHeader); without that column, a markdown title ('## Methods')."""
    flag = getattr(r, "IsSectionHeader", None)
    if flag is not None and not pd.isna(flag):
        return str(flag).strip().lower() in ("1", "1.0", "true")
    return bool(re.match(r"\s*#{1,6}\s+\S", str(r.Sentence)))


class ELMLoader(DatasetLoader):
    name = "medical"

    def __init__(self, data_dir, files):
        self.ds = pd.read_csv(os.path.join(data_dir, files["dataset"]))
        qs = pd.read_csv(os.path.join(data_dir, files["questions"])).fillna({"task_instruction": ""})
        qs["choices_text"] = qs["choices_text"].apply(ast.literal_eval)
        self.qs = qs
        s = pd.read_csv(os.path.join(data_dir, files["sentences"]))
        s["items"] = s["ChecklistItem"].fillna("[]").apply(ast.literal_eval)
        s["contexts"] = s["items"].apply(lambda l: {context_from_item(i) for i in l})
        self._sent = {}
        for (p, r), g in s.groupby(["PairID", "Protocol/Results"]):
            rt = 1 if r == "Protocol" else 2
            self._sent[(int(p), rt)] = g.sort_values("SentenceID").reset_index(drop=True)
        self._docs = {}
        self.items = [self._make_item(q) for _, q in qs.iterrows()]
        self._q = {it.item_id: q for it, (_, q) in zip(self.items, qs.iterrows())}

    # ---------- items ----------
    def _make_item(self, q):
        opts = [c.split(", ", 1)[1] if ", " in c else c for c in q["choices_text"]]
        empty = opts.index(q["EmptyOption"]) + 1 if q.get("EmptyOption") in opts else 0
        if not empty:
            given = q.get("EmptyOption")
            if given is not None and str(given).strip() not in ("", "nan", "None"):
                # empty_option = 0 switches rule A off for this question, so a value that was given but did
                # not match any option must not pass in silence (it matches all 125 questions today).
                warnings.warn(f"question {q['question_index']}: EmptyOption {given!r} is not one of its options, "
                              f"so fixed rule A cannot fill this question", stacklevel=2)
        selection = "Select only one option." if q["type"] == "choice" else "Select all possible options."
        instr = (str(q["task_instruction"]).strip() + "\n" + selection).strip()
        return Item(item_id=q["question_index"], question=str(q["question_text"]), options=opts,
                    qtype=q["type"], instruction=instr, query=build_query(q["question_text"], q["context"]),
                    empty_option=empty, group=q["question_index"].split("__")[0])

    # ---------- documents ----------
    def _doc(self, pairid, rt):
        key = (int(pairid), int(rt))
        if key not in self._docs:
            g = self._sent.get(key)
            units = [] if g is None else [
                Unit(uid=int(r.SentenceID), text=str(r.Sentence), section=str(r.SectionHeaders),
                     heading=_is_header_row(r))
                for r in g.itertuples()]
            self._docs[key] = Document(doc_id=f"{key[0]}_{key[1]}",
                                       doc_type="Trial protocol" if key[1] == 1 else "Trial results paper",
                                       units=units)
        return self._docs[key]

    def _gold(self, pairid, rt, context):
        g = self._sent.get((int(pairid), int(rt)))
        if g is None:
            return []
        return [int(i) for i, c in zip(g["SentenceID"], g["contexts"]) if context in c]

    def documents(self, split):
        d = self.ds[self.ds["Split"] == split]
        return [self._doc(r.pairid, r.report_type) for r in d.itertuples()]

    def cluster_of(self, doc_id):
        """The clinical trial, not the document: doc_id is '<pairid>_1' (its protocol) or '<pairid>_2'
        (its results paper), so the two documents of one trial share this value. They are not independent
        observations — the same team wrote both, and 82 of the questions are put to both of them — so a
        confidence interval resamples the trial and takes its two documents together."""
        return re.sub(r"_[12]$", "", str(doc_id))

    # ---------- tasks ----------
    def tasks(self, split, limit_docs=None, item_ids=None):
        d = self.ds[self.ds["Split"] == split]
        if limit_docs:
            d = d.head(limit_docs)
        out = []
        for it in self.items:                       # item-major order = same order as the old code
            if item_ids and it.item_id not in item_ids:
                continue
            q = self._q[it.item_id]
            for r in d.itertuples():
                if q["applicability"] == "Protocol" and r.report_type != 1:
                    continue
                if q["applicability"] == "Results" and r.report_type != 2:
                    continue
                doc = self._doc(r.pairid, r.report_type)
                if not doc.units:
                    continue
                expert_text = getattr(r, q["context"], None) if q["context"] in self.ds.columns else None
                out.append(Task(dataset="medical", split=split, doc=doc, item=it,
                                gold_units=self._gold(r.pairid, r.report_type, q["context"]),
                                meta={"pairid": int(r.pairid), "report_type": int(r.report_type),
                                      "expert_text": None if pd.isna(expert_text) else expert_text}))
        return out

    # ---------- gold answers (evaluation only) ----------
    def gold_answer(self, task):
        row = self.ds[(self.ds.pairid == task.meta["pairid"]) & (self.ds.report_type == task.meta["report_type"])]
        if row.empty:
            return None
        row = row.iloc[0]
        qi = task.item.item_id
        if task.item.qtype == "choice":
            v = row.get(qi)
            return None if pd.isna(v) else int(v)
        cols = [c for c in self.ds.columns if c.startswith(qi + "___")]
        vals = [int(row[c]) if pd.notna(row[c]) else 0 for c in cols]
        return [k + 1 for k, v in enumerate(vals) if v == 1]
