"""
ContractNLI loader (legal), official JSON release.

  documents[*]: id, text, spans = [[start, end], ...]  (a span = a sentence or a list item)
                annotation_sets[0].annotations[hyp_id] = {choice, spans = [span indices]}
  labels[hyp_id] = {hypothesis, short_description}     (17 fixed hypotheses)

Units = spans (uid = span index). Gold evidence = annotated span indices
(empty when the answer is NotMentioned).
"""
import json
import os

from core.schema import Document, Item, Task, Unit
from .base import DatasetLoader

OPTIONS = ["Entailment", "Contradiction", "NotMentioned"]


class ContractNLILoader(DatasetLoader):
    name = "legal"

    def __init__(self, data_dir, files):
        self.data_dir, self.files = data_dir, files
        self._data = {}

    def _load(self, split):
        if split not in self._data:
            with open(os.path.join(self.data_dir, self.files[split]), encoding="utf-8") as f:
                self._data[split] = json.load(f)
        return self._data[split]

    def _items(self, split):
        labels = self._load(split)["labels"]
        def num(k):
            try:
                return int(k.split("-")[-1])
            except ValueError:
                return 10 ** 6
        out = []
        for hid in sorted(labels, key=num):
            h = labels[hid]["hypothesis"]
            out.append(Item(item_id=hid, question=f'STATEMENT: "{h}"', options=list(OPTIONS), qtype="choice",
                            instruction="Select only one option.", query=h, empty_option=3, group=hid))
        return out

    @staticmethod
    def _doc(d):
        text = d["text"]
        units = [Unit(uid=i, text=text[a:b].strip(), section=None) for i, (a, b) in enumerate(d["spans"])]
        return Document(doc_id=f"c{d['id']}", doc_type="Non-disclosure agreement (contract)", units=units)

    def documents(self, split):
        return [self._doc(d) for d in self._load(split)["documents"]]

    def tasks(self, split, limit_docs=None, item_ids=None):
        data = self._load(split)
        docs = data["documents"][:limit_docs] if limit_docs else data["documents"]
        out = []
        for it in self._items(split):
            if item_ids and it.item_id not in item_ids:
                continue
            for d in docs:
                ann = d["annotation_sets"][0]["annotations"].get(it.item_id)
                if ann is None:
                    continue
                out.append(Task(dataset="legal", split=split, doc=self._doc(d), item=it,
                                gold_units=sorted(int(s) for s in ann.get("spans", [])),
                                meta={"contract_id": d["id"], "gold_choice": ann["choice"]}))
        return out

    def gold_answer(self, task):
        return OPTIONS.index(task.meta["gold_choice"]) + 1
