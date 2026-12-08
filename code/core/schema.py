"""
The common shapes every part of the code agrees on.

A dataset (medical or legal) is turned into:
  Document : the text, split into numbered UNITS (a sentence in ELM, a span in ContractNLI)
  Item     : one checklist question (same for every document it applies to)
  Task     : one (document x item) pair = one question the system must answer

Experiments return one Record per Task. A Record is written as ONE line in
predictions.jsonl. Gold answers are NOT stored in the Record: evaluate.py reads
them from the dataset directly, so no experiment can see them by mistake.
"""
from dataclasses import dataclass, field, asdict
from typing import Any, Optional


@dataclass
class Unit:
    uid: int                    # number shown to the model as [S{uid}]
    text: str
    section: Optional[str] = None   # chunks never cross a section
    heading: bool = False           # a section title, not a sentence of the text (the search may skip it)


@dataclass
class Document:
    doc_id: str                 # e.g. "12_1" (pairid_reporttype) or "contract_58"
    doc_type: str               # shown to the model, e.g. "Trial protocol"
    units: list                 # list[Unit], in document order

    def unit_map(self):
        return {u.uid: u for u in self.units}


@dataclass
class Item:
    item_id: str                # e.g. "r1a" (ELM question_index) or "nda-1"
    question: str               # question / statement shown to the model
    options: list               # ["Yes", "No", ...] -> shown as "1. Yes" ...
    qtype: str                  # "choice" (one answer) or "multilabel" (list of answers)
    instruction: str = ""       # question-specific instruction (may be empty)
    query: str = ""             # FIXED search query (used by case 1 and as fallback)
    empty_option: int = 0       # option meaning "not reported / not mentioned" (1-based)
    group: str = ""             # metric group (ELM sub-questions share a group)


@dataclass
class Task:
    dataset: str
    split: str
    doc: Document
    item: Item
    gold_units: list = field(default_factory=list)   # expert evidence uids (ONLY case 1 + evaluation use this)
    meta: dict = field(default_factory=dict)         # dataset-specific extras (never shown to agents by default)

    @property
    def key(self):
        return f"{self.doc.doc_id}|{self.item.item_id}"


@dataclass
class Judgment:
    """What one model said in one call (parsed)."""
    answer: Any = None          # int (choice) or sorted list[int] (multilabel); None = unparsable
    cited: list = field(default_factory=list)       # uids the model cited as evidence
    sufficient: Optional[bool] = None               # model's own view: is the evidence enough?
    missing: str = ""                               # what is missing (becomes the new search query)
    rationale: str = ""
    raw: str = ""                                   # full model text (kept in the trace)


@dataclass
class Record:
    dataset: str
    split: str
    exp: str
    doc_id: str
    item_id: str
    models: dict                # {"agent_a":..., "agent_b":..., "arbiter":...} or {"single": ...}
    final_answer: Any
    cited_units: list
    path: str                   # single / agreed / revised / arbiter / research / gold / fulldoc ...
    trace: dict                 # everything needed for the analyses (queries, retrieved uids, per-agent answers)
    n_calls: int = 0            # calls made in THIS experiment
    in_tokens: int = 0
    out_tokens: int = 0
    cost_usd: float = 0.0
    reused_calls: int = 0       # calls re-used from Stage A (counted in the total cost of the system)
    reused_in_tokens: int = 0
    reused_out_tokens: int = 0
    reused_cost_usd: float = 0.0
    latency_s: float = 0.0
    version: str = ""
    config_hash: str = ""

    def to_dict(self):
        return asdict(self)
