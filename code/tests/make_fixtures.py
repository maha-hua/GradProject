"""
Tiny synthetic copies of both datasets (same file formats as the real ones) for the smoke test.
Written to <out>/data/medical and <out>/data/legal.
"""
import json
import os
import random

import pandas as pd

WORDS = ("trial patients randomised allocation sealed envelopes computer generated sequence funding grant "
         "sponsor ethics committee approval primary outcome follow up adverse events harms consent blinding").split()


def sentence(rnd, extra=""):
    return (" ".join(rnd.choice(WORDS) for _ in range(10)) + " " + extra).strip().capitalize() + "."


def make_medical(out, rnd):
    os.makedirs(out, exist_ok=True)
    qs = pd.DataFrame([
        {"question_index": "r1a", "question_text": "1a. [Both] Is the intervention named in the title?",
         "task_instruction": "", "choices_text": str(["1, Yes", "2, No"]), "choices_index": str([1, 2]),
         "type": "choice", "applicability": "Both", "context": "text1a_title", "EmptyOption": "No"},
        {"question_index": "m6", "question_text": "6. [Both] What sources of funding are reported?",
         "task_instruction": "Funding can be a grant or a sponsor.",
         "choices_text": str(["1, Grant", "2, Sponsor", "3, Not reported"]), "choices_index": str([1, 2, 3]),
         "type": "multilabel", "applicability": "Both", "context": "text6_funding", "EmptyOption": "Not reported"},
        {"question_index": "p9", "question_text": "9. [Protocol] Is the randomisation method described?",
         "task_instruction": "", "choices_text": str(["1, Yes", "2, No", "3, Not applicable"]),
         "choices_index": str([1, 2, 3]), "type": "choice", "applicability": "Protocol",
         "context": "text9_randomisation", "EmptyOption": "No"}])
    qs.to_csv(os.path.join(out, "Questions.csv"), index=False)
    ds_rows, sent_rows = [], []
    for pair in range(1, 9):
        split = "valid" if pair <= 2 else ("test" if pair <= 4 else "train")
        for rt in (1, 2):
            row = {"Split": split, "pairid": pair, "report_type": rt, "link": f"PMC{pair}{rt}"}
            sents, sid = [], 0
            for sec in ["Title", "Methods", "Funding"]:
                for _ in range(4):
                    items = []
                    if sec == "Title" and sid == 0 and rnd.random() < .7:
                        items = ["1a_Title"]
                    if sec == "Methods" and rnd.random() < .25:
                        items = ["9_Randomisation"]
                    if sec == "Funding" and rnd.random() < .3:
                        items = ["6_Funding"]
                    sents.append({"Protocol/Results": "Protocol" if rt == 1 else "Results", "PairID": pair,
                                  "PMCID": f"PMC{pair}{rt}", "SentenceID": sid, "Sentence": sentence(rnd, sec.lower()),
                                  "SentenceNoMarkers": "", "ChecklistItem": str(items), "SectionHeaders": str([sec]),
                                  "IsSectionHeader": 0, "SentenceStartOffset": 0, "SentenceEndOffset": 0, "Split": split})
                    sid += 1
            sent_rows += sents
            has = lambda it: any(it in s["ChecklistItem"] for s in sents)
            row["r1a"] = 1 if has("1a_Title") else 2
            g = [1 if has("6_Funding") else 0, 0, 0 if has("6_Funding") else 1]
            for k, v in enumerate(g, 1):
                row[f"m6___{k}"] = v
            row["p9"] = (1 if has("9_Randomisation") else 2) if rt == 1 else None
            row["text1a_title"] = "title text" if has("1a_Title") else None
            row["text6_funding"] = "funding text" if has("6_Funding") else None
            row["text9_randomisation"] = "rand text" if has("9_Randomisation") else None
            ds_rows.append(row)
    pd.DataFrame(ds_rows).to_csv(os.path.join(out, "Dataset.csv"), index=False)
    pd.DataFrame(sent_rows).to_csv(os.path.join(out, "sentences.csv"), index=False)


def make_legal(out, rnd):
    os.makedirs(out, exist_ok=True)
    labels = {f"nda-{i}": {"hypothesis": h, "short_description": h[:20]} for i, h in
              [(1, "Confidential information shall only include technical information."),
               (2, "The receiving party may share information with its employees."),
               (4, "The agreement shall not grant any license to the receiving party.")]}
    for split, n in [("train.json", 2), ("dev.json", 3), ("test.json", 3)]:
        docs = []
        for d in range(n):
            spans, text = [], ""
            for _ in range(15):
                s = sentence(rnd, "confidential information employees license") + " "
                spans.append([len(text), len(text) + len(s) - 1])
                text += s
            ann = {}
            for hid in labels:
                ch = rnd.choice(["Entailment", "Contradiction", "NotMentioned"])
                ann[hid] = {"choice": ch, "spans": [] if ch == "NotMentioned" else rnd.sample(range(15), 2)}
            docs.append({"id": f"{split[:3]}{d}", "file_name": "", "text": text, "document_type": "search-pdf",
                         "url": "", "spans": spans, "annotation_sets": [{"annotations": ann}]})
        with open(os.path.join(out, split), "w") as f:
            json.dump({"documents": docs, "labels": labels}, f)


def make_all(root, seed=0):
    rnd = random.Random(seed)
    make_medical(os.path.join(root, "data", "medical"), rnd)
    make_legal(os.path.join(root, "data", "legal"), rnd)
    return root


if __name__ == "__main__":
    import sys
    print(make_all(sys.argv[1] if len(sys.argv) > 1 else "tests/fixtures/shared"))
