"""
Documents of the TEST split as plain-text files, ready to upload to the demo, each with the expert's answers
beside it (so an answer of the demo can be compared with the expert's by eye). Free: no model is called.

    python demo/export_examples.py --shared <GradProject-shared> --out <folder> --n 3

Writes, per document:  <name>.txt  (the text)  and  <name>_expert_answers.xlsx  (question, expert answer, evidence).
The documents chosen are the ones of typical length (closest to the median), so their cost is typical too.
The demo cuts the text into sentences again, so sentence numbers can differ from the numbers in the dataset.
"""
import argparse
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import pandas as pd                                # noqa: E402
from openpyxl import Workbook                      # noqa: E402

from core.io import load_config                    # noqa: E402
from data.base import load_dataset                 # noqa: E402
from demo.pipeline import fmt_answer               # noqa: E402
from evaluation.excel import write_sheet           # noqa: E402


def document_text(doc, sections):
    """Medical: a title on its own line, one sentence per line, an empty line between sections. Legal: a span per line."""
    if not sections:
        return "\n".join(u.text.replace("\n", " ") for u in doc.units if u.text.strip())
    out, last = [], object()
    for u in doc.units:
        text = u.text.replace("\n", " ").strip()
        if not text:
            continue
        if u.heading:
            out += ["", text, ""]
        else:
            if u.section != last and out and out[-1] != "":
                out.append("")
            out.append(text)
        last = u.section
    return "\n".join(out).strip() + "\n"


def typical(docs, n):
    """The n documents whose length is closest to the median length."""
    med = sorted(len(d.units) for d in docs)[len(docs) // 2]
    return sorted(docs, key=lambda d: (abs(len(d.units) - med), d.doc_id))[:n]


def export(dataset, shared, out, n, split="test"):
    loader = load_dataset(load_config(dataset), shared)
    tasks = loader.tasks(split)
    by_doc = {}
    for t in tasks:
        by_doc.setdefault(t.doc.doc_id, []).append(t)
    docs = list({t.doc.doc_id: t.doc for t in tasks}.values())
    if dataset == "medical":                              # some of each kind: results papers and protocols
        kinds = {"results": [d for d in docs if d.doc_type != "Trial protocol"],
                 "protocol": [d for d in docs if d.doc_type == "Trial protocol"]}
        chosen = [(f"medical_{k}_{d.doc_id}", d) for k, ds in kinds.items() for d in typical(ds, (n + (k == "results")) // 2)]
    else:
        chosen = [(f"legal_nda_{d.doc_id}", d) for d in typical(docs, n)]
    os.makedirs(out, exist_ok=True)
    for name, doc in chosen:
        with open(os.path.join(out, name + ".txt"), "w", encoding="utf-8") as f:
            f.write(document_text(doc, sections=dataset == "medical"))
        units = doc.unit_map()
        rows = [{"question id": t.item.item_id, "question": t.item.question,
                 "expert answer": fmt_answer(t.item, loader.gold_answer(t)),
                 "expert evidence": "\n".join(units[u].text for u in t.gold_units if u in units) or "none"}
                for t in by_doc[doc.doc_id]]
        wb = Workbook()
        wb.remove(wb.active)
        write_sheet(wb, "Expert answers", pd.DataFrame(rows), rtl=False,
                    widths={"question": 60, "expert answer": 26, "expert evidence": 90},
                    note=f"{name}: {doc.doc_type}, {len(doc.units)} sentences, {len(rows)} questions ({split} split)")
        wb.save(os.path.join(out, name + "_expert_answers.xlsx"))
        print(f"{name}.txt   {len(doc.units)} sentences, {len(rows)} questions")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--shared", default="/content/drive/MyDrive/GradProject-shared")
    p.add_argument("--out", default="/content/drive/MyDrive/GradProject-v1.1/results/step7_demo/documents")
    p.add_argument("--n", type=int, default=3, help="documents per dataset")
    p.add_argument("--datasets", default="medical,legal")
    a = p.parse_args()
    for ds in a.datasets.split(","):
        export(ds, a.shared, a.out, a.n)
    print("written to", a.out)
