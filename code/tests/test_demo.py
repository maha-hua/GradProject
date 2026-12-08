"""
Free test of the demo (Step 7): fake models, synthetic data, no internet.

    python tests/test_demo.py

Checks: the text is cut into sentences and sections, the kind is recognised, every system answers every question,
the fixed rules are applied, cost is reported per question and per document, the Excel file and a saved example
are written, and a questions file works for a document from another field.
"""
import os
import sys
import tempfile

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

import pandas as pd                                # noqa: E402

from demo import pipeline as P                     # noqa: E402
from tests.make_fixtures import make_all           # noqa: E402

PAPER = """# Title

A randomised trial of sealed envelopes. Patients were randomised by a computer generated sequence (Fig. 2).

## Methods

Allocation used sealed envelopes, e.g. opaque ones. The primary outcome was follow up at 12 weeks.
Adverse events were recorded.

## Funding

The trial was funded by a grant. The sponsor had no role in the analysis.
"""
CONTRACT = """1. Confidential information shall include technical information only.
2. The receiving party may share the information with its employees. No license is granted.
3. This agreement is governed by the laws of the state."""


def main():
    tmp = tempfile.mkdtemp(prefix="gp_demo_")
    shared = make_all(os.path.join(tmp, "shared"))
    demo = P.Demo(shared, mock=True)

    units = P.split_units(PAPER, sections=True)
    assert [u.text for u in units if u.heading] == ["# Title", "## Methods", "## Funding"], units
    assert any("(Fig. 2)" in u.text for u in units), "an abbreviation must not end a sentence"
    assert len({u.section for u in units}) == 3
    assert [u.uid for u in units] == list(range(len(units)))
    legal_units = P.split_units(CONTRACT, sections=False)
    assert len(legal_units) == 4 and all(u.section is None for u in legal_units), legal_units

    kind, cost, _ = demo.detect(PAPER)
    assert kind in demo.settings["kinds"] and cost >= 0

    for kind, text in [("medical_protocol", PAPER), ("medical_results", PAPER), ("legal", CONTRACT)]:
        doc = P.make_document(text, kind, name=f"{kind}.txt")
        items = demo.items(kind)
        assert items, kind
        if kind == "medical_results":
            assert all("[Protocol]" not in it.question for it in items)
        for system in demo.settings["systems"]:
            seen = []
            res = demo.run(doc, kind, items, system, progress=lambda n, total, spent: seen.append(n))
            assert not res["errors"], res["errors"]
            assert len(res["rows"]) == len(items) == len(seen)
            for r in res["rows"]:
                assert r["cost_usd"] > 0 and r["calls"] >= 2, r
                assert r["path"] in P.PATH_LABEL, r["path"]
                assert r["evidence"] or r["answer"] is None or r["rule"] or not r["answer_before_rules"] \
                    or r["answer_text"], r
                if not r["evidence"] and r["rule"]:
                    assert r["rule"].startswith(("A", "B"))
            assert abs(res["total"]["cost_usd"] - sum(r["cost_usd"] for r in res["rows"])) < 1e-6
            two = not demo.settings["systems"][system].get("model")
            assert all(len(r["agents"]) == (2 if two else 1) for r in res["rows"])
            print(f"ok  {kind:17s} {system:20s} {len(res['rows'])} questions  "
                  f"paths {sorted({r['path'] for r in res['rows']})}  ${res['total']['cost_usd']:.4f}")
    xlsx = P.to_excel(res, os.path.join(tmp, "answers.xlsx"))
    assert set(pd.ExcelFile(xlsx).sheet_names) == {"Answers", "Summary", "Settings", "Prompts"}
    name = P.save_example(res, os.path.join(tmp, "examples"))
    assert P.load_example(os.path.join(tmp, "examples"), name)["rows"] == res["rows"]
    assert len(P.table(res)) == len(res["rows"])

    # a document from another field: the questions come from a file
    qfile = os.path.join(tmp, "questions.csv")
    pd.DataFrame([{"question": "Is the governing law stated?", "options": "Yes | No | Not mentioned",
                   "empty_option": "Not mentioned"},
                  {"question": "Which parties are named?", "options": "Employees | Sponsor | None",
                   "type": "multilabel", "instruction": "Name every party."}]).to_csv(qfile, index=False)
    items = demo.items("other", qfile)
    assert [it.qtype for it in items] == ["choice", "multilabel"] and items[0].empty_option == 3
    res = demo.run(P.make_document(CONTRACT, "other", doc_type="Lease"), "other", items, "two_agents_research")
    assert len(res["rows"]) == 2 and not res["system"]["measured_in_research"] and not res["errors"]
    print("ok  other (questions file)")
    print("\nDEMO TEST PASSED")


if __name__ == "__main__":
    main()
