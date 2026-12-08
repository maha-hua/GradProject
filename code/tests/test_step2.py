"""
Free test of Step 2 from start to finish, with fake models and the tiny synthetic datasets.
It checks the pipeline, not the science: titles are removed from the evidence and from the search, the old search
is untouched, several queries are fused, the paid part resumes and respects the cost cap, Qwen joins by one
setting, and the decision is written only when the three writers are complete.

    python tests/test_step2.py
"""
import copy
import os
import sys
import tempfile

import pandas as pd

os.environ.setdefault("MPLBACKEND", "Agg")
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from core import decisions as D                                # noqa: E402
from core.io import apply_overrides                            # noqa: E402
from evaluation import step2                                   # noqa: E402
from experiments import step2_queries as Q                     # noqa: E402
from retrieval import Retriever, chunk_uids, is_heading        # noqa: E402
from tests.make_fixtures import make_all                       # noqa: E402

SIZES = {"medical_pairs": 2, "legal_contracts": 2}


def add_titles(shared):
    """Turn the first sentence of every 'Methods' and 'Funding' section into a section title, and mark the
    'Methods' title as expert evidence (as the real data does). One title is a table caption (must be kept)."""
    path = os.path.join(shared, "data", "medical", "sentences.csv")
    s = pd.read_csv(path)
    first = s.groupby(["PairID", "Protocol/Results", "SectionHeaders"])["SentenceID"].transform("min") == s["SentenceID"]
    m, f = first & s["SectionHeaders"].str.contains("Methods"), first & s["SectionHeaders"].str.contains("Funding")
    s.loc[m, ["Sentence", "IsSectionHeader", "ChecklistItem"]] = ["## Methods", 1, str(["9_Randomisation"])]
    s.loc[f, ["Sentence", "IsSectionHeader"]] = ["### Table 2 Funding sources", 1]
    s.to_csv(path, index=False)


def main():
    tmp = tempfile.mkdtemp(prefix="gp_step2_")
    shared, out = make_all(os.path.join(tmp, "shared")), os.path.join(tmp, "results", "step2_search")
    add_titles(shared)
    sample, dec = os.path.join(tmp, "dev_sample.yaml"), os.path.join(tmp, "decisions.yaml")
    import yaml
    real = D.load_decisions()                                   # the test starts from Step 0 only, whatever is decided for real
    with open(dec, 'w', encoding='utf-8') as f:
        yaml.safe_dump({'step0_check_basics': real['step0_check_basics']}, f)
    design = D.load_step(step2.STEP)
    design["confidence"]["n_boot"] = 200
    V = len(design["variants"])
    assert V == 7 and design["variants"][0]["retrieval"] == {} and design["baseline"] == "s1_old"
    assert list(step2.writers(design)) == ["glimmer", "deepseek"]
    assert list(step2.writers(design, "off")) == ["glimmer", "deepseek", "qwen"]
    assert list(step2.writers(design, "on")) == ["glimmer", "deepseek", "qwenT"]
    assert step2.writers(design, "on")["qwenT"]["spec"]["extra_body"]["chat_template_kwargs"]["enable_thinking"] is True
    assert "QWEN = None" in step2.check_qwen(None, dec) and "WARNING" in step2.check_qwen("on", dec)
    D.record_decision('step1_qwen_thinking', {'status': 'passed', 'qwen': {'thinking': False}}, dec)
    assert "QWEN = 'off'" in step2.check_qwen(None, dec) and 'matches' in step2.check_qwen('off', dec)
    assert 'WARNING' in step2.check_qwen('on', dec)

    # --- the query prompts and the parser
    assert Q.parse_queries("Query 1: a b\nQuery 2: \"c d\"\nQuery 3: a b", 3) == ["a b", "c d"]
    assert Q.parse_queries("no query line here", 1) == []

    summaries, results, envs, heads = {}, {}, {}, []
    for ds in design["datasets"]:
        env = step2.setup(ds, shared, mock=True, sample_path=sample, sizes=SIZES, decisions_path=dec)
        envs[ds] = env
        info = step2.describe(env)
        assert info["with_expert_evidence"] > 0 and info["counted"] > 0, info
        h = step2.heading_report(env)
        heads.append(h)
        if ds == "medical":
            t = next(t for t in env.tasks if len(env.gold[t.key]) < len(t.gold_units))
            titles = [u for u in t.doc.units if u.heading]
            assert titles and not is_heading(next(u for u in titles if "Table" in u.text)), "a caption is kept"
            assert is_heading(next(u for u in titles if u.text == "## Methods"))
            p = Q.build_prompt("per_option", "query_per_option", next(t for t in env.tasks if t.item.item_id == "m6"))
            assert "Query 2:" in p and "Not reported" not in p.split("OPTIONS TO SEARCH FOR")[1].split("QUESTION-SPECIFIC")[0]
            # the search with skip_headings never returns a title; without it the v1.0 search is unchanged
            cfg = copy.deepcopy(env.cfg)
            apply_overrides(cfg, {"retrieval": {"skip_headings": True, "unit": "sentence", "neighbors": 1, "top_k": 32, "max_units": 6}})
            r = Retriever(cfg)
            d1 = r.retrieve_detailed(t.doc, t.item.query)
            units = t.doc.unit_map()
            assert not any(is_heading(units[u]) for u in chunk_uids(d1["chunks"]))
            assert chunk_uids(r.retrieve_multi(t.doc, [t.item.query])["chunks"]) == chunk_uids(d1["chunks"])
            multi = chunk_uids(r.retrieve_multi(t.doc, [t.item.query, "funding grant sponsor", "ethics committee approval"])["chunks"])
            assert 0 < len(multi) <= 6 and not any(is_heading(units[u]) for u in multi)
            # the same with the real code path (meaning search + re-ranker), using stand-in models
            from tests import fake_models
            fake_models.install()
            cfg_b = copy.deepcopy(cfg)
            apply_overrides(cfg_b, {"retrieval": {"kind": "bge", "keyword_search": True, "k_candidates": 8}})
            rb = Retriever(cfg_b)
            one = chunk_uids(rb.retrieve_detailed(t.doc, t.item.query)["chunks"])
            assert chunk_uids(rb.retrieve_multi(t.doc, [t.item.query, t.item.query])["chunks"]) == one, "repeated query = one query"
            many = chunk_uids(rb.retrieve_multi(t.doc, [t.item.query, "funding grant sponsor"])["chunks"])
            assert 0 < len(many) <= 6 and not any(is_heading(units[u]) for u in many)
        else:
            assert int(h.loc[h["what"].str.contains("marked as a section title"), "count"].iloc[0]) == 0

        assert len(step2.estimate(env, design)) == 2 * 3 and len(step2.estimate(env, design, "off")) == 3 * 3
        assert step2.write_queries(env, design, confirm=False, out_dir=out) == []
        step2.write_queries(env, design, confirm=True, limit_docs=1, out_dir=out, concurrency=4)         # the pilot
        pilot = step2.projected_cost(env, design, out_dir=out)
        assert len(pilot) == 6 and (pilot.questions_done < pilot.questions_total).all()
        step2.search(env, design, out_dir=out)                                                           # partial search
        detail, summary, _, _ = step2.evaluate(env, design, out_dir=out)
        assert len(summary) == V and not summary["complete"].any()
        full = step2.write_queries(env, design, confirm=True, out_dir=out, concurrency=4)                # the full run
        assert all(s["errors_now"] == 0 for s in full)
        assert all(s["ran_now"] == 0 for s in step2.write_queries(env, design, confirm=True, out_dir=out, concurrency=4))
        assert step2.search(env, design, out_dir=out) > 0 and step2.search(env, design, out_dir=out) == 0   # resumes
        detail, summary, by_size, keep = step2.evaluate(env, design, out_dir=out)
        assert len(detail) == V * 2 and detail["complete"].all() and summary["complete"].all()
        assert not step2.is_complete({ds: summary}, design, None), "no decision before Qwen"

        # --- Qwen joins by one setting; nothing already paid is paid again
        again = step2.write_queries(env, design, "off", confirm=True, out_dir=out, concurrency=4)
        assert sum(s["ran_now"] for s in again) == 3 * len(env.tasks)
        step2.search(env, design, "off", out_dir=out)
        detail, summary, by_size, keep = step2.evaluate(env, design, "off", out_dir=out)
        assert len(detail) == V * 3 and summary["complete"].all() and len(by_size) == V
        lo, m, hi = summary["interval_low"], summary["recall (mean of writers)"], summary["interval_high"]
        assert ((lo <= m + 1e-9) & (m <= hi + 1e-9)).all()
        assert summary["change vs v1.0"].notna().sum() == V - 1 and summary["change vs previous"].notna().sum() == V - 1
        old = detail[detail.variant == "s1_old"]
        if ds == "medical":
            assert (old["recall_with_titles"] <= old["recall"] + 1e-9).all(), "titles in the evidence can only lower the count"
        rows = step2.load_rows(env, design, "off", out)
        assert all(len(r["retrieved"]) <= 32 for rs in rows.values() for r in rs.values())
        assert len(step2.plots(detail, summary, ds, out)) == 2
        summaries[ds], results[ds] = summary, (detail, summary, by_size, keep)
        print(f"ok  {ds}: {V} methods x 3 writers, {info['counted']} questions counted")
        print(summary[["method", "recall (mean of writers)", "change vs previous", "vs v1.0"]].round(3).to_string(index=False))

    assert step2.is_complete(summaries, design, "off")
    decision, ranking = step2.decide(summaries, design, "off", decisions_path=dec)
    assert len(decision["candidates_for_step3"]) <= 2 and "s1_old" not in decision["candidates_for_step3"]
    assert D.require(step2.STEP, dec)["status"] == "passed"
    costs = pd.concat([step2.projected_cost(e, design, "off", out) for e in envs.values()], ignore_index=True)
    path = step2.write_summary(envs, design, results, pd.concat(heads, ignore_index=True), costs, decision, ranking, "off", out)
    assert os.path.exists(path)
    sheets = pd.ExcelFile(path).sheet_names
    assert {"read first", "methods medical", "queries medical", "titles check", "ranking", "decision"} <= set(sheets), sheets
    assert step2.write_summary(envs, design, {}, heads[0]).startswith("(nothing saved yet")

    capped = copy.deepcopy(design)                                 # the cost cap stops the paid part
    capped["cost_cap_usd"] = 0.0
    out2 = os.path.join(tmp, "results2", "step2_search")
    s = step2.write_queries(envs["legal"], capped, confirm=True, only_writers=["glimmer"], out_dir=out2, concurrency=2)
    assert all(x["ran_now"] == 0 and x["errors_now"] == len(envs["legal"].tasks) for x in s), "the cap must stop the run"
    try:
        step2.decide({"medical": summaries["medical"]}, design, "off", record=False)
        raise AssertionError("decide must refuse when a dataset is missing")
    except RuntimeError:
        pass
    print("\ndecision:", decision)
    print("\nSTEP 2 TEST PASSED")


if __name__ == "__main__":
    main()
