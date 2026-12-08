"""
Free test of Step 3 from start to finish, with fake models and the tiny synthetic datasets.
It checks the pipeline, not the science: Step 3 refuses to start before Steps 1 and 2, takes the Qwen setting and
the candidates from the decisions file, re-uses the queries Step 2 saved, resumes, respects the cost cap, and
writes the chosen search.

    python tests/test_step3.py
"""
import copy
import os
import sys
import tempfile

import yaml

os.environ.setdefault("MPLBACKEND", "Agg")
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from core import decisions as D                                # noqa: E402
from evaluation import step2, step3                            # noqa: E402
from tests.make_fixtures import make_all                       # noqa: E402
from tests.test_step2 import add_titles                        # noqa: E402

SIZES = {"medical_pairs": 2, "legal_contracts": 2}


def main():
    tmp = tempfile.mkdtemp(prefix="gp_step3_")
    shared = make_all(os.path.join(tmp, "shared"))
    add_titles(shared)
    out2, out3 = os.path.join(tmp, "results", "step2_search"), os.path.join(tmp, "results", "step3_search_effect")
    sample, dec = os.path.join(tmp, "dev_sample.yaml"), os.path.join(tmp, "decisions.yaml")
    with open(dec, "w", encoding="utf-8") as f:                  # the test starts from Step 0 only
        yaml.safe_dump({"step0_check_basics": D.load_decisions()["step0_check_basics"]}, f)
    kw = dict(shared=shared, mock=True, sample_path=sample, sizes=SIZES, decisions_path=dec)
    design = D.load_step(step3.STEP)
    design["confidence"]["n_boot"] = 200

    for missing in ("Step 1", "Step 2"):                         # Step 3 refuses to start before Steps 1 and 2
        try:
            step3.setup("legal", step2_out=out2, **kw)
            raise AssertionError(f"setup must refuse without {missing}")
        except RuntimeError:
            pass
        if missing == "Step 1":
            D.record_decision("step1_qwen_thinking", {"status": "passed", "qwen": {"thinking": False}}, dec)

    # --- Step 2 with fake models: saves Qwen's queries and records two candidates
    d2 = D.load_step(step2.STEP)
    d2["confidence"]["n_boot"] = 100
    summaries = {}
    for ds in d2["datasets"]:
        e2 = step2.setup(ds, **kw)
        step2.write_queries(e2, d2, "off", confirm=True, out_dir=out2, concurrency=4)
        step2.search(e2, d2, "off", out_dir=out2)
        summaries[ds] = step2.evaluate(e2, d2, "off", out_dir=out2)[1]
    dec2, _ = step2.decide(summaries, d2, "off", decisions_path=dec)
    D.record_decision(step2.STEP, dict(dec2, candidates_for_step3=["s5_keywords", "s7_per_option"]), dec)   # exercise both query kinds

    pl = step3.plan(dec)
    assert pl.names == ["s1_old", "s5_keywords", "s7_per_option"] and pl.writer == "qwen" and pl.spec == {}
    bad = os.path.join(tmp, "bad.yaml")                          # Step 2 run with another Qwen setting -> refuse
    with open(bad, "w", encoding="utf-8") as f:
        yaml.safe_dump(dict(D.load_decisions(dec), step2_search=dict(dec2, qwen_setting="on")), f)
    try:
        step3.plan(bad)
        raise AssertionError("plan must refuse when Step 2 used another Qwen setting")
    except RuntimeError:
        pass

    evals, tables, fb, envs = {}, {}, [], {}
    for ds in design["datasets"]:
        env = step3.setup(ds, step2_out=out2, **kw)
        envs[ds] = env
        info = step3.describe(env)
        assert info["with_expert_evidence"] > 0 and (ds == "medical" or info["without_expert_evidence"] > 0), info
        est = step3.estimate(env, design)
        assert len(est) == 3 and (est["queries_from_step2"] == info["with_expert_evidence"]).all()
        assert step3.run(env, design, confirm=False, out_dir=out3) == []
        step3.run(env, design, confirm=True, limit_docs=1, out_dir=out3, concurrency=4)                 # the pilot
        pilot = step3.projected_cost(env, step3.load_runs(env, out3))
        assert len(pilot) == 3 and (pilot.questions_done < pilot.questions_total).all()
        full = step3.run(env, design, confirm=True, out_dir=out3, concurrency=4)                        # the full run
        assert all(s["errors_now"] == 0 for s in full)
        assert all(s["ran_now"] == 0 for s in step3.run(env, design, confirm=True, out_dir=out3, concurrency=4))
        runs = step3.load_runs(env, out3)
        assert all(len(r) == len(env.tasks) for r in runs.values())
        for name, recs in runs.items():
            src = {r["trace"]["query_source"] for r in recs if env.by_key[f"{r['doc_id']}|{r['item_id']}"].gold_units}
            assert src == {"step2"}, "queries saved by Step 2 must be re-used, not paid again"
            assert all(r["exp"] == "exp3" and len(r["trace"]["retrieved_uids"]) <= 32 for r in recs)
            assert any(r["reused_cost_usd"] > 0 for r in recs)
            if info["without_expert_evidence"]:                    # these queries did not exist: written now, and paid now
                new = [r for r in recs if not env.by_key[f"{r['doc_id']}|{r['item_id']}"].gold_units]
                assert all(r["trace"]["query_source"] != "step2" and r["n_calls"] == 2 and r["reused_calls"] == 0 for r in new)
        table, scores, W = step3.evaluate(env, design, runs)      # also checks fast metric == official metric
        main = step3.MAIN[ds]
        assert len(table) == 3 and table["complete"].all()
        assert ((table["interval_low"] <= table[main] + 1e-9) & (table[main] <= table["interval_high"] + 1e-9)).all()
        f = step3.found_but_not_counted(env, runs)
        assert len(f) == 9 and abs(f.groupby("variant")["share_of_questions"].sum() - 1).max() < 1e-9
        assert f.groupby("variant")["questions"].sum().eq(sum(bool(g) for g in env.gold.values())).all()
        evals[ds], tables[ds] = (table, scores, W), table
        fb.append(f)
        assert len(step3.plots(table, f, ds, out3)) == 3
        assert os.path.exists(step3.write_answers(env, runs, out3))
        assert os.path.exists(os.path.join(step3.run_dir(out3, ds, "s7_per_option"), "prompts_used", "query_per_option.txt"))
        print(f"ok  {ds}: 3 searches, {len(env.tasks)} questions each")
        print(table[["search", main, "expert_sentences_returned", "cost_per_question_cents"]].round(3).to_string(index=False))

    assert step3.is_complete(evals, pl, design)
    decision, comps = step3.decide(evals, pl, design, decisions_path=dec)
    assert decision["search"] in pl.names and decision["query_prompt_file"].startswith("query")
    assert len(comps) >= 4                                         # two candidates x two datasets against the baseline
    saved = D.require(step3.STEP, dec)
    assert saved["search"] == decision["search"] and saved["retrieval"] == decision["retrieval"]
    import pandas as pd
    path = step3.write_summary(tables, pd.concat(fb, ignore_index=True), design, comps, decision, out3)
    assert {"results medical", "found but not counted", "comparisons", "decision"} <= set(pd.ExcelFile(path).sheet_names)
    assert step3.write_summary({}, None, design).startswith("(nothing saved yet")
    try:
        step3.decide({"medical": evals["medical"]}, pl, design, record=False)
        raise AssertionError("decide must refuse when a dataset is missing")
    except RuntimeError:
        pass

    capped = copy.deepcopy(design)                                 # the cost cap stops the paid run
    capped["cost_cap_usd"] = 0.0
    s = step3.run(envs["legal"], capped, confirm=True, names=["s1_old"], out_dir=os.path.join(tmp, "r2", "step3"), concurrency=2)
    assert s[0]["ran_now"] == 0 and s[0]["errors_now"] == len(envs["legal"].tasks), "the cap must stop the run"
    print("\ndecision:", {k: decision[k] for k in ("search", "why", "accepted", "query_prompt")})
    print("\nSTEP 3 TEST PASSED")


if __name__ == "__main__":
    main()
