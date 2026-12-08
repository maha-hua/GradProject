"""
Free test of Step 1 from start to finish, with fake models and the tiny synthetic datasets.
It checks the pipeline, not the science: the sample is drawn once, the run resumes, the cost cap stops it,
the fast metric equals the official one, and the decision is written.

    python tests/test_step1.py
"""
import copy
import os
import shutil
import sys
import tempfile

os.environ.setdefault("MPLBACKEND", "Agg")
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from core import decisions as D, dev_sample                    # noqa: E402
from evaluation import step1                                   # noqa: E402
from tests.make_fixtures import make_all                       # noqa: E402

SIZES = {"medical_pairs": 2, "legal_contracts": 2}


def main():
    tmp = tempfile.mkdtemp(prefix="gp_step1_")
    shared, out = make_all(os.path.join(tmp, "shared")), os.path.join(tmp, "results", "step1_qwen_thinking")
    sample, dec = os.path.join(tmp, "dev_sample.yaml"), os.path.join(tmp, "decisions.yaml")
    shutil.copy(D.DECISIONS, dec)
    design = D.load_step(step1.STEP)
    design["confidence"]["n_boot"] = 200
    N = len(step1.variants(design))
    assert N == 2 and set(step1.variants(design)) == {'qwen_current', 'qwenT_current'}

    evals, tables = {}, {}
    for ds in design["datasets"]:
        env = step1.setup(ds, shared, mock=True, sample_path=sample, sizes=SIZES, decisions_path=dec)
        info = step1.describe(env)
        assert info["questions"] > 0 and info["with_expert_evidence"] > 0, info
        first = dev_sample.ensure(ds, env.loader, 42, sample, SIZES)
        assert first == dev_sample.ensure(ds, env.loader, 999, sample, SIZES), "the sample must never be drawn again"
        assert len(step1.estimate(env, design)) == N
        assert step1.run(env, design, confirm=False, out_dir=out) == [], "nothing may run without confirm=True"

        step1.run(env, design, confirm=True, limit_docs=1, out_dir=out, concurrency=4)          # the pilot
        pilot = step1.projected_cost(env, design, step1.load_runs(env, design, out))
        assert len(pilot) == N and (pilot.questions_done < pilot.questions_total).all()
        full = step1.run(env, design, confirm=True, out_dir=out, concurrency=4)                  # the full run
        assert all(s["errors_now"] == 0 for s in full)
        again = step1.run(env, design, confirm=True, out_dir=out, concurrency=4)                 # resume: nothing left
        assert all(s["ran_now"] == 0 for s in again), "finished questions must be skipped"

        runs = step1.load_runs(env, design, out)
        assert all(len(r) == len(env.tasks) for r in runs.values())
        table, scores, W = step1.evaluate(env, design, runs)       # also checks fast metric == official metric
        assert len(table) == N and table["complete"].all()
        main_col = f"{step1.MAIN[ds]} model_decides"
        assert ((table["interval_low"] <= table[main_col] + 1e-9) & (table[main_col] <= table["interval_high"] + 1e-9)).all()
        evals[ds], tables[ds] = (table, scores, W), table
        assert len(step1.plots(table, ds, out)) == 2
        assert os.path.exists(step1.write_answers(env, runs, out))
        for v in step1.variants(design):
            assert os.path.exists(os.path.join(step1.run_dir(out, ds, v), "prompts_used", "system.txt"))
        print(f"ok  {ds}: {N} variants, {len(env.tasks)} questions each")
        print(table[["variant", main_col, f"{step1.MAIN[ds]} like_paper", "cost_per_question_cents"]].round(3).to_string(index=False))

    decision, comps = step1.decide(evals, design, decisions_path=dec)
    assert set(decision["prompt_per_model"]) == set(design["model_settings"]) and decision["qwen"]["thinking"] in (True, False)
    assert len(comps) == 2                    # Qwen thinking off vs on, one row per dataset
    assert D.require(step1.STEP, dec)["status"] == "passed"
    assert os.path.exists(step1.write_summary(tables, comps, decision, out))
    assert os.path.exists(os.path.join(tmp, "results", "run_log.csv"))

    capped = copy.deepcopy(design)                                 # the cost cap: a new run must refuse to spend more
    capped["cost_cap_usd"] = 0.0
    env = step1.setup("legal", shared, mock=True, sample_path=sample, sizes=SIZES, decisions_path=dec)
    out2 = os.path.join(tmp, "results2", "step1_qwen_thinking")
    s = step1.run(env, capped, confirm=True, names=["qwen_current"], out_dir=out2, concurrency=2)
    assert s[0]["ran_now"] == 0 and s[0]["errors_now"] == len(env.tasks), "the cap must stop the run"

    try:                                                           # Step 1 refuses to start before Step 0 passed
        step1.setup("legal", shared, mock=True, sample_path=sample, sizes=SIZES, decisions_path=os.path.join(tmp, "none.yaml"))
        raise AssertionError("setup must refuse without Step 0")
    except RuntimeError:
        pass
    print("\ndecision:", {k: v for k, v in decision.items() if k != "ranking"})
    print("\nSTEP 1 TEST PASSED")


if __name__ == "__main__":
    main()
