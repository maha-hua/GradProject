"""
Free test of Step 6 (the final test) from start to finish, with fake models and the tiny synthetic datasets.
It checks the pipeline, not the science: Step 6 refuses to start before Steps 0 to 3; every model uses the chosen
search and its query prompt; notebooks a and b never touch each other's files; the model of the full document is
chosen by the written rule, once; notebook c waits for the first answers of b; runs resume; each notebook has its
own cost cap; and every table, workbook and plot is written.

    python tests/test_step6.py
"""
import os
import shutil
import sys
import tempfile

import yaml

os.environ.setdefault("MPLBACKEND", "Agg")
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import run                                                     # noqa: E402
from core import decisions as D                                # noqa: E402
from core.io import read_jsonl                                 # noqa: E402
from evaluation import step6 as S                              # noqa: E402
from tests.make_fixtures import make_all                       # noqa: E402
from tests.test_step2 import add_titles                        # noqa: E402

EARLIER = ("step0_check_basics", "step1_qwen_thinking", "step2_search", "step3_search_effect")


def tree(folder):
    out = {}
    for root, _, files in os.walk(folder):
        for f in files:
            p = os.path.join(root, f)
            out[os.path.relpath(p, folder)] = os.path.getmtime(p)
    return out


def main():
    tmp = tempfile.mkdtemp(prefix="gp_step6_")
    shared = make_all(os.path.join(tmp, "shared"))
    add_titles(shared)
    out, dec = os.path.join(tmp, "results", "step6_final_test"), os.path.join(tmp, "decisions.yaml")
    design = D.load_step(S.STEP)
    design["confidence"]["n_boot"] = 200
    kw = dict(shared=shared, out_dir=out, mock=True, decisions_path=dec)

    # --- refuses to start until Steps 0 to 3 have passed
    passed = {}
    for step in EARLIER:
        with open(dec, "w", encoding="utf-8") as f:
            yaml.safe_dump(passed, f)
        try:
            S.setup("legal", design, **kw)
            raise AssertionError(f"setup must refuse before {step}")
        except RuntimeError:
            pass
        passed[step] = {"status": "passed", "qwen": {"thinking": False}}
    with open(dec, "w", encoding="utf-8") as f:
        yaml.safe_dump(passed, f)

    res_all, envs = {}, []
    for ds in design["datasets"]:
        env = S.setup(ds, design, **kw)
        envs.append(env)
        info = S.describe(env)
        assert info["split"] == "test" and info["questions"] > 0 and info["query_prompt"] == "query_options", info
        r = env.cfg["retrieval"]                                  # the chosen search = search 6 of Step 2
        assert r["unit"] == "sentence" and r["keyword_search"] and r["skip_headings"] and r["max_units"] == 32, r
        assert "mxbai" in r["rerank_model"] and env.cfg["query_prompt"]["kind"] == "options"
        n = len(env.tasks)

        ids = {p: [x.id for x in S.plan(env, p)] for p in "abc"}
        assert ids["a"] == ["exp1/qwen", "exp1/glimmer", "exp1/deepseek", "exp2/BEST"], ids["a"]
        assert ids["b"][:3] == ["stage_a/qwen", "stage_a/glimmer", "stage_a/deepseek"] and len(ids["b"]) == 9, ids["b"]
        assert ids["c"] == ["exp4/multi", "exp5/multi"]
        assert len(S.estimate(env)) == 15 and S.estimate(env, "a").rough_cost_usd.sum() > 0
        assert S.run(env, "a", confirm=False) == []

        # --- notebook c cannot start before b: nothing is run, nothing is paid
        assert S.ready(env, "c") and S.run(env, "c", confirm=True, concurrency=4) == []
        assert not os.path.exists(os.path.join(S.raw_root(out), "exp4_multi", ds))

        # --- notebook a: pilot, full, the rule, then the full document
        pilot = S.run(env, "a", confirm=True, limit_docs=1, concurrency=4)
        assert len(pilot) == 3 and all(s["errors_now"] == 0 for s in pilot)
        pc = S.projected_cost(env, "a")
        assert len(pc) == 3 and (pc.questions_done < pc.questions_total).all()
        try:
            S.choose_full_document(env)
            raise AssertionError("the model must not be chosen before experiment 1 is complete")
        except RuntimeError:
            pass
        S.run(env, "a", confirm=True, concurrency=4)
        assert S.full_document_model(env) is None, "the rule is applied by its own cell, not by run()"
        choice = S.choose_full_document(env)
        main = design["main_metric"][ds]
        top = max(choice["experiment_1"], key=lambda m: (choice["experiment_1"][m][main], -choice["experiment_1"][m]["cost_per_question_cents"]))
        assert choice["model"] == top and S.full_document_model(env) == top
        assert S.choose_full_document(env) == choice, "the model must be chosen once"
        assert [x.id for x in S.plan(env, "a")][-1] == f"exp2/{top}"
        full = S.run(env, "a", confirm=True, concurrency=4)
        assert all(s["errors_now"] == 0 for s in full) and full[-1]["ran_now"] == n and full[-1]["variant"] == top
        assert all(s["ran_now"] == 0 for s in S.run(env, "a", confirm=True, concurrency=4)), "resume failed"
        assert bool(S.status(env, "a").complete.all())
        ra = S.results(env, "a")
        assert ra.complete and len(ra.table) == 4 and set(ra.table.notebook) == {"step6a"}
        assert ra.table.loc[ra.table.run.str.startswith("exp1"), f"{main} like_paper (exp 1 only)"].notna().all()
        assert (ra.comparisons.verdict.str.startswith("waits for")).all(), "a alone has nothing to compare with yet"

        # --- notebook b: must not touch a single file of notebook a
        before_b = tree(S.raw_root(out))
        pilot = S.run(env, "b", confirm=True, limit_docs=1, concurrency=4)
        assert len(pilot) == 9 and all(s["errors_now"] == 0 for s in pilot)
        S.run(env, "b", confirm=True, concurrency=4)
        assert all(s["ran_now"] == 0 for s in S.run(env, "b", confirm=True, concurrency=4)), "resume failed"
        after_b = tree(S.raw_root(out))
        assert all(after_b[k] == v for k, v in before_b.items() if k.startswith(("exp1_gold", "exp2_full"))), \
            "notebook b changed files of notebook a"
        for m in design["single_models"]:
            sa = read_jsonl(os.path.join(S.raw_root(out), "stage_a", ds, "test", f"{m}.jsonl"))
            assert len(sa) == n and all(x["trace"]["query_prompt"] == "query_options" for x in sa)
            assert all(len(x["trace"]["retrieved_uids"]) <= 32 for x in sa), "sentence budget not respected"
            assert all(x["models"] == {"single": m} for x in sa)
        rb = S.results(env, "b")
        assert rb.complete and len(rb.table) == 6 and rb.table.expert_sentences_returned.notna().all()
        assert len(rb.fbnc) == 9 and (~rb.comparisons.verdict.str.startswith("waits")).sum() >= 7   # 1 vs 3, 2 vs 3, 3 vs 3b

        # --- notebook c: starts from the first answers of b
        assert S.ready(env, "c") == ""
        S.run(env, "c", confirm=True, limit_docs=1, concurrency=4)
        full = S.run(env, "c", confirm=True, concurrency=4)
        assert all(s["errors_now"] == 0 for s in full)
        rc = S.results(env, "c")
        assert rc.complete and len(rc.table) == 2 and len(rc.agents) == 2
        assert rc.runs["exp4/multi"][0]["models"] == {"agent_a": "qwen", "agent_b": "glimmer", "arbiter": "deepseek"}
        a = rc.agents.iloc[0]
        assert abs(a[["agreed_at_once", "agreed_after_revision", "sent_to_arbiter"]].sum() - 1) < 1e-9
        assert len(rc.comparisons) == 10 and not rc.comparisons.verdict.str.startswith("waits").any()
        first = {x["doc_id"] + "|" + x["item_id"]: x["trace"]["initial"]["qwen"]["answer"] for x in rc.runs["exp4/multi"]}
        exp3 = {x["doc_id"] + "|" + x["item_id"]: x["final_answer"] for x in rb.runs["exp3/qwen"]}
        assert first == exp3, "experiment 4 must start from the answers of experiment 3"

        # --- each notebook: its cap, its money, its files
        sa, sb, sc = (S.spent_so_far(out, p) for p in "abc")
        assert min(sa, sb, sc) > 0 and abs(S.spent_so_far(out) - (sa + sb + sc)) < 1e-9
        for p, r in (("a", ra), ("b", rb), ("c", rc)):
            assert len(S.plots(r.table, ds, design, p, out)) == 2
            for path in S.write_answers(env, r.runs):
                assert os.path.exists(path), path

        # --- everything together
        r = S.results(env)
        assert r.complete and len(r.table) == 12 and r.table.interval_low.notna().all()
        for colname in [S.KEY[k] for k in design["metrics"][ds]]:
            assert colname in r.table.columns and r.table[colname].notna().all(), colname
        assert len(r.comparisons) == len(design["comparisons"]) and not r.comparisons.verdict.str.startswith("waits").any()
        assert len(S.plots(r.table, ds, design, None, out)) == 2
        res_all[ds] = r

    for p in "abc":
        res = {e.dataset: S.results(e, p) for e in envs}
        assert os.path.exists(S.write_summary(res, envs, design, p, out))
    path = S.write_summary(res_all, envs, design, None, out)
    assert path.endswith("final_summary.xlsx") and os.path.exists(path)
    listing = S.files(out)
    assert {"final_summary.xlsx", "step6a_summary.xlsx", "medical_exp1_expert_evidence_answers.xlsx",
            "legal_exp5_two_agents_research_answers.xlsx", "medical_exp3b_single_agent_research_answers.xlsx"} <= set(listing.file)
    assert len(listing[listing.folder == "excel"]) == 4 + 12 and len(listing[listing.folder == "plots"]) == 16
    d = S.record(design, res_all, envs, dec)
    assert d["status"] == "passed" and d["search"] == "s6_options" and set(d["full_document_model"]) == {"medical", "legal"}
    assert D.load_decisions(dec)["step3_search_effect"]["status"] == "passed", "an earlier decision was lost"
    assert {f for f in os.listdir(out) if f.startswith("run_log")} == {"run_log_step6a.csv", "run_log_step6b.csv", "run_log_step6c.csv"}

    # --- the cost cap of a notebook stops it before anything is sent
    capped = dict(design, parts={**design["parts"], "b": dict(design["parts"]["b"], cost_cap_usd=0)})
    env0 = S.setup("legal", capped, shared=shared, out_dir=os.path.join(tmp, "capped"), mock=True, decisions_path=dec)
    assert S.run(env0, "b", confirm=True, concurrency=4) == []

    # --- the command line: one model for a single-agent experiment
    cli = os.path.join(tmp, "cli")
    s = run.main(["--exp", "exp1", "--dataset", "legal", "--split", "test", "--model", "deepseek", "--mock",
                  "--shared", shared, "--results", cli, "--concurrency", "4"])
    assert s[0]["errors_now"] == 0 and s[0]["variant"] == "deepseek"
    for bad in (["--exp", "exp4", "--model", "qwen"], ["--exp", "exp1", "--model", "nobody"]):
        try:
            run.main(bad + ["--dataset", "legal", "--split", "test", "--mock", "--shared", shared, "--results", cli])
            raise AssertionError(f"{bad} must be refused")
        except SystemExit:
            pass

    shutil.rmtree(tmp, ignore_errors=True)
    print("\nSTEP 6 TEST PASSED")


if __name__ == "__main__":
    main()
