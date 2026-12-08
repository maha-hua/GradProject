"""
Tests of the search code. No model download, no cost.

  python tests/test_retrieval.py

1. With the default settings the new retriever returns EXACTLY what the v1.0 retriever returns
   (tfidf path and the 'bge' path with stand-in models), on every question of both datasets.
2. Sentence search with neighbours respects the sentence budget and the section borders.
3. Keyword search, fusion, merging of passages, and saving/restoring passages behave as documented.
4. The search tests run end to end and write the Excel summary and the plot.
"""
import copy
import os
import shutil
import sys
import tempfile

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from core.io import apply_overrides, chunks_to_json, load_config, use_mock_models   # noqa: E402
from data.base import load_dataset                                                    # noqa: E402
from retrieval import Retriever, chunk_uids, merge_chunks, new_chunks_only           # noqa: E402
from retrieval.fusion import rrf                                                      # noqa: E402
from retrieval.keyword import BM25                                                    # noqa: E402
from retrieval.legacy_v10 import Retriever as OldRetriever                            # noqa: E402
from tests.make_fixtures import make_all                                              # noqa: E402

SENT = {"unit": "sentence", "neighbors": 1, "k_candidates": 12, "top_k": 32, "max_units": 6}


def all_tasks(shared, dataset):
    cfg = load_config(dataset)
    loader = load_dataset(cfg, shared)
    return [t for split in ("train", "valid", "test") for t in loader.tasks(split)]


def with_retrieval(cfg, changes):
    c = copy.deepcopy(cfg)
    apply_overrides(c, {"retrieval": changes})
    return c


def same_as_v10(shared, kind):
    n = 0
    for ds in ("medical", "legal"):
        cfg = load_config(ds)
        if kind == "tfidf":
            use_mock_models(cfg)
        new, old = Retriever(cfg), OldRetriever(cfg)
        for t in all_tasks(shared, ds):
            for q in (t.item.query, t.item.question):
                a = [(c["cid"], c["ids"], c["render"]) for c in new.retrieve(t.doc, q)]
                b = [(c["cid"], c["ids"], c["render"]) for c in old.retrieve(t.doc, q)]
                assert a == b, f"{kind}: differs from v1.0 on {ds} {t.key}"
                n += 1
    print(f"  ok  default settings == v1.0 retriever ({kind}, {n} searches)")


def sentence_mode(shared):
    for ds in ("medical", "legal"):
        cfg = with_retrieval(use_mock_models(load_config(ds)), SENT)
        ret = Retriever(cfg)
        for t in all_tasks(shared, ds)[:40]:
            d = ret.retrieve_detailed(t.doc, t.item.query)
            uids = chunk_uids(d["chunks"])
            assert 0 < len(uids) <= SENT["max_units"], "sentence budget not respected"
            pos = {u.uid: i for i, u in enumerate(t.doc.units)}
            for b in d["chunks"]:                                  # a passage never crosses a section
                secs = {t.doc.units[pos[i]].section for i in b["ids"]}
                assert len(secs) == 1, "passage crosses a section"
                p = [pos[i] for i in b["ids"]]
                assert p == list(range(p[0], p[0] + len(p))), "passage is not a run of consecutive sentences"
            cids = [b["cid"] for b in d["chunks"]]
            assert cids == sorted(cids), "passages not in document order"
            assert set(d["seeds"]) <= {pos[i] for i in uids}, "a chosen sentence is missing from the output"
            # saved and restored passages give the same text
            back = ret.restore(t.doc, chunks_to_json(d["chunks"]))
            assert [b["render"] for b in back] == [b["render"] for b in d["chunks"]]
    print("  ok  sentence search + neighbours: budget, sections, order, save/restore")


def keyword_and_fusion():
    texts = ["the trial was funded by a grant", "randomisation used sealed envelopes", "patients gave consent"]
    s = BM25(texts).scores("sealed envelopes randomisation")
    assert s.argmax() == 1 and s[0] == 0 and s[2] == 0
    assert rrf([[2, 0, 1], [0, 2]], k=60)[:2] == [2, 0] or rrf([[2, 0, 1], [0, 2]], k=60)[:2] == [0, 2]
    assert rrf([[5, 6, 7], []]) == [5, 6, 7], "an empty keyword ranking must not change the order"
    assert rrf([[1, 2, 3], [3]])[0] == 3, "a piece found by both searches comes first"
    print("  ok  keyword search and fusion")


def keyword_changes_search(shared):
    cfg = use_mock_models(load_config("medical"))
    plain = Retriever(with_retrieval(cfg, SENT))
    both = Retriever(with_retrieval(cfg, {**SENT, "keyword_search": True}))
    mmr = Retriever(with_retrieval(cfg, {**SENT, "mmr_lambda": 0.5}))
    for t in all_tasks(shared, "medical")[:20]:
        for r in (plain, both, mmr):
            assert 0 < len(chunk_uids(r.retrieve(t.doc, t.item.query))) <= SENT["max_units"]
    print("  ok  keyword search and MMR run inside the pipeline")


def merging(shared):
    cfg = with_retrieval(use_mock_models(load_config("legal")), SENT)
    ret = Retriever(cfg)
    t = all_tasks(shared, "legal")[0]
    a = ret.retrieve(t.doc, t.item.query)
    b = ret.retrieve(t.doc, "license employees")
    m = merge_chunks(a, b)
    assert chunk_uids(m) == sorted(set(chunk_uids(a)) | set(chunk_uids(b))), "merge lost or invented sentences"
    assert len(chunk_uids(m)) == sum(len(x["ids"]) for x in m), "a sentence appears twice after merging"
    n = new_chunks_only(b, a)
    assert set(chunk_uids(n)) == set(chunk_uids(b)) - set(chunk_uids(a))
    print("  ok  merging passages from two searches")


def search_tests_end_to_end(shared, tmp):
    from evaluation import retrieval_tests as rt
    results = os.path.join(tmp, "results")
    for ds in ("medical", "legal"):
        df = rt.main(["run", "--dataset", ds, "--split", "train", "--shared", shared, "--results", results,
                      "--tfidf", "--check_v10", "--all_tasks",
                      "--tests", "test0_current,test1_sentence_w1,test2_keywords_w1,test3_question_query,extra_mmr"])
        assert len(df) == 5 and df["recall"].between(0, 1).all()
        base = rt.tests_dir(results, ds, "train")
        for f in ("summary.xlsx", "summary.csv", "recall.png", "test0_current/rows.jsonl", "test0_current/config_used.yaml"):
            assert os.path.exists(os.path.join(base, f)), f"missing {f}"
        again = rt.main(["run", "--dataset", ds, "--split", "train", "--shared", shared, "--results", results,
                         "--tfidf", "--all_tasks", "--tests", "test0_current"])
        assert len(again) == 5, "report must still list every test after a re-run"
        # model-written queries: cost estimate only, then the mock run
        assert rt.main(["write-queries", "--dataset", ds, "--split", "train", "--model", "qwen", "--shared", shared,
                        "--results", results, "--mock"]) is None
        rt.main(["write-queries", "--dataset", ds, "--split", "train", "--model", "qwen", "--shared", shared,
                 "--results", results, "--mock", "--yes"])
        shutil.copytree(os.path.join(results, "_mock", "development"), os.path.join(results, "development"),
                        dirs_exist_ok=True)
        df = rt.main(["run", "--dataset", ds, "--split", "train", "--shared", shared, "--results", results,
                      "--tfidf", "--tests", "test3_model_query"])
        assert "test3_model_query" in set(df["test"])
    print("  ok  search tests end to end (run, resume, report, model-written queries)")
    return results


def main():
    tmp = tempfile.mkdtemp(prefix="gp_retrieval_")
    shared = make_all(os.path.join(tmp, "shared"))
    same_as_v10(shared, "tfidf")
    from tests import fake_models
    fake_models.install()
    same_as_v10(shared, "bge")
    sentence_mode(shared)
    keyword_and_fusion()
    keyword_changes_search(shared)
    merging(shared)
    results = search_tests_end_to_end(shared, tmp)
    keep = os.environ.get("KEEP_RESULTS")
    if keep:
        shutil.copytree(results, keep, dirs_exist_ok=True)
    shutil.rmtree(tmp, ignore_errors=True)
    print("\nRETRIEVAL TESTS PASSED")


if __name__ == "__main__":
    main()
