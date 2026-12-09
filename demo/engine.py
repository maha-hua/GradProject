"""
The demo engine: answers ONE checklist question on ONE test document, live, with the code of the final test,
and puts the expert's answer and evidence next to it.

Nothing here is new research logic. It calls the same parts as the experiments:
  experiments/stage_a.py      first answer of an agent (own query -> search -> judge) = experiment 3
  agents/research.py          searching again (experiment 3b)
  agents/multi_agent.py       two agents, revision, arbiter (experiments 4 and 5)
  evaluation/rules.py         the two fixed rules (A: no evidence, B: conditional questions)

The data are the TEST split only, read with the normal loaders from demo/data/ (built by build_pack.py).
"""
import copy
import os
import re
import sys
import threading
import time

import yaml

HERE = os.path.dirname(os.path.abspath(__file__))
CODE = os.path.join(os.path.dirname(HERE), "code")
sys.path.insert(0, CODE)

from agents.agent import Agent, judgment_dict                       # noqa: E402
from agents.llm import Usage, build_llms                            # noqa: E402
from agents.multi_agent import run_multi                            # noqa: E402
from agents.research import research                                # noqa: E402
from agents.stage_a_utils import needs_more_evidence, stage_a_view  # noqa: E402
from core import decisions as D                                     # noqa: E402
from core.context import Ctx, make_record, usage_from_json          # noqa: E402
from core.io import load_config, use_mock_models                    # noqa: E402
from data.base import load_dataset                                  # noqa: E402
from evaluation import rules                                        # noqa: E402
from experiments import stage_a                                     # noqa: E402
from retrieval import Retriever, chunk_uids                         # noqa: E402
from retrieval import models as search_models                      # noqa: E402

PATH_LABEL = {"single": "one agent, one search", "sufficient_kept": "one agent; the first search was enough",
              "research": "one agent searched again", "agreed": "the two agents agreed",
              "revised": "the two agents agreed after the revision round", "arbiter": "the arbiter decided"}


def load_settings():
    with open(os.path.join(HERE, "systems.yaml"), encoding="utf-8") as f:
        return yaml.safe_load(f)


def search_overrides():
    """The search of the final test: its retrieval settings and its query prompt."""
    design = D.load_step("step6_final_test")
    s2 = D.load_step("step2_search")
    v = next(x for x in s2["variants"] if x["name"] == design["search"]["variant"])
    qp = s2["query_prompts"][v["query_prompt"]]
    ov = {"retrieval": copy.deepcopy(v.get("retrieval") or {}),
          "query_prompt": {"name": v["query_prompt"], "file": qp["file"], "kind": qp["kind"]}}
    return ov, design


def fmt(item, answer):
    """3 -> 'Not reported'; [1, 2] -> 'Grant; Sponsor'."""
    if answer is None:
        return "(no usable answer)"
    nums = answer if isinstance(answer, list) else [answer]
    if not nums:
        return "(none)"
    return "; ".join(item.options[n - 1] if 1 <= n <= len(item.options) else str(n) for n in nums)


def same(a, b):
    if isinstance(a, list) or isinstance(b, list):
        return sorted(a or []) == sorted(b or [])
    return a == b


class Engine:
    def __init__(self, shared=None, mock=False, warm_up=True):
        self.data_dir = shared or HERE            # the loaders read <shared>/data/medical and <shared>/data/legal
        self.mock = mock
        self.S = load_settings()
        self.search_ov, self.design = search_overrides()
        self.spent = 0.0
        self.lock = threading.Lock()
        self._loaders, self._tasks, self._retrievers, self._ctx = {}, {}, {}, {}
        self.speed = {}                                  # what the start-up check measured (shown in /api/meta)
        self._build_lock = threading.Lock()
        self._picked = threading.Event()                 # the re-ranker precision is chosen before any search
        if mock:
            self._picked.set()
        self.warm = {}                                   # documents whose search index is ready, per dataset
        for ds in self.S["datasets"]:
            self._load(ds)
        self.speed["saved_index_files"] = 0 if mock else self._load_saved_index()
        if not mock and warm_up:
            threading.Thread(target=self._warm_up, daemon=True).start()
        elif not mock:
            self._picked.set()

    def _load_saved_index(self):
        """The embeddings built by build_index.py, put in the search's own cache (same key: model + MD5 of the
        texts). A document whose text or search settings changed has no matching file and is embedded live."""
        import numpy as np
        folder = os.path.join(self.data_dir, "data", "index")
        if not os.path.isdir(folder):
            return 0
        name = load_config("medical", copy.deepcopy(self.search_ov))["retrieval"]["embed_model"]
        n = 0
        for f in os.listdir(folder):
            if f.endswith(".npy"):
                search_models._EMBEDDINGS[(name, f[:-4])] = np.load(os.path.join(folder, f))
                n += 1
        return n

    # ------------------------------------------------------------------ speed (the demo runs on a small CPU)
    def _pick_reranker(self):
        """The re-ranker loads in half precision; on some CPUs that is many times slower than full precision.
        Both give the same model; time a small batch with each and keep the faster one."""
        import torch
        from sentence_transformers import CrossEncoder
        name = self.search_ov["retrieval"].get("rerank_model") or load_config("medical")["retrieval"]["rerank_model"]
        pairs = [("funding of the trial", "The trial was funded by a national research grant. " * 6)] * 8
        best = None
        for label, kw in (("default", {}), ("float32", {"model_kwargs": {"dtype": torch.float32}})):
            try:
                m = CrossEncoder(name, **kw)
                m.predict(pairs[:1])
                t0 = time.time()
                m.predict(pairs)
                sec = time.time() - t0
            except Exception as e:                         # keep the other one
                self.speed[f"rerank_{label}"] = repr(e)[:120]
                continue
            self.speed[f"rerank_{label}_s"] = round(sec, 2)
            if best is None or sec < best[0]:
                best = (sec, label, m)
        if best:
            search_models._RERANKERS[name] = best[2]
            self.speed["rerank_used"] = best[1]
        self.speed["torch_threads"] = torch.get_num_threads()

    def _warm_up(self):
        """Builds the search index of every test document in the background, so a question is fast.
        A question on a document that is not ready yet builds that one document first."""
        try:
            t0 = time.time()
            try:
                self._pick_reranker()
            finally:
                self._picked.set()
            for ds in self.S["datasets"]:
                self._retriever(ds)
            self.speed["models_loaded_s"] = round(time.time() - t0, 1)
            for ds in self.S["datasets"]:
                docs = {t.doc.doc_id: t.doc for t in self._tasks[ds].values()}
                self.warm[ds] = [0, len(docs)]
                for d in docs.values():
                    self._retrievers[ds].prepare([d])
                    self.warm[ds][0] += 1
            self.speed["all_documents_ready_s"] = round(time.time() - t0, 1)
        except Exception as e:
            self.speed["warm_up_error"] = repr(e)[:300]

    # ------------------------------------------------------------------ data
    def _load(self, ds):
        cfg = load_config(ds)
        loader = load_dataset(cfg, self.data_dir)
        tasks = loader.tasks(self.S["split"])
        self._loaders[ds] = loader
        self._tasks[ds] = {t.key: t for t in tasks}

    def documents(self, ds):
        seen, out = set(), []
        for t in self._tasks[ds].values():
            d = t.doc
            if d.doc_id in seen:
                continue
            seen.add(d.doc_id)
            if ds == "medical":
                kind = "Protocol" if d.doc_id.endswith("_1") else "Results"
                label = f"Trial {t.meta['pairid']} · {kind}"
            else:
                name = self._contract_names().get(t.meta["contract_id"], "")
                label = f"Contract {t.meta['contract_id']}" + (f" · {name}" if name else "")
            num = [int(x) for x in re.findall(r"\d+", d.doc_id)]
            out.append({"id": d.doc_id, "label": label, "sentences": len(d.units), "_k": num})
        out.sort(key=lambda x: x.pop("_k"))
        return out

    def _contract_names(self):
        """Contract id -> its file name without the extension (shown in the document list)."""
        try:
            docs = self._loaders["legal"]._load(self.S["split"])["documents"]
            return {d["id"]: re.sub(r"\.(pdf|txt|html?|docx?)$", "", d.get("file_name", ""), flags=re.I).strip()[:60]
                    for d in docs}
        except Exception:
            return {}

    def questions(self, ds, doc_id):
        out = []
        short = self._legal_short() if ds == "legal" else {}
        for t in self._tasks[ds].values():
            if t.doc.doc_id != doc_id:
                continue
            it = t.item
            if ds == "medical":
                num = rules.number_of(it.question) or it.item_id
                text = it.question.split(".", 1)[1].strip() if "." in it.question else it.question
                text = re.sub(r"^\[(Both|Protocol|Results)\]\s*", "", text)
            else:
                num = it.item_id.replace("nda-", "")
                text = short.get(it.item_id) or it.question
            out.append({"id": it.item_id, "num": num, "text": text, "full": it.question,
                        "options": list(it.options),
                        "parents": [{"id": p.item.item_id, "num": rules.number_of(p.item.question)}
                                    for p in self._parents(ds, t)]})
        return out

    def _legal_short(self):
        try:
            labels = self._loaders["legal"]._load(self.S["split"])["labels"]
            return {k: v.get("hypothesis") for k, v in labels.items()}
        except Exception:
            return {}

    # ------------------------------------------------------------------ systems
    def available(self, key):
        s = self.S["systems"][key]
        return self.mock or bool(os.environ.get(s["needs_key"], "").strip())

    def systems(self, ds):
        out = []
        for key, s in self.S["systems"].items():
            m = self.S["measured"][ds].get(key, {})
            out.append({"key": key, "label": s["label"], "sub": s["sub"], "kind": s["kind"], "exp": s["exp"],
                        "test_f1": m.get("f1"), "test_accuracy": m.get("accuracy"),
                        "usd_per_question": m.get("usd"), "available": self.available(key)})
        return out

    def _retriever(self, ds):
        self._picked.wait(timeout=600)
        with self._build_lock:
            return self._make_retriever(ds)

    def _make_retriever(self, ds):
        if ds not in self._retrievers:
            cfg = load_config(ds, copy.deepcopy(self.search_ov))
            if self.mock:
                use_mock_models(cfg)
            self._retrievers[ds] = Retriever(cfg)
        return self._retrievers[ds]

    def _context(self, ds, key):
        if (ds, key) in self._ctx:
            return self._ctx[(ds, key)]
        retriever = self._retriever(ds)
        s = self.S["systems"][key]
        ov = copy.deepcopy(self.search_ov)
        claude = {k: copy.deepcopy(v) for k, v in self.S["claude_models"].items()}
        ov["models"] = claude
        if s["kind"] == "single":
            ov.update({"agents": [s["model"]], "best_single": s["model"]})
        else:
            two = self.design["two_agents"]
            ov.update({"agents": list(two["agents"]), "arbiter": two["arbiter"]})
        cfg = load_config(ds, ov)
        if self.mock:
            use_mock_models(cfg)
        # only build clients for the models this system uses (a Claude key is not needed for Qwen)
        used = set(cfg["agents"]) | ({cfg["arbiter"]} if s["kind"] == "multi" else set())
        cfg["models"] = {k: v for k, v in cfg["models"].items() if k in used}
        llms = build_llms(cfg, None)                       # no cache: the demo shows the real cost
        agents = {k: Agent(k, llms[k], cfg, retriever) for k in cfg["agents"]}
        ctx = Ctx(cfg, self._loaders[ds], retriever, llms, agents, self.data_dir, "", "")
        self._ctx[(ds, key)] = ctx
        return ctx

    # ------------------------------------------------------------------ answering
    def _answer(self, ctx, task, key):
        """One question with one system, exactly as in the final test. Returns (record, agents view)."""
        t0 = time.time()
        s = self.S["systems"][key]
        first = {n: stage_a.make_fn(ctx, n)(task) for n in ctx.agent_names}          # experiment 3 / Stage A
        view = {n: {"query": r["trace"]["query"], "answer": r["trace"]["judgment"]["answer"],
                    "cited": r["trace"]["judgment"]["cited"], "rationale": r["trace"]["judgment"]["rationale"]}
                for n, r in first.items()}
        if s["kind"] == "single":
            name = s["model"]
            rec = first[name]
            if s["exp"] == "exp3":
                return rec, view
            # experiment 3b: search again only when the evidence is missing (same rule as the final test)
            agent = ctx.agents[name]
            j, chunks, q = stage_a_view(ctx, rec, task)
            reason = needs_more_evidence(j, task.item)
            trace = {"query": q, "initial": judgment_dict(j), "retrieved_uids": chunk_uids(chunks), "trigger": reason}
            if reason is None:
                return make_record(ctx, task, "exp3b", {"single": name}, j.answer, j.cited, "sufficient_kept",
                                   trace, Usage(), reused=usage_from_json(rec), t0=t0), view
            r = research(agent, task, j, chunks)
            jf = r["judgment"]
            trace.update({"research_query": r["query"], "final": judgment_dict(jf)})
            view[name].update({"second_query": r["query"], "revised_answer": jf.answer,
                               "revised_rationale": jf.rationale, "why_again": reason})
            return make_record(ctx, task, "exp3b", {"single": name}, jf.answer, jf.cited, "research", trace,
                               r["usage"], reused=usage_from_json(rec), t0=t0), view
        a, b = ctx.agent_names
        final, cited, path, trace, use = run_multi(ctx, task, first[a], first[b], s["exp"] == "exp5")
        reused = usage_from_json(first[a]).add(usage_from_json(first[b]))
        for n in (a, b):
            rv = (trace.get("revised") or {}).get(n)
            if rv:
                view[n].update({"revised_answer": rv["answer"], "revised_rationale": rv["rationale"],
                                "second_query": trace.get(f"{n}_research_query", "")})
        rec = make_record(ctx, task, s["exp"], {"agent_a": a, "agent_b": b, "arbiter": ctx.cfg["arbiter"]},
                          final, cited, path, trace, use, reused=reused, t0=t0)
        if trace.get("arbiter"):
            view["arbiter"] = {"model": ctx.cfg["arbiter"], "answer": trace["arbiter"]["answer"],
                               "cited": trace["arbiter"]["cited"], "rationale": trace["arbiter"]["rationale"]}
        return rec, view

    def _parents(self, ds, task):
        """Rule B needs the answer of the parent question(s) ('32b. [If 32a=No]' needs 32a)."""
        if ds != "medical":
            return []
        num = rules.number_of(task.item.question)
        if num == "14d":
            want = set(rules.P14D_PARENTS)
        else:
            m = rules.CONDITION.search(str(task.item.question))
            want = {m.group(1)} if m else set()
        return [t for t in self._tasks[ds].values()
                if t.doc.doc_id == task.doc.doc_id and rules.number_of(t.item.question) in want]

    def run(self, ds, doc_id, item_id, key, stage=lambda text: None, known=None):
        """known: {parent item_id: (answer, cited uids)} = answers of parent questions already given on this
        document by this system (from the history); they are used for rule B instead of asking again."""
        known = known or {}
        if key not in self.S["systems"]:
            raise ValueError(f"unknown system {key}")
        if not self.available(key):
            raise PermissionError(f"{self.S['systems'][key]['label']} needs {self.S['systems'][key]['needs_key']}")
        with self.lock:
            if self.spent >= self.S["spend_cap_usd"]:
                raise PermissionError(f"the demo has spent its limit (${self.S['spend_cap_usd']}); "
                                      "restart it or raise spend_cap_usd in demo/systems.yaml")
        task = self._tasks[ds].get(f"{doc_id}|{item_id}")
        if task is None:
            raise KeyError("this question does not apply to this document")
        t0 = time.time()
        stage("Loading the search models")
        ctx = self._context(ds, key)
        stage("Reading the document")
        ctx.retriever.prepare([task.doc])
        t_doc = time.time() - t0
        parents = self._parents(ds, task)
        ask = [t for t in parents if t.item.item_id not in known]
        stage("Searching the document and asking the model" + (" (and its parent question, for rule B)" if ask else ""))
        done = {}
        for t in parents:
            if t.item.item_id in known:
                ans, cited = known[t.item.item_id]
                done[t.key] = ({"doc_id": doc_id, "item_id": t.item.item_id, "final_answer": ans,
                                "cited_units": list(cited), "path": "saved", "trace": {}, "cost_usd": 0.0,
                                "in_tokens": 0, "out_tokens": 0, "n_calls": 0}, {})
            else:
                done[t.key] = self._answer(ctx, t, key)
        done[task.key] = self._answer(ctx, task, key)
        recs = [r for r, _ in done.values()]
        by_key = {t.key: t for t in parents + [task]}
        ruled = {f"{r['doc_id']}|{r['item_id']}": r for r in rules.apply_rules(ds, ctx.loader, by_key, recs)}
        r = ruled[task.key]
        view = done[task.key][1]

        cost = sum(x["cost_usd"] + x.get("reused_cost_usd", 0.0) for x in recs)
        tin = sum(x["in_tokens"] + x.get("reused_in_tokens", 0) for x in recs)
        tout = sum(x["out_tokens"] + x.get("reused_out_tokens", 0) for x in recs)
        calls = sum(x["n_calls"] + x.get("reused_calls", 0) for x in recs)
        with self.lock:
            self.spent += cost

        item, units = task.item, task.doc.unit_map()
        gold = ctx.loader.gold_answer(task)
        cited = [u for u in r["cited_units"] if u in units]
        gold_u = [u for u in task.gold_units if u in units]
        both = sorted(set(cited) & set(gold_u))
        rationale = self._rationale(r, view)
        agents = {n: {**v, "answer_text": fmt(item, v.get("answer")),
                      "revised_text": fmt(item, v["revised_answer"]) if "revised_answer" in v else None}
                  for n, v in view.items()}
        sys_ = self.S["systems"][key]
        return {
            "dataset": ds, "doc_id": doc_id, "item_id": item_id, "system": key, "system_label": sys_["label"],
            "question": item.question, "options": list(item.options),
            "model": {"answer": r["final_answer"], "answer_text": fmt(item, r["final_answer"]),
                      "evidence": [{"uid": u, "text": units[u].text, "in_expert": u in gold_u} for u in cited],
                      "rationale": rationale, "path": PATH_LABEL.get(r["path"], r["path"]),
                      "rule": r.get("rule", ""), "before_rules": fmt(item, r.get("answer_before_rules")),
                      "agents": agents,
                      "parents": [{"question": t.item.question, "answer": fmt(t.item, ruled[t.key]["final_answer"]),
                                   "saved": t.item.item_id in known} for t in parents]},
            "expert": {"answer": gold, "answer_text": fmt(item, gold),
                       "evidence": [{"uid": u, "text": units[u].text, "in_model": u in cited} for u in gold_u]},
            "compare": {"same_answer": same(r["final_answer"], gold), "expert_sentences": len(gold_u),
                        "expert_sentences_found": len(both), "model_sentences": len(cited)},
            "cost": {"usd": round(cost, 6), "in_tokens": tin, "out_tokens": tout, "calls": calls,
                     "seconds": round(time.time() - t0, 1), "seconds_reading_document": round(t_doc, 1),
                     "spent_since_start": round(self.spent, 6),
                     "extra_questions_for_rule_b": len(ask)},
            "mock": self.mock,
        }

    @staticmethod
    def _rationale(r, view):
        tr = r["trace"]
        if r["path"] == "arbiter":
            return tr["arbiter"]["rationale"]
        if r["path"] == "revised":
            return next(iter(tr["revised"].values()))["rationale"]
        if r["path"] == "research":
            return tr["final"]["rationale"]
        if "initial" in tr and isinstance(tr["initial"], dict) and "rationale" in tr["initial"]:
            return tr["initial"]["rationale"]
        return next(iter(view.values())).get("rationale", "")
