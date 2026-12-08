"""Everything an experiment needs, built once: config, data, retriever, models, agents.

shared_root  = GradProject-shared (the data).   results_root = GradProject-v1.1/results."""
import os
import time
from dataclasses import dataclass

from agents.agent import Agent, judgment_dict
from data.base import load_dataset
from .io import load_config, use_mock_models, local_work_dir
from agents.llm import Usage, build_llms
from retrieval import Retriever


@dataclass
class Ctx:
    cfg: dict
    loader: object
    retriever: object
    llms: dict
    agents: dict
    shared_root: str
    results_root: str
    stage_root: str = ""   # where Stage A is saved/read (the results folder)

    @property
    def agent_names(self):
        return list(self.cfg["agents"])

    @property
    def best(self):
        return self.cfg["best_single"]


def build_context(dataset, shared_root, results_root, mock=False, overrides=None, use_cache=True):
    cfg = load_config(dataset, overrides)
    if mock:
        use_mock_models(cfg)
    loader = load_dataset(cfg, shared_root)
    retriever = Retriever(cfg)
    cache = os.path.join(local_work_dir(), f"llm_cache_{dataset}.sqlite") if use_cache else None
    llms = build_llms(cfg, None if mock else cache)      # never cache fake answers
    agents = {k: Agent(k, llms[k], cfg, retriever) for k in cfg["agents"]}
    stage_root = results_root
    return Ctx(cfg, loader, retriever, llms, agents, shared_root, results_root, stage_root)


def make_record(ctx, task, exp, models, final, cited, path, trace, usage, reused=None, t0=None):
    reused = reused or Usage()
    trace = dict(trace)
    trace["calls"] = usage.log
    trace["coverage_ratio"] = trace.get("coverage_ratio")
    return {
        "dataset": task.dataset, "split": task.split, "exp": exp,
        "doc_id": task.doc.doc_id, "item_id": task.item.item_id, "models": models,
        "final_answer": final, "cited_units": sorted(cited or []), "path": path, "trace": trace,
        "n_calls": usage.calls, "in_tokens": usage.in_tokens, "out_tokens": usage.out_tokens,
        "cost_usd": round(usage.cost_usd, 6),
        "reused_calls": reused.calls, "reused_in_tokens": reused.in_tokens,
        "reused_out_tokens": reused.out_tokens, "reused_cost_usd": round(reused.cost_usd, 6),
        "latency_s": round(time.time() - t0, 2) if t0 else round(usage.seconds, 2),
        "n_units_doc": len(task.doc.units),
        "version": ctx.cfg["version"], "config_hash": ctx.cfg["config_hash"],
    }


def usage_from_json(d):
    """Rebuild a Usage from a saved Stage A record (for counting re-used calls)."""
    return Usage(calls=d["n_calls"], in_tokens=d["in_tokens"], out_tokens=d["out_tokens"],
                 cost_usd=d["cost_usd"], seconds=0.0, log=[])


__all__ = ["Ctx", "build_context", "make_record", "usage_from_json", "judgment_dict"]
