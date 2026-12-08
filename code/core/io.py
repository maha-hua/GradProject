"""
Config, paths, saving and the shared task runner (parallel, resumable, syncs to Drive).

Folder layout (on Google Drive):
  GradProject-shared/data/{medical,legal}/        the datasets (read only, same files as v1.0)
  GradProject-v1.1/code/                          this code
  GradProject-v1.1/results/
      {exp folder}/raw/{dataset}/{split}/{variant}/predictions.jsonl, errors.jsonl,
                                                   config_snapshot.yaml, summary.json, metrics.json
      stage_a/{dataset}/{split}/{agent}.jsonl      first answer of each agent (re-used by 3, 3b, 4, 5)
      comparison/                                  tables and plots across experiments
      development/                                 search tests, prompt test, validation tuning
"""
import hashlib
import json
import os
import shutil
import tempfile
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed

import yaml

from . import VERSION

CODE_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


# ---------------------------------------------------------------- config
def load_config(dataset, overrides=None):
    with open(os.path.join(CODE_ROOT, "configs", "base.yaml")) as f:
        cfg = yaml.safe_load(f)
    with open(os.path.join(CODE_ROOT, "configs", f"{dataset}.yaml")) as f:
        cfg.update(yaml.safe_load(f))
    apply_overrides(cfg, overrides)
    cfg["config_hash"] = hashlib.sha256(json.dumps(cfg, sort_keys=True, default=str).encode()).hexdigest()[:12]
    cfg["version"] = VERSION
    return cfg


def apply_overrides(cfg, overrides):
    """Change settings for one run without editing the yaml files.
    Accepts dotted keys {"retrieval.top_k": 12} and nested dicts {"retrieval": {"top_k": 12}}."""
    for k, v in (overrides or {}).items():
        d = cfg
        parts = k.split(".")
        for p in parts[:-1]:
            d = d.setdefault(p, {})
        if isinstance(v, dict) and isinstance(d.get(parts[-1]), dict):
            apply_overrides(d[parts[-1]], v)
        else:
            d[parts[-1]] = v
    return cfg


def use_mock_models(cfg):
    """Replace every model with the mock backend (tests, zero cost)."""
    for spec in cfg["models"].values():
        spec["backend"] = "mock"
    cfg["retrieval"]["kind"] = "tfidf"
    return cfg


# ---------------------------------------------------------------- paths
EXP_FOLDERS = {"exp1": "exp1_gold", "exp2": "exp2_full", "exp3": "exp3_single", "exp3b": "exp3b_research",
               "exp4": "exp4_multi", "exp5": "exp5_multi_research"}


def exp_dir(results_root, exp):
    """results/exp1_gold, results/exp3_single, ... (one folder per experiment)."""
    return os.path.join(results_root, EXP_FOLDERS[exp])


def result_dir(results_root, dataset, exp, split, variant):
    """Where the raw files of one run live (the readable Excel files are written next to raw/)."""
    return os.path.join(exp_dir(results_root, exp), "raw", dataset, split, variant)


def raw_runs(results_root, dataset, split):
    """Every finished run of a dataset and split: list of (exp, variant, path to predictions.jsonl)."""
    out = []
    for exp in EXP_FOLDERS:
        base = os.path.join(exp_dir(results_root, exp), "raw", dataset, split)
        if os.path.isdir(base):
            for variant in sorted(os.listdir(base)):
                f = os.path.join(base, variant, "predictions.jsonl")
                if os.path.exists(f):
                    out.append((exp, variant, f))
    return out


def stage_a_path(results_root, dataset, split, agent):
    return os.path.join(results_root, "stage_a", dataset, split, f"{agent}.jsonl")


def read_jsonl(path):
    if not os.path.exists(path):
        return []
    with open(path, encoding="utf-8") as f:
        return [json.loads(l) for l in f if l.strip()]


def local_work_dir():
    base = "/content/work" if os.path.isdir("/content") else os.path.join(tempfile.gettempdir(), "gp_work")
    os.makedirs(base, exist_ok=True)
    return base


# ---------------------------------------------------------------- stage A records
def chunks_to_json(chunks):
    return [{"cid": c["cid"], "ids": c["ids"]} for c in chunks]


def chunks_from_json(retriever, doc, items):
    return retriever.restore(doc, items)


def load_stage_a(results_root, dataset, split, agent):
    path = stage_a_path(results_root, dataset, split, agent)
    recs = read_jsonl(path)
    if not recs:
        raise FileNotFoundError(f"Stage A results not found: {path}. Run Stage A first.")
    return {f"{r['doc_id']}|{r['item_id']}": r for r in recs}


# ---------------------------------------------------------------- runner
class Runner:
    """Runs fn(task) -> dict for every task, in parallel; writes one JSON line per task.
    Restartable: tasks already in the output file are skipped."""

    def __init__(self, out_path, cfg, concurrency=None, sync_every=None, meta=None):
        self.out_path = out_path
        self.dir = os.path.dirname(out_path)
        os.makedirs(self.dir, exist_ok=True)
        self.cfg = cfg
        self.concurrency = concurrency or cfg.get("concurrency", 8)
        self.sync_every = sync_every or cfg.get("sync_every", 50)
        self.meta = meta or {}
        tag = hashlib.md5(out_path.encode()).hexdigest()[:10]
        self.local = os.path.join(local_work_dir(), f"{tag}_{os.path.basename(out_path)}")
        self.local_err = self.local + ".errors"
        self.lock = threading.Lock()

    def _sync(self):
        shutil.copy(self.local, self.out_path)
        if os.path.exists(self.local_err):
            shutil.copy(self.local_err, os.path.join(self.dir, "errors.jsonl"))

    def _check_resume(self, saved):
        """Refuse to resume a file that was written with other settings.

        The resume key is doc_id|item_id and carries no fingerprint, so without this check a run with
        changed settings would silently keep the old records and mix two configurations in one file.
        The key itself is left alone on purpose: changing it would make every saved record look unfinished
        and a resume would pay for the whole run again."""
        mine = self.cfg.get("config_hash")
        if not mine:
            return
        theirs = {r.get("config_hash") for r in saved if r.get("config_hash")}
        other = theirs - {mine}
        if other:
            raise RuntimeError(
                f"{self.out_path} holds {len(saved)} records written with a different configuration "
                f"(config_hash {sorted(other)}, this run is {mine}). Resuming would mix two settings in one "
                f"file. Move or delete that file, or run with the settings it was written with.")

    def run(self, tasks, fn):
        if os.path.exists(self.out_path):                 # resume from what is already on Drive
            shutil.copy(self.out_path, self.local)
        saved = read_jsonl(self.local)
        self._check_resume(saved)
        done = {f"{r['doc_id']}|{r['item_id']}" for r in saved}
        todo = [t for t in tasks if t.key not in done]
        print(f"-> {self.out_path}\n   tasks: {len(tasks)} | already done: {len(done)} | to run: {len(todo)}")
        with open(os.path.join(self.dir, "config_snapshot.yaml"), "w") as f:
            yaml.safe_dump({k: v for k, v in self.cfg.items()} | {"run_meta": self.meta}, f, sort_keys=False)
        t0, n, cost, errors = time.time(), 0, 0.0, 0
        open(self.local, "a").close()
        with ThreadPoolExecutor(self.concurrency) as ex:
            futs = {ex.submit(fn, t): t for t in todo}
            for fu in as_completed(futs):
                t = futs[fu]
                try:
                    rec = fu.result()
                    line = json.dumps(rec, ensure_ascii=False, default=str)
                    with self.lock:
                        with open(self.local, "a", encoding="utf-8") as f:
                            f.write(line + "\n")
                    n += 1
                    cost += rec.get("cost_usd", 0.0)
                except Exception as e:                        # the task is retried on the next run
                    errors += 1
                    with self.lock, open(self.local_err, "a") as f:
                        f.write(json.dumps({"key": t.key, "error": repr(e)[:500]}) + "\n")
                    if errors <= 3:
                        print(f"   ! error on {t.key}: {e!r}"[:300])
                if (n + errors) % self.sync_every == 0:
                    self._sync()
                    el = time.time() - t0
                    print(f"   {n + errors}/{len(todo)} | {el / 60:.1f} min | cost so far ${cost:.3f} | errors {errors}")
        self._sync()
        summary = {"tasks": len(tasks), "ran_now": n, "errors_now": errors,
                   "minutes": round((time.time() - t0) / 60, 2), "cost_usd_now": round(cost, 4),
                   "version": self.cfg.get("version"), "config_hash": self.cfg.get("config_hash")} | self.meta
        with open(os.path.join(self.dir, "summary.json"), "w") as f:
            json.dump(summary, f, indent=2)
        print(f"   done: {n} ok, {errors} errors, ${cost:.3f}, {summary['minutes']} min"
              + ("  -> run the same command again to retry the errors" if errors else ""))
        return summary
