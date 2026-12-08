"""Read and write configs/decisions.yaml: the single place where every step records its result."""
import datetime
import os

import yaml

CODE_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DECISIONS = os.path.join(CODE_ROOT, "configs", "decisions.yaml")
HEADER = ("# One file for the decisions. Each step writes its result here; the next step reads it.\n"
          "# A step refuses to run when the decision of an earlier step is missing.\n"
          "# Written by the notebooks. Do not edit by hand.\n")


def load_step(step):
    """The design of one step (configs/steps/<step>.yaml)."""
    with open(os.path.join(CODE_ROOT, "configs", "steps", f"{step}.yaml"), encoding="utf-8") as f:
        return yaml.safe_load(f)


def load_decisions(path=None):
    path = path or DECISIONS
    if not os.path.exists(path):
        return {}
    with open(path, encoding="utf-8") as f:
        return yaml.safe_load(f) or {}


def record_decision(step, decision, path=None):
    """Write the result of one step and keep the others."""
    path = path or DECISIONS
    d = load_decisions(path)
    d[step] = dict(decision, date=datetime.date.today().isoformat())
    with open(path, "w", encoding="utf-8") as f:
        f.write(HEADER)
        yaml.safe_dump(d, f, sort_keys=False, allow_unicode=True)
    return d[step]


def require(step, path=None):
    """Stop with a clear message unless an earlier step has passed."""
    d = load_decisions(path).get(step) or {}
    if d.get("status") != "passed":
        raise RuntimeError(f"'{step}' has not passed yet (status: {d.get('status', 'missing')}). Run its notebook first.")
    return d
