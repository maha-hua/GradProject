"""
STEP 7 — the demo. Logic only (the page is demo/app.py).

The demo answers the checklist questions of ONE uploaded document with the same code as the experiments:
    experiments/stage_a.py     the first answer of each agent (own query -> search -> judge)
    agents/multi_agent.py      the two agents, the revision round and the arbiter (experiments 4 and 5)
    evaluation/rules.py        the two fixed rules
The search and the two agents are the ones of the final test (configs/steps/step6_final_test.yaml).
Nothing is scored: a new document has no expert answers, so the demo shows the answer and its evidence only.

    read_text(path)                  -> the text of a .txt / .md / .pdf / .docx file
    make_document(text, kind)        -> the text cut into numbered sentences (same shape as the datasets)
    Demo(shared).detect(text)        -> which kind of document it is (one cheap call)
    Demo(shared).run(...)            -> one answer per question, with evidence, rationale and cost
    to_excel(result, path)           -> the result as an Excel file
"""
import copy
import hashlib
import json
import os
import re
import time
from concurrent.futures import ThreadPoolExecutor, as_completed

import pandas as pd
import yaml

import prompts
from agents.agent import Agent
from agents.llm import build_llms
from agents.multi_agent import run_multi
from core import decisions as D
from core.context import Ctx, make_record, usage_from_json
from core.io import CODE_ROOT, apply_overrides, load_config, use_mock_models
from core.schema import Document, Item, Task, Unit
from data.base import load_dataset
from evaluation import rules
from experiments import stage_a
from retrieval import Retriever

PATH_LABEL = {"single": "one agent", "agreed": "the two agents agreed",
              "revised": "the two agents agreed after the revision round", "arbiter": "the arbiter decided"}


def load_settings():
    with open(os.path.join(CODE_ROOT, "configs", "demo.yaml"), encoding="utf-8") as f:
        return yaml.safe_load(f)


# ---------------------------------------------------------------- reading a file
def read_text(path):
    """Returns (text, warning). The warning is empty for plain text."""
    ext = os.path.splitext(path)[1].lower()
    if ext == ".pdf":
        from pypdf import PdfReader                      # imported here: only needed for a PDF
        pages = [p.extract_text() or "" for p in PdfReader(path).pages]
        return "\n\n".join(pages), load_settings()["pdf_warning"]
    if ext == ".docx":
        import docx                                      # python-docx
        return "\n\n".join(p.text for p in docx.Document(path).paragraphs), ""
    with open(path, encoding="utf-8", errors="replace") as f:
        return f.read(), ""


# ---------------------------------------------------------------- cutting the text into sentences
_ABBREVIATIONS = r"(?:e\.g|i\.e|et al|Fig|Figs|vs|Dr|Mr|Mrs|Ms|Prof|No|Nos|approx|cf|Inc|Ltd|Co|Corp|Sec|Art)\."
_SENTENCE_END = re.compile(r"(?<=[.!?])[\"')\]]?\s+(?=[\"'(\[]?[A-Z0-9])")
_NUMBERED = re.compile(r"^\s*(?:#{1,6}\s+\S|\d+(?:\.\d+)*\.?\s+[A-Z])")


def split_sentences(paragraph):
    """A paragraph -> its sentences. Abbreviations ('et al.', 'Fig.') and list numbers do not end a sentence."""
    hide = lambda m: m.group(0).replace(".", "\u2024")              # a dot that does not end a sentence
    protected = re.sub(_ABBREVIATIONS, hide, paragraph)
    protected = re.sub(r"^\s*\(?(?:\d+(?:\.\d+)*|[a-zA-Z])[.)]", hide, protected)      # a list number: 2.1. or (a)
    return [s.replace("\u2024", ".").strip() for s in _SENTENCE_END.split(protected) if s and s.strip()]


def _is_title(line):
    """A section title: one short line without a full stop ('## Methods', '2.1 Randomisation', 'METHODS')."""
    words = line.split()
    if not words or len(line) > 80 or len(words) > 10 or line[-1] in ".!?;,":
        return False
    return bool(_NUMBERED.match(line)) or line.isupper() or line.istitle()


def split_units(text, sections=True):
    """The text as numbered units. Paragraphs are separated by an empty line; lines of one paragraph are joined.
    sections=True  : a title line starts a section (medical papers: the search never crosses a section).
    sections=False : no sections, every line is cut on its own (contracts: a clause or list item per line)."""
    text = text.replace("\r\n", "\n").replace("\r", "\n")
    units = []

    def add(sentence, section, heading=False):
        units.append(Unit(uid=len(units), text=sentence, section=section, heading=heading))

    if not sections:
        for line in text.split("\n"):
            for s in split_sentences(line.strip()):
                add(s, None)
        return units
    section = "Start"
    for block in re.split(r"\n\s*\n", text):
        lines = [l.strip() for l in block.split("\n") if l.strip()]
        if not lines:
            continue
        if _is_title(lines[0]):                           # a title on its own line, maybe followed by its text
            section = re.sub(r"^#+\s*", "", lines[0])
            add(lines[0], section, heading=True)
            lines = lines[1:]
        paragraph = re.sub(r"(\w)-\s+(\w)", r"\1\2", " ".join(lines)) if lines else ""   # undo line-end hyphens
        for s in split_sentences(paragraph):
            add(s, section)
    return units


def make_document(text, kind, doc_type=None, name="uploaded"):
    k = load_settings()["kinds"][kind]
    doc_id = "demo_" + hashlib.md5(text.encode("utf-8")).hexdigest()[:8]
    doc = Document(doc_id=doc_id, doc_type=doc_type or k["doc_type"], units=split_units(text, k["sections"]))
    doc.name = name                                       # shown on the page only
    return doc


# ---------------------------------------------------------------- questions
def read_questions(path):
    """A questions file (.csv or .xlsx) -> list of Item.
    Columns: question (needed), options (needed, separated by | ), instruction, type (choice | multilabel),
    empty_option (the text of the option that means 'not reported'; the no-evidence rule needs it)."""
    df = pd.read_excel(path) if path.lower().endswith((".xlsx", ".xls")) else pd.read_csv(path)
    df.columns = [str(c).strip().lower() for c in df.columns]
    missing = {"question", "options"} - set(df.columns)
    if missing:
        raise ValueError(f"the questions file needs the columns: question, options (missing: {sorted(missing)})")
    items = []
    for n, r in enumerate(df.fillna("").to_dict("records"), 1):
        options = [o.strip() for o in re.split(r"\s*\|\s*", str(r["options"])) if o.strip()]
        if not str(r["question"]).strip() or len(options) < 2:
            raise ValueError(f"row {n}: a question needs its text and at least two options separated by |")
        qtype = "multilabel" if str(r.get("type", "")).strip().lower() == "multilabel" else "choice"
        selection = "Select only one option." if qtype == "choice" else "Select all possible options."
        empty = str(r.get("empty_option", "")).strip()
        items.append(Item(item_id=f"q{n}", question=str(r["question"]).strip(), options=options, qtype=qtype,
                          instruction=(str(r.get("instruction", "")).strip() + "\n" + selection).strip(),
                          query=str(r["question"]).strip(), empty_option=options.index(empty) + 1 if empty in options else 0,
                          group=f"q{n}"))
    return items


def standard_items(loader, kind):
    """The checklist of the dataset for this kind of document (the questions of the experiments)."""
    k = load_settings()["kinds"][kind]
    if k["dataset"] == "medical":
        keep = ("Both", k["applicability"])
        return [it for it in loader.items if loader._q[it.item_id]["applicability"] in keep]
    if k["dataset"] == "legal":
        return loader._items("train")                     # the 17 statements are the same in every split
    raise ValueError("this kind of document has no standard checklist: upload a questions file")


# ---------------------------------------------------------------- the system
def search_overrides():
    """The search of the final test: its retrieval settings and its query prompt (same code path as Step 6)."""
    design = D.load_step("step6_final_test")
    s2 = D.load_step("step2_search")
    v = next(x for x in s2["variants"] if x["name"] == design["search"]["variant"])
    qp = s2["query_prompts"][v["query_prompt"]]
    return {"retrieval": copy.deepcopy(v.get("retrieval") or {}),
            "query_prompt": {"name": v["query_prompt"], "file": qp["file"], "kind": qp["kind"]}}, v, design


def fmt_answer(item, answer):
    """3 -> 'Not reported'; [1, 2] -> 'Grant; Sponsor'."""
    if answer is None:
        return "(no usable answer)"
    nums = answer if isinstance(answer, list) else [answer]
    return "; ".join(item.options[n - 1] if 1 <= n <= len(item.options) else str(n) for n in nums)


class Demo:
    def __init__(self, shared, mock=False):
        self.shared, self.mock = shared, mock
        self.settings = load_settings()
        self.overrides, self.search, self.design = search_overrides()
        self._loaders, self._ctx = {}, {}

    # ---- building blocks (built once, kept)
    def loader(self, dataset):
        if dataset not in self._loaders:
            self._loaders[dataset] = load_dataset(load_config(dataset), self.shared)
        return self._loaders[dataset]

    def config(self, dataset, system=None):
        """The settings of one run: base.yaml + the dataset + the search of the final test + who answers."""
        ov = copy.deepcopy(self.overrides)
        if system:
            s = self.settings["systems"][system]
            if s.get("model"):
                ov.update({"best_single": s["model"], "agents": [s["model"]]})
            else:
                two = self.design["two_agents"]
                ov.update({"agents": list(two["agents"]), "arbiter": two["arbiter"]})
        if dataset == "custom":
            c = self.settings["custom_domain"]
            cfg = load_config(c["base_config"], ov)
            apply_overrides(cfg, {"dataset": "custom",
                                  "domain": {"persona": c["persona"], "general_instruction": c["general_instruction"]}})
        else:
            cfg = load_config(dataset, ov)
        if self.mock:
            use_mock_models(cfg)
        return cfg

    def context(self, dataset, system):
        key = (dataset, system)
        if key not in self._ctx:
            cfg = self.config(dataset, system)
            retriever = Retriever(cfg)
            llms = build_llms(cfg, None)                  # no answer cache: the demo shows the real cost
            agents = {k: Agent(k, llms[k], cfg, retriever) for k in cfg["agents"]}
            loader = self.loader(dataset) if dataset != "custom" else None
            self._ctx[key] = Ctx(cfg, loader, retriever, llms, agents, self.shared, "", "")
        return self._ctx[key]

    def items(self, kind, questions_path=None):
        if questions_path:
            return read_questions(questions_path)
        return standard_items(self.loader(self.settings["kinds"][kind]["dataset"]), kind)

    # ---- which kind of document is it? one cheap call
    def detect(self, text):
        """Returns (kind, cost in dollars, the model's reply)."""
        d = self.settings["detect"]
        cfg = self.config("legal")
        llm = build_llms({**cfg, "models": {d["model"]: cfg["models"][d["model"]]}}, None)[d["model"]]
        reply, use = llm.chat([{"role": "user", "content": prompts.load("demo_detect_type").format(
            text=text[: d["first_chars"]])}], "detect_type")
        m = re.search(r"(?:Type|Answer)\W{0,4}(\d)", reply or "")
        kind = d["choices"].get(int(m.group(1))) if m else None
        return kind or "other", use.cost_usd, reply

    # ---- answering
    def _answer(self, ctx, task, system):
        """One question, exactly as in the experiments. Returns the record (same shape as predictions.jsonl)."""
        t0 = time.time()
        s = self.settings["systems"][system]
        first = {name: stage_a.make_fn(ctx, name)(task) for name in ctx.agent_names}     # experiment 3 / Stage A
        if s.get("model"):
            return first[s["model"]], first
        a, b = ctx.agent_names
        final, cited, path, trace, use = run_multi(ctx, task, first[a], first[b], s["exp"] == "exp5")
        reused = usage_from_json(first[a]).add(usage_from_json(first[b]))
        models = {"agent_a": a, "agent_b": b, "arbiter": ctx.cfg["arbiter"]}
        return make_record(ctx, task, s["exp"], models, final, cited, path, trace, use, reused=reused, t0=t0), first

    def run(self, doc, kind, items, system, progress=None, detect_cost=0.0):
        """Every question of `items` on `doc`. progress(done, total, cost so far) is called after each question."""
        t0 = time.time()
        k = self.settings["kinds"][kind]
        dataset = k["dataset"]
        ctx = self.context(dataset, system)
        if not doc.units:
            raise ValueError("no text could be read from the document")
        tasks = [Task(dataset=dataset, split="demo", doc=doc, item=it) for it in items]
        ctx.retriever.prepare([doc])
        cap, spent, recs, firsts, errors = self.settings["cost_cap_usd"], 0.0, {}, {}, []
        with ThreadPoolExecutor(self.settings["concurrency"]) as ex:
            futs = {ex.submit(self._answer, ctx, t, system): t for t in tasks}
            for n, fu in enumerate(as_completed(futs), 1):
                t = futs[fu]
                try:
                    rec, first = fu.result()
                    recs[t.key], firsts[t.key] = rec, first
                    spent += rec["cost_usd"] + rec.get("reused_cost_usd", 0.0)
                except Exception as e:                    # the question is shown as failed, the others go on
                    errors.append({"item_id": t.item.item_id, "error": repr(e)[:300]})
                if progress:
                    progress(n, len(tasks), spent)
                if spent >= cap:
                    for other in futs:
                        other.cancel()
                    errors.append({"item_id": "*", "error": f"cost cap reached (${cap}): raise cost_cap_usd in "
                                                             "configs/demo.yaml to answer the remaining questions"})
                    break
        by_key = {t.key: t for t in tasks}
        ordered = [recs[t.key] for t in tasks if t.key in recs]
        ruled = rules.apply_rules(dataset, ctx.loader, by_key, ordered)          # the two fixed rules
        rows = [self._row(n, by_key[f"{r['doc_id']}|{r['item_id']}"], r, firsts) for n, r in enumerate(ruled, 1)]
        s = self.settings["systems"][system]
        return {
            "document": {"name": getattr(doc, "name", doc.doc_id), "doc_id": doc.doc_id, "kind": kind,
                         "kind_label": k["label"], "doc_type": doc.doc_type, "sentences": len(doc.units),
                         "units": [{"uid": u.uid, "text": u.text, "heading": bool(u.heading)} for u in doc.units]},
            "system": {"key": system, "label": s["label"], "experiment": s["exp"],
                       "models": {m: ctx.cfg["models"][m]["model"] for m in
                                  list(ctx.cfg["agents"]) + ([ctx.cfg["arbiter"]] if not s.get("model") else [])},
                       "search": self.search["label"], "query_prompt": self.overrides["query_prompt"]["file"],
                       "judge_prompt": ctx.cfg.get("judge_prompt", "judge"), "retrieval": ctx.retriever.settings,
                       "config_hash": ctx.cfg["config_hash"], "version": ctx.cfg["version"], "mock": self.mock,
                       "measured_in_research": dataset != "custom"},
            "rows": rows, "errors": errors,
            "total": {"questions": len(rows), "cost_usd": round(sum(r["cost_usd"] for r in rows) + detect_cost, 6),
                      "detect_cost_usd": round(detect_cost, 6), "calls": sum(r["calls"] for r in rows),
                      "seconds": round(time.time() - t0, 1)},
        }

    def _row(self, n, task, r, firsts):
        """One line of the result: what the page and the Excel file show for one question."""
        item, units, tr = task.item, task.doc.unit_map(), r["trace"]
        first = firsts[task.key]
        agents = {}
        for name, rec in first.items():
            j = rec["trace"]["judgment"]
            agents[name] = {"query": rec["trace"]["query"], "answer": fmt_answer(item, j["answer"]),
                            "evidence": j["cited"], "rationale": j["rationale"]}
            revised = (tr.get("revised") or {}).get(name)
            if revised:
                agents[name].update({"revised_answer": fmt_answer(item, revised["answer"]),
                                     "revised_rationale": revised["rationale"],
                                     "second_query": tr.get(f"{name}_research_query", "")})
        if r["path"] == "arbiter":
            rationale = tr["arbiter"]["rationale"]
        elif r["path"] == "revised":
            rationale = next(iter(tr["revised"].values()))["rationale"]
        else:
            rationale = next(iter(agents.values()))["rationale"]
        return {
            "n": n, "item_id": item.item_id, "question": item.question, "options": list(item.options),
            "answer": r["final_answer"], "answer_text": fmt_answer(item, r["final_answer"]),
            "evidence": [{"uid": u, "text": units[u].text} for u in r["cited_units"] if u in units],
            "rationale": rationale, "path": r["path"], "path_label": PATH_LABEL.get(r["path"], r["path"]),
            "rule": r.get("rule", ""), "answer_before_rules": fmt_answer(item, r.get("answer_before_rules")),
            "agents": agents,
            "arbiter": ({"answer": fmt_answer(item, tr["arbiter"]["answer"]), "rationale": tr["arbiter"]["rationale"]}
                        if tr.get("arbiter") else None),
            "cost_usd": round(r["cost_usd"] + r.get("reused_cost_usd", 0.0), 6),
            "calls": r["n_calls"] + r.get("reused_calls", 0),
            "in_tokens": r["in_tokens"] + r.get("reused_in_tokens", 0),
            "out_tokens": r["out_tokens"] + r.get("reused_out_tokens", 0),
            "seconds": r["latency_s"],
        }


# ---------------------------------------------------------------- showing and saving
def table(result):
    """The short table of the page: one line per question."""
    return pd.DataFrame([{"#": r["n"], "Question": r["question"], "Answer": r["answer_text"],
                          "Evidence": ", ".join(f"S{e['uid']}" for e in r["evidence"]) or "none",
                          "How it was decided": r["path_label"] + (f" | rule {r['rule']}" if r["rule"] else ""),
                          "Cost ($)": round(r["cost_usd"], 5)} for r in result["rows"]])


def to_excel(result, path):
    """Answers (one line per question), Summary, Settings and the prompts that were used."""
    from openpyxl import Workbook
    from evaluation.excel import write_sheet
    wb = Workbook()
    wb.remove(wb.active)
    rows = []
    for r in result["rows"]:
        row = {"#": r["n"], "question id": r["item_id"], "question": r["question"],
               "options": "\n".join(f"{i}. {o}" for i, o in enumerate(r["options"], 1)),
               "answer": r["answer_text"],
               "evidence": "\n".join(f"[S{e['uid']}] {e['text']}" for e in r["evidence"]) or "none",
               "rationale": r["rationale"], "how it was decided": r["path_label"],
               "fixed rule": r["rule"], "answer before the rules": r["answer_before_rules"]}
        for name, a in r["agents"].items():
            row[f"{name}: query"] = a["query"]
            row[f"{name}: first answer"] = a["answer"]
            row[f"{name}: rationale"] = a["rationale"]
            if "revised_answer" in a:
                row[f"{name}: answer after revision"] = a["revised_answer"]
        if r["arbiter"]:
            row["arbiter: answer"] = r["arbiter"]["answer"]
        row.update({"cost (USD)": r["cost_usd"], "model calls": r["calls"], "seconds": r["seconds"]})
        rows.append(row)
    wide = {"question": 50, "options": 28, "evidence": 70, "rationale": 45, "answer": 22, "how it was decided": 26}
    write_sheet(wb, "Answers", pd.DataFrame(rows), widths=wide, formats={"cost (USD)": "0.00000"}, rtl=False,
                note="No expert answers exist for a new document: the answers are shown, not scored.")
    d, s, t = result["document"], result["system"], result["total"]
    summary = [("document", d["name"]), ("kind", d["kind_label"]), ("sentences", d["sentences"]),
               ("system", s["label"]), ("questions answered", t["questions"]),
               ("total cost (USD)", t["cost_usd"]), ("of which: recognising the kind (USD)", t["detect_cost_usd"]),
               ("cost per question (USD)", round(t["cost_usd"] / max(1, t["questions"]), 6)),
               ("model calls", t["calls"]), ("seconds", t["seconds"]),
               ("measured in the research", "yes" if s["measured_in_research"] else
                "NO: the system was tested on medical papers and NDAs only"),
               ("questions that failed", len(result["errors"]))]
    write_sheet(wb, "Summary", pd.DataFrame(summary, columns=["what", "value"]), widths={"what": 38, "value": 60},
                rtl=False)
    settings = [("experiment code", s["experiment"]), ("search", s["search"]), ("query prompt", s["query_prompt"]),
                ("judge prompt", s["judge_prompt"]), ("config hash", s["config_hash"]), ("code version", s["version"]),
                ("mock (fake models)", s["mock"])]
    settings += [(f"model: {k}", v) for k, v in s["models"].items()]
    settings += [(f"retrieval.{k}", str(v)) for k, v in s["retrieval"].items()]
    write_sheet(wb, "Settings", pd.DataFrame(settings, columns=["setting", "value"]),
                widths={"setting": 30, "value": 60}, rtl=False)
    used = ["system", s["judge_prompt"], s["query_prompt"], "research_query", "review_revision", "review_arbiter"]
    write_sheet(wb, "Prompts", pd.DataFrame([(p, prompts.load(p)) for p in used], columns=["prompt file", "text"]),
                widths={"prompt file": 22, "text": 110}, rtl=False)
    wb.save(path)
    return path


def save_example(result, folder):
    """Keep a finished result, so it can be shown on the day without the internet or the models."""
    os.makedirs(folder, exist_ok=True)
    name = re.sub(r"[^\w.-]+", "_", f"{result['document']['name']}__{result['system']['key']}")[:120] + ".json"
    with open(os.path.join(folder, name), "w", encoding="utf-8") as f:
        json.dump(result, f, ensure_ascii=False, indent=1, default=str)
    return name


def list_examples(folder):
    return sorted(f for f in os.listdir(folder) if f.endswith(".json")) if folder and os.path.isdir(folder) else []


def load_example(folder, name):
    with open(os.path.join(folder, name), encoding="utf-8") as f:
        return json.load(f)
