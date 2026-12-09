"""
The demo server: the page (demo/web/) and a small API that answers one question live.

    python demo/server.py                 # http://127.0.0.1:7860
    python demo/server.py --mock          # fake models, no cost, no key (try the page)

Keys are read from the environment, never from a file in the repository:
    DEEPINFRA_API_KEY   Qwen, Glimmer, DeepSeek
    ANTHROPIC_API_KEY   Claude Haiku and Sonnet (optional; without it they are shown as unavailable)
On Hugging Face Spaces they are set under Settings -> Variables and secrets.
"""
import argparse
import os
import threading
import time
import uuid

import uvicorn
from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

from engine import Engine
from history import History

HERE = os.path.dirname(os.path.abspath(__file__))
WEB = os.path.join(HERE, "web")


class RunRequest(BaseModel):
    dataset: str
    doc_id: str
    item_id: str
    system: str


def create_app(mock=False):
    engine = Engine(mock=mock)
    history = History()
    app = FastAPI(title="Checklist Verifier")
    labels = {}

    def label_of(ds, doc_id, item_id):
        """What the history table shows: 'Trial 2 · Protocol', '2a'."""
        if ds not in labels:
            labels[ds] = {d["id"]: d["label"] for d in engine.documents(ds)}
        q = next((q for q in engine.questions(ds, doc_id) if q["id"] == item_id), {})
        return labels[ds].get(doc_id, doc_id), q.get("num", item_id)

    def check(ds):
        if ds not in engine.S["datasets"]:
            raise HTTPException(404, f"unknown dataset {ds}")

    @app.get("/api/meta")
    def meta():
        return {"mock": engine.mock, "spend_cap_usd": engine.S["spend_cap_usd"],
                "datasets": {k: {**v, "systems": engine.systems(k)} for k, v in engine.S["datasets"].items()}}

    @app.get("/api/documents/{ds}")
    def documents(ds: str):
        check(ds)
        return engine.documents(ds)

    @app.get("/api/questions/{ds}/{doc_id}")
    def questions(ds: str, doc_id: str):
        check(ds)
        return engine.questions(ds, doc_id)

    # A run can take a while (the first question on a document builds its search index), longer than a web
    # proxy waits for one request. So /api/run starts the run and returns at once; the page asks /api/job/<id>.
    jobs = {}

    def work(job, req):
        try:
            known = {}
            for h in reversed(history.list()):            # oldest first, so the newest answer wins
                if (h.get("dataset"), h.get("doc_id"), h.get("system")) == (req.dataset, req.doc_id, req.system):
                    known[h["item_id"]] = (h["model"]["answer"], [e["uid"] for e in h["model"]["evidence"]])
            r = engine.run(req.dataset, req.doc_id, req.item_id, req.system,
                           stage=lambda text: job.update(stage=text), known=known)
            doc_label, q_num = label_of(req.dataset, req.doc_id, req.item_id)
            job["result"] = history.add(dict(r, id=job["id"], doc_label=doc_label, q_num=q_num))
            job["status"] = "done"
        except (KeyError, ValueError, PermissionError) as e:
            job.update(status="error", error=str(e))
        except Exception as e:                # a model or network failure: shown on the page
            job.update(status="error", error=f"the run failed: {e!r}"[:400])

    @app.post("/api/run")
    def run(req: RunRequest):
        check(req.dataset)
        if req.system not in engine.S["systems"]:
            raise HTTPException(400, f"unknown system {req.system}")
        for k in [k for k, j in jobs.items() if time.time() - j["started"] > 3600]:
            jobs.pop(k, None)                 # forget runs older than an hour
        jid = uuid.uuid4().hex
        job = {"id": jid, "status": "running", "stage": "Starting", "started": time.time()}
        jobs[jid] = job
        threading.Thread(target=work, args=(job, req), daemon=True).start()
        return {"job": jid}

    @app.get("/api/job/{jid}")
    def job(jid: str):
        j = jobs.get(jid)
        if j is None:
            raise HTTPException(404, "unknown run (the server may have restarted)")
        return {k: v for k, v in j.items() if k != "started"} | {"seconds": round(time.time() - j["started"])}

    @app.get("/api/history")
    def get_history():
        return history.list()

    @app.get("/api/status")
    def status():
        return {"speed": engine.speed, "documents_ready": engine.warm, "spent_usd": round(engine.spent, 6),
                "history": history.status, "history_items": len(history.items)}

    @app.get("/")
    def index():
        return FileResponse(os.path.join(WEB, "index.html"))

    app.mount("/", StaticFiles(directory=WEB), name="web")
    return app


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--mock", action="store_true", help="fake models, no cost")
    p.add_argument("--host", default="0.0.0.0")
    p.add_argument("--port", type=int, default=int(os.environ.get("PORT", 7860)))
    a = p.parse_args()
    uvicorn.run(create_app(mock=a.mock or os.environ.get("DEMO_MOCK") == "1"), host=a.host, port=a.port)
