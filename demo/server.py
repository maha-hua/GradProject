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

import uvicorn
from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

from engine import Engine

HERE = os.path.dirname(os.path.abspath(__file__))
WEB = os.path.join(HERE, "web")


class RunRequest(BaseModel):
    dataset: str
    doc_id: str
    item_id: str
    system: str


def create_app(mock=False):
    engine = Engine(mock=mock)
    app = FastAPI(title="Checklist Verifier")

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

    @app.post("/api/run")
    def run(req: RunRequest):                 # a plain def: FastAPI runs it in a worker thread
        check(req.dataset)
        try:
            return engine.run(req.dataset, req.doc_id, req.item_id, req.system)
        except (KeyError, ValueError) as e:
            raise HTTPException(400, str(e))
        except PermissionError as e:
            raise HTTPException(403, str(e))
        except Exception as e:                # a model or network failure: shown on the page
            raise HTTPException(502, f"the run failed: {e!r}"[:400])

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
