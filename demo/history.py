"""
The request history of the demo, shared by everyone who opens the page, and kept when the server restarts.

Every answered question is one line of history.jsonl (the whole result: answers, evidence, cost).
The file lives on the server's disk, and, when the server has a Hugging Face token, it is also copied after each
question to a PRIVATE dataset repository, from which it is read back at start. On Hugging Face Spaces:
    secret   HF_TOKEN       a token with "write" access (Settings -> Variables and secrets)
    variable HISTORY_REPO   optional; default <space owner>/checklist-verifier-history (created if missing)
Without a token the history lasts until the server restarts.
"""
import json
import os
import tempfile
import threading
import time

FILE = "history.jsonl"


class History:
    def __init__(self, folder=None):
        self.folder = folder or os.path.join(tempfile.gettempdir(), "checklist_demo")
        os.makedirs(self.folder, exist_ok=True)
        self.path = os.path.join(self.folder, FILE)
        self.lock = threading.Lock()
        self.token = os.environ.get("HF_TOKEN", "").strip()
        owner = os.environ.get("SPACE_AUTHOR_NAME", "").strip()
        self.repo = os.environ.get("HISTORY_REPO", "").strip() or (f"{owner}/checklist-verifier-history" if owner else "")
        self.remote = bool(self.token and self.repo)
        self.status = "kept until the server restarts (no Hugging Face token)"
        self.items = []
        self._dirty = threading.Event()
        if self.remote:
            self._pull()
            threading.Thread(target=self._pusher, daemon=True).start()
        elif os.path.exists(self.path):
            self.items = self._read(self.path)

    # ------------------------------------------------------------------ disk
    @staticmethod
    def _read(path):
        with open(path, encoding="utf-8") as f:
            return [json.loads(l) for l in f if l.strip()]

    def add(self, item):
        item = dict(item, saved_at=time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()))
        with self.lock:
            self.items.append(item)
            with open(self.path, "a", encoding="utf-8") as f:
                f.write(json.dumps(item, ensure_ascii=False, default=str) + "\n")
        self._dirty.set()
        return item

    def list(self):
        with self.lock:
            return list(reversed(self.items))            # newest first

    # ------------------------------------------------------------------ the copy on Hugging Face
    def _api(self):
        from huggingface_hub import HfApi
        return HfApi(token=self.token)

    def _pull(self):
        try:
            api = self._api()
            api.create_repo(self.repo, repo_type="dataset", private=True, exist_ok=True)
            if api.file_exists(self.repo, FILE, repo_type="dataset"):
                from huggingface_hub import hf_hub_download
                p = hf_hub_download(self.repo, FILE, repo_type="dataset", token=self.token,
                                    local_dir=self.folder, force_download=True)
                self.items = self._read(p)
            else:
                open(self.path, "w").close()              # a new history: forget any local leftovers
            self.status = f"saved in the private dataset {self.repo}"
        except Exception as e:                            # the demo still works, the history is local only
            self.remote = False
            self.status = f"kept until the server restarts (could not reach {self.repo}: {e!r})"[:300]

    def _pusher(self):
        """Copies the file after each question (in the background, so a question never waits for it)."""
        while True:
            self._dirty.wait()
            time.sleep(2)                                 # several questions at once -> one upload
            self._dirty.clear()
            try:
                with self.lock:
                    data = open(self.path, "rb").read()
                self._api().upload_file(path_or_fileobj=data, path_in_repo=FILE, repo_id=self.repo,
                                        repo_type="dataset", commit_message=f"{len(self.items)} requests")
                self.status = f"saved in the private dataset {self.repo}"
            except Exception as e:
                self.status = f"last copy to {self.repo} failed: {e!r}"[:300]
                self._dirty.set()
                time.sleep(30)
