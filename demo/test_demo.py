"""
Free test of the demo (fake models, synthetic data, no key, no cost):
    python demo/test_demo.py
Builds a tiny data pack from the synthetic fixtures of code/tests, then runs every system on both datasets.
"""
import os
import sys
import tempfile

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(os.path.dirname(HERE), "code"))
sys.path.insert(0, HERE)

from tests.make_fixtures import make_all   # noqa: E402
import build_pack                          # noqa: E402
from engine import Engine                  # noqa: E402


def main():
    with tempfile.TemporaryDirectory() as tmp:
        make_all(os.path.join(tmp, "full"))
        build_pack.build(os.path.join(tmp, "full"), out=os.path.join(tmp, "pack", "data"))
        eng = Engine(shared=os.path.join(tmp, "pack"), mock=True)
        n = 0
        for ds in eng.S["datasets"]:
            doc = eng.documents(ds)[0]["id"]
            q = eng.questions(ds, doc)[0]["id"]
            for s in eng.systems(ds):
                r = eng.run(ds, doc, q, s["key"])
                assert r["model"]["answer_text"] and r["expert"]["answer_text"], r
                assert r["cost"]["calls"] >= 2 and r["cost"]["usd"] > 0, r["cost"]
                n += 1
        print(f"ok: {n} runs (every system on both datasets)")


if __name__ == "__main__":
    main()
