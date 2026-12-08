"""
Builds demo/data/ from the full datasets: the TEST split only, in the SAME file format as the originals,
so the normal loaders (code/data/) read it unchanged. Run it once; the output is committed with the demo.

    python demo/build_pack.py --shared <path to GradProject-shared>

  medical: Questions.csv (whole), Dataset.csv (test rows), sentences.csv (sentences of the test documents)
  legal:   test.json (whole; the official ContractNLI test file)
"""
import argparse
import os
import shutil

import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))


def build(shared, out=os.path.join(HERE, "data"), split="test"):
    src_m, dst_m = os.path.join(shared, "data", "medical"), os.path.join(out, "medical")
    os.makedirs(dst_m, exist_ok=True)
    shutil.copy(os.path.join(src_m, "Questions.csv"), dst_m)
    ds = pd.read_csv(os.path.join(src_m, "Dataset.csv"))
    ds = ds[ds["Split"] == split]
    ds.to_csv(os.path.join(dst_m, "Dataset.csv"), index=False)
    keep = {(int(p), "Protocol" if int(r) == 1 else "Results") for p, r in zip(ds["pairid"], ds["report_type"])}
    s = pd.read_csv(os.path.join(src_m, "sentences.csv"))
    mask = [(int(p), str(r)) in keep for p, r in zip(s["PairID"], s["Protocol/Results"])]
    s[mask].to_csv(os.path.join(dst_m, "sentences.csv"), index=False)
    print(f"medical: {len(ds)} documents, {sum(mask)} sentences")

    src_l, dst_l = os.path.join(shared, "data", "legal"), os.path.join(out, "legal")
    os.makedirs(dst_l, exist_ok=True)
    shutil.copy(os.path.join(src_l, "test.json"), dst_l)
    print("legal: test.json copied")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--shared", required=True, help="the GradProject-shared folder")
    p.add_argument("--split", default="test")
    a = p.parse_args()
    build(a.shared, split=a.split)
