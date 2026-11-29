"""M5: build the feature table for every cleaned pair and save it.

Run from the project root:  python scripts/build_features.py
Output: data/processed/features.parquet  (ids + label + orig_split + features)
"""
import sys
import time
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import numpy as np
import pandas as pd

from src.config import DATA_PROCESSED
from src.data_loader import load_raw, add_ids, clean_dataset
from src.features import prepare_resume, prepare_jd, pair_features
from src.matcher import Embedder, SIM_THRESHOLD

OUT = DATA_PROCESSED / "features.parquet"


def main():
    t0 = time.time()
    df = clean_dataset(add_ids(load_raw()))
    emb = Embedder()

    # 1) prepare each UNIQUE resume and JD once (643 + 351), not 8000 times
    res_first = df.drop_duplicates("resume_id").set_index("resume_id")["resume_text"]
    jd_first = df.drop_duplicates("jd_id").set_index("jd_id")["job_description_text"]
    print(f"encoding {len(res_first)} resumes and {len(jd_first)} JDs (first run takes a few minutes)...")
    resumes = {rid: prepare_resume(txt, emb) for rid, txt in res_first.items()}
    jds = {jid: prepare_jd(txt, emb) for jid, txt in jd_first.items()}
    emb.save()                       # cache embeddings so re-runs are fast
    print(f"prepared in {time.time() - t0:.0f}s")

    # 2) one feature row per pair
    rows = []
    for r in df.itertuples(index=False):
        f, _ = pair_features(resumes[r.resume_id], jds[r.jd_id], SIM_THRESHOLD)
        rows.append({"resume_id": r.resume_id, "jd_id": r.jd_id, "label": r.label,
                     "orig_split": r.orig_split, **f})
    feats = pd.DataFrame(rows)
    OUT.parent.mkdir(parents=True, exist_ok=True)
    feats.to_parquet(OUT, index=False)
    print(f"saved {feats.shape} -> {OUT}  (total {time.time() - t0:.0f}s)\n")

    # 3) AUDIT of the requirement splitter over ALL JDs (turns "looked right on one example" into numbers)
    n_reqs = pd.Series({j: len(v["reqs"]) for j, v in jds.items()})
    kinds = pd.Series([r["kind"] for v in jds.values() for r in v["reqs"]]).value_counts()
    prios = pd.Series([r["priority"] for v in jds.values() for r in v["reqs"]]).value_counts()
    print("=== Requirement splitter audit (unique JDs) ===")
    print(f"requirements per JD: median {n_reqs.median():.0f}, mean {n_reqs.mean():.1f}, max {n_reqs.max()}")
    print(f"JDs with 0 requirements:         {(n_reqs == 0).mean():.1%}")
    print(f"JDs with >=1 mandatory:          {np.mean([any(r['priority']=='mandatory' for r in v['reqs']) for v in jds.values()]):.1%}")
    print(f"JDs with an experience req:      {np.mean([any(r['kind']=='experience' for r in v['reqs']) for v in jds.values()]):.1%}")
    print("requirement kinds:\n", kinds.to_string())
    print("requirement priorities:\n", prios.to_string())

    # 4) quick sanity: missing values per feature, and mean of key features per label
    print("\n=== Missing (NaN) share per feature, top 8 ===")
    print(feats.isna().mean().sort_values(ascending=False).head(8).round(3).to_string())
    print("\n=== Mean of key features by label ===")
    key = ["mand_met_ratio", "met_ratio", "skill_coverage", "years_gap", "doc_sim_head", "doc_sim_centroid", "req_sim_mean"]
    print(feats.groupby("label")[key].mean().round(3).to_string())


if __name__ == "__main__":
    main()