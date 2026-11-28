"""Load the HF resume-JD fit dataset, assign stable IDs, and report data quality."""
import hashlib
import re

import pandas as pd
from datasets import load_dataset

from src.config import DATA_RAW, LABELS

DATASET_NAME = "cnamuangtoun/resume-job-description-fit"
RAW_FILE = DATA_RAW / "pairs.parquet"


def normalize(text: str) -> str:
    """Lowercase, collapse all whitespace to single spaces, strip ends."""
    if text is None:
        return ""
    return re.sub(r"\s+", " ", str(text)).strip().lower()


def make_id(text: str) -> str:
    """Stable fingerprint of normalized text: first 10 chars of its md5 hex."""
    return hashlib.md5(normalize(text).encode("utf-8")).hexdigest()[:10]


def load_raw(use_cache: bool = True) -> pd.DataFrame:
    """Load both HF splits into one DataFrame with an 'orig_split' column.
    Caches to data/raw/pairs.parquet so later runs are offline and fast."""
    if use_cache and RAW_FILE.exists():
        return pd.read_parquet(RAW_FILE)
    print("downloading dataset (first run only)...", flush=True)
    ds = load_dataset(DATASET_NAME)
    parts = []
    for split in ds.keys():                       # "train", "test"
        part = ds[split].to_pandas()
        part["orig_split"] = split                # remember where each row came from
        parts.append(part)
    df = pd.concat(parts, ignore_index=True)
    DATA_RAW.mkdir(parents=True, exist_ok=True)
    df.to_parquet(RAW_FILE, index=False)
    return df


def add_ids(df: pd.DataFrame) -> pd.DataFrame:
    """Add resume_id and jd_id columns (stable hashes)."""
    df = df.copy()
    df["resume_id"] = df["resume_text"].map(make_id)
    df["jd_id"] = df["job_description_text"].map(make_id)
    return df


def quality_report(df: pd.DataFrame) -> dict:
    """Return a dict of data-quality numbers. Needs resume_id / jd_id columns."""
    report = {}
    report["n_pairs"] = len(df)
    report["n_unique_resumes"] = df["resume_id"].nunique()
    report["n_unique_jds"] = df["jd_id"].nunique()
    report["label_counts"] = df["label"].value_counts().to_dict()
    report["label_values_ok"] = bool(df["label"].isin(LABELS).all())
    report["short_resumes"] = int((df["resume_text"].map(normalize).str.len() < 200).sum())
    report["exact_duplicates"] = int(df.duplicated(subset=["resume_id", "jd_id", "label"]).sum())
    labels_per_pair = df.groupby(["resume_id", "jd_id"])["label"].nunique()
    report["conflicting_pairs"] = int((labels_per_pair > 1).sum())

    tr = df[df["orig_split"] == "train"]
    te = df[df["orig_split"] == "test"]
    report["resumes_in_both_official_splits"] = len(set(tr["resume_id"]) & set(te["resume_id"]))
    report["test_resumes_total"] = te["resume_id"].nunique()
    report["jds_in_both_official_splits"] = len(set(tr["jd_id"]) & set(te["jd_id"]))
    report["test_jds_total"] = te["jd_id"].nunique()
    return report


def clean_dataset(df: pd.DataFrame) -> pd.DataFrame:
    """Drop exact duplicates, conflicting pairs, and near-empty resumes/JDs.
    Every drop here must be written down in docs/DATA_CARD.md."""
    n0 = len(df)

    # 1. exact duplicates: same resume, same JD, same label -> keep one copy
    df = df.drop_duplicates(subset=["resume_id", "jd_id", "label"])
    n1 = len(df)

    # 2. conflicting pairs: same resume + JD but different labels -> drop all of them
    n_labels = df.groupby(["resume_id", "jd_id"])["label"].transform("nunique")
    df = df[n_labels == 1]
    n2 = len(df)

    # 3. near-empty texts
    long_enough = (df["resume_text"].map(normalize).str.len() >= 50) & \
                  (df["job_description_text"].map(normalize).str.len() >= 50)
    df = df[long_enough]
    n3 = len(df)

    print(f"exact duplicates removed:  {n0 - n1}")
    print(f"conflicting rows removed:  {n1 - n2}")
    print(f"near-empty rows removed:   {n2 - n3}")
    return df.reset_index(drop=True)


if __name__ == "__main__":
    df = add_ids(load_raw())
    for k, v in quality_report(df).items():
        print(f"{k}: {v}")
    clean = clean_dataset(df)
    print("after cleaning:", len(clean))