"""Three ways to split the pairs, from most leaky to most honest.

official        - the dataset's own train/test. Test JDs are new, but 476/477 test resumes were seen in train.
jd_disjoint     - no JD appears in both train and test (unseen jobs; candidates may repeat).
fully_disjoint  - no resume AND no JD appears in both (unseen jobs AND unseen candidates).
                  Closest to CampusPe's hidden test. Pairs that mix a train side with a test side are dropped.
"""
import numpy as np
import pandas as pd
from sklearn.model_selection import GroupShuffleSplit

from src.config import SEED


def official_split(df: pd.DataFrame):
    return df[df.orig_split == "train"], df[df.orig_split == "test"]


def jd_disjoint_split(df: pd.DataFrame, test_frac: float = 0.2, seed: int = SEED):
    gss = GroupShuffleSplit(n_splits=1, test_size=test_frac, random_state=seed)
    tr_idx, te_idx = next(gss.split(df, groups=df["jd_id"]))
    return df.iloc[tr_idx], df.iloc[te_idx]


def fully_disjoint_split(df: pd.DataFrame, test_frac: float = 0.3, seed: int = SEED):
    rng = np.random.default_rng(seed)
    resumes, jds = df["resume_id"].unique(), df["jd_id"].unique()
    test_res = set(rng.choice(resumes, size=int(len(resumes) * test_frac), replace=False))
    test_jds = set(rng.choice(jds, size=int(len(jds) * test_frac), replace=False))
    in_r, in_j = df["resume_id"].isin(test_res), df["jd_id"].isin(test_jds)
    test = df[in_r & in_j]
    train = df[~in_r & ~in_j]
    return train, test          # rows with one side in each set are dropped (the price of honesty)


def check_disjoint(train: pd.DataFrame, test: pd.DataFrame) -> dict:
    """Numbers to print next to every split, so leakage is visible, not assumed."""
    return {"train_rows": len(train), "test_rows": len(test),
            "shared_resumes": len(set(train.resume_id) & set(test.resume_id)),
            "shared_jds": len(set(train.jd_id) & set(test.jd_id))}