"""M7: evaluate the honest-test predictions saved by src/train.py.

Run from the project root:  python scripts/error_analysis.py
Prints: confusion matrix, per-class report, performance by job category and by candidate profile,
score/label consistency, and the most confident mistakes to analyse by hand.
Saves:  docs/results/confusion_matrix.png, by_category.csv, by_profile.csv, error_cases.csv
"""
import re
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import classification_report, confusion_matrix, f1_score

from src.config import DATA_PROCESSED, LABELS, ROOT
from src.data_loader import add_ids, clean_dataset, load_raw

OUT = ROOT / "docs" / "results"
CATEGORIES = [   # first match wins; order matters
    ("data/ML", r"data scien|machine learning|data analy|analytics|\bml\b|deep learning|data engineer"),
    ("software/web", r"developer|software engineer|full[- ]stack|front[- ]?end|back[- ]?end|\.net|java\b|react|python developer"),
    ("cloud/devops/IT", r"devops|cloud|aws|azure|system admin|network|infrastructure|sre\b|it support"),
    ("finance/accounting", r"accountant|accounting|finance|financial|audit|tax"),
    ("sales/marketing/business", r"sales|marketing|business analyst|business development|account manager|product manager"),
    ("healthcare", r"nurse|medical|clinical|health|pharma"),
]
KEY = ["mand_met_ratio", "mand_contra_count", "mand_unknown_ratio", "skill_coverage", "years_gap", "doc_sim_head"]


def category(jd: str) -> str:
    head = jd[:600].lower()                 # the title/first lines describe the role best
    return next((name for name, pat in CATEGORIES if re.search(pat, head)), "other")


def group_report(df: pd.DataFrame, col: str) -> pd.DataFrame:
    rows = []
    for g, d in df.groupby(col):
        rows.append({col: g, "n": len(d), "macro_f1": f1_score(d.label, d.pred, labels=LABELS, average="macro", zero_division=0),
                     "accuracy": (d.label == d.pred).mean(),
                     "fit_vs_nofit_accuracy": ((d.label != "No Fit") == (d.pred != "No Fit")).mean()})
    return pd.DataFrame(rows).sort_values("n", ascending=False).round(3)


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    pr = pd.read_parquet(DATA_PROCESSED / "test_predictions.parquet")
    texts = clean_dataset(add_ids(load_raw()))[["resume_id", "jd_id", "resume_text", "job_description_text"]]
    df = pr.merge(texts, on=["resume_id", "jd_id"], how="left")
    proba = df[["p_nofit", "p_potential", "p_good"]].values
    df["pred"] = np.array(LABELS)[proba.argmax(axis=1)]          # final rule chosen in M6
    df["confidence"] = proba.max(axis=1)

    # 1) overall
    print("=== Honest test set (fully disjoint):", len(df), "pairs ===\n")
    print(classification_report(df.label, df.pred, labels=LABELS, digits=3, zero_division=0))
    cm = confusion_matrix(df.label, df.pred, labels=LABELS)
    print("Confusion matrix (rows = true, cols = predicted):")
    print(pd.DataFrame(cm, index=[f"true {l}" for l in LABELS], columns=[f"pred {l}" for l in LABELS]).to_string(), "\n")
    fig, ax = plt.subplots(figsize=(5, 4))
    ax.imshow(cm, cmap="Blues")
    ax.set_xticks(range(3), LABELS, rotation=20); ax.set_yticks(range(3), LABELS)
    for i in range(3):
        for j in range(3):
            ax.text(j, i, cm[i, j], ha="center", va="center")
    ax.set_xlabel("predicted"); ax.set_ylabel("true"); ax.set_title("Confusion matrix (honest test)")
    plt.tight_layout(); plt.savefig(OUT / "confusion_matrix.png", dpi=120)

    # 2) by job category
    df["job_category"] = df.job_description_text.fillna("").map(category)
    by_cat = group_report(df, "job_category")
    print("=== By job category ===\n", by_cat.to_string(index=False), "\n")
    by_cat.to_csv(OUT / "by_category.csv", index=False)

    # 3) by candidate profile
    if "cand_years" in df:
        df["experience_profile"] = pd.cut(df.cand_years, [-0.1, 1, 5, 10, 100],
                                          labels=["0-1 yrs (fresher-like)", "1-5 yrs", "5-10 yrs", "10+ yrs"])
        df["experience_profile"] = df.experience_profile.cat.add_categories("unknown").fillna("unknown")
        by_prof = group_report(df, "experience_profile")
        print("=== By candidate experience ===\n", by_prof.to_string(index=False), "\n")
        by_prof.to_csv(OUT / "by_profile.csv", index=False)

    # 4) confidence vs correctness (does 'low confidence' actually mean 'more errors'?)
    df["conf_band"] = pd.cut(df.confidence, [0, 0.5, 0.6, 0.7, 1.0], labels=["<0.5", "0.5-0.6", "0.6-0.7", ">=0.7"])
    print("=== Accuracy by confidence band ===")
    print(df.groupby("conf_band", observed=True).apply(lambda d: pd.Series(
        {"n": len(d), "accuracy": round((d.label == d.pred).mean(), 3)}), include_groups=False).to_string(), "\n")

    # 5) score / label consistency
    order = {l: i for i, l in enumerate(LABELS)}
    print("=== Score vs predicted label (should rise with the label) ===")
    print(df.groupby("pred").score.describe()[["count", "mean", "min", "max"]].reindex(LABELS).round(1).to_string())
    odd = ((df.pred == "Good Fit") & (df.score < 50)) | ((df.pred == "No Fit") & (df.score >= 50))
    print(f"inconsistent cases (Suitable with score<50 or Unsuitable with score>=50): {odd.mean():.1%}\n")

    # 6) the most confident mistakes -> analyse these by hand
    wrong = df[df.label != df.pred].copy()
    wrong["distance"] = (wrong.label.map(order) - wrong.pred.map(order)).abs()
    cases = wrong.sort_values(["distance", "confidence"], ascending=False).head(8)
    keep = ["label", "pred", "confidence", "score", "job_category"] + [k for k in KEY if k in df]
    cases[keep + ["resume_text", "job_description_text"]].to_csv(OUT / "error_cases.csv", index=False)
    print("=== 8 most confident, most severe mistakes (full text in docs/results/error_cases.csv) ===")
    for i, (_, r) in enumerate(cases.iterrows(), 1):
        print(f"\n--- case {i}: TRUE {r.label} | PRED {r.pred} ({r.confidence:.0%}) | score {r.score:.0f} | {r.job_category}")
        print("    " + " | ".join(f"{k}={r[k]:.2f}" for k in KEY if k in df and pd.notna(r[k])))
        print(f"    JD:     {str(r.job_description_text)[:160]!r}")
        print(f"    RESUME: {str(r.resume_text)[:160]!r}")


if __name__ == "__main__":
    main()