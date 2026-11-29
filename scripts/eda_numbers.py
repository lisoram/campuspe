"""Print the numbers behind the EDA findings (same calculations as notebooks/01_eda.ipynb)."""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import numpy as np
import pandas as pd
from scipy import stats
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import roc_auc_score

from src.config import LABELS
from src.data_loader import add_ids, clean_dataset, load_raw

df = clean_dataset(add_ids(load_raw()))

print("F1 labels %:", (df.label.value_counts(normalize=True) * 100).round(1).to_dict())

per_resume = df.groupby("resume_id").size()
print(f"F2 pairs per resume: median {per_resume.median():.0f}, max {per_resume.max()}")

df["words"] = df.resume_text.str.split().str.len()
print("F3 median resume words by label:", df.groupby("label").words.median().reindex(LABELS).to_dict())
h, p = stats.kruskal(*[df.loc[df.label == l, "words"] for l in LABELS])
rho, p_rho = stats.spearmanr(df.words, df.label.map({l: i for i, l in enumerate(LABELS)}))
print(f"F3 Kruskal-Wallis H={h:.1f} p={p:.2e} | Spearman rho={rho:.3f} p={p_rho:.2e}")

jd = df.groupby("jd_id").label.agg(n="size", good=lambda s: (s == "Good Fit").mean(),
                                    nofit=lambda s: (s == "No Fit").mean())
jd = jd[jd.n >= 10]
print(f"F4 JDs with >=10 pairs: {len(jd)} | Good-Fit share per JD: min {jd.good.min():.2f}, "
      f"median {jd.good.median():.2f}, max {jd.good.max():.2f}, std {jd.good.std():.2f} | "
      f"No-Fit share std {jd.nofit.std():.2f}")

vec = TfidfVectorizer(stop_words="english", min_df=2, sublinear_tf=True)
vec.fit(pd.concat([df.resume_text, df.job_description_text]))
cos = np.asarray(vec.transform(df.resume_text).multiply(vec.transform(df.job_description_text)).sum(axis=1)).ravel()
print("F5 mean TF-IDF cosine by label:", pd.Series(cos).groupby(df.label.values).mean().reindex(LABELS).round(3).to_dict())
print(f"F5 AUC of TF-IDF cosine alone (Fit vs No Fit): {roc_auc_score((df.label != 'No Fit').astype(int), cos):.3f}")