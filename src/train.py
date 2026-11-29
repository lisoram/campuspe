"""M6: baselines + 3 models, compared on 3 splits, then tuning, calibration and the final model.

Run from the project root:  python -m src.train
Outputs:
    docs/results/experiments.csv     every run, every metric
    data/processed/test_predictions.parquet   honest-test predictions for error analysis (M7)
    models/model.joblib + models/model_meta.json   the final calibrated model for predict()
"""
import json
import time

import joblib
import numpy as np
import pandas as pd
from lightgbm import LGBMClassifier
from sklearn.calibration import CalibratedClassifierCV
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score, recall_score, roc_auc_score
from sklearn.model_selection import StratifiedGroupKFold, cross_val_predict
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from src.config import DATA_PROCESSED, LABELS, MODELS, ROOT, SEED, set_seed
from src.data_loader import add_ids, clean_dataset, load_raw
from src.split import check_disjoint, fully_disjoint_split, jd_disjoint_split, official_split

RESULTS = ROOT / "docs" / "results"
ID_COLS = ["resume_id", "jd_id", "label", "orig_split"]
LENGTH_COLS = ["resume_len_log", "jd_len_log"]
DOC_SIM_COLS = ["doc_sim_head", "doc_sim_centroid"]


# ---------------------------------------------------------------- models
def make_models() -> dict:
    """Every model is a Pipeline, so imputation/scaling are FIT ON TRAIN ONLY inside .fit() (no leakage)."""
    return {
        "logreg": make_pipeline(
            SimpleImputer(strategy="median", add_indicator=True),   # NaN -> median + a 'was missing' column
            StandardScaler(),                                       # LogReg needs features on one scale
            LogisticRegression(C=1.0, class_weight="balanced", max_iter=3000)),
        "random_forest": make_pipeline(
            SimpleImputer(strategy="median", add_indicator=True),
            RandomForestClassifier(n_estimators=300, min_samples_leaf=5, class_weight="balanced_subsample",
                                   n_jobs=-1, random_state=SEED)),
        "lightgbm": LGBMClassifier(                                 # handles NaN natively
            n_estimators=300, learning_rate=0.05, num_leaves=15, min_child_samples=30,
            subsample=0.8, subsample_freq=1, colsample_bytree=0.8, class_weight="balanced",
            random_state=SEED, verbose=-1),
    }


# ---------------------------------------------------------------- metrics
def evaluate(y_true, proba, prefix="") -> dict:
    """Metrics beyond accuracy. proba columns are in LABELS order."""
    y_true = np.asarray(y_true)
    pred = np.array(LABELS)[proba.argmax(axis=1)]
    fit_true = (y_true != "No Fit").astype(int)
    fit_score = proba[:, 1] + proba[:, 2]                    # P(Potential) + P(Good)
    rec = recall_score(y_true, pred, labels=LABELS, average=None, zero_division=0)
    return {
        f"{prefix}macro_f1": f1_score(y_true, pred, labels=LABELS, average="macro", zero_division=0),
        f"{prefix}accuracy": accuracy_score(y_true, pred),
        f"{prefix}fit_auc": roc_auc_score(fit_true, fit_score) if len(set(fit_true)) > 1 else np.nan,
        f"{prefix}log_loss": multiclass_log_loss(y_true, proba),
        f"{prefix}recall_nofit": rec[0], f"{prefix}recall_potential": rec[1], f"{prefix}recall_good": rec[2],
    }


def multiclass_log_loss(y_true, proba) -> float:
    """Average -log(probability given to the TRUE class). Written by hand on purpose:
    sklearn's log_loss assumes columns in alphabetical label order, ours are in LABELS order."""
    idx = np.array([LABELS.index(y) for y in np.asarray(y_true)])
    return float(-np.mean(np.log(np.clip(proba[np.arange(len(idx)), idx], 1e-7, 1))))


def ordered_proba(model, X) -> np.ndarray:
    """predict_proba with columns forced into LABELS order (sklearn sorts classes alphabetically)."""
    p = model.predict_proba(X)
    order = [list(model.classes_).index(l) for l in LABELS]
    return p[:, order]


def ece(y_true, proba, n_bins: int = 10) -> float:
    """Expected calibration error of the top prediction: |confidence - accuracy|, averaged over bins."""
    conf = proba.max(axis=1)
    correct = (np.array(LABELS)[proba.argmax(axis=1)] == np.asarray(y_true)).astype(float)
    bins = np.minimum((conf * n_bins).astype(int), n_bins - 1)
    return float(sum(abs(conf[bins == b].mean() - correct[bins == b].mean()) * (bins == b).mean()
                     for b in range(n_bins) if (bins == b).any()))


# ---------------------------------------------------------------- baselines
def tfidf_baseline(train_txt, test_txt, y_train):
    """Baseline 2: keyword overlap only. TF-IDF is FIT ON TRAIN TEXT ONLY."""
    vec = TfidfVectorizer(stop_words="english", min_df=2, sublinear_tf=True)
    vec.fit(pd.concat([train_txt.resume_text, train_txt.job_description_text]))

    def cos(t):
        r, j = vec.transform(t.resume_text), vec.transform(t.job_description_text)
        return np.asarray(r.multiply(j).sum(axis=1))           # rows are L2-normalised -> dot = cosine

    clf = LogisticRegression(class_weight="balanced", max_iter=1000)   # learns the thresholds on 1 feature
    clf.fit(cos(train_txt), y_train)
    return ordered_proba(clf, cos(test_txt))


# ---------------------------------------------------------------- score -> label bands
def score_from_proba(proba: np.ndarray) -> np.ndarray:
    """0-100 score = expected suitability: Good counts 1, Potential 0.5, No Fit 0."""
    return 100 * (proba[:, 2] + 0.5 * proba[:, 1])


def tune_bands(y_true, scores) -> tuple:
    """Pick the two score cutoffs that maximise macro-F1 (on out-of-fold TRAIN predictions)."""
    best = (-1, 40, 70)
    for lo in range(10, 80, 2):
        for hi in range(lo + 4, 95, 2):
            pred = np.where(scores >= hi, "Good Fit", np.where(scores >= lo, "Potential Fit", "No Fit"))
            f1 = f1_score(y_true, pred, labels=LABELS, average="macro", zero_division=0)
            if f1 > best[0]:
                best = (f1, lo, hi)
    return best[1], best[2], best[0]


# ---------------------------------------------------------------- main
def main():
    set_seed()
    t0 = time.time()
    RESULTS.mkdir(parents=True, exist_ok=True)
    MODELS.mkdir(parents=True, exist_ok=True)

    feats = pd.read_parquet(DATA_PROCESSED / "features.parquet")
    texts = clean_dataset(add_ids(load_raw()))[["resume_id", "jd_id", "resume_text", "job_description_text"]]
    data = feats.merge(texts, on=["resume_id", "jd_id"], how="left", validate="one_to_one")
    all_feats = [c for c in feats.columns if c not in ID_COLS]
    print(f"{len(data)} pairs, {len(all_feats)} features")

    runs = []
    splits = {"official": official_split(data), "jd_disjoint": jd_disjoint_split(data),
              "fully_disjoint": fully_disjoint_split(data)}

    # ---- Experiment 1: every model on every split (how much does leakage inflate scores?)
    for split_name, (tr, te) in splits.items():
        info = check_disjoint(tr, te)
        print(f"\n[{split_name}] {info}")
        ytr, yte = tr["label"], te["label"]

        dummy = DummyClassifier(strategy="most_frequent").fit(tr[all_feats], ytr)
        runs.append({"experiment": "split_x_model", "split": split_name, "model": "baseline_majority",
                     "features": "-", **info, **evaluate(yte, ordered_proba(dummy, te[all_feats]))})
        runs.append({"experiment": "split_x_model", "split": split_name, "model": "baseline_tfidf",
                     "features": "tfidf_cosine", **info, **evaluate(yte, tfidf_baseline(tr, te, ytr))})

        for name, model in make_models().items():
            model.fit(tr[all_feats], ytr)
            row = {"experiment": "split_x_model", "split": split_name, "model": name, "features": "all", **info,
                   **evaluate(yte, ordered_proba(model, te[all_feats])),
                   **evaluate(ytr, ordered_proba(model, tr[all_feats]), prefix="train_")}
            runs.append(row)
            print(f"  {name:14} test macro-F1 {row['macro_f1']:.3f} | train {row['train_macro_f1']:.3f} "
                  f"| fit-AUC {row['fit_auc']:.3f}")

    # ---- Experiment 2: feature ablation on the honest split (what actually carries the signal?)
    tr, te = splits["fully_disjoint"]
    ablations = {"all": all_feats,
                 "no_length (shortcut test)": [c for c in all_feats if c not in LENGTH_COLS],
                 "no_doc_sim": [c for c in all_feats if c not in DOC_SIM_COLS],
                 "checklist_only": [c for c in all_feats if c not in DOC_SIM_COLS + LENGTH_COLS],
                 "doc_sim_only": DOC_SIM_COLS}
    print("\n[ablation on fully_disjoint, lightgbm]")
    for abl_name, cols in ablations.items():
        m = make_models()["lightgbm"].fit(tr[cols], tr["label"])
        row = {"experiment": "ablation", "split": "fully_disjoint", "model": "lightgbm", "features": abl_name,
               **evaluate(te["label"], ordered_proba(m, te[cols]))}
        runs.append(row)
        print(f"  {abl_name:28} macro-F1 {row['macro_f1']:.3f} | fit-AUC {row['fit_auc']:.3f}")

    # ---- Experiment 3: small hyperparameter search, grouped CV on TRAIN only
    feat_cols = [c for c in all_feats if c not in LENGTH_COLS]        # decided by the ablation (see log)
    cv = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=SEED)
    folds = list(cv.split(tr[feat_cols], tr["label"], groups=tr["jd_id"]))
    print("\n[tuning lightgbm, 5-fold grouped CV on train]")
    best = (None, -1)
    for leaves in (7, 15, 31):
        for min_child in (20, 50):
            for n_est in (200, 400):
                m = make_models()["lightgbm"].set_params(num_leaves=leaves, min_child_samples=min_child,
                                                          n_estimators=n_est)
                oof = cross_val_predict(m, tr[feat_cols], tr["label"], cv=folds)
                f1 = f1_score(tr["label"], oof, average="macro")
                runs.append({"experiment": "tuning", "split": "fully_disjoint/train-cv", "model": "lightgbm",
                             "features": f"leaves={leaves},min_child={min_child},n_est={n_est}", "macro_f1": f1})
                if f1 > best[1]:
                    best = (dict(num_leaves=leaves, min_child_samples=min_child, n_estimators=n_est), f1)
    print(f"  best params {best[0]}  cv macro-F1 {best[1]:.3f}")

    # ---- Experiment 4: calibration (are the probabilities honest?)
    base = make_models()["lightgbm"].set_params(**best[0])
    raw = base.fit(tr[feat_cols], tr["label"])
    p_raw = ordered_proba(raw, te[feat_cols])
    cal = CalibratedClassifierCV(make_models()["lightgbm"].set_params(**best[0]), method="sigmoid", cv=folds)
    cal.fit(tr[feat_cols], tr["label"])
    p_cal = ordered_proba(cal, te[feat_cols])
    for tag, p in (("tuned_raw", p_raw), ("tuned_calibrated", p_cal)):
        row = {"experiment": "calibration", "split": "fully_disjoint", "model": f"lightgbm_{tag}",
               "features": "no_length", **evaluate(te["label"], p), "ece": ece(te["label"], p)}
        runs.append(row)
        print(f"  {tag:18} macro-F1 {row['macro_f1']:.3f} | log-loss {row['log_loss']:.3f} | ECE {row['ece']:.3f}")

    # ---- score bands, tuned on out-of-fold TRAIN predictions (never on test)
    oof_proba = np.zeros((len(tr), 3))
    for fit_idx, val_idx in folds:
        m = CalibratedClassifierCV(make_models()["lightgbm"].set_params(**best[0]), method="sigmoid", cv=3)
        m.fit(tr[feat_cols].iloc[fit_idx], tr["label"].iloc[fit_idx])
        oof_proba[val_idx] = ordered_proba(m, tr[feat_cols].iloc[val_idx])
    lo, hi, band_f1 = tune_bands(tr["label"].values, score_from_proba(oof_proba))
    test_scores = score_from_proba(p_cal)
    band_pred = np.where(test_scores >= hi, "Good Fit", np.where(test_scores >= lo, "Potential Fit", "No Fit"))
    band_test_f1 = f1_score(te["label"], band_pred, labels=LABELS, average="macro")
    print(f"\n[score bands] Unsuitable < {lo} <= Partially Suitable < {hi} <= Suitable "
          f"(train-OOF macro-F1 {band_f1:.3f}, test macro-F1 {band_test_f1:.3f})")

    # ---- save test predictions for error analysis (M7)
    pred_df = te[["resume_id", "jd_id", "label"]].copy()
    pred_df[["p_nofit", "p_potential", "p_good"]] = p_cal
    pred_df["score"] = test_scores
    pred_df["pred_band"] = band_pred
    pred_df = pd.concat([pred_df.reset_index(drop=True), te[feat_cols].reset_index(drop=True)], axis=1)
    pred_df.to_parquet(DATA_PROCESSED / "test_predictions.parquet", index=False)

    # ---- final model: same recipe, refit on ALL data (more data > holding some back, once evaluated)
    groups_all = data["jd_id"]
    folds_all = list(StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=SEED)
                     .split(data[feat_cols], data["label"], groups=groups_all))
    final = CalibratedClassifierCV(make_models()["lightgbm"].set_params(**best[0]), method="sigmoid", cv=folds_all)
    final.fit(data[feat_cols], data["label"])
    joblib.dump(final, MODELS / "model.joblib")
    honest = next(r for r in runs if r["model"] == "lightgbm_tuned_calibrated")
    meta = {"features": feat_cols, "labels": LABELS, "best_params": best[0],
            "band_low": lo, "band_high": hi, "trained_rows": len(data),
            "honest_test_metrics": {k: round(float(v), 4) for k, v in honest.items()
                                    if isinstance(v, (int, float, np.floating)) and not isinstance(v, bool)}}
    json.dump(meta, open(MODELS / "model_meta.json", "w"), indent=2)

    pd.DataFrame(runs).to_csv(RESULTS / "experiments.csv", index=False)
    print(f"\nsaved experiments.csv, test_predictions.parquet, model.joblib  ({time.time() - t0:.0f}s)")


if __name__ == "__main__":
    main()