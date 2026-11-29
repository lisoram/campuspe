"""predict(resume, job_description) -> JSON-serializable dict.

Score meaning (0-100): the model's EXPECTED suitability = 100 x (P(Good Fit) + 0.5 x P(Potential Fit)),
using calibrated probabilities. 80 means "on average this pair looks like a Good/Potential fit";
it is a ranking score, not a percentage of requirements met.
Suitability: the most likely class under the calibrated model (chosen in M6 over tuned score bands,
which overfit). Missing information (resume silent) is reported separately from confirmed mismatches.
"""
import json
from functools import lru_cache

import joblib
import numpy as np
import pandas as pd

from src.config import LABELS, MODELS
from src.extractors import DEGREE_NAMES
from src.features import prepare_jd, prepare_resume, pair_features
from src.matcher import SIM_THRESHOLD, Embedder

LABEL_TO_SUITABILITY = {"No Fit": "Unsuitable", "Potential Fit": "Partially Suitable", "Good Fit": "Suitable"}
LOW_CONFIDENCE = 0.6         # top calibrated probability below this -> flag as uncertain

READABLE = {
    "mand_met_ratio": "share of mandatory requirements met", "met_ratio": "share of all requirements met",
    "mand_contra_count": "mandatory requirements contradicted", "contra_count": "requirements contradicted",
    "mand_unknown_ratio": "share of mandatory requirements not mentioned",
    "unknown_ratio": "share of requirements not mentioned", "pref_met_ratio": "share of preferred requirements met",
    "skill_coverage": "share of the JD's skills found in the resume", "skill_overlap": "number of shared skills",
    "skill_jaccard": "skill-set overlap", "years_gap": "experience vs required years",
    "degree_gap": "degree level vs required", "doc_sim_head": "overall resume-JD similarity",
    "doc_sim_centroid": "overall similarity of resume content to the requirements",
    "req_sim_mean": "average evidence strength per requirement", "mand_sim_mean": "evidence strength for mandatory requirements",
    "req_sim_min": "weakest requirement evidence", "pref_sim_mean": "evidence strength for preferred requirements",
    "n_reqs": "number of requirements in the JD", "n_mandatory": "number of mandatory requirements",
    "n_preferred": "number of preferred requirements", "req_years": "years of experience required",
    "cand_years": "candidate's years of experience", "req_years_missing": "JD states no experience requirement",
    "cand_years_missing": "resume states no experience", "req_degree": "degree level required",
    "cand_degree": "candidate's degree level", "cand_degree_missing": "resume states no degree",
    "jd_skill_count": "number of skills the JD asks for", "cv_skill_count": "number of skills in the resume",
}


@lru_cache(maxsize=1)
def _load():
    """Load model, metadata and embedder ONCE per process (not once per prediction)."""
    model = joblib.load(MODELS / "model.joblib")
    meta = json.load(open(MODELS / "model_meta.json"))
    return model, meta, Embedder()


def _explain(model, X: pd.DataFrame, cls: str, top: int = 3) -> tuple:
    """Average LightGBM per-feature contributions (SHAP-style, built in) across the calibrated folds."""
    contribs = []
    for cc in model.calibrated_classifiers_:
        est = cc.estimator
        raw = est.booster_.predict(X, pred_contrib=True).reshape(len(est.classes_), -1)   # (classes, feats+1)
        contribs.append(raw[list(est.classes_).index(cls), :-1])                           # drop bias term
    c = pd.Series(np.mean(contribs, axis=0), index=X.columns)
    c = c[X.iloc[0].notna() | c.ne(0)]
    up = [(READABLE.get(k, k), float(v)) for k, v in c.sort_values(ascending=False).head(top).items() if v > 0]
    down = [(READABLE.get(k, k), float(v)) for k, v in c.sort_values().head(top).items() if v < 0]
    return up, down


def _assess_experience(need, have) -> dict:
    if need is None:
        status = "no requirement stated"
    elif have is None:
        status = "missing information: resume does not state experience"
    elif have >= need:
        status = "meets requirement"
    else:
        status = "confirmed mismatch: below requirement"
    return {"required_years": need, "candidate_years": have, "status": status}


def _assess_degree(need, have) -> dict:
    if need is None:
        status = "no requirement stated"
    elif have is None:
        status = "missing information: resume does not state a degree"
    elif have >= need:
        status = "meets requirement"
    else:
        status = "confirmed mismatch: below requirement"
    return {"required_degree": DEGREE_NAMES.get(need), "candidate_degree": DEGREE_NAMES.get(have), "status": status}


def predict(resume: str, job_description: str) -> dict:
    resume, job_description = resume or "", job_description or ""
    warnings = []
    if len(resume.split()) < 20:
        warnings.append("Resume is very short or empty; prediction is unreliable.")
    if len(job_description.split()) < 10:
        warnings.append("Job description is very short or empty; prediction is unreliable.")

    model, meta, emb = _load()
    prof, jdp = prepare_resume(resume, emb), prepare_jd(job_description, emb)
    feats, checks = pair_features(prof, jdp, SIM_THRESHOLD)
    X = pd.DataFrame([feats])[meta["features"]]

    proba = model.predict_proba(X)[0]
    proba = {c: float(p) for c, p in zip(model.classes_, proba)}
    p = np.array([proba[l] for l in LABELS])
    label = LABELS[int(p.argmax())]
    score = round(100 * (proba["Good Fit"] + 0.5 * proba["Potential Fit"]), 1)
    confidence = float(p.max())

    mandatory = [c for c in checks if c["priority"] == "mandatory"]
    missing_info = [c["text"] for c in mandatory if c["status"] == "not_mentioned"]
    mismatches = [c["text"] for c in checks if c["status"] == "contradicted"]
    need_years = max((c["required_years"] for c in checks
                      if c["kind"] == "experience" and c.get("required_years") is not None), default=None)

    up, down = _explain(model, X, label)
    met_m = sum(c["status"] == "met" for c in mandatory)
    explanation = (
        f"Predicted '{LABEL_TO_SUITABILITY[label]}' with {confidence:.0%} confidence. "
        f"{met_m} of {len(mandatory)} mandatory requirements are met, {len(mismatches)} confirmed mismatch(es), "
        f"{len(missing_info)} mandatory requirement(s) not mentioned in the resume. "
        + (f"Pushing towards this result: {', '.join(n for n, _ in up)}. " if up else "")
        + (f"Pushing against it: {', '.join(n for n, _ in down)}." if down else "")
    )
    if confidence < LOW_CONFIDENCE:
        warnings.append("Low confidence: the model is unsure between classes; treat as borderline.")

    return {
        "matching_score": score,
        "suitability": LABEL_TO_SUITABILITY[label],
        "confidence": round(confidence, 3),
        "low_confidence": confidence < LOW_CONFIDENCE,
        "class_probabilities": {LABEL_TO_SUITABILITY[l]: round(proba[l], 3) for l in LABELS},
        "matched_skills": sorted(jdp["skills"] & prof["skills"]),
        "missing_skills": sorted(jdp["skills"] - prof["skills"]),
        "missing_mandatory_requirements": missing_info,          # MISSING INFORMATION (resume silent)
        "confirmed_mismatches": mismatches,                      # CONFIRMED MISMATCH (resume contradicts)
        "experience_assessment": _assess_experience(need_years, prof["years"]),
        "qualification_assessment": _assess_degree(jdp["degree"], prof["degree"]),
        "requirements_checked": [{"requirement": c["text"], "priority": c["priority"], "status": c["status"],
                                  "evidence": c["evidence"]} for c in checks],
        "explanation": explanation,
        "warnings": warnings,
    }


if __name__ == "__main__":
    out = predict("Data Analyst at Acme 2021 - 2023. Built dashboards in Tableau for business teams. "
                  "Skills: Python, SQL, pandas, Excel. B.Tech in CSE, XYZ College 2017 - 2021",
                  "Requirements:\n- Bachelor's degree in Computer Science\n- 3+ years of experience with Python and SQL\n"
                  "- Strong knowledge of scikit-learn and pandas\nPreferred:\n- AWS is a plus")
    print(json.dumps(out, indent=2))