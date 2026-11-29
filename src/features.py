"""Turn a (resume, JD) pair into a fixed-length row of numbers for the ML model.

Leakage-free by construction: nothing in this file is FITTED on our data.
The embedding model is pretrained elsewhere, and every feature is computed from
one pair alone. So it is safe to build features for all rows before splitting.

Missing values stay NaN on purpose (unknown != 0). M6 handles them inside the model pipeline.
"""
import numpy as np

from src.cleaning import clean
from src.matcher import check_requirement, resume_profile
from src.requirements import split_requirements
from src.extractors import extract_degree, extract_skills

NAN = float("nan")


def _ratio(num, den):
    return num / den if den else NAN          # no mandatory requirements -> ratio is unknown, not 0


def _cos(a, b):
    return float(a @ b) if a is not None and b is not None else NAN


def _centroid(vecs):
    if len(vecs) == 0:
        return None
    c = vecs.mean(axis=0)
    n = np.linalg.norm(c)
    return c / n if n else None


def prepare_resume(resume: str, embedder) -> dict:
    """Everything about one resume that does NOT depend on the JD (cache this per resume)."""
    prof = resume_profile(resume)
    prof["sent_vecs"] = embedder.encode(prof["sentences"])
    prof["centroid"] = _centroid(prof["sent_vecs"])
    prof["head_vec"] = embedder.encode([clean(resume)[:2000]])[0] if resume and resume.strip() else None
    prof["n_words"] = len((resume or "").split())
    return prof


def prepare_jd(jd: str, embedder) -> dict:
    """Everything about one JD that does NOT depend on the resume (cache this per JD)."""
    text = clean(jd)
    reqs = split_requirements(jd)
    req_vecs = embedder.encode([r["text"] for r in reqs])
    return {"reqs": reqs, "req_vecs": req_vecs, "centroid": _centroid(req_vecs),
            "head_vec": embedder.encode([text[:2000]])[0] if text else None,
            "skills": extract_skills(text), "degree": extract_degree(text, mode="min"),
            "n_words": len((jd or "").split())}


def pair_features(prof: dict, jdp: dict, threshold: float) -> tuple:
    """Return (features dict, checklist list) for one prepared resume + prepared JD."""
    checks = [check_requirement(r, prof, jdp["req_vecs"][i], prof["sent_vecs"], threshold)
              for i, r in enumerate(jdp["reqs"])]

    def status_counts(rows):
        n = len(rows)
        met = sum(r["status"] == "met" for r in rows)
        con = sum(r["status"] == "contradicted" for r in rows)
        unk = sum(r["status"] == "not_mentioned" for r in rows)
        sims = [r["similarity"] for r in rows]
        return n, met, con, unk, (float(np.mean(sims)) if sims else NAN)

    mand = [c for c in checks if c["priority"] == "mandatory"]
    pref = [c for c in checks if c["priority"] == "preferred"]
    n_all, met_all, con_all, unk_all, sim_all = status_counts(checks)
    n_m, met_m, con_m, unk_m, sim_m = status_counts(mand)
    n_p, met_p, _, _, sim_p = status_counts(pref)

    # skills (whole documents)
    jd_sk, cv_sk = jdp["skills"], prof["skills"]
    overlap = len(jd_sk & cv_sk)

    # experience: required years from real experience requirements only
    need_years = max((c["required_years"] for c in checks
                      if c["kind"] == "experience" and c.get("required_years") is not None), default=None)
    have_years = prof["years"]
    # education
    need_deg, have_deg = jdp["degree"], prof["degree"]

    f = {
        # requirement checklist
        "n_reqs": n_all, "n_mandatory": n_m, "n_preferred": n_p,
        "met_ratio": _ratio(met_all, n_all), "contra_count": con_all, "unknown_ratio": _ratio(unk_all, n_all),
        "mand_met_ratio": _ratio(met_m, n_m), "mand_contra_count": con_m, "mand_unknown_ratio": _ratio(unk_m, n_m),
        "pref_met_ratio": _ratio(met_p, n_p),
        "req_sim_mean": sim_all, "mand_sim_mean": sim_m, "pref_sim_mean": sim_p,
        "req_sim_min": min((c["similarity"] for c in checks), default=NAN),
        # skills
        "jd_skill_count": len(jd_sk), "cv_skill_count": len(cv_sk), "skill_overlap": overlap,
        "skill_coverage": _ratio(overlap, len(jd_sk)),
        "skill_jaccard": _ratio(overlap, len(jd_sk | cv_sk)),
        # experience (NaN = unknown; the *_missing flags let linear models see "unknown" explicitly)
        "req_years": NAN if need_years is None else need_years,
        "cand_years": NAN if have_years is None else have_years,
        "years_gap": NAN if need_years is None or have_years is None else have_years - need_years,
        "cand_years_missing": int(have_years is None), "req_years_missing": int(need_years is None),
        # education
        "req_degree": NAN if need_deg is None else need_deg,
        "cand_degree": NAN if have_deg is None else have_deg,
        "degree_gap": NAN if need_deg is None or have_deg is None else have_deg - need_deg,
        "cand_degree_missing": int(have_deg is None),
        # whole-document meaning (catches "wrong field overall", the M4 blind spot)
        "doc_sim_head": _cos(prof["head_vec"], jdp["head_vec"]),
        "doc_sim_centroid": _cos(prof["centroid"], jdp["centroid"]),
        # length: kept ONLY to test whether it is a shortcut (EDA finding 3)
        "resume_len_log": float(np.log1p(prof["n_words"])),
        "jd_len_log": float(np.log1p(jdp["n_words"])),
    }
    return f, checks


def featurize(resume: str, jd: str, embedder, threshold: float) -> tuple:
    """One pair, end to end. predict() uses exactly this, so training and serving can't drift apart."""
    return pair_features(prepare_resume(resume, embedder), prepare_jd(jd, embedder), threshold)