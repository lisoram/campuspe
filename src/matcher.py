"""Check every JD requirement against the resume.

Status per requirement:
    met            - evidence found
    not_mentioned  - resume says nothing about it          -> MISSING INFORMATION
    contradicted   - resume states something that fails it  -> CONFIRMED MISMATCH
"""
import hashlib
import pickle
import re
from pathlib import Path

import numpy as np

from src.cleaning import clean
from src.config import EMBEDDING_MODEL, DATA_PROCESSED
from src.extractors import (DEGREE_NAMES, extract_degree, extract_required_years,
                            extract_resume_years, extract_skills)
from src.requirements import split_requirements

SIM_THRESHOLD = 0.55          # starting value; tuned on validation data in M6
CACHE_FILE = DATA_PROCESSED / "embedding_cache.pkl"


class Embedder:
    """Sentence embeddings with a cache: each unique text is encoded only once, ever."""

    def __init__(self, model_name: str = EMBEDDING_MODEL, cache_file: Path = CACHE_FILE):
        self.model_name, self.cache_file = model_name, cache_file
        self._model = None
        self.cache = pickle.load(open(cache_file, "rb")) if cache_file.exists() else {}

    def _key(self, text: str) -> str:
        return hashlib.md5(text.encode("utf-8")).hexdigest()

    def encode(self, texts: list) -> np.ndarray:
        missing = [t for t in dict.fromkeys(texts) if self._key(t) not in self.cache]
        if missing:
            if self._model is None:                       # load the model only when needed
                from sentence_transformers import SentenceTransformer
                self._model = SentenceTransformer(self.model_name)
            vecs = self._model.encode(missing, batch_size=64, normalize_embeddings=True,
                                      show_progress_bar=len(missing) > 500)
            for t, v in zip(missing, vecs):
                self.cache[self._key(t)] = v.astype(np.float32)
        if not texts:
            return np.zeros((0, 384), dtype=np.float32)
        return np.vstack([self.cache[self._key(t)] for t in texts])

    def save(self):
        self.cache_file.parent.mkdir(parents=True, exist_ok=True)
        pickle.dump(self.cache, open(self.cache_file, "wb"))


def resume_sentences(resume: str, min_words: int = 3) -> list:
    """Resume -> evidence sentences (lines, then sentences inside long lines)."""
    out = []
    for line in clean(resume).split("\n"):
        for piece in re.split(r"(?<=[.!?;])\s+", line):
            piece = piece.strip(" -*\t")
            if len(piece.split()) >= min_words:
                out.append(piece)
    return out or ([clean(resume)] if resume and resume.strip() else [])


def resume_profile(resume: str) -> dict:
    """Facts about the candidate, extracted once per resume."""
    text = clean(resume)
    return {"skills": extract_skills(text),
            "years": extract_resume_years(text),
            "degree": extract_degree(text, mode="max"),
            "sentences": resume_sentences(resume)}


def check_requirement(req: dict, profile: dict, req_vec: np.ndarray, sent_vecs: np.ndarray,
                      threshold: float = SIM_THRESHOLD) -> dict:
    text = req["text"]
    req_skills = extract_skills(text)
    result = {**req, "status": "not_mentioned", "evidence": None, "similarity": 0.0,
              "req_skills": sorted(req_skills),
              "matched_skills": sorted(req_skills & profile["skills"]),
              "missing_skills": sorted(req_skills - profile["skills"])}

    # similarity is always computed: it's a feature for M5 even when a rule decides the status
    if len(sent_vecs):
        sims = sent_vecs @ req_vec                     # normalised vectors -> dot product = cosine
        best = int(np.argmax(sims))
        result["similarity"] = float(sims[best])
        result["evidence"] = profile["sentences"][best]

    # 1) experience: numbers CAN contradict
    if req["kind"] == "experience":
        need, have = extract_required_years(text), profile["years"]
        result.update(required_years=need, candidate_years=have)
        if need is not None:
            if have is None:
                result["status"] = "not_mentioned"
            elif have >= need:
                result["status"] = "met"
            else:
                result["status"] = "contradicted"
            return result

    # 2) education: ordinal levels CAN contradict
    if req["kind"] == "education":
        need, have = extract_degree(text, mode="min"), profile["degree"]
        result.update(required_degree=DEGREE_NAMES.get(need), candidate_degree=DEGREE_NAMES.get(have))
        if have is None:
            result["status"] = "not_mentioned"
        elif have >= need:
            result["status"] = "met"
        else:
            result["status"] = "contradicted"
        return result

       # 3) skills: present = met. Absent is NOT a contradiction (not listing != not having)
    if req_skills:
        coverage = len(result["matched_skills"]) / len(req_skills)
        result["skill_coverage"] = coverage
        if coverage >= 0.5:
            result["status"] = "met"
            return result

    # 4) everything else: meaning-based match against the best resume sentence
    if result["similarity"] >= threshold:
        result["status"] = "met"
    return result


def build_checklist(resume: str, jd: str, embedder: Embedder, threshold: float = SIM_THRESHOLD) -> dict:
    profile = resume_profile(resume)
    reqs = split_requirements(jd)
    req_vecs = embedder.encode([r["text"] for r in reqs])
    sent_vecs = embedder.encode(profile["sentences"])
    checks = [check_requirement(r, profile, req_vecs[i], sent_vecs, threshold) for i, r in enumerate(reqs)]
    return {"profile": {k: v for k, v in profile.items() if k != "sentences"},
            "jd_skills": sorted(extract_skills(clean(jd))),
            # years taken only from real experience requirements, not company bios
            "jd_required_years": max((r["required_years"] for r in checks
                                      if r["kind"] == "experience" and r.get("required_years") is not None),
                                     default=None),
            "jd_required_degree": extract_degree(clean(jd), mode="min"),
            "requirements": checks}


def print_checklist(cl: dict):
    icon = {"met": "MET ", "not_mentioned": " ?  ", "contradicted": " X  "}
    p = cl["profile"]
    print(f"Candidate: years={p['years']} degree={DEGREE_NAMES.get(p['degree'])} skills={sorted(p['skills'])}")
    print(f"JD needs:  years={cl['jd_required_years']} degree={DEGREE_NAMES.get(cl['jd_required_degree'])}\n")
    for r in cl["requirements"]:
        print(f"[{icon[r['status']]}] ({r['priority'][:4]}/{r['kind'][:4]}) sim={r['similarity']:.2f}  {r['text'][:70]}")
        if r["status"] == "met" and r["kind"] in ("other", "skill") and not r["matched_skills"]:
            print(f"        evidence: {r['evidence'][:80]}")