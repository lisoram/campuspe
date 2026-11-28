"""Splits a job description into individual requirements.
Tags each requirement as mandatory or preferred.
"""
"""Split a job description into individual requirements and tag each one.

Each requirement is a dict:
    text      - the requirement sentence
    section   - which JD section it came from (required / preferred / responsibility / general)
    priority  - mandatory / preferred / responsibility / general
    kind      - experience / education / skill / other
"""
import re

from src.cleaning import clean
from src.extractors import EXPLICIT_YEARS, FRESHER, extract_degree, extract_skills

SECTION_HEADERS = [
    ("preferred", r"(preferred|desired|nice[- ]to[- ]have|good[- ]to[- ]have|bonus|plus points?|additional)\s*(qualifications|skills|requirements)?"),
    ("required", r"(requirements?|required|qualifications?|must[- ]have|minimum qualifications|basic qualifications|what (we|you)('re| are)? look(ing)? for|who you are|skills|eligibility)"),
    ("responsibility", r"(responsibilities|key responsibilities|duties|what you('ll| will) do|role|the role|your role|job description)"),
    ("skip", r"(benefits|perks|about (us|the company)|who we are|our culture|equal opportunity|eeo|compensation|salary|why (join|work with) us|awards?( and accolades)?|regards|thanks|thank you|contact)"),
]
HEADER_RE = [(name, re.compile(rf"^\s*{pat}\s*[:\-–]", re.I)) for name, pat in SECTION_HEADERS]
HEADER_ALONE_RE = [(name, re.compile(rf"^\s*{pat}\s*:?\s*$", re.I)) for name, pat in SECTION_HEADERS]

MANDATORY_CUES = re.compile(r"\b(must|required|requires?|minimum|at least|mandatory|essential|need to have|should have|strong (knowledge|experience))\b", re.I)
PREFERRED_CUES = re.compile(r"\b(preferred|nice to have|good to have|a plus|is a plus|bonus|desirable|advantage|advantageous|ideally|familiarity)\b", re.I)
BOILERPLATE = re.compile(r"\b(equal opportunity|eoe|race|religion|gender identity|veteran|disability status|apply now|click here)\b", re.I)

# recruiter signatures, contact details, company marketing: never requirements
JUNK = re.compile(
    r"(@|https?://|www\.|\bfax\b|\bphone\b|\bph\b|\btel\b|\(\d{3}\)|\d{3}[-.\s]\d{3}[-.\s]\d{4}|"
    r"\bsuite\b|\bhqs?\b|headquarter|linked\s?in|\bregards\b|\bthanks\b|\binc\.|\bllc\b|\bpvt\b|"
    r"award|accolade|\bwe believe\b|our (rich|clients|mission|culture|values)|"
    r"\blocation\s*:|work mode|duration\s*:|rate\s*:|\bvisa\b|\bc2c\b|\bw2\b)",
    re.I)
# company talk ("We are...", "Our team...") is kept ONLY if it carries a requirement signal
COMPANY_TALK = re.compile(r"^(we|our|at|join)\b", re.I)
REQUIREMENT_SIGNAL = re.compile(r"\b(experience|knowledge|proficien|skill|degree|ability|familiar|understanding|must|required|years?)\b", re.I)
# a number of years is an EXPERIENCE requirement only if experience-like words are nearby
EXPERIENCE_WORDS = re.compile(r"\b(experience|exp|background|working|work|hands[- ]on|industry|relevant|professional)\b", re.I)

SENT_SPLIT = re.compile(r"(?<=[.!?;])\s+(?=[A-Z0-9])")


def _segments(jd: str):
    """Yield text pieces: lines first, then sentences inside long lines."""
    for line in clean(jd).split("\n"):
        line = line.strip(" -*\t")
        if not line:
            continue
        for piece in SENT_SPLIT.split(line):
            piece = piece.strip(" -*\t")
            if piece:
                yield piece


def _priority(text: str, section: str) -> str:
    # an explicit cue in the sentence beats the section it sits in
    if PREFERRED_CUES.search(text):
        return "preferred"
    if MANDATORY_CUES.search(text):
        return "mandatory"
    if section == "required":
        return "mandatory"
    if section in ("preferred", "responsibility"):
        return section
    return "general"


def _kind(text: str) -> str:
    if FRESHER.search(text) or (EXPLICIT_YEARS.search(text) and EXPERIENCE_WORDS.search(text)):
        return "experience"
    if extract_degree(text) is not None:
        return "education"
    if extract_skills(text):
        return "skill"
    return "other"


def split_requirements(jd: str, min_words: int = 3, max_reqs: int = 40) -> list:
    reqs, section = [], "general"
    for seg in _segments(jd):
        # 1. a header on its own line: switch section, keep nothing
        alone = next((n for n, r in HEADER_ALONE_RE if r.match(seg)), None)
        if alone:
            section = alone
            continue
        # 2. a header glued to text: "Requirements: 3+ years of Python"
        for name, r in HEADER_RE:
            m = r.match(seg)
            if m:
                section, seg = name, seg[m.end():].strip()
                break
        if section == "skip" or BOILERPLATE.search(seg) or JUNK.search(seg):
            continue
        if COMPANY_TALK.match(seg) and not REQUIREMENT_SIGNAL.search(seg):
            continue
        kind = _kind(seg)
        # short pieces are usually noise, EXCEPT short experience/education lines ("Freshers welcome.")
        if len(seg.split()) < min_words and kind not in ("experience", "education"):
            continue
        priority = _priority(seg, section)
        # a stated number of years or a degree in an unlabelled JD is almost always a requirement
        if priority == "general" and kind in ("experience", "education"):
            priority = "mandatory"
        reqs.append({"text": seg, "section": section, "priority": priority, "kind": kind})
    return reqs[:max_reqs]