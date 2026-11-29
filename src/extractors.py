"""Extract structured facts from cleaned text. Rule: unknown -> None, never 0."""
import re

YEAR = r"(?:19[7-9]\d|20[0-3]\d)"

# "5 years", "5+ years", "3-5 yrs", "over 10 years" -> captures the FIRST number
EXPLICIT_YEARS = re.compile(
    r"(\d{1,2}(?:\.\d+)?)\s*(?:\+|plus)?\s*(?:(?:-|–|to)\s*\d{1,2}\s*)?(?:years?|yrs?)\b",
    re.IGNORECASE,
)
# "2016 - 2019", "Jan 2018 to Mar 2020", "05 2014toCurrent"
DATE_RANGE = re.compile(
    rf"({YEAR})\s*(?:-|–|—|to|until|till)\s*(?:[A-Za-z]{{3,9}}\.?\s*|\d{{1,2}}[/ ]\s*)?"
    rf"({YEAR}|present|current|now|date|today)",
    re.IGNORECASE,
)
EDU_WORDS = re.compile(
    r"\b(b\.?\s?tech|b\.?e\.|bachelor|master|m\.?\s?tech|degree|university|college|"
    r"school|cgpa|gpa|graduat|diploma|ph\.?d|b\.?sc|m\.?sc|mba|education)\b",
    re.IGNORECASE,
)
FRESHER = re.compile(r"\b(freshers?|fresh graduates?|entry[- ]level|no prior experience)\b", re.I)


def _merged_span_years(spans):
    """Total years covered by (start, end) spans, overlaps counted once."""
    if not spans:
        return 0
    spans = sorted(spans)
    total, (cur_s, cur_e) = 0, spans[0]
    for s, e in spans[1:]:
        if s <= cur_e:                  # overlaps the current block -> extend it
            cur_e = max(cur_e, e)
        else:                           # gap -> close the block, start a new one
            total += cur_e - cur_s
            cur_s, cur_e = s, e
    return total + (cur_e - cur_s)

def _clause(text: str, m) -> str:
    """The text around a match, but only within its own clause (stops at . ; | or a line break).
    So 'Data Analyst 2019 - 2023. B.Tech 2015 - 2019' does not mix the job with the degree."""
    left = text[max(0, m.start() - 80): m.start()]
    cut = max(left.rfind(c) for c in ".\n;|")
    left = left[cut + 1:] if cut >= 0 else left
    right = text[m.end(): m.end() + 40]
    stops = [i for i in (right.find(c) for c in ".\n;|") if i >= 0]
    right = right[:min(stops)] if stops else right
    return left + m.group(0) + right


def extract_resume_years(text: str):
    """Candidate's years of work experience, or None if not determinable."""
    if not text:
        return None
    explicit = [float(m.group(1)) for m in EXPLICIT_YEARS.finditer(text)]
    if explicit:
        return min(max(explicit), 50.0)               # cap absurd values

    all_years = [int(y) for y in re.findall(YEAR, text)]
    present = max(all_years) if all_years else None   # assumption: latest year in doc = "now"
    spans = []
    for m in DATE_RANGE.finditer(text):
        if EDU_WORDS.search(_clause(text, m)):        # education dates are not work
            continue
        start = int(m.group(1))
        end_raw = m.group(2).lower()
        end = int(end_raw) if end_raw.isdigit() else max(present or start, start + 1)
        if end >= start:
            spans.append((start, end))
    if spans:
        return float(_merged_span_years(spans))
    if FRESHER.search(text):
        return 0.0                                    # KNOWN zero, not unknown
    return None


def extract_required_years(jd: str):
    """Minimum years a JD asks for; the largest requirement if several. None if not stated."""
    if not jd:
        return None
    if FRESHER.search(jd):
        return 0.0
    found = [float(m.group(1)) for m in EXPLICIT_YEARS.finditer(jd)]
    return max(found) if found else None


# ordered highest first; resume -> highest found, JD -> lowest accepted
DEGREES = [
    (4, re.compile(r"\b(ph\.?\s?d|doctorate|doctoral)\b", re.I)),
    (3, re.compile(r"\b(master'?s?|m\.?\s?tech|m\.e\.|m\.?\s?sc|m\.?s\.?\s(?:in|degree)|mba|mca|post\s?graduate)\b", re.I)),
    (2, re.compile(r"\b(bachelor'?s?|b\.?\s?tech|b\.e\.|b\.?\s?sc|b\.?s\.?\s(?:in|degree)|b\.?a\.?\s(?:in|degree)|bca|b\.?\s?com|undergraduate)\b", re.I)),
    (1, re.compile(r"\b(diploma|associate'?s? degree)\b", re.I)),
]
DEGREE_NAMES = {1: "Diploma", 2: "Bachelor", 3: "Master", 4: "PhD"}


def extract_degree(text: str, mode: str = "max"):
    """Ordinal degree level 1-4, or None. mode='max' for resumes, 'min' for JDs."""
    if not text:
        return None
    levels = [lvl for lvl, pat in DEGREES if pat.search(text)]
    if not levels:
        return None
    return max(levels) if mode == "max" else min(levels)

# ---------------- skills (M3 part 2) ----------------
import json
from functools import lru_cache
from pathlib import Path

SKILLS_DIR = Path(__file__).resolve().parent.parent / "skills"

# words that are skills ONLY when capitalised ("Excel" yes, "excel at" no)
CASE_SENSITIVE = {"excel": "Excel", "spark": "Spark", "swift": "Swift", "spring": "Spring",
                  "rust": "Rust", "ruby": "Ruby", "dart": "Dart", "hive": "Hive",
                  "flask": "Flask", "rag": "RAG", "sales": "Sales"}
# single letters: only via explicit synonyms like "c programming", "r language"
NEVER_ALONE = {"c", "r"}


def _boundary(term: str) -> str:
    # skill names contain + # . / so plain \b fails ("c++", ".net", "ci/cd")
    body = re.escape(term).replace(r"\ ", r"[\s\-]+")   # "machine learning" also matches "machine-learning"
    return rf"(?<![\w+#]){body}(?![\w+#])"


@lru_cache(maxsize=1)          # build the big regex ONCE, reuse for every call
def _skill_patterns():
    vocab = json.load(open(SKILLS_DIR / "skills_vocab.json", encoding="utf-8"))
    synonyms = json.load(open(SKILLS_DIR / "synonyms.json", encoding="utf-8"))
    canonical = sorted({s for group in vocab.values() for s in group})
    alias_to_canon = {s: s for s in canonical if s not in NEVER_ALONE and s not in CASE_SENSITIVE}
    alias_to_canon.update(synonyms)
    aliases = sorted(alias_to_canon, key=len, reverse=True)   # longest first
    insensitive = re.compile("|".join(_boundary(a) for a in aliases), re.IGNORECASE)
    sensitive = re.compile("|".join(_boundary(w) for w in CASE_SENSITIVE.values()))
    case_map = {v: k for k, v in CASE_SENSITIVE.items()}
    return insensitive, alias_to_canon, sensitive, case_map


def extract_skills(text: str) -> set:
    """Canonical skill names found in text. Empty set if none."""
    if not text:
        return set()
    insensitive, alias_to_canon, sensitive, case_map = _skill_patterns()
    found = set()
    for m in insensitive.finditer(text):
        key = re.sub(r"[\s\-]+", " ", m.group(0).lower())
        found.add(alias_to_canon.get(key, alias_to_canon.get(m.group(0).lower())))
    rest = insensitive.sub(" ", text)   # blank out matches so "Spring Boot" doesn't also give "spring"
    found |= {case_map[m.group(0)] for m in sensitive.finditer(rest)}
    found.discard(None)
    return found

if __name__ == "__main__":
    from src.cleaning import clean
    cases = [
        ("clean", "HighlightsProficient inObjective-C, JavaScript,PyTorch"),
        ("resume_years", "Software Engineer 2016 - 2019. Data Scientist 2019 to Present. Reviewed 2021"),
        ("resume_years", "B.Tech in CSE, XYZ College 2021 - 2025. CGPA 8.4"),
        ("resume_years", "Fresher with strong Python skills"),
        ("resume_years", "Built projects in Python and SQL"),
        ("resume_years", "Over 7 years of experience in sales"),
        ("required_years", "Requires 3-5 years of experience in Java"),
        ("required_years", "Freshers welcome. Knowledge of SQL"),
        ("degree_resume", "B.Tech in ECE (2018), M.Tech in VLSI (2020)"),
        ("degree_jd", "Bachelor's or Master's degree in Computer Science"),
        ("degree_resume", "Worked with MS Office and Excel"),
    ]
    fns = {"clean": clean, "resume_years": extract_resume_years,
           "required_years": extract_required_years,
           "degree_resume": lambda t: extract_degree(t, "max"),
           "degree_jd": lambda t: extract_degree(t, "min")}
    for kind, text in cases:
        print(f"{kind:15} | {fns[kind](text)!r:45} | {text[:50]}")