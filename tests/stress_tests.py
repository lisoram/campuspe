"""Stress tests: inputs where WE know the right behaviour, so we can check the model, not just score it.

Run from the project root:  python -m tests.stress_tests
"""
import json
import time

from src.predict import predict

JD = """Data Analyst
Requirements:
- Bachelor's degree in Computer Science, Statistics or related field
- 2+ years of experience in data analysis
- Strong knowledge of Python, SQL and Excel
- Experience building dashboards in Tableau or Power BI
Preferred:
- Familiarity with machine learning is a plus"""

GOOD = """Data Analyst, Infosys, 2020 - 2024
Built Tableau dashboards for the sales leadership team and automated weekly reports with Python and SQL.
Cleaned and analysed customer data in Excel and pandas; trained a churn model with scikit-learn.
B.Tech in Computer Science, RV College of Engineering, 2016 - 2020"""

STUFFED = """Skills: Python SQL Excel Tableau Power BI machine learning pandas statistics dashboards data analysis
Python SQL Excel Tableau Python SQL Excel Tableau"""

SYNONYMS = GOOD.replace("Python and SQL", "Python3 and MySQL").replace("Excel and pandas", "MS Excel and pandas") \
               .replace("scikit-learn", "sklearn")

NO_SQL = GOOD.replace(" and SQL", "").replace("Python and SQL", "Python")

CHEF_JD = """Head Chef
Requirements:
- 5+ years of experience in a professional kitchen
- Expertise in continental and Indian cuisine
- Food safety certification required"""

FRESHER = """B.Tech in Computer Science, BMS College of Engineering, 2021 - 2025, CGPA 8.6
Projects: Sales dashboard in Power BI; SQL analysis of retail data; Python scripts for data cleaning.
Fresher looking for a data analyst role."""

SENIOR_JD = JD.replace("2+ years", "5+ years")


def run():
    results, t_total, n = [], 0.0, 0

    def p(resume, jd):
        nonlocal t_total, n
        t = time.time()
        out = predict(resume, jd)
        t_total += time.time() - t
        n += 1
        json.dumps(out)                       # must be JSON-serializable, or this raises
        return out

    def check(name, ok, detail):
        results.append((name, "PASS" if ok else "FAIL", detail))

    good = p(GOOD, JD)
    check("1. good match scores well", good["matching_score"] >= 50,
          f"score {good['matching_score']}, {good['suitability']}")

    stuffed = p(STUFFED, JD)
    check("2. keyword stuffing does not beat real evidence", stuffed["matching_score"] < good["matching_score"],
          f"stuffed {stuffed['matching_score']} vs good {good['matching_score']}")

    syn = p(SYNONYMS, JD)
    check("3. synonyms barely change the score", abs(syn["matching_score"] - good["matching_score"]) <= 10,
          f"synonyms {syn['matching_score']} vs original {good['matching_score']}")

    nosql = p(NO_SQL, JD)
    check("4. deleting a required skill does not raise the score", nosql["matching_score"] <= good["matching_score"] + 1,
          f"without SQL {nosql['matching_score']} vs {good['matching_score']}; missing skills {nosql['missing_skills']}")

    chef = p(GOOD, CHEF_JD)
    check("5. unrelated job -> Unsuitable", chef["suitability"] == "Unsuitable",
          f"{chef['suitability']}, score {chef['matching_score']}")

    fresh = p(FRESHER, SENIOR_JD)
    exp = fresh["experience_assessment"]["status"]
    check("6. fresher vs 5+ yrs JD -> experience flagged as mismatch", exp.startswith("confirmed mismatch"), exp)

    silent = p(GOOD.replace("2020 - 2024", ""), JD)
    exp2 = silent["experience_assessment"]["status"]
    check("7. resume with no dates -> 'missing information', not 'mismatch'", exp2.startswith("missing information"), exp2)

    for name, (r, j) in {"empty resume": ("", JD), "empty JD": (GOOD, ""), "both empty": ("", ""),
                         "garbage": ("@@@ ### 12345 lorem ipsum", "!!! ??? ...")}.items():
        try:
            out = p(r, j)
            check(f"8. {name} handled", bool(out["warnings"]), f"warnings: {out['warnings'][:1]}")
        except Exception as e:                                      # noqa: BLE001 - a crash IS the failure
            check(f"8. {name} handled", False, f"crashed: {type(e).__name__}: {e}")

    again = p(GOOD, JD)
    check("9. deterministic (same input -> same output)", again == good, "")

    for name, status, detail in results:
        print(f"[{status}] {name:62} {detail}")
    passed = sum(s == "PASS" for _, s, _ in results)
    print(f"\n{passed}/{len(results)} passed | avg latency {t_total / n:.2f}s per prediction (first call includes model load)")


if __name__ == "__main__":
    run()