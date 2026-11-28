import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.matcher import Embedder, build_checklist, print_checklist
from src.data_loader import load_raw

JD = """Requirements:
- Bachelor's degree in Computer Science or related field
- 3+ years of experience with Python and SQL
- Strong knowledge of scikit-learn and pandas
- Experience building dashboards for business stakeholders
Preferred Qualifications:
- Experience with AWS SageMaker is a plus
- Master's degree preferred
Benefits: health insurance, flexible hours."""

RESUME = """Data Analyst at Acme 2021 - 2023
Built reports in Tableau for business teams and sales managers.
Skills: Python, SQL, pandas, Excel
B.Tech in CSE, XYZ College 2017 - 2021"""

emb = Embedder()
print("=== 1. Analyst vs Data JD ===")
print_checklist(build_checklist(RESUME, JD, emb))
print("\n=== 2. Chef vs Data JD ===")
print_checklist(build_checklist("Chef at Taj Hotels. Cooked continental cuisine for 200 guests daily.", JD, emb))
print("\n=== 3. A real dataset pair ===")
row = load_raw().iloc[0]
print("LABEL:", row["label"])
print_checklist(build_checklist(row["resume_text"], row["job_description_text"], emb))
emb.save()