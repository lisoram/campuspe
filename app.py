"""Basic UI for the CampusPe matcher.  Run:  streamlit run app.py
The UI only collects input and displays output; all logic lives in src/predict.py."""
import io

import streamlit as st
from pypdf import PdfReader

from src.predict import predict

st.set_page_config(page_title="CampusPe Resume-JD Matcher", layout="wide")
st.title("Resume – Job Description Suitability")
st.caption("Score 0-100 = expected suitability from a calibrated ML model. "
           "'Missing information' means the resume is silent; 'confirmed mismatch' means it contradicts the requirement.")


def pdf_to_text(uploaded) -> str:
    reader = PdfReader(io.BytesIO(uploaded.read()))
    return "\n".join(page.extract_text() or "" for page in reader.pages)


left, right = st.columns(2)
with left:
    st.subheader("Resume")
    pdf = st.file_uploader("Upload a PDF resume", type=["pdf"])
    resume_text = st.text_area("...or paste resume text", height=260, key="resume")
with right:
    st.subheader("Job description")
    jd_text = st.text_area("Paste the job description", height=330, key="jd")

if st.button("Evaluate", type="primary"):
    resume = resume_text
    if pdf is not None:
        try:
            resume = pdf_to_text(pdf)
        except Exception as e:
            st.error(f"Could not read the PDF: {e}")
            st.stop()
        if not resume.strip():
            st.warning("No text found in the PDF (it may be a scanned image). Paste the text instead.")
    if not resume.strip() or not jd_text.strip():
        st.error("Please provide both a resume and a job description.")
        st.stop()

    with st.spinner("Evaluating..."):
        out = predict(resume, jd_text)

    for w in out["warnings"]:
        st.warning(w)

    c1, c2, c3 = st.columns(3)
    c1.metric("Matching score", f"{out['matching_score']:.0f} / 100")
    c2.metric("Suitability", out["suitability"])
    c3.metric("Confidence", f"{out['confidence']:.0%}" + (" (low)" if out["low_confidence"] else ""))

    st.markdown("**Explanation**")
    st.write(out["explanation"])

    a, b = st.columns(2)
    with a:
        st.markdown("**Matched skills**")
        st.write(", ".join(out["matched_skills"]) or "None found")
        st.markdown("**Skills in the JD not found in the resume**")
        st.write(", ".join(out["missing_skills"]) or "None")
        st.markdown("**Experience**")
        st.json(out["experience_assessment"])
    with b:
        st.markdown("**Missing mandatory requirements** (resume is silent: missing information)")
        st.write(out["missing_mandatory_requirements"] or "None")
        st.markdown("**Confirmed mismatches** (resume contradicts the requirement)")
        st.write(out["confirmed_mismatches"] or "None")
        st.markdown("**Qualification**")
        st.json(out["qualification_assessment"])

    with st.expander("Requirement-by-requirement checklist"):
        st.dataframe(out["requirements_checked"], width="stretch")
    with st.expander("Raw JSON output (what predict() returns)"):
        st.json(out)