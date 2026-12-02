"""Basic UI.  Run:  streamlit run app.py"""
import json, pathlib, sys
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent / "src"))
import streamlit as st
from matcher.inference import predict
from matcher.pdfio import pdf_to_text

st.set_page_config(page_title="Candidate-Job Suitability", layout="wide")
st.title("Candidate-Job Suitability Matcher")
SAMPLE_R = pathlib.Path(__file__).parent / "examples"
def ex(name):
    p = SAMPLE_R / name
    return p.read_text() if p.exists() else ""

c1, c2 = st.columns(2)
with c1:
    st.subheader("Resume")
    mode = st.radio("Input", ["Paste text", "Upload PDF"], horizontal=True)
    resume = ""
    if mode == "Upload PDF":
        up = st.file_uploader("PDF resume", type=["pdf"])
        if up is not None:
            resume = pdf_to_text(up.read())
            if len(resume.strip()) < 20:
                st.warning("Little/no text extracted (scanned image PDF?). Paste the text instead.")
            resume = st.text_area("Extracted text (editable)", resume, height=300)
    else:
        if "r" not in st.session_state: st.session_state.r = ex("resume_strong.txt")
        resume = st.text_area("Resume text", st.session_state.r, height=340)
with c2:
    st.subheader("Job description")
    if "j" not in st.session_state: st.session_state.j = ex("jd_data_scientist.txt")
    jd = st.text_area("Job description text", st.session_state.j, height=340)
if st.button("Evaluate", type="primary"):
    out = predict(resume, jd)
    a, b, c = st.columns(3)
    a.metric("Matching score (0-100)", out["score"]); b.metric("Suitability", out["suitability"])
    c.metric("Confidence", f'{out["confidence"]["level"]} ({out["confidence"]["value"]})')
    if out["assessment_status"] != "ok": st.error("Insufficient information: treat this result as unreliable.")
    st.info(out["explanation"]); st.caption(out["score_meaning"])
    l, r = st.columns(2)
    with l:
        st.markdown("**Matched skills**")
        st.table(out["matched_skills"] or [{"skill": "-", "evidence": "none found"}])
        if out["partially_matched_skills"]: st.markdown("**Weak / partial evidence**"); st.table(out["partially_matched_skills"])
    with r:
        st.markdown("**Missing mandatory requirements**")
        st.caption("not_evidenced = not mentioned (absence unconfirmed) | confirmed_mismatch = resume says it lacks it")
        st.table(out["missing_mandatory_requirements"] or [{"requirement": "-", "status": "none"}])
    e, q = st.columns(2)
    e.markdown("**Experience**"); e.json(out["experience_assessment"]); q.markdown("**Qualification**"); q.json(out["qualification_assessment"])
    for w in out["warnings"] + out["information_gaps"]: st.warning(w)
    with st.expander("Top score drivers"): st.table(out["top_factors"])
    with st.expander("Raw JSON"): st.code(json.dumps(out, indent=2), language="json")
