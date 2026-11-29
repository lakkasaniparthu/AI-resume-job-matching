"""Local résumé-to-job recommendation demo."""

import re

import joblib
import pandas as pd
import streamlit as st

from src.matching import ARTIFACT, METHODS, SemanticMatcher, rank_jobs
from src.rjdb import REVISION


@st.cache_resource
def load_semantic_model():
    return SemanticMatcher()


@st.cache_resource
def load_fitted_models():
    artifact = joblib.load(ARTIFACT)
    if artifact["source_revision"] != REVISION:
        raise ValueError("Rerun the experiment to rebuild the models for the current RJDB release.")
    return artifact


def parse_jobs(value):
    return [part.strip() for part in re.split(r"^[ \t]*---[ \t]*$", value, flags=re.M)
            if part.strip()]


def main():
    st.set_page_config(page_title="Résumé–job matcher", layout="centered")
    st.title("Résumé–job matcher")
    st.write("Compare a résumé with jobs you’re considering. The scores are for job-search assistance.")
    with st.form("match"):
        pasted = st.text_area("Résumé text", height=140)
        uploaded = st.file_uploader("Or upload a UTF-8 text file", type=["txt"])
        job_text = st.text_area("Job descriptions", height=180,
                                help="Put three hyphens (---) on a separate line between jobs.")
        method = st.selectbox("Matching method", METHODS)
        submitted = st.form_submit_button("Rank jobs", type="primary")

    if not submitted:
        return
    try:
        resume = pasted.strip() or (uploaded.getvalue().decode("utf-8-sig") if uploaded else "")
    except UnicodeDecodeError:
        st.error("Save the résumé as UTF-8 text or paste its contents above.")
        return
    jobs = parse_jobs(job_text)
    if not resume.strip() or not jobs:
        st.error("Enter a résumé and at least one job description.")
        return

    try:
        artifacts = load_fitted_models() if method in (METHODS[1], METHODS[3]) else {}
        semantic = load_semantic_model() if method in (METHODS[2], METHODS[3]) else None
        scores = rank_jobs(resume, jobs, method, artifacts.get("vectorizer"), semantic,
                           artifacts.get("logistic"))
    except FileNotFoundError:
        st.error("Run python -m src.experiment to fit TF-IDF and logistic regression.")
        return
    except (ValueError, OSError) as error:
        st.error(str(error))
        return

    ranked = sorted(zip(range(1, len(jobs) + 1), scores), key=lambda item: -item[1])
    table = pd.DataFrame([
        {"Rank": rank, "Job": job_id, "Opening line": jobs[job_id - 1].splitlines()[0][:90],
         "Score": float(score)}
        for rank, (job_id, score) in enumerate(ranked, 1)
    ])
    st.subheader("Ranked jobs")
    st.dataframe(table, hide_index=True,
                 column_config={"Score": st.column_config.NumberColumn(format="%.4f")})
    if method == METHODS[3]:
        st.caption("This score estimates the synthetic RJDB label under the fitted model.")
    else:
        st.caption("Scores are similarity measures specific to the selected method.")
    st.caption("Résumé text is processed in the current session.")


if __name__ == "__main__":
    main()
