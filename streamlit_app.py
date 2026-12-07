import os
import sys
import pandas as pd
import streamlit as st

# Allow importing from src/ when running streamlit run app/streamlit_app.py
ROOT_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if ROOT_DIR not in sys.path:
    sys.path.insert(0, ROOT_DIR)

from src.recommender import SKILL_COLUMNS, assess_skill_level, recommend_careers

st.set_page_config(
    page_title="Skill Predictor",
    page_icon="🎯",
    layout="wide",
)

st.title("🎯 AI-Based Student Skill Assessment & Career Recommendation")
st.write(
    "Adjust student skill scores below to evaluate proficiency levels, "
    "get top career recommendations, and identify skill gaps."
)

data_path = os.path.join(ROOT_DIR, "data", "career_skills.csv")
career_df = pd.read_csv(data_path)

st.sidebar.header("Student Skill Scores (0–100)")
student_scores = {}
labels = {
    "programming": "Programming",
    "dsa": "Data Structures & Algorithms",
    "database_sql": "Database & SQL",
    "statistics_math": "Statistics & Math",
    "web_dev": "Web Development",
    "ml_ai": "Machine Learning & AI",
    "cloud_devops": "Cloud & DevOps",
}

for col in SKILL_COLUMNS:
    student_scores[col] = st.sidebar.slider(
        labels.get(col, col),
        min_value=0,
        max_value=100,
        value=60,
        step=5,
    )

st.subheader("📊 Skill Proficiency Assessment")
levels = assess_skill_level(student_scores)
cols = st.columns(len(SKILL_COLUMNS))
for idx, col in enumerate(SKILL_COLUMNS):
    with cols[idx]:
        st.metric(
            label=labels.get(col, col),
            value=f"{student_scores[col]}/100",
            delta=levels[col],
        )

st.divider()

st.subheader("🚀 Recommended Career Roles & Skill Gaps")
top_n = st.slider("Number of recommendations to show", 1, len(career_df), 3)
recommendations = recommend_careers(student_scores, career_df, top_n=top_n)

for rec in recommendations:
    with st.container(border=True):
        st.markdown(f"### {rec['career_role']} — **{rec['match_percentage']}% Match**")
        if rec["skill_gaps"]:
            st.write("**Skills to improve (Gap ≥ 20):**")
            gap_df = pd.DataFrame(rec["skill_gaps"])
            gap_df["skill"] = gap_df["skill"].map(lambda s: labels.get(s, s))
            gap_df.columns = ["Skill", "Current Score", "Target Score", "Gap"]
            st.dataframe(gap_df, use_container_width=True, hide_index=True)
        else:
            st.success("Great alignment! No major skill gaps for this role.")
          
