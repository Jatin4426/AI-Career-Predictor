import os
import json
import joblib
import numpy as np
import pandas as pd
import streamlit as st
import plotly.graph_objects as go
import plotly.express as px
from fpdf import FPDF
from resume_parser import analyze_resume

# Page Configuration
st.set_page_config(
    page_title="AI Career & Skill Gap Predictor",
    page_icon="🎯",
    layout="wide"
)

# 1. Load Saved Model & Metrics
@st.cache_resource
def load_artifacts():
    if not os.path.exists("models/career_model.pkl") or not os.path.exists("models/metrics.json"):
        return None, None
    model = joblib.load("models/career_model.pkl")
    with open("models/metrics.json", "r") as f:
        metadata = json.load(f)
    return model, metadata

model, metadata = load_artifacts()

if model is None:
    st.error("Model files nahi mili! Pehle terminal mein `python train.py` run karein.")
    st.stop()

career_benchmarks = metadata["career_benchmarks"]
feature_importance = metadata["feature_importance"]
model_comparison = metadata["model_comparison"]
best_model_name = metadata["best_model"]

# 2. PDF Report Generator
def generate_pdf(name, top_careers, skills, roadmap_items, ats_result=None):
    pdf = FPDF()
    pdf.add_page()
    pdf.set_font("Arial", "B", 16)
    pdf.cell(0, 10, "AI Career & Skill Gap Report", ln=True, align="C")
    pdf.ln(5)

    pdf.set_font("Arial", "", 12)
    pdf.cell(0, 8, f"Candidate Name: {name if name else 'Student'}", ln=True)
    pdf.cell(0, 8, f"Model Used: {best_model_name}", ln=True)
    pdf.ln(4)

    pdf.set_font("Arial", "B", 13)
    pdf.cell(0, 8, "Top 3 Career Matches:", ln=True)
    pdf.set_font("Arial", "", 11)
    for role, prob in top_careers:
        pdf.cell(0, 7, f"- {role}: {prob:.1f}% Match", ln=True)
    pdf.ln(4)

    if ats_result:
        pdf.set_font("Arial", "B", 13)
        pdf.cell(0, 8, f"Resume ATS Score: {ats_result['ats_score']}%", ln=True)
        pdf.set_font("Arial", "", 11)
        matched_str = ", ".join(ats_result["matched_skills"]) if ats_result["matched_skills"] else "None"
        missing_str = ", ".join(ats_result["missing_skills"]) if ats_result["missing_skills"] else "None"
        pdf.multi_cell(0, 7, f"Matched Keywords: {matched_str}")
        pdf.multi_cell(0, 7, f"Missing Keywords: {missing_str}")
        pdf.ln(4)

    pdf.set_font("Arial", "B", 13)
    pdf.cell(0, 8, "Skill Assessment (out of 10):", ln=True)
    pdf.set_font("Arial", "", 11)
    for skill, score in skills.items():
        status = "Needs Improvement" if score < 6 else "Good"
        pdf.cell(0, 7, f"- {skill}: {score}/10 ({status})", ln=True)
    pdf.ln(4)

    pdf.set_font("Arial", "B", 13)
    pdf.cell(0, 8, "Recommended Learning Roadmap:", ln=True)
    pdf.set_font("Arial", "", 11)
    if roadmap_items:
        for skill, tip in roadmap_items:
            pdf.multi_cell(0, 7, f"- {skill}: {tip}")
    else:
        pdf.cell(0, 7, "All core skills are strong! Focus on projects and interviews.", ln=True)

    pdf_output = pdf.output(dest="S")
    return pdf_output.encode("latin-1") if isinstance(pdf_output, str) else bytes(pdf_output)

# 3. Sidebar Inputs
st.sidebar.header("👤 Candidate Profile")
user_name = st.sidebar.text_input("Your Name", placeholder="e.g., Jatin Kumar")

st.sidebar.header("📊 Rate Your Skills (1 - 10)")
python_score = st.sidebar.slider("Python", 1, 10, 7)
sql_score = st.sidebar.slider("SQL", 1, 10, 6)
ml_score = st.sidebar.slider("Machine Learning (ML)", 1, 10, 7)
stats_score = st.sidebar.slider("Statistics", 1, 10, 6)
comm_score = st.sidebar.slider("Communication", 1, 10, 7)

st.sidebar.header("📄 Resume ATS Check (Optional)")
uploaded_resume = st.sidebar.file_uploader("Upload Resume (PDF)", type=["pdf"])

predict_btn = st.sidebar.button("🚀 Analyze Profile & Predict", use_container_width=True)

# Main Header
st.title("🎯 AI-Based Student Career & Skill Gap Predictor")
st.markdown(f"Powered by **{best_model_name}** | Skill Gap Radar | Resume ATS Analyzer | Explainable AI")
st.divider()

skills = {
    "Python": python_score,
    "SQL": sql_score,
    "ML": ml_score,
    "Statistics": stats_score,
    "Communication": comm_score
}

roadmap_resources = {
    "Python": "Build 2-3 mini projects (Pandas, NumPy) & practice on LeetCode/HackerRank.",
    "SQL": "Master Joins, Subqueries, and Window Functions on SQLBolt & StrataScratch.",
    "ML": "Study Supervised/Unsupervised algorithms & build end-to-end Scikit-learn pipelines on Kaggle.",
    "Statistics": "Revise Probability, Distributions, and Hypothesis Testing (StatQuest on YouTube).",
    "Communication": "Practice explaining your ML projects clearly, mock interviews, and presentations."
}

if predict_btn or uploaded_resume is not None:
    input_df = pd.DataFrame([skills])
    probs = model.predict_proba(input_df)[0]
    classes = model.classes_

    sorted_indices = np.argsort(probs)[::-1][:3]
    top_careers = [(classes[i], probs[i] * 100) for i in sorted_indices]
    best_career, best_score = top_careers[0]

    # Analyze Resume if uploaded
    ats_result = None
    if uploaded_resume is not None:
        ats_result = analyze_resume(uploaded_resume, best_career)

    # 4 Clean Tabs
    tab1, tab2, tab3, tab4 = st.tabs([
        "🏆 Career Match",
        "📈 Skill Gap & XAI",
        "📄 Resume ATS Analyzer",
        "🗺️ Roadmap & Model Insights"
    ])

    # --- TAB 1: Career Match ---
    with tab1:
        st.subheader(f"Top Recommended Career: **{best_career}**")
        col1, col2, col3 = st.columns(3)
        for col, (role, score) in zip([col1, col2, col3], top_careers):
            with col:
                st.metric(label=role, value=f"{score:.1f}% Match")
                st.progress(int(score))

        st.info("Predictions are generated by a trained ML pipeline comparing Random Forest, Gradient Boosting, and Logistic Regression.")

    # --- TAB 2: Skill Gap Radar & Explainable AI ---
    with tab2:
        col_left, col_right = st.columns(2)

        with col_left:
            st.subheader(f"Your Skills vs. Ideal {best_career}")
            categories = list(skills.keys())
            user_vals = list(skills.values())
            ideal_vals = career_benchmarks[best_career]

            fig_radar = go.Figure()
            fig_radar.add_trace(go.Scatterpolar(
                r=user_vals + [user_vals[0]],
                theta=categories + [categories[0]],
                fill="toself",
                name="Your Skills",
                line_color="#00CC96"
            ))
            fig_radar.add_trace(go.Scatterpolar(
                r=ideal_vals + [ideal_vals[0]],
                theta=categories + [categories[0]],
                fill="toself",
                name=f"Ideal {best_career}",
                line_color="#636EFA"
            ))
            fig_radar.update_layout(
                polar=dict(radialaxis=dict(visible=True, range=[0, 10])),
                showlegend=True,
                height=400
            )
            st.plotly_chart(fig_radar, use_container_width=True)

        with col_right:
            st.subheader("Explainable AI: Feature Importance")
            imp_df = pd.DataFrame({
                "Skill": list(feature_importance.keys()),
                "Importance (%)": list(feature_importance.values())
            }).sort_values(by="Importance (%)", ascending=True)

            fig_imp = px.bar(
                imp_df,
                x="Importance (%)",
                y="Skill",
                orientation="h",
                text="Importance (%)",
                color="Importance (%)",
                color_continuous_scale="Blues"
            )
            fig_imp.update_layout(height=400, showlegend=False)
            st.plotly_chart(fig_imp, use_container_width=True)

        st.subheader("Skill Status Breakdown")
        for skill, value in skills.items():
            if value < 6:
                st.warning(f"⚠️ Improve **{skill}** — Current Score: {value}/10")
            else:
                st.success(f"✅ **{skill}** — Good ({value}/10)")

    # --- TAB 3: Resume ATS Analyzer ---
    with tab3:
        st.subheader(f"Resume ATS Match for **{best_career}**")
        if ats_result:
            st.metric(label="ATS Keyword Match Score", value=f"{ats_result['ats_score']}%")
            st.progress(int(ats_result["ats_score"]))

            c1, c2 = st.columns(2)
            with c1:
                st.success("✅ **Matched Keywords Found in Resume:**")
                if ats_result["matched_skills"]:
                    st.write(", ".join(ats_result["matched_skills"]))
                else:
                    st.write("No target keywords detected.")
            with c2:
                st.warning("⚠️ **Missing Keywords to Add:**")
                if ats_result["missing_skills"]:
                    st.write(", ".join(ats_result["missing_skills"]))
                else:
                    st.write("All key skills are present in your resume!")
        else:
            st.info("👈 Left sidebar mein apna **Resume (PDF)** upload karein ATS Match Score aur missing keywords dekhne ke liye.")

    # --- TAB 4: Roadmap, PDF Report & Model Evaluation ---
    with tab4:
        st.subheader("📚 Personalized Learning Roadmap")
        weak_skills = [(s, roadmap_resources[s]) for s, v in skills.items() if v < 6]

        if weak_skills:
            for skill, tip in weak_skills:
                st.markdown(f"**🔹 {skill}:** {tip}")
        else:
            st.success("🎉 All your core skills are 6/10 or above! Focus on real-world portfolio projects and mock interviews.")

        st.divider()
        st.subheader("📄 Download Career Report")
        pdf_bytes = generate_pdf(user_name, top_careers, skills, weak_skills, ats_result)
        st.download_button(
            label="⬇️ Download Full Report (PDF)",
            data=pdf_bytes,
            file_name="Career_Skill_Gap_Report.pdf",
            mime="application/pdf",
            use_container_width=True
        )

        st.divider()
        st.subheader("🤖 ML Model Evaluation & Comparison")
        comp_df = pd.DataFrame(model_comparison).T.reset_index().rename(columns={"index": "Model"})
        st.dataframe(comp_df, use_container_width=True, hide_index=True)
else:
    st.info("👈 Left sidebar mein apna naam, skills select karein (ya apna Resume PDF upload karein) aur **Analyze Profile & Predict** par click karein.")