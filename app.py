import streamlit as st
import pandas as pd
from sklearn.tree import DecisionTreeClassifier
import plotly.express as px

st.set_page_config(
    page_title="AI Career Predictor",
    page_icon="🎯",
    layout="wide"
)

# Sample training dataset
data = pd.DataFrame({
    "Python": [9, 8, 3, 4, 7, 2, 8, 5],
    "SQL": [9, 8, 3, 4, 7, 2, 6, 9],
    "ML": [9, 8, 2, 3, 4, 2, 9, 3],
    "Statistics": [8, 7, 3, 4, 5, 3, 8, 6],
    "Communication": [5, 6, 9, 8, 7, 9, 5, 7],
    "Career": [
        "Data Scientist", "Data Scientist",
        "Business Analyst", "Business Analyst",
        "Data Analyst", "Business Analyst",
        "Data Scientist", "Data Analyst"
    ]
})

X = data.drop("Career", axis=1)
y = data["Career"]

model = DecisionTreeClassifier(max_depth=3, random_state=42)
model.fit(X, y)

st.title("🎯 AI Student Career & Skill Gap Predictor")
st.write("Analyze your skills and discover your career path.")

st.sidebar.header("Enter Your Skills")

skills = {}
for skill in X.columns:
    skills[skill] = st.sidebar.slider(
        skill, 0, 10, 5
    )

if st.sidebar.button("Predict My Career"):

    student = pd.DataFrame([skills])

    prediction = model.predict(student)[0]

    st.success(f"Recommended Career: {prediction}")

    score = round(student.mean(axis=1).iloc[0] * 10)

    st.metric("Skill Readiness Score", f"{score}%")

    st.subheader("Your Skill Analysis")

    chart = pd.DataFrame({
        "Skill": list(skills.keys()),
        "Score": list(skills.values())
    })

    fig = px.bar(
        chart,
        x="Skill",
        y="Score",
        color="Score",
        range_y=[0, 10],
        title="Your Technical Skill Levels"
    )

    st.plotly_chart(fig, use_container_width=True)

    st.subheader("Skill Gap Analysis")

    for skill, value in skills.items():
        if value < 6:
            st.warning(f"Improve {skill} - Current Score: {value}/10")
        else:
            st.success(f"{skill} - Good")

    st.subheader("Recommended Learning Roadmap")

    roadmap = {
        "Python": "Practice Python projects",
        "SQL": "Learn joins and subqueries",
        "ML": "Study ML algorithms",
        "Statistics": "Learn probability and hypothesis testing",
        "Communication": "Practice presentations and interviews"
    }

    for skill, value in skills.items():
        if value < 6:
            st.write(f"📚 {skill}: {roadmap[skill]}")

    st.info(
        "Note: This is an educational prototype. "
        "Predictions are based on a small synthetic dataset "
        "and are not validated career recommendations."
    )

else:
    st.info("Enter your skills in the sidebar and click Predict My Career.")
    