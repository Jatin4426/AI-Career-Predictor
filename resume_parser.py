import re
from pypdf import PdfReader

# Role-wise ATS Keywords
ROLE_KEYWORDS = {
    "Data Scientist": [
        "python", "sql", "machine learning", "deep learning", "statistics",
        "pandas", "numpy", "scikit-learn", "tensorflow", "pytorch", "nlp", "eda"
    ],
    "Data Analyst": [
        "sql", "excel", "python", "power bi", "tableau", "statistics",
        "pandas", "data visualization", "dashboard", "etl", "reporting"
    ],
    "ML Engineer": [
        "python", "machine learning", "deep learning", "pytorch", "tensorflow",
        "fastapi", "docker", "mlops", "git", "scikit-learn", "deployment", "api"
    ],
    "Business Analyst": [
        "sql", "excel", "power bi", "tableau", "communication", "stakeholder",
        "requirements", "kpi", "dashboard", "agile", "presentation"
    ],
    "Backend Python Dev": [
        "python", "sql", "fastapi", "django", "flask", "rest api",
        "postgresql", "mysql", "git", "docker", "backend", "microservices"
    ],
}

def extract_text_from_pdf(uploaded_file):
    reader = PdfReader(uploaded_file)
    text = ""
    for page in reader.pages:
        page_text = page.extract_text()
        if page_text:
            text += page_text + "\n"
    return text.lower()

def analyze_resume(uploaded_file, target_role):
    text = extract_text_from_pdf(uploaded_file)
    keywords = ROLE_KEYWORDS.get(target_role, [])

    matched = []
    missing = []

    for kw in keywords:
        # Word-boundary match for accuracy
        if re.search(r"\b" + re.escape(kw) + r"\b", text):
            matched.append(kw.title())
        else:
            missing.append(kw.title())

    ats_score = round((len(matched) / len(keywords)) * 100, 1) if keywords else 0.0
    return {
        "ats_score": ats_score,
        "matched_skills": matched,
        "missing_skills": missing,
    }