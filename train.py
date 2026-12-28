import os
import json
import joblib
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score

# Ensure directories exist
os.makedirs("data", exist_ok=True)
os.makedirs("models", exist_ok=True)

# 1. Generate Realistic Career Dataset
def create_dataset():
    np.random.seed(42)
    profiles = {
        "Data Scientist":     [8, 7, 9, 9, 7],
        "Data Analyst":       [6, 9, 4, 8, 8],
        "ML Engineer":        [9, 6, 9, 7, 6],
        "Business Analyst":   [4, 8, 3, 7, 9],
        "Backend Python Dev": [9, 8, 3, 4, 6],
    }

    rows = []
    for career, base in profiles.items():
        for _ in range(250):
            skills = [int(np.clip(val + np.random.randint(-2, 3), 1, 10)) for val in base]
            rows.append(skills + [career])

    df = pd.DataFrame(rows, columns=["Python", "SQL", "ML", "Statistics", "Communication", "Career"])
    df.to_csv("data/career_dataset.csv", index=False)
    return df, profiles

# 2. Train & Compare Multiple Models
def train_and_evaluate():
    df, profiles = create_dataset()
    X = df[["Python", "SQL", "ML", "Statistics", "Communication"]]
    y = df["Career"]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    models = {
        "Random Forest": RandomForestClassifier(n_estimators=150, random_state=42),
        "Gradient Boosting": GradientBoostingClassifier(random_state=42),
        "Logistic Regression": LogisticRegression(max_iter=1000, random_state=42),
    }

    results = {}
    best_model = None
    best_name = ""
    best_f1 = 0.0

    for name, model in models.items():
        model.fit(X_train, y_train)
        preds = model.predict(X_test)
        acc = round(accuracy_score(y_test, preds) * 100, 2)
        f1 = round(f1_score(y_test, preds, average="macro") * 100, 2)
        results[name] = {"Accuracy (%)": acc, "Macro F1 (%)": f1}
        print(f"{name} -> Accuracy: {acc}%, Macro F1: {f1}%")

        if f1 > best_f1:
            best_f1 = f1
            best_model = model
            best_name = name

    # Save Best Model
    joblib.dump(best_model, "models/career_model.pkl")

    # Feature Importance (for Explainable AI tab)
    if hasattr(best_model, "feature_importances_"):
        importances = dict(zip(X.columns, [round(float(x) * 100, 2) for x in best_model.feature_importances_]))
    else:
        importances = {col: 20.0 for col in X.columns}

    metadata = {
        "best_model": best_name,
        "model_comparison": results,
        "feature_importance": importances,
        "career_benchmarks": profiles,
    }

    with open("models/metrics.json", "w") as f:
        json.dump(metadata, f, indent=4)

    print(f"\nSaved Best Model: {best_name} (Macro F1: {best_f1}%)")
    print("Files created: data/career_dataset.csv, models/career_model.pkl, models/metrics.json")

if __name__ == "__main__":
    train_and_evaluate()