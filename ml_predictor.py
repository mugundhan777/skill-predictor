import os
import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score

SKILL_COLUMNS = [
    "programming",
    "dsa",
    "database_sql",
    "statistics_math",
    "web_dev",
    "ml_ai",
    "cloud_devops",
]


def generate_training_data(career_df: pd.DataFrame, samples_per_role: int = 80, seed: int = 42) -> pd.DataFrame:
    """Generate realistic synthetic student skill samples labeled with best-fit career roles."""
    rng = np.random.default_rng(seed)
    rows = []

    for _, career_row in career_df.iterrows():
        role = career_row["career_role"]
        target_vec = career_row[SKILL_COLUMNS].values.astype(float)

        for _ in range(samples_per_role):
            noise = rng.normal(loc=0.0, scale=12.0, size=len(SKILL_COLUMNS))
            scores = np.clip(np.round(target_vec + noise), 0, 100).astype(int)
            record = {col: int(scores[i]) for i, col in enumerate(SKILL_COLUMNS)}
            record["career_role"] = role
            rows.append(record)

    return pd.DataFrame(rows).sample(frac=1.0, random_state=seed).reset_index(drop=True)


def train_model(career_csv_path: str, model_out_path: str) -> dict:
    """Train a Random Forest classifier and save it to disk."""
    career_df = pd.read_csv(career_csv_path)
    dataset = generate_training_data(career_df)

    X = dataset[SKILL_COLUMNS]
    y = dataset["career_role"]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    clf = RandomForestClassifier(n_estimators=150, random_state=42)
    clf.fit(X_train, y_train)

    preds = clf.predict(X_test)
    acc = round(float(accuracy_score(y_test, preds)) * 100, 2)

    os.makedirs(os.path.dirname(model_out_path), exist_ok=True)
    joblib.dump({"model": clf, "accuracy": acc, "classes": list(clf.classes_)}, model_out_path)

    return {"accuracy": acc, "classes": list(clf.classes_)}


def predict_career_probabilities(student_scores: dict, model_path: str) -> list[dict]:
    """Return predicted career probabilities for a student's skill scores."""
    bundle = joblib.load(model_path)
    clf = bundle["model"]
    classes = bundle["classes"]

    X_input = pd.DataFrame([[student_scores[col] for col in SKILL_COLUMNS]], columns=SKILL_COLUMNS)
    probs = clf.predict_proba(X_input)[0]

    ranked = [
        {"career_role": role, "ml_probability_pct": round(float(prob) * 100, 2)}
        for role, prob in zip(classes, probs)
    ]
    ranked.sort(key=lambda item: item["ml_probability_pct"], reverse=True)
    return ranked


if __name__ == "__main__":
    base_dir = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
    csv_path = os.path.join(base_dir, "data", "career_skills.csv")
    mdl_path = os.path.join(base_dir, "models", "career_rf_model.pkl")

    metrics = train_model(csv_path, mdl_path)
    print(f"Model trained successfully! Test Accuracy: {metrics['accuracy']}%")

    sample_student = {
        "programming": 85,
        "dsa": 70,
        "database_sql": 75,
        "statistics_math": 85,
        "web_dev": 25,
        "ml_ai": 90,
        "cloud_devops": 55,
    }
    print("\nPredicted Career Probabilities:")
    for item in predict_career_probabilities(sample_student, mdl_path):
        print(f"  - {item['career_role']}: {item['ml_probability_pct']}%")
      
