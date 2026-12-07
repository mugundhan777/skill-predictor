import pandas as pd
import numpy as np
from sklearn.metrics.pairwise import cosine_similarity

SKILL_COLUMNS = [
    "programming",
    "dsa",
    "database_sql",
    "statistics_math",
    "web_dev",
    "ml_ai",
    "cloud_devops",
]


def assess_skill_level(student_scores: dict) -> dict:
    """Classify each skill score into Beginner, Intermediate, or Advanced."""
    levels = {}
    for skill, score in student_scores.items():
        if score < 40:
            levels[skill] = "Beginner"
        elif score < 75:
            levels[skill] = "Intermediate"
        else:
            levels[skill] = "Advanced"
    return levels


def recommend_careers(
    student_scores: dict, career_df: pd.DataFrame, top_n: int = 3
) -> list[dict]:
    """Recommend top career roles and identify missing/weak skills."""
    student_vec = np.array([[student_scores[col] for col in SKILL_COLUMNS]])
    career_vecs = career_df[SKILL_COLUMNS].values

    similarities = cosine_similarity(student_vec, career_vecs)[0]

    results = []
    for idx, row in career_df.iterrows():
        match_pct = round(float(similarities[idx]) * 100, 2)
        gaps = []
        for col in SKILL_COLUMNS:
            required = row[col]
            current = student_scores[col]
            if required - current >= 20:
                gaps.append(
                    {
                        "skill": col,
                        "current": current,
                        "required": int(required),
                        "gap": int(required - current),
                    }
                )

        results.append(
            {
                "career_role": row["career_role"],
                "match_percentage": match_pct,
                "skill_gaps": sorted(gaps, key=lambda x: x["gap"], reverse=True),
            }
        )

    results.sort(key=lambda x: x["match_percentage"], reverse=True)
    return results[:top_n]


if __name__ == "__main__":
    df = pd.read_csv("data/career_skills.csv")

    sample_student = {
        "programming": 80,
        "dsa": 60,
        "database_sql": 75,
        "statistics_math": 70,
        "web_dev": 35,
        "ml_ai": 65,
        "cloud_devops": 30,
    }

    print("=== Skill Assessment ===")
    print(assess_skill_level(sample_student))

    print("\n=== Top Career Recommendations ===")
    recs = recommend_careers(sample_student, df, top_n=3)
    for r in recs:
        print(f"\nRole: {r['career_role']} ({r['match_percentage']}% match)")
        if r["skill_gaps"]:
            print("Gaps to work on:")
            for g in r["skill_gaps"]:
                print(
                    f"  - {g['skill']}: current {g['current']} / target {g['required']}"
                )
        else:
            print("No major skill gaps!")
          
