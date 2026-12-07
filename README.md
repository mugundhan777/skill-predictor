# Skill Predictor: AI-Based Student Skill Assessment and Career Recommendation System

An AI-powered capstone project designed to assess students' technical and foundational skills, predict career suitability using machine learning and similarity matching, and highlight skill gaps for target roles.

## Key Features
- **Student Skill Assessment:** Evaluates skill scores (0–100) across 7 core domains (`Programming`, `DSA`, `Database & SQL`, `Statistics & Math`, `Web Dev`, `ML/AI`, and `Cloud/DevOps`) and classifies them into *Beginner*, *Intermediate*, or *Advanced*.
- **Career Recommendation (Cosine Similarity):** Computes alignment percentages between a student's skill profile and role skill benchmarks.
- **ML Career Probability Prediction:** Uses a **Random Forest Classifier** trained on synthetic student-role skill profiles to predict role suitability probabilities.
- **Skill Gap Analysis:** Flags specific skills where the target requirement exceeds the student's current score by 20+ points.
- **Interactive Web App:** Built with **Streamlit** for real-time experimentation and capstone demonstrations.

## Tech Stack
- **Language:** Python
- **Data & ML:** Pandas, NumPy, Scikit-learn, Joblib
- **Frontend / Demo UI:** Streamlit

## Repository Structure
```text
skill-predictor/
├── app/
│   └── streamlit_app.py      # Interactive Streamlit web application
├── data/
│   └── career_skills.csv     # Career role skill benchmarks (0-100 scale)
├── models/                   # Generated trained model artifacts (.pkl)
├── src/
│   ├── recommender.py        # Skill level assessment, cosine similarity & gap analysis
│   └── ml_predictor.py       # Synthetic data generator, Random Forest trainer & predictor
├── requirements.txt
└── README.md
