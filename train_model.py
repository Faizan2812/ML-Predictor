"""
PROJECT 4 — Model training script
======================================================================
IMPORTANT WORKFLOW LESSON
Do NOT train your model inside the Streamlit app for real projects.
Train it once here, save the artifact, and commit the artifact to Git.
The web app then only LOADS the model — which keeps it fast and makes
the deployed app reproducible.

    python train_model.py        →  writes model/student_model.joblib

Re-run this whenever the data or the model changes, then commit the
new .joblib file alongside your code.
======================================================================
"""

from pathlib import Path

import joblib
import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, r2_score
from sklearn.model_selection import train_test_split

HERE = Path(__file__).resolve().parent
DATA = HERE / "data" / "student_performance.csv"
OUT = HERE / "model" / "student_model.joblib"

FEATURES = [
    "attendance_pct",
    "study_hours_per_week",
    "previous_gpa_marks",
    "sleep_hours",
    "assignments_submitted",
]
TARGET = "final_marks"

df = pd.read_csv(DATA)

X, y = df[FEATURES], df[TARGET]
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

model = RandomForestRegressor(n_estimators=120, max_depth=8, random_state=42, n_jobs=-1)
model.fit(X_train, y_train)

preds = model.predict(X_test)
metrics = {
    "r2": round(float(r2_score(y_test, preds)), 4),
    "mae": round(float(mean_absolute_error(y_test, preds)), 3),
    "n_train": int(len(X_train)),
    "n_test": int(len(X_test)),
    "features": FEATURES,
}

OUT.parent.mkdir(exist_ok=True)
joblib.dump(
    {"model": model, "metrics": metrics, "features": FEATURES},
    OUT,
    compress=3,   # keeps the committed artifact small enough for Git
)

print(f"Saved {OUT}")
print(f"  R²  = {metrics['r2']}")
print(f"  MAE = {metrics['mae']} marks")
