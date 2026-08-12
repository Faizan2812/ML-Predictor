"""
PROJECT 4 — Student Performance Predictor
======================================================================
Wrap a trained machine-learning model in a web interface so that
someone who cannot write Python can still use it.

THE WORKFLOW THIS PROJECT TEACHES
    train_model.py   →  model/student_model.joblib  →  app.py
    (run once)          (committed to Git)             (only loads it)

Training inside the app would re-train on every deployment and make
the app slow. Training separately and committing the artifact is what
real teams do.

WHAT YOU LEARN
  • @st.cache_resource  — load the model once, share it with everyone
  • st.form()           — collect several inputs before predicting
  • Confidence & explanation — never show a bare number
  • Batch prediction    — score a whole uploaded CSV at once

HOW TO RUN
    python train_model.py      (only if the .joblib file is missing)
    streamlit run app.py
======================================================================
"""

import warnings
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import streamlit as st

st.set_page_config(page_title="Performance Predictor", page_icon="🎓", layout="wide")

HERE = Path(__file__).resolve().parent
MODEL_PATH = HERE / "model" / "student_model.joblib"
DATA_PATH = HERE / "data" / "student_performance.csv"


# ---------------------------------------------------------------------
# @st.cache_resource vs @st.cache_data
#   cache_data     → for DATA. Returns a COPY every call. Safe to edit.
#   cache_resource → for THINGS YOU DO NOT COPY: models, database
#                    connections. Returns the SAME object to everyone.
# A model belongs in cache_resource.
# ---------------------------------------------------------------------
@st.cache_resource(show_spinner="Loading the model…")
def load_model():
    """Load the committed model, and rebuild it if that is not possible.

    A model saved by one version of scikit-learn cannot always be opened by a
    different version. Because the server installs its own copy of the library,
    that can happen months after you deploy. Rather than showing the user a
    stack trace, we fall back to training a fresh model from the CSV.
    """
    try:
        # scikit-learn warns rather than fails when the saved model came from a
        # different version of the library. Those results cannot be trusted, so
        # we treat the warning as seriously as an error and rebuild instead.
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            bundle = joblib.load(MODEL_PATH)
        version_mismatch = any(
            "InconsistentVersionWarning" in type(w.message).__name__
            or "version" in str(w.message).lower()
            for w in caught
        )
        if version_mismatch:
            raise RuntimeError("saved model was built by a different scikit-learn version")
        return bundle["model"], bundle["metrics"], bundle["features"], False
    except Exception:
        model, metrics, features = train_from_csv()
        return model, metrics, features, True


@st.cache_resource(show_spinner="Rebuilding the model…")
def train_from_csv():
    """Reproduce the model from the data, using the server's own library version."""
    from sklearn.ensemble import RandomForestRegressor
    from sklearn.metrics import mean_absolute_error, r2_score
    from sklearn.model_selection import train_test_split

    features = [
        "attendance_pct",
        "study_hours_per_week",
        "previous_gpa_marks",
        "sleep_hours",
        "assignments_submitted",
    ]
    df = pd.read_csv(DATA_PATH)
    X_train, X_test, y_train, y_test = train_test_split(
        df[features], df["final_marks"], test_size=0.2, random_state=42
    )
    model = RandomForestRegressor(
        n_estimators=120, max_depth=8, random_state=42, n_jobs=-1
    ).fit(X_train, y_train)
    preds = model.predict(X_test)
    metrics = {
        "r2": round(float(r2_score(y_test, preds)), 4),
        "mae": round(float(mean_absolute_error(y_test, preds)), 3),
        "n_train": int(len(X_train)),
        "n_test": int(len(X_test)),
    }
    return model, metrics, features


@st.cache_data
def load_training_data() -> pd.DataFrame:
    return pd.read_csv(DATA_PATH)


if not MODEL_PATH.exists():
    st.error(
        "The trained model is missing.\n\n"
        "Run `python train_model.py` from this folder first, then reload the page."
    )
    st.stop()

model, metrics, FEATURES, was_rebuilt = load_model()
train_df = load_training_data()

# Human-friendly labels and sensible slider ranges for each feature.
FIELD_INFO = {
    "attendance_pct": ("Attendance", "%", 35.0, 100.0, 80.0, 0.5),
    "study_hours_per_week": ("Study hours per week", "hrs", 0.0, 30.0, 11.0, 0.5),
    "previous_gpa_marks": ("Previous semester marks", "/100", 25.0, 100.0, 70.0, 0.5),
    "sleep_hours": ("Sleep per night", "hrs", 3.0, 10.0, 7.0, 0.1),
    "assignments_submitted": ("Assignments submitted", "of 10", 0.0, 10.0, 8.0, 1.0),
}

st.title("🎓 Student Performance Predictor")
st.write(
    "This app predicts a student's final marks out of 100 from five study habits. "
    "The model is a Random Forest trained on "
    f"{metrics['n_train']:,} student records and validated on {metrics['n_test']:,} more."
)

# ---------------------------------------------------------------------
# SIDEBAR — model information, always visible
# ---------------------------------------------------------------------
st.sidebar.title("🧠 About the model")
st.sidebar.metric("R² score", f"{metrics['r2']:.3f}", help="1.0 is perfect; 0.0 is no better than the mean")
st.sidebar.metric("Mean absolute error", f"{metrics['mae']:.1f} marks")
if was_rebuilt:
    st.sidebar.info(
        "The saved model could not be opened with this version of scikit-learn, "
        "so it was retrained from the CSV. Re-run `train_model.py` and commit the "
        "new file to remove this message."
    )
else:
    st.sidebar.caption(
        "Loaded from `model/student_model.joblib`, which was produced by "
        "`train_model.py` and committed to the repository."
    )
st.sidebar.divider()
st.sidebar.warning(
    "This is a teaching demo built on synthetic data. "
    "Never use a model like this to make real decisions about a real student."
)

tab_predict, tab_explain, tab_batch, tab_data = st.tabs(
    ["🎯 Predict", "🔬 How it decides", "📦 Batch predict", "📊 Training data"]
)

# ---------------------------------------------------------------------
# TAB 1 — single prediction
# ---------------------------------------------------------------------
with tab_predict:
    col_in, col_out = st.columns([1, 1.2])

    with col_in:
        st.subheader("Enter the student's details")
        # A form means the model only runs when the button is pressed,
        # instead of on every single slider movement.
        with st.form("prediction_form"):
            values = {}
            for feat in FEATURES:
                label, unit, lo, hi, default, step = FIELD_INFO[feat]
                values[feat] = st.slider(
                    f"{label} ({unit})", min_value=lo, max_value=hi, value=default, step=step
                )
            submitted = st.form_submit_button("🎯 Predict final marks", type="primary", width="stretch")

    with col_out:
        st.subheader("Prediction")
        sample = pd.DataFrame([values])[FEATURES]

        # Predict on load as well as on submit, so the tab is never empty.
        predicted = float(model.predict(sample)[0])

        # A Random Forest is many trees. The spread of their individual
        # answers is a reasonable, honest uncertainty estimate.
        tree_preds = np.array([t.predict(sample.values)[0] for t in model.estimators_])
        spread = float(tree_preds.std())

        st.markdown(f"# {predicted:.1f} / 100")
        st.progress(min(predicted / 100, 1.0))

        c1, c2, c3 = st.columns(3)
        c1.metric("Predicted marks", f"{predicted:.1f}")
        c2.metric("Likely range", f"±{spread * 1.96:.1f}")
        grade = ("A" if predicted >= 85 else "B" if predicted >= 75
                 else "C" if predicted >= 65 else "D" if predicted >= 50 else "F")
        c3.metric("Expected grade", grade)

        if predicted >= 50:
            st.success(f"Predicted to **pass**, around a grade {grade}.")
        else:
            st.error("Predicted to **fall below the 50-mark pass line**.")

        st.caption(
            f"The {len(tree_preds)} trees in the forest gave answers between "
            f"{tree_preds.min():.1f} and {tree_preds.max():.1f}. "
            "A wide spread means the model is unsure."
        )

        if submitted:
            st.toast("Prediction updated", icon="✅")

    st.divider()
    st.subheader("What if this student changed one habit?")
    st.caption(
        "The chart re-runs the model while varying a single input and holding the rest fixed. "
        "This is how you turn a prediction into advice."
    )
    what_if = st.selectbox(
        "Vary this input", FEATURES, format_func=lambda f: FIELD_INFO[f][0]
    )
    label, unit, lo, hi, _, _ = FIELD_INFO[what_if]
    sweep = np.linspace(lo, hi, 25)
    rows = []
    for v in sweep:
        trial = sample.copy()
        trial[what_if] = v
        rows.append({label: round(v, 2), "predicted_marks": float(model.predict(trial)[0])})
    st.line_chart(pd.DataFrame(rows).set_index(label))

# ---------------------------------------------------------------------
# TAB 2 — model explanation
# ---------------------------------------------------------------------
with tab_explain:
    st.subheader("Which inputs matter most?")
    st.write(
        "Feature importance tells you how much each input contributed to the model's "
        "decisions overall. It does **not** prove causation — it describes the model, "
        "not the world."
    )

    importance = (
        pd.DataFrame(
            {
                "feature": [FIELD_INFO[f][0] for f in FEATURES],
                "importance": model.feature_importances_,
            }
        )
        .set_index("feature")
        .sort_values("importance", ascending=False)
    )
    st.bar_chart(importance)

    st.divider()
    c1, c2 = st.columns(2)
    with c1:
        st.subheader("Model quality")
        st.metric("R² on held-out data", f"{metrics['r2']:.3f}")
        st.metric("Mean absolute error", f"{metrics['mae']:.2f} marks")
        st.caption(
            "An MAE of about 5 means a typical prediction is roughly five marks "
            "away from the truth in either direction."
        )
    with c2:
        st.subheader("How to read this honestly")
        st.info(
            "A model trained on synthetic data will always look tidier than reality. "
            "Before trusting any model, ask: where did the data come from, who is "
            "missing from it, and what happens to someone if the prediction is wrong?"
        )

# ---------------------------------------------------------------------
# TAB 3 — batch prediction
# ---------------------------------------------------------------------
with tab_batch:
    st.subheader("Score an entire class at once")
    st.write(
        "Upload a CSV containing the five feature columns and the app returns a "
        "prediction for every row. This is the feature that makes non-programmers "
        "actually adopt your model."
    )

    template = train_df[FEATURES].head(5)
    st.download_button(
        "⬇️ Download a CSV template",
        template.to_csv(index=False).encode("utf-8"),
        "prediction_template.csv",
        "text/csv",
    )

    batch_file = st.file_uploader("Upload your CSV", type=["csv"], key="batch")
    if batch_file is not None:
        batch = pd.read_csv(batch_file)
        missing = [c for c in FEATURES if c not in batch.columns]
        if missing:
            st.error(f"Missing required column(s): {', '.join(missing)}")
        else:
            # Anything non-numeric (a stray word, an empty cell) would crash the
            # model, so clean the columns first and report what was dropped.
            clean = batch.copy()
            for col in FEATURES:
                clean[col] = pd.to_numeric(clean[col], errors="coerce")
            bad_rows = int(clean[FEATURES].isna().any(axis=1).sum())
            clean = clean.dropna(subset=FEATURES)

            if clean.empty:
                st.error(
                    "None of the rows contained valid numbers in all five feature columns."
                )
                st.stop()
            if bad_rows:
                st.warning(
                    f"{bad_rows} row(s) had missing or non-numeric values and were skipped."
                )

            with st.spinner("Scoring rows…"):
                out = clean.copy()
                out["predicted_marks"] = model.predict(clean[FEATURES]).round(1)
                out["expected_result"] = np.where(out["predicted_marks"] >= 50, "Pass", "Fail")

            st.success(f"Scored {len(out):,} rows.")
            m1, m2 = st.columns(2)
            m1.metric("Predicted pass rate", f"{(out['expected_result'] == 'Pass').mean():.1%}")
            m2.metric("Average predicted marks", f"{out['predicted_marks'].mean():.1f}")

            st.dataframe(out, width="stretch", hide_index=True)
            st.download_button(
                "⬇️ Download predictions",
                out.to_csv(index=False).encode("utf-8"),
                "predictions.csv",
                "text/csv",
                type="primary",
            )

# ---------------------------------------------------------------------
# TAB 4 — the training data
# ---------------------------------------------------------------------
with tab_data:
    st.subheader("The data the model learned from")
    st.dataframe(train_df, width="stretch", height=360, hide_index=True)

    c1, c2 = st.columns(2)
    with c1:
        st.write("**Distribution of final marks**")
        counts = pd.cut(train_df["final_marks"], bins=20).value_counts().sort_index()
        counts.index = [f"{i.left:.0f}–{i.right:.0f}" for i in counts.index]
        st.bar_chart(counts)
    with c2:
        st.write("**Relationship with the strongest predictor**")
        x_axis = st.selectbox("X axis", FEATURES, index=1, format_func=lambda f: FIELD_INFO[f][0])
        st.scatter_chart(train_df, x=x_axis, y="final_marks", color="result")
