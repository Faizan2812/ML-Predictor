# 🎓 Project 4 — Student Performance Predictor

**Put a machine-learning model behind a UI a non-programmer can use**

| | |
|---|---|
| **Level** | Intermediate → Advanced |
| **Time needed** | 35 minutes |
| **Run with** | `streamlit run app.py` |
| **Concepts** | Train/serve split · cache_resource · model artifacts in Git · explainability |

---

## Why this project exists

This is the number-one reason data scientists reach for Streamlit. It also teaches
the most important **engineering** lesson of the workshop: train your model in a separate
script, commit the artifact, and let the app only *load* it. Training inside the app makes
every deployment slow and every result irreproducible.

---

## What you will learn

| Concept | What it does and why it matters |
|---|---|
| The train / serve split | `train_model.py` runs once and writes `model/student_model.joblib`. The app never trains. |
| `@st.cache_resource` | For models and database connections. Returns the **same** object to every user. Contrast with `@st.cache_data`, which returns a copy. |
| Committing artifacts | The `.joblib` file is committed to Git (698 KB, compressed). GitHub rejects files over 100 MB — keep models small or fetch them at runtime. |
| `st.form()` | So the model runs on Submit rather than on every slider nudge. |
| Honest uncertainty | The spread across the forest's individual trees becomes a confidence range. |
| Feature importance | Show *why* the model decided, not just what it decided. |
| What-if analysis | Sweep one input while holding the rest fixed — this turns a prediction into advice. |
| Batch scoring | Upload a CSV, score every row, download the result. This is the feature that gets your model adopted. |

---

## Files in this project

```
project-4-ml-predictor/
├── app.py                       ← the web app (loads the model only)
├── train_model.py               ← run once; writes the .joblib artifact
├── requirements.txt             ← includes scikit-learn and joblib
├── .gitignore
├── data/
│   └── student_performance.csv  ← 900 records
└── model/
    └── student_model.joblib     ← the committed trained model
```

---

## ▶️ Run it locally

```bash
cd project-4-ml-predictor
python -m venv .venv

# Windows PowerShell
.venv\Scripts\activate
# macOS / Linux
source .venv/bin/activate

pip install -r requirements.txt
streamlit run app.py
```

Your browser opens at **http://localhost:8501**. Stop the server with <kbd>Ctrl</kbd>+<kbd>C</kbd>.

---

## 🧭 Guided walkthrough

Work through these in order. Each step is designed to make one idea concrete.

1. Run `python train_model.py` and read the printed R² and MAE. This is the step that must happen **before** deployment.
2. Run the app. Move the sliders and press Predict. Note the ± range next to the prediction — that comes from the disagreement between the forest's trees.
3. Open the **How it decides** tab. Study hours and assignments dominate. Feature importance describes the *model*, not the world — say that out loud.
4. Use the **What if** chart at the bottom of the Predict tab. Vary sleep hours and watch the curve. This is what makes a model useful to a human.
5. Download the CSV template in the Batch tab, then upload it straight back. Every row gets scored.
6. Change `n_estimators` in `train_model.py`, re-run it, and reload the app. The new model is picked up because `@st.cache_resource` keys on the file it loaded.

---

## 🔨 Extend it yourself

- [ ] Swap `RandomForestRegressor` for `GradientBoostingRegressor` and compare the MAE.
- [ ] Add a classification target (`result`) and show pass/fail probability with `predict_proba`.
- [ ] Display the training R² and test R² side by side to make over-fitting visible.
- [ ] Add input validation that warns when the entered values fall outside the training range.
- [ ] Log every prediction to `st.session_state` and let the user download their prediction history.

---

## 🚀 Deploy this project from GitHub

Streamlit Community Cloud does not accept uploads — it **clones your GitHub repository**,
installs `requirements.txt`, and runs your script. The repository *is* the deployment.

```bash
cd project-4-ml-predictor
git init
git add .
git commit -m "ML predictor app"
git branch -M main
git remote add origin https://github.com/<your-username>/student-performance-predictor.git
git push -u origin main
```

Then:

1. Open **[share.streamlit.io](https://share.streamlit.io)** and sign in with GitHub
2. **Create app → Deploy a public app from GitHub**
3. Repository `<your-username>/student-performance-predictor` · Branch `main` · Main file path **`app.py`**
4. Click **Deploy**

Two to three minutes later you have a public HTTPS URL. Every future `git push` redeploys
the app automatically.

> **Golden rule:** whatever you `import`, list in `requirements.txt`. Never list standard
> library modules (`os`, `pathlib`, `datetime`, `io`, `json`) — they ship with Python and
> listing them breaks the build.

---

## 🧰 Troubleshooting

| Symptom | Fix |
|---|---|
| `streamlit: command not found` | Activate the virtual environment, or run `python -m streamlit run app.py` |
| `ModuleNotFoundError` | `pip install -r requirements.txt` |
| `FileNotFoundError` for a data file | Run the command from **this project's folder**, not from the parent directory |
| `Port 8501 is already in use` | `streamlit run app.py --server.port 8502` |
| `set_page_config() can only be called once` | It must be the **first** Streamlit command in the file |
| Deployed app: `ModuleNotFoundError` | A package is missing from `requirements.txt`. Add it, commit, push |
| Deployed app shows an old version | **Manage app → Reboot** in the Streamlit Cloud dashboard |
