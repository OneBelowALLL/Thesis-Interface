# SleepLens — Explainable AI Research Lab

A standalone, Vercel-deployable research demonstration for the student sleep and study-related exhaustion project.

## What's included

- Existing portfolio-inspired palette: warm cream, blush pink, sage green, and forest-green text.
- HTML, CSS and vanilla JavaScript frontend.
- Python serverless inference endpoint at `/api/predict`.
- Four saved model pipelines from the supplied training-results archive:
  - E1 Phone Only — fixed CatBoost pipeline
  - E1 Combined — saved CV-selected CatBoost pipeline
  - E2 Combined — Random Forest classifier
  - E3 Combined + C2 — CatBoost regression pipeline
- Four original global SHAP beeswarm plots.
- Original evaluation plots for E1, E2 and E3.
- Responsive layout and light/dark theme.

## Deploy to Vercel through GitHub

1. Download and extract this ZIP.
2. Create a **new GitHub repository** for this research app.
3. Upload the **contents** of the extracted `SleepLens-Research-App` folder to the repository root. Do not upload the ZIP as a single file.
4. In Vercel, choose **Add New → Project**, import that GitHub repository, and deploy.
5. Keep the Framework Preset as **Other** if Vercel asks. Do not set a custom build command or output directory.
6. Vercel detects the Python function in `api/predict.py`; the static `index.html` is served as the frontend.
7. After deployment, open the site and check that the header status changes to **Model API ready**. Then open **Prediction studio** and run the sample profile.

The Python runtime is pinned to 3.13 and the scikit-learn version is pinned to 1.6.1 to match the saved `ColumnTransformer` model artifacts. Do not casually upgrade scikit-learn: the saved models were serialized with version 1.6.1.

Vercel's current Python runtime documentation: https://vercel.com/docs/functions/runtimes/python

## Local development

Use Vercel's local development server so the `/api/predict` Python function works:

```bash
python -m venv .venv
# Windows:
.venv\Scripts\activate
# macOS/Linux:
source .venv/bin/activate

pip install -r requirements.txt
npm install -g vercel
vercel dev
```

Then open the local URL printed by Vercel.

Do not open `index.html` directly with `file://`; the prediction API needs a server.

## Feature handling and experiment integrity

The interface follows the feature roles in the supplied model artifacts and feature dictionary:

- E1 Phone Only uses B1–B9.
- E1 Combined uses the smartphone-use and academic-context predictors.
- E2 uses Combined predictors. C2 defines the short-sleep label in training and is **not** included as an E2 input.
- E3 uses Combined predictors plus C2.
- A3 (university name) is not requested or used as a predictor.
- D1, D2, D3, D5, D6 and D7 are the E3 target items, so the interface does not ask the user to enter them.

B2 and B8 use the questionnaire response-band midpoint encodings documented in the research run. B9 uses the midpoint clock times for cyclic sine/cosine encoding; "No consistent time" is represented by missing sine/cosine values plus its indicator. "None" workload pressure and "Not sure" screen time are passed as missing values for the fitted imputers to handle.

## Important research notes

- E1 and E3 are regression estimates with modest reported predictive performance.
- E2 short sleep is the project's operational definition: C2 < 7 hours. It is not a clinical diagnosis.
- E3 is an exploratory six-item study-related exhaustion composite, not a clinically validated burnout scale.
- SHAP images in the interface are **global research-run explanations**. They are not personalised explanations for a new user prediction and do not show causal effects.
- Evaluation metrics shown on the overview page are cross-validation results, not individual prediction confidence.
- Questionnaire values are processed for inference and are not saved by this app. Hosting-provider infrastructure may still produce operational logs.

## Project structure

```text
SleepLens-Research-App/
├── api/
│   └── predict.py
├── assets/
│   ├── shap-e1-phone.png
│   ├── shap-e1-combined.png
│   ├── shap-e2.png
│   ├── shap-e3.png
│   ├── e1-actual-vs-predicted.png
│   ├── e2-confusion-matrix.png
│   ├── e2-roc-curve.png
│   └── e3-actual-vs-predicted.png
├── models/
│   ├── e1_phone_only.joblib
│   ├── e1_combined.joblib
│   ├── e2_random_forest.joblib
│   └── e3_exhaustion.joblib
├── app.js
├── index.html
├── styles.css
├── requirements.txt
├── .python-version
└── vercel.json
```

## Limitations

This is an academic demonstration, not a clinical product. It does not retrain models, reproduce nested cross-validation, perform external validation, or provide causal recommendations. The models are loaded from the supplied run archive; the raw student-level dataset is not included.
