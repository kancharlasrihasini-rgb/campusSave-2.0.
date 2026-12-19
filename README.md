# CampusSave 2.0 — Prototype

A Streamlit demonstration of a campus food-demand planning and human-reviewed surplus workflow.

## 1. Requirements
- Python 3.10 or newer (Python 3.11 recommended)
- Internet connection for the initial package installation
- Terminal / Command Prompt

## 2. Run locally

Extract the ZIP, open a terminal in this folder, then run:

### Windows
```bash
py -m venv .venv
.venv\Scripts\activate
python -m pip install -r requirements.txt
streamlit run app.py
```

### macOS / Linux
```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
streamlit run app.py
```

Streamlit will print a local URL, usually http://localhost:8501. Open it in your browser.

## 3. What is included
- `app.py`: full application source
- `sample_data.csv`: synthetic demonstration records (not real campus data)
- `requirements.txt`: Python dependencies

## 4. CSV format for your own data
Required headers:
`date,dish,meal_period,preorders,campus_event,exam_day,prepared,sold,leftover,stockout`

Example:
```csv
date,dish,meal_period,preorders,campus_event,exam_day,prepared,sold,leftover,stockout
2026-12-01,Idli,breakfast,24,0,0,60,55,5,0
```

Use one row per dish per meal period per date. Counts should use the same unit (portions). `campus_event`, `exam_day`, and `stockout` should be 0 or 1.

## 5. Model behavior and limitations
- A Random Forest regression model predicts observed sold portions from dish, meal period, weekday, month, pre-orders, event and exam-day indicators.
- Stockout rows are excluded from training when enough non-stockout rows exist, because sold portions can understate demand after a stockout.
- A time-ordered holdout MAE is displayed when the dataset is large enough.
- The suggested preparation quantity applies an operator-selected buffer to the prediction. This is a demo decision aid, not an automatic kitchen instruction.
- The sample CSV is generated synthetic data. Do not describe its metrics as real-world validation.
- This app does not certify food safety. The surplus tab is only a human-review checklist. Follow current FSSAI requirements and your institution/vendor's approved SOP. Do not distribute food when safety or traceability is uncertain.

## 6. Competition demonstration
Suggested walkthrough:
1. Open Overview and explain that the sample data is synthetic.
2. Choose a dish/date and enter pre-orders and campus signals in Demand forecast.
3. Show how the predicted demand and suggested preparation quantity change.
4. Open Surplus workflow and demonstrate that incomplete checks block review.
5. Explain the pilot plan: collect real baseline data from a willing canteen, compare model predictions with actual results, and report limitations honestly.

## 7. Suggested pilot data
Ask a participating vendor to record, for each dish and meal period:
- date, pre-orders, prepared portions, sold portions, leftovers
- whether the dish sold out
- campus event / exam-day indicator
- optionally: weather, price changes, menu changes, and time of last stockout

Obtain permission and avoid collecting personal student information. Use aggregated counts where possible.
