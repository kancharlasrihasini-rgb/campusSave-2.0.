import streamlit as st
import pandas as pd
import numpy as np
from datetime import date
from pathlib import Path
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error
from sklearn.model_selection import train_test_split

st.set_page_config(page_title="CampusSave 2.0", page_icon="🥗", layout="wide")

APP_DIR = Path(__file__).parent
SAMPLE_PATH = APP_DIR / "sample_data.csv"

st.title("🥗 CampusSave 2.0")
st.caption("Campus meal-demand planning and safe-surplus workflow | Prototype, not a production food-safety system")

with st.expander("What this prototype does / limitations", expanded=False):
    st.markdown("""
    - Forecasts observed meal sales using historical records, pre-orders, weekday, meal period, campus events and exam-day signals.
    - Recommends a preparation quantity using a user-selected safety buffer.
    - Provides a checklist for deciding whether surplus may be considered for an approved sale/donation workflow.
    - The bundled data is **synthetic demonstration data**, not real campus evidence.
    - Sales can underestimate true demand when a dish stocks out. The model excludes stockout rows from training where possible, but this does not remove all bias.
    - This prototype does not certify food as safe. Follow current FSSAI requirements and your institution/vendor's approved food-safety SOP.
    """)

@st.cache_data
def load_sample():
    return pd.read_csv(SAMPLE_PATH, parse_dates=["date"])

def clean_data(df):
    required = {
        "date", "dish", "meal_period", "preorders", "campus_event", "exam_day",
        "prepared", "sold", "leftover", "stockout"
    }
    missing = required - set(df.columns)
    if missing:
        raise ValueError("Missing required columns: " + ", ".join(sorted(missing)))
    out = df.copy()
    out["date"] = pd.to_datetime(out["date"], errors="coerce")
    out = out.dropna(subset=["date", "dish", "meal_period"])
    for c in ["preorders", "campus_event", "exam_day", "prepared", "sold", "leftover", "stockout"]:
        out[c] = pd.to_numeric(out[c], errors="coerce")
    out = out.dropna(subset=["preorders", "campus_event", "exam_day", "prepared", "sold", "leftover", "stockout"])
    out["dish"] = out["dish"].astype(str)
    out["meal_period"] = out["meal_period"].astype(str)
    for c in ["preorders", "campus_event", "exam_day", "prepared", "sold", "leftover", "stockout"]:
        out[c] = out[c].clip(lower=0)
    out["campus_event"] = out["campus_event"].astype(int).clip(0, 1)
    out["exam_day"] = out["exam_day"].astype(int).clip(0, 1)
    out["stockout"] = out["stockout"].astype(int).clip(0, 1)
    out["weekday"] = out["date"].dt.dayofweek
    return out

FEATURES = ["dish", "meal_period", "weekday", "preorders", "campus_event", "exam_day", "month"]

def make_features(df):
    x = df[["dish", "meal_period", "weekday", "preorders", "campus_event", "exam_day"]].copy()
    x["month"] = df["date"].dt.month.values
    return pd.get_dummies(x, columns=["dish", "meal_period"], dtype=int)

def align_features(x, columns):
    return x.reindex(columns=columns, fill_value=0)

uploaded = st.sidebar.file_uploader("Optional: upload your campus CSV", type=["csv"])
if uploaded is not None:
    try:
        raw = pd.read_csv(uploaded)
        source_label = "Uploaded dataset"
    except Exception as exc:
        st.error(f"Could not read uploaded CSV: {exc}")
        st.stop()
else:
    raw = load_sample()
    source_label = "Bundled synthetic sample data"

try:
    data = clean_data(raw)
except Exception as exc:
    st.error(f"Dataset problem: {exc}")
    st.info("Use the column format described in README.md or download the sample CSV from the project folder.")
    st.stop()

if len(data) < 12:
    st.warning("The dataset has fewer than 12 usable rows. Forecasts may be unreliable; add more historical records.")
if data["dish"].nunique() < 2:
    st.warning("Only one dish is present. The prototype works best with several dishes and enough history.")

st.sidebar.caption(f"Data source: {source_label}")
st.sidebar.caption(f"Usable rows: {len(data)}")

# Prepare model data. Stockout records are excluded because observed sales may understate demand.
train_data = data[data["stockout"] == 0].copy()
if len(train_data) < 8:
    train_data = data.copy()
    training_note = "Too few non-stockout rows; trained on all rows, including possible censored sales."
else:
    training_note = f"Excluded {len(data) - len(train_data)} stockout row(s) from model training."

X = make_features(train_data)
y = train_data["sold"].astype(float)
model = RandomForestRegressor(n_estimators=180, min_samples_leaf=2, random_state=42)
model.fit(X, y)
feature_columns = list(X.columns)

# Basic time-aware holdout metric where feasible
mae = None
if len(train_data) >= 20:
    ordered = train_data.sort_values("date")
    cut = max(1, int(len(ordered) * 0.8))
    tr, te = ordered.iloc[:cut], ordered.iloc[cut:]
    if len(tr) >= 8 and len(te) >= 2:
        xtr = align_features(make_features(tr), feature_columns)
        xte = align_features(make_features(te), feature_columns)
        eval_model = RandomForestRegressor(n_estimators=180, min_samples_leaf=2, random_state=42)
        eval_model.fit(xtr, tr["sold"].astype(float))
        mae = mean_absolute_error(te["sold"].astype(float), eval_model.predict(xte))

tab1, tab2, tab3, tab4 = st.tabs(["Overview", "Demand forecast", "Surplus workflow", "Data & model"])

with tab1:
    st.subheader("Campus food operations snapshot")
    total_prepared = int(data["prepared"].sum())
    total_sold = int(data["sold"].sum())
    total_leftover = int(data["leftover"].sum())
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Records", f"{len(data):,}")
    c2.metric("Prepared portions", f"{total_prepared:,}")
    c3.metric("Sold portions", f"{total_sold:,}")
    c4.metric("Recorded leftovers", f"{total_leftover:,}")
    st.caption("These totals describe the selected dataset only. With the bundled data, all numbers are synthetic.")
    by_dish = data.groupby("dish", as_index=False)[["prepared", "sold", "leftover"]].sum()
    st.bar_chart(by_dish.set_index("dish")[["prepared", "sold", "leftover"]])
    day_summary = data.groupby(data["date"].dt.date, as_index=False)[["prepared", "sold", "leftover"]].sum()
    day_summary = day_summary.rename(columns={"date": "Date"})
    st.line_chart(day_summary.set_index("Date")[["prepared", "sold", "leftover"]])
    st.markdown("**Interpretation tip:** High leftovers may indicate over-preparation, but low leftovers do not always mean good planning—stockouts can hide unmet demand.")

with tab2:
    st.subheader("Forecast demand for a dish and meal period")
    c1, c2, c3 = st.columns(3)
    dish_options = sorted(data["dish"].unique().tolist())
    meal_options = sorted(data["meal_period"].unique().tolist())
    with c1:
        selected_dish = st.selectbox("Dish", dish_options)
        target_date = st.date_input("Forecast date", value=date.today())
    with c2:
        selected_meal = st.selectbox("Meal period", meal_options)
        preorders = st.number_input("Confirmed pre-orders", min_value=0, max_value=5000, value=20, step=5)
    with c3:
        campus_event = st.selectbox("Major campus event?", [("No", 0), ("Yes", 1)], format_func=lambda x: x[0])[1]
        exam_day = st.selectbox("Exam day?", [("No", 0), ("Yes", 1)], format_func=lambda x: x[0])[1]
        current_plan = st.number_input("Current planned portions", min_value=0, max_value=5000, value=100, step=5)

    safety_buffer = st.slider("Preparation buffer (%)", min_value=0, max_value=30, value=8, step=1,
                              help="A planning buffer chosen by the operator, not a food-safety setting.")
    future = pd.DataFrame([{
        "date": pd.Timestamp(target_date),
        "dish": selected_dish,
        "meal_period": selected_meal,
        "weekday": pd.Timestamp(target_date).dayofweek,
        "preorders": preorders,
        "campus_event": campus_event,
        "exam_day": exam_day,
    }])
    xf = align_features(make_features(future), feature_columns)
    forecast = max(0, float(model.predict(xf)[0]))
    forecast_round = int(round(forecast))
    recommended = int(np.ceil(forecast * (1 + safety_buffer / 100)))
    delta = current_plan - recommended

    a, b, c = st.columns(3)
    a.metric("Predicted demand", f"{forecast_round} portions")
    b.metric("Suggested preparation", f"{recommended} portions")
    c.metric("Current plan vs suggestion", f"{delta:+d}", help="Positive means the current plan is above the suggestion; negative means below.")
    if current_plan > recommended:
        st.warning(f"The current plan is {current_plan - recommended} portions above the model suggestion. Review batch size and expected walk-in demand.")
    elif current_plan < forecast_round:
        st.warning("The current plan is below predicted demand. Review stockout risk before reducing preparation.")
    else:
        st.success("The current plan is near or above the model suggestion. A human operator should make the final decision.")

    st.caption(training_note)
    if mae is not None:
        st.info(f"Time-ordered holdout MAE: {mae:.1f} portions. This is a retrospective estimate on this dataset, not a guarantee of future accuracy.")
    else:
        st.info("A holdout MAE is not shown because there are too few suitable records. Collect more historical data before judging model accuracy.")
    st.markdown("**Model note:** This is a small Random Forest regression demo. For a real pilot, compare it with simple baselines, validate by time period, and account for stockouts, menu changes, weather and data quality.")

with tab3:
    st.subheader("Surplus review checklist")
    st.write("Use this only to demonstrate a human-reviewed workflow. The app does not decide whether food is safe.")
    left, right = st.columns(2)
    with left:
        surplus_dish = st.text_input("Surplus dish / batch label", value="")
        surplus_qty = st.number_input("Surplus portions", min_value=0, max_value=5000, value=0, step=1)
        prepared_time = st.text_input("Preparation time (record local date/time)", placeholder="e.g., 2026-12-19 11:30")
        storage_recorded = st.checkbox("Storage / temperature record reviewed")
    with right:
        vendor_sop = st.checkbox("Responsible vendor confirms applicable SOP was followed")
        within_safe_window = st.checkbox("Authorized person confirms food is within applicable safe time window")
        traceable = st.checkbox("Batch is identifiable and handoff can be recorded")
        approved_partner = st.checkbox("Approved sale / donation recipient or workflow is available")
    st.warning("Do not use appearance or smell alone to judge safety. If safety, time/temperature history, traceability, or applicable rules are uncertain, do not distribute the food.")
    all_checks = storage_recorded and vendor_sop and within_safe_window and traceable and approved_partner and surplus_qty > 0 and bool(surplus_dish.strip()) and bool(prepared_time.strip())
    if all_checks:
        st.success("Checklist complete: eligible for human review under the vendor's approved process. This is not a safety certification or automatic approval.")
        st.code(f"Review record\nDish/batch: {surplus_dish}\nQuantity: {surplus_qty}\nPreparation time: {prepared_time}\nStatus: Pending authorized human approval")
    else:
        st.error("Not ready for review: complete the required records/checks. Any failed or uncertain safety condition means exclude from distribution.")
    st.caption("For deployment, replace this demo checklist with your institution's current approved food-safety SOP, authorization and auditable records.")

with tab4:
    st.subheader("Dataset and model details")
    st.markdown("**Expected CSV columns**")
    st.code("date,dish,meal_period,preorders,campus_event,exam_day,prepared,sold,leftover,stockout", language="text")
    st.markdown("""
    - `date`: date in YYYY-MM-DD format
    - `dish`: menu item name
    - `meal_period`: e.g., breakfast, lunch, dinner
    - `preorders`: confirmed pre-orders for the dish / period
    - `campus_event`, `exam_day`: 0 or 1
    - `prepared`, `sold`, `leftover`: observed portion counts
    - `stockout`: 1 if the dish sold out during the period, otherwise 0
    """)
    st.dataframe(data.sort_values("date", ascending=False), use_container_width=True, hide_index=True)
    st.download_button("Download currently loaded dataset", data=raw.to_csv(index=False).encode("utf-8"),
                       file_name="campussave_data.csv", mime="text/csv")
    st.markdown("**Data quality checks**")
    st.write(f"Date range: {data['date'].min().date()} to {data['date'].max().date()}")
    st.write(f"Dishes: {data['dish'].nunique()} | Meal periods: {data['meal_period'].nunique()} | Stockout records: {int(data['stockout'].sum())}")
    if (data["sold"] > data["prepared"]).any():
        st.warning("Some rows have sold > prepared. Check whether portions or records are inconsistent.")
    if (data["leftover"] > data["prepared"]).any():
        st.warning("Some rows have leftover > prepared. Check data quality.")
    st.caption("For a fair evaluation, use data collected from your own campus and report sample size, dates, missing values and limitations.")