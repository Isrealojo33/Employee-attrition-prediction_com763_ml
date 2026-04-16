import streamlit as st
import pickle
import pandas as pd

# load saved files
model = pickle.load(open("model.pkl", "rb"))
scaler = pickle.load(open("scaler.pkl", "rb"))
feature_names = pickle.load(open("feature_names.pkl", "rb"))
baseline = pickle.load(open("baseline.pkl", "rb"))
risk_thresholds = pickle.load(open("risk_thresholds.pkl", "rb"))
categories = pickle.load(open("categories.pkl", "rb"))

st.set_page_config(page_title="Employee Attrition Prediction")
st.title("Employee Attrition Prediction")
st.write("Enter employee details below.")
st.info("This demo uses selected user inputs and fills the remaining model inputs with a typical employee profile from the training data.")

# numeric inputs
age = st.number_input("Age", min_value=18, max_value=60, value=36)
monthly_income = st.number_input("Monthly Income", min_value=1000, max_value=25000, value=5000, step=100)
job_satisfaction = st.slider("Job Satisfaction", 1, 4, 3)
work_life_balance = st.slider("Work Life Balance", 1, 4, 3)
years_at_company = st.number_input("Years At Company", min_value=0, max_value=40, value=5)
distance_from_home = st.number_input("Distance From Home", min_value=1, max_value=30, value=7)
total_working_years = st.number_input("Total Working Years", min_value=0, max_value=40, value=10)

# categorical inputs
business_travel = st.selectbox("Business Travel", categories["Business Travel"])
department = st.selectbox("Department", categories["Department"])
job_role = st.selectbox("Job Role", categories["Job Role"])
marital_status = st.selectbox("Marital Status", categories["Marital Status"])
over_time = st.selectbox("Over Time", categories["Over Time"])
gender = st.selectbox("Gender", categories["Gender"])

def set_one_hot(row, prefix, selected_value):
    matching_cols = [c for c in row.index if c.startswith(prefix + "_")]
    for col in matching_cols:
        row[col] = 0

    selected_col = f"{prefix}_{selected_value}"
    if selected_col in row.index:
        row[selected_col] = 1

if st.button("Predict", key="predict_btn"):
    # start from a real baseline employee
    row = pd.Series(baseline).reindex(feature_names, fill_value=0).copy()

    # update numeric features
    numeric_updates = {
        "Age": age,
        "Monthly Income": monthly_income,
        "Job Satisfaction": job_satisfaction,
        "Work Life Balance": work_life_balance,
        "Years At Company": years_at_company,
        "Distance From Home": distance_from_home,
        "Total Working Years": total_working_years,
    }

    for col, value in numeric_updates.items():
        if col in row.index:
            row[col] = value

    # update categorical features
    set_one_hot(row, "Business Travel", business_travel)
    set_one_hot(row, "Department", department)
    set_one_hot(row, "Job Role", job_role)
    set_one_hot(row, "Marital Status", marital_status)
    set_one_hot(row, "Over Time", over_time)
    set_one_hot(row, "Gender", gender)

    # keep exact feature order
    input_df = pd.DataFrame([row], columns=feature_names)

    # scale exactly like training
    input_scaled = scaler.transform(input_df)

    # probability of attrition = class 1
    prob_leave = model.predict_proba(input_scaled)[0, 1]

    st.metric("Attrition probability", f"{prob_leave:.1%}")

    low_cut = risk_thresholds["low"]
    high_cut = risk_thresholds["high"]

    if prob_leave >= high_cut:
        st.error("High attrition risk")
    elif prob_leave >= low_cut:
        st.warning("Medium attrition risk")
    else:
        st.success("Low attrition risk")