
import streamlit as st
import pandas as pd
import plotly.express as px
import joblib

st.set_page_config(
    page_title="Customer Churn Dashboard",
    page_icon="📊",
    layout="wide"
)

st.title("Customer Churn Prediction & Analysis")
st.write("Customer behavior and churn analysis dashboard")

# Load data and model
df = pd.read_csv("cleaned_data.csv")
model = joblib.load("churn_model.joblib")

# KPI calculations
total = len(df)
churned = (df["Churn"] == "Yes").sum()
retained = (df["Churn"] == "No").sum()
rate = churned / total * 100

# KPI cards
c1, c2, c3, c4 = st.columns(4)

c1.metric("Total Customers", total)
c2.metric("Churned Customers", churned)
c3.metric("Retained Customers", retained)
c4.metric("Churn Rate", f"{rate:.2f}%")

st.divider()

# Churn distribution
col1, col2 = st.columns(2)

with col1:
    fig = px.pie(
        df,
        names="Churn",
        title="Customer Churn Distribution",
        hole=0.4
    )
    st.plotly_chart(fig, use_container_width=True)

with col2:
    fig = px.histogram(
        df,
        x="Contract",
        color="Churn",
        barmode="group",
        title="Churn by Contract Type"
    )
    st.plotly_chart(fig, use_container_width=True)

# Monthly charges analysis
fig = px.histogram(
    df,
    x="MonthlyCharges",
    color="Churn",
    title="Monthly Charges Analysis"
)
st.plotly_chart(fig, use_container_width=True)

st.divider()

# Prediction section
st.subheader("Customer Churn Prediction")

customer_id = st.selectbox(
    "Select Customer ID",
    df["customerID"].tolist()
)

if st.button("Predict Churn"):
    customer = df[df["customerID"] == customer_id]

    features = customer.drop(
        columns=["customerID", "Churn"]
    )

    prediction = model.predict(features)[0]
    probability = model.predict_proba(features)[0][1]

    if prediction == 1:
        st.warning("Customer is likely to Churn")
    else:
        st.success("Customer is likely to Stay")

    st.write(
        "Churn Probability:",
        f"{probability * 100:.2f}%"
    )

st.caption("Developed using Python, Machine Learning and Streamlit")
