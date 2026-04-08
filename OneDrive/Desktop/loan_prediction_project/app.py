import streamlit as st
import numpy as np
import pickle
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

with open('model.pkl', 'rb') as f:
    model, scaler = pickle.load(f)


df = pd.read_csv('data/loan_data.csv')
st.title("🏦 AI Loan Approval System")
st.write("This system predicts loan approval using Machine Learning")
df = pd.read_csv('data/loan_data.csv')

st.subheader("📊 Dataset Preview")
st.write(df.head())

st.subheader("Loan Status Distribution")
fig, ax = plt.subplots()
sns.countplot(x='Loan_Status', data=df, ax=ax)
st.pyplot(fig)

income = st.number_input("Applicant Income")
loan_amount = st.number_input("Loan Amount")
credit_history = st.selectbox("Credit History", [0, 1])

if st.button("Predict"):
    features = np.array([[income, loan_amount, credit_history]])
    features = scaler.transform(features)

    prediction = model.predict(features)
    prob = model.predict_proba(features)[0][1]

    if prediction[0] == 1:
        st.success(f"Loan Approved ✅ (Probability: {prob:.2f})")
    else:
        st.error(f"Loan Rejected ❌ (Probability: {prob:.2f})")