import streamlit as st
import pandas as pd
import joblib
import pickle

# Load model, scaler, and label encoders
model = joblib.load("logreg_churn_model_improved_with_interaction.pkl")
scaler = joblib.load("scaler.pkl")
with open("label_encoders.pkl", "rb") as f:
    le_dict = pickle.load(f)

# Title and description
st.title("Telco Customer Churn Predictor")
st.write("Enter customer details below to predict whether they will churn.")

# Input fields based on dataset columns
gender = st.selectbox("Gender", ["Male", "Female"])
senior_citizen = st.selectbox("Senior Citizen", [0, 1])
partner = st.selectbox("Partner", ["Yes", "No"])
dependents = st.selectbox("Dependents", ["Yes", "No"])
tenure = st.number_input("Tenure (months)", min_value=0, max_value=72, step=1)
phone_service = st.selectbox("Phone Service", ["Yes", "No"])
multiple_lines = st.selectbox("Multiple Lines", ["No", "Yes", "No phone service"])
internet_service = st.selectbox("Internet Service", ["DSL", "Fiber optic", "No"])
online_security = st.selectbox("Online Security", ["No", "Yes", "No internet service"])
online_backup = st.selectbox("Online Backup", ["No", "Yes", "No internet service"])
device_protection = st.selectbox("Device Protection", ["No", "Yes", "No internet service"])
tech_support = st.selectbox("Tech Support", ["No", "Yes", "No internet service"])
streaming_tv = st.selectbox("Streaming TV", ["No", "Yes", "No internet service"])
streaming_movies = st.selectbox("Streaming Movies", ["No", "Yes", "No internet service"])
contract = st.selectbox("Contract", ["Month-to-month", "One year", "Two year"])
paperless_billing = st.selectbox("Paperless Billing", ["Yes", "No"])
payment_method = st.selectbox("Payment Method", ["Electronic check", "Mailed check", "Bank transfer (automatic)", "Credit card (automatic)"])
monthly_charges = st.number_input("Monthly Charges ($)", min_value=18.0, max_value=120.0, step=0.1)
total_charges = st.number_input("Total Charges ($)", min_value=0.0, max_value=8000.0, step=0.1)

# Initialize prediction result
prediction_result = None
probability_result = None

# Predict button
if st.button("Predict"):
    # Prepare input data
    input_data = pd.DataFrame({
        "gender": [gender],
        "SeniorCitizen": [senior_citizen],
        "Partner": [partner],
        "Dependents": [dependents],
        "tenure": [tenure],
        "PhoneService": [phone_service],
        "MultipleLines": [multiple_lines],
        "InternetService": [internet_service],
        "OnlineSecurity": [online_security],
        "OnlineBackup": [online_backup],
        "DeviceProtection": [device_protection],
        "TechSupport": [tech_support],
        "StreamingTV": [streaming_tv],
        "StreamingMovies": [streaming_movies],
        "Contract": [contract],
        "PaperlessBilling": [paperless_billing],
        "PaymentMethod": [payment_method],
        "MonthlyCharges": [monthly_charges],
        "TotalCharges": [total_charges]
    })

    # Encode categorical variables using saved label encoders
    for col in input_data.select_dtypes(include=['object']).columns:
        input_data[col] = le_dict[col].transform(input_data[col])

    # Add feature engineering (tenure * MonthlyCharges) before scaling
    input_data["tenure_monthly_interaction"] = input_data["tenure"] * input_data["MonthlyCharges"]

    # Scale numeric features (including the new interaction term)
    numeric_cols = ["SeniorCitizen", "tenure", "MonthlyCharges", "TotalCharges", "tenure_monthly_interaction"]
    input_data[numeric_cols] = scaler.transform(input_data[numeric_cols])

    # Predict
    prediction = model.predict(input_data)
    probability = model.predict_proba(input_data)[:, 1]

    # Store results
    prediction_result = "Yes" if prediction[0] == 1 else "No"
    probability_result = probability[0] * 100

# Display result only if prediction is made
if prediction_result is not None:
    st.write("### Prediction Result")
    st.write(f"**Churn: {prediction_result}** (Probability: {probability_result:.2f}%)")

# Add a note about the model
st.write("---")
st.write("**Model Info**: This prediction uses a Logistic Regression model with an ROC-AUC of 0.84+, optimized with SMOTE and a tenure-monthly charges interaction term.")