💼 Customer Churn Prediction App

🧠 Overview
This project predicts whether a customer will churn (leave) using Telco customer data. It combines machine learning with a user-friendly interface to help businesses proactively reduce churn and improve customer retention.

⚡ Problem Statement
Customer churn is costly — losing customers reduces revenue and growth. Most businesses don’t have accurate predictive tools to identify at-risk customers early. This app solves that by predicting churn and providing actionable insights.

🧩 Solution

Churn Prediction Model: Logistic Regression with SMOTE, trained on Telco dataset.

Key Insights from Data:

Longer tenure → lower churn probability

Higher monthly charges → slightly higher churn risk

Engineered features like tenure_monthly_interaction improve prediction

Business Impact:

Enables early retention campaigns

Reduces customer acquisition costs

Improves overall revenue by keeping valuable customers

💻 Tech Stack

Component	Technology
ML Model	Logistic Regression + SMOTE
Backend	Python, scikit-learn, pandas, numpy
Frontend	Streamlit
Data Preprocessing	LabelEncoder, StandardScaler

🧱 Architecture Flow
1️⃣ User enters customer data via Streamlit UI
2️⃣ Data is preprocessed (scaled & encoded)
3️⃣ Logistic Regression model predicts churn probability
4️⃣ Result is displayed as Churn / No Churn with probability
5️⃣ Insights can be used for retention strategies

💎 Unique Features
✅ Handles imbalanced data with SMOTE
✅ Easy-to-deploy Streamlit app
✅ Actionable business insights from model predictions
✅ Interpretable model for understanding drivers of churn

🌐 Live Demo
Check out the live app here: Customer Churn Prediction App

https://customer-churn-app-by-varun.streamlit.app/

🧠 How to Run Locally
1️⃣ Install dependencies:

pip install streamlit pandas scikit-learn imbalanced-learn joblib


2️⃣ Run the app:

streamlit run app.py


3️⃣ Input customer details and get churn prediction

👨‍💻 Author
Varun B | B.Tech Data Science |
Aspiring Data Scientist & AI Enthusiast