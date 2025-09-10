import streamlit as st
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report
import joblib
import os

# Page configuration
st.set_page_config(
    page_title="Credit Scoring System",
    page_icon="💳",
    layout="wide"
)

# Title
st.title("💳 Credit Scoring System")
st.markdown("---")

# Sidebar for navigation
st.sidebar.title("Navigation")
page = st.sidebar.radio("Go to", ["Home", "Data Upload", "Model Training", "Prediction", "Analytics"])

# Initialize session state
if 'model' not in st.session_state:
    st.session_state.model = None
if 'data' not in st.session_state:
    st.session_state.data = None

def main():
    if page == "Home":
        show_home()
    elif page == "Data Upload":
        show_data_upload()
    elif page == "Model Training":
        show_model_training()
    elif page == "Prediction":
        show_prediction()
    elif page == "Analytics":
        show_analytics()

def show_home():
    st.header("Welcome to Credit Scoring System")
    st.write("""
    This application helps you:
    - Upload and analyze credit data
    - Train machine learning models for credit scoring
    - Make predictions on new applicants
    - Visualize analytics and insights
    """)

    col1, col2, col3 = st.columns(3)
    with col1:
        st.metric("Total Records", "0")
    with col2:
        st.metric("Model Accuracy", "0%")
    with col3:
        st.metric("Predictions Made", "0")

def show_data_upload():
    st.header("📊 Data Upload & Preprocessing")

    uploaded_file = st.file_uploader("Choose a CSV file", type="csv")

    if uploaded_file is not None:
        df = pd.read_csv(uploaded_file)
        st.session_state.data = df

        st.subheader("Data Preview")
        st.dataframe(df.head())

        st.subheader("Data Summary")
        col1, col2 = st.columns(2)
        with col1:
            st.write("Shape:", df.shape)
            st.write("Columns:", list(df.columns))
        with col2:
            st.write("Data Types:")
            st.write(df.dtypes)

        # Basic statistics
        st.subheader("Basic Statistics")
        st.write(df.describe())

def show_model_training():
    st.header("🤖 Model Training")

    if st.session_state.data is None:
        st.warning("Please upload data first in the Data Upload section.")
        return

    df = st.session_state.data

    st.subheader("Feature Selection")
    target_col = st.selectbox("Select target column", df.columns)

    if target_col:
        features = [col for col in df.columns if col != target_col]
        X = df[features]
        y = df[target_col]

        # Handle missing values
        X = X.fillna(X.mean())

        st.subheader("Train-Test Split")
        test_size = st.slider("Test size", 0.1, 0.5, 0.2)
        X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=test_size, random_state=42)

        if st.button("Train Model"):
            with st.spinner("Training model..."):
                model = RandomForestClassifier(n_estimators=100, random_state=42)
                model.fit(X_train, y_train)

                # Predictions
                y_pred = model.predict(X_test)

                # Metrics
                accuracy = accuracy_score(y_test, y_pred)
                report = classification_report(y_test, y_pred)

                st.session_state.model = model

                st.success(f"Model trained successfully! Accuracy: {accuracy:.2%}")

                st.subheader("Model Performance")
                st.text(report)

                # Save model
                if st.button("Save Model"):
                    joblib.dump(model, 'credit_model.pkl')
                    st.success("Model saved as credit_model.pkl")

def show_prediction():
    st.header("🔮 Make Predictions")

    if st.session_state.model is None:
        st.warning("Please train a model first.")
        return

    model = st.session_state.model

    st.subheader("Enter Applicant Data")

    # Create input fields based on model features
    # This is a simplified version - in practice, you'd dynamically create inputs
    age = st.number_input("Age", min_value=18, max_value=100, value=30)
    income = st.number_input("Annual Income", min_value=0, value=50000)
    debt = st.number_input("Debt Amount", min_value=0, value=10000)
    credit_score = st.number_input("Current Credit Score", min_value=300, max_value=850, value=650)

    if st.button("Predict Credit Risk"):
        # Create input array
        input_data = np.array([[age, income, debt, credit_score]])

        prediction = model.predict(input_data)
        probability = model.predict_proba(input_data)

        st.subheader("Prediction Result")
        if prediction[0] == 1:
            st.error("High Risk - Loan Denied")
        else:
            st.success("Low Risk - Loan Approved")

        st.write(f"Probability of Default: {probability[0][1]:.2%}")

def show_analytics():
    st.header("📈 Analytics Dashboard")

    if st.session_state.data is None:
        st.warning("Please upload data first.")
        return

    df = st.session_state.data

    # Simple analytics
    st.subheader("Data Distribution")

    # Select column for visualization
    numeric_cols = df.select_dtypes(include=[np.number]).columns
    if len(numeric_cols) > 0:
        col_to_plot = st.selectbox("Select column to visualize", numeric_cols)

        st.bar_chart(df[col_to_plot].value_counts())

if __name__ == "__main__":
    main()
