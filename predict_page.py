import streamlit as st
import pickle
import numpy as np

def Load_Model():
    with open('saved_steps.pkl', 'rb') as file:
        data = pickle.load(file)
    return data

data = Load_Model()
le_country = data["le_country"]
le_education = data["le_education"]
model = data["model"]

def show_predict_page():
    st.title("Software Developer Salary Prediction")
    st.write("Enter the details below to predict the salary:")
    
    countries = (
        "United States",
        "India",
        "United Kingdom",
        "Germany",
        "Canada",
        "Brazil",
        "France",
        "Spain",
        "Australia",
        "Netherlands",
        "Poland",
        "Italy",
        "Russian Federation",
        "Sweden",
    )
    education = (
        "Less than a Bachelors",
        "Bachelor’s degree",
        "Master’s degree",
        "Post grad",
    )
    country = st.selectbox("Country", countries)
    education_level = st.selectbox("Education Level", education)
    experience = st.slider("Years of Experience", 0, 50, 3)

    button = st.button("Predict Salary")
    if button:
        X = np.array([[country, education_level, experience]])
        X[:, 0] = le_country.transform(X[:, 0])
        X[:, 1] = le_education.transform(X[:, 1])
        X = X.astype(float)

        salary = model.predict(X)
        st.subheader(f"The estimated salary is ${salary[0]:.2f}")
        
        
