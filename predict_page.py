import streamlit as st
import pickle
import numpy as np
import time

st.set_page_config(
    page_title="Salary Predictor AI",
    page_icon="💰",
    layout="centered",
    initial_sidebar_state="collapsed"
)

st.markdown("""
    <style>
    /* Main Background */
    .stApp {
        background: linear-gradient(to bottom right, #f8f9fa, #e9ecef);
    }
    
    /* Card Styling for Inputs */
    .css-1r6slb0 {
        background-color: white;
        padding: 2rem;
        border-radius: 15px;
        box-shadow: 0 4px 6px rgba(0, 0, 0, 0.1);
    }
    
    /* Custom Button Styling */
    .stButton>button {
        width: 100%;
        background-color: #4CAF50;
        color: white;
        border: none;
        border-radius: 8px;
        padding: 0.75rem 1rem;
        font-weight: 600;
        transition: all 0.3s ease;
    }
    .stButton>button:hover {
        background-color: #45a049;
        box-shadow: 0 4px 12px rgba(76, 175, 80, 0.3);
        transform: translateY(-2px);
    }
    
    /* Headings */
    h1 {
        color: #1a1a1a;
        font-family: 'Helvetica Neue', sans-serif;
        font-weight: 700;
        text-align: center;
    }
    h3 {
        color: #4a4a4a;
        text-align: center;
        margin-bottom: 2rem;
    }
    </style>
    """, unsafe_allow_html=True)

@st.cache_resource
def Load_Model():
    with open('saved_steps.pkl', 'rb') as file:
        data = pickle.load(file)
    return data

try:
    data = Load_Model()
    le_country = data["le_country"]
    le_education = data["le_education"]
    model = data["model"]
except FileNotFoundError:
    st.error("Error: 'saved_steps.pkl' not found. Please ensure the model file is in the directory.")
    st.stop()

def show_predict_page():
   
    st.title("Developer Salary AI")
    st.markdown("### Estimate your potential earnings based on global data")
    
    st.write("---") 


    countries = (
        "United States", "India", "United Kingdom", "Germany", "Canada", 
        "Brazil", "France", "Spain", "Australia", "Netherlands", 
        "Poland", "Italy", "Russian Federation", "Sweden"
    )
    
    education = (
        "Less than a Bachelors", 
        "Bachelor’s degree", 
        "Master’s degree", 
        "Post grad"
    )

 
    col1, col2 = st.columns(2)
    
    with col1:
        country = st.selectbox("🌍 Location", countries, help="Select the country you work in")
    
    with col2:
        education_level = st.selectbox("🎓 Education", education, help="Highest degree obtained")

    st.write("")
    experience = st.slider("⏳ Years of Professional Experience", 0, 50, 3)
    st.write("")

    predict_btn = st.button("🚀 Calculate Salary")

    if predict_btn:
        with st.spinner("Analyzing market trends..."):
            time.sleep(0.8) 
            
            try:
                X = np.array([[country, education_level, experience]])
                X[:, 0] = le_country.transform(X[:, 0])
                X[:, 1] = le_education.transform(X[:, 1])
                X = X.astype(float)

                salary = model.predict(X)
                
                st.write("---")
                st.success("Prediction Complete!")
                
                c1, c2, c3 = st.columns([1,2,1])
                with c2:
                    st.metric(
                        label="Estimated Annual Salary", 
                        value=f"${salary[0]:,.2f}", 
                        delta="USD"
                    )
            except Exception as e:
                st.error(f"An error occurred during prediction: {e}")

if __name__ == "__main__":
    show_predict_page()