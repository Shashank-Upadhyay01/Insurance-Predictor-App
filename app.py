import streamlit as st
import joblib
import pandas as pd

# 1. Load the trained model
model = joblib.load('model_insurance.pkl')

# 2. App Title
st.title("🏥 Medical Insurance Cost Predictor")
st.write("Enter patient details to predict insurance costs with 87% accuracy.")

# 3. Sidebar Inputs
st.sidebar.header("Patient Data")
age = st.sidebar.slider("Age", 18, 65, 30)
sex = st.sidebar.selectbox("Sex", ("Male", "Female"))
bmi = st.sidebar.slider("BMI", 15.0, 54.0, 25.0)
children = st.sidebar.slider("Children", 0, 5, 0)
smoker = st.sidebar.selectbox("Smoker?", ("Yes", "No"))
region = st.sidebar.selectbox("Region", ("Southeast", "Southwest", "Northwest", "Northeast"))

# 4. Preprocessing
sex_male = 1 if sex == "Male" else 0
smoker_yes = 1 if smoker == "Yes" else 0

region_northwest = 1 if region == "Northwest" else 0
region_southeast = 1 if region == "Southeast" else 0
region_southwest = 1 if region == "Southwest" else 0

# KEY STEP: Calculate the interaction term 'bmi_smoker'
bmi_smoker = bmi * smoker_yes

# 5. Create DataFrame with EXACT column names from your notebook
input_data = pd.DataFrame({
    'age': [age],
    'bmi': [bmi],
    'children': [children],
    'sex_male': [sex_male],
    'smoker_yes': [smoker_yes],
    'region_northwest': [region_northwest],
    'region_southeast': [region_southeast],
    'region_southwest': [region_southwest],
    'bmi_smoker': [bmi_smoker]
})

# 6. Predict
if st.button("Calculate Cost"):
    prediction = model.predict(input_data)
    st.success(f"Estimated Cost: ${prediction[0]:,.2f}")

    if smoker_yes == 1:
        st.warning("Smoking increases the cost significantly due to the BMI interaction!")