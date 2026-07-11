#Gender   -   1 = Female 0 = male
#Churn   -    1 = Yes 0 = No
#scaler is exported as scaler.pkl
#mode = model.pkl
#order of x =  'Age', 'Gender', 'Tenure', 'MonthlyCharges

import streamlit as st
import joblib
import numpy as np

scaler = joblib.load("scaler.pkl")
model = joblib.load("model.pkl")

st.title("Churn Prediction App")

st.divider()

st.write("Please enter the value and hit the predict buttton for getting a prediction")

age = st.number_input("Enter age: ",min_value=10, max_value=100, value=30)

tenure = st.number_input("Enter tenure ",min_value=0, max_value=130, value=10)

monthlycharge = st.number_input("Enter monthly charge ",min_value=30, max_value=150)
 
gender = st.selectbox("Enter the Gender",["Male", "Female"])

st.divider()

predictbutton = st.button("Predict")

if predictbutton:
    gender_Selected = 1 if gender == "Female" else 0

    X = [age,gender_Selected,tenure,monthlycharge]

    X1 = np.array(X)

    X_array = scaler.transform([X1])

    prediction = model.predict(X_array)[0]

    predicted = "Yes" if prediction ==1 else "No"

    st.balloons()

    st.write(f"Predicted : {predicted}")
else:
    st.write("Please enter the values and use predict button!!!")

 

