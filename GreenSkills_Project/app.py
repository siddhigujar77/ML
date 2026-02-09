import streamlit as st
import pandas as pd
import numpy as np
from sklearn.linear_model import LinearRegression
from sklearn.preprocessing import LabelEncoder

# Title
st.title("Noise Pollution Health Risk Prediction")

st.write("Predict health risk based on noise pollution parameters")

# Sample dataset (same logic as your project)
data = {
    'noise_db': [45, 60, 75, 85, 50, 65, 80],
    'traffic_density': [10, 30, 50, 70, 20, 40, 60],
    'area_type': ['Residential', 'Commercial', 'Industrial', 'Industrial', 'Residential', 'Commercial', 'Industrial'],
    'time_of_day': ['Morning', 'Afternoon', 'Evening', 'Night', 'Morning', 'Evening', 'Night'],
    'health_risk_score': [20, 45, 70, 90, 25, 55, 85]
}

df = pd.DataFrame(data)

# Encode categorical values
le_area = LabelEncoder()
le_time = LabelEncoder()

df['area_type'] = le_area.fit_transform(df['area_type'])
df['time_of_day'] = le_time.fit_transform(df['time_of_day'])

# Train model
X = df[['noise_db', 'traffic_density', 'area_type', 'time_of_day']]
y = df['health_risk_score']

model = LinearRegression()
model.fit(X, y)

# User Inputs
st.header("Enter Input Values")

noise_db = st.slider("Noise Level (dB)", 30, 120, 60)
traffic = st.slider("Traffic Density", 0, 100, 30)
area = st.selectbox("Area Type", ['Residential', 'Commercial', 'Industrial'])
time = st.selectbox("Time of Day", ['Morning', 'Afternoon', 'Evening', 'Night'])

# Encode inputs
area_encoded = le_area.transform([area])[0]
time_encoded = le_time.transform([time])[0]

# Prediction
if st.button("Predict Health Risk"):
    input_data = np.array([[noise_db, traffic, area_encoded, time_encoded]])
    prediction = model.predict(input_data)

    st.success(f"Predicted Health Risk Score: {prediction[0]:.2f}")

    if prediction < 40:
        st.info("Low Health Risk")
    elif prediction < 70:
        st.warning("Medium Health Risk")
    else:
        st.error("High Health Risk")
