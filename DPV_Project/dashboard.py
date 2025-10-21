import streamlit as st
import pandas as pd
import plotly.express as px
import joblib
import os
from data_generator import generate_data
from training_model import train_model

st.set_page_config(page_title="Satellite Anomaly Detector", page_icon="🛰️", layout="wide")
st.title("Satellite Telemetry Anomaly Detection")

st.sidebar.header("Steps")  
step = st.sidebar.radio("Choose Step:", ["1. Generate Data", "2. Train Model", "3. Detect Anomalies"])

if step == "1. Generate Data":
    st.header("Step 1: Generate Data")
    st.write("Create synthetic satellite telemetry data with some anomalies")
    
    if st.button("Generate Data", type="primary"):
        generate_data()
        df = pd.read_csv('data.csv')
        st.success(f"Created {len(df)} records!")
        st.dataframe(df.head(10))
        
     
        fig = px.line(df, y='battery_temp', title='Battery Temperature')
        st.plotly_chart(fig, use_container_width=True)

elif step == "2. Train Model":
    st.header("Step 2: Train Model")
    
    if not os.path.exists('data.csv'):
        st.error("Please generate data first!")
    else:
        st.write("Train Isolation Forest to detect anomalies")
        
        if st.button("Train Model", type="primary"):
            train_model()
            st.success("Model trained successfully!")
            st.balloons()


elif step == "3. Detect Anomalies":
    st.header("Step 3: Detect Anomalies")
    
    if not os.path.exists('model.pkl'):
        st.error("Please train model first!")
    else:
        model = joblib.load('model.pkl')
        
        st.subheader("Test with Manual Input")
        
        col1, col2, col3, col4, col5 = st.columns(5)
        
        with col1:
            battery_temp = st.number_input("Battery Temp (°C)", value=20.0)
        with col2:
            voltage = st.number_input("Voltage (V)", value=30.0)
        with col3:
            current = st.number_input("Current (A)", value=3.5)
        with col4:
            wheel_temp = st.number_input("Wheel Temp (°C)", value=25.0)
        with col5:
            wheel_rpm = st.number_input("Wheel RPM", value=3500.0)
        
        if st.button("Check for Anomaly", type="primary"):
           
            input_data = pd.DataFrame([[battery_temp, voltage, current, wheel_temp, wheel_rpm]], 
                                     columns=['battery_temp', 'voltage', 'current', 'wheel_temp', 'wheel_rpm'])
            prediction = model.predict(input_data)[0]
            
            if prediction == -1:
                st.error("ANOMALY DETECTED!")
            else:
                st.success("Normal Operation")
        
        st.divider()
        

        st.subheader("Batch Detection")
        
        if st.button("Test on All Data"):
            df = pd.read_csv('data.csv')
            predictions = model.predict(df)
            df['is_anomaly'] = (predictions == -1).astype(int)
            
            st.metric("Anomalies Found", df['is_anomaly'].sum())
            
          
            fig = px.scatter(df, y='battery_temp', color='is_anomaly',
                           title='Battery Temperature - Anomalies in Red',
                           color_discrete_map={0: 'blue', 1: 'red'})
            st.plotly_chart(fig, use_container_width=True)
            
            st.dataframe(df[df['is_anomaly'] == 1].head(10))