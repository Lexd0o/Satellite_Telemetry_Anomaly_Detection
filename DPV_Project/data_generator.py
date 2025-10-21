import numpy as np
import pandas as pd
from datetime import datetime, timedelta

def generate_data():
    np.random.seed(42)
    n_samples = 500
 
    battery_temp = np.random.normal(20, 2, n_samples)
    voltage = np.random.normal(30, 1, n_samples)
    current = np.random.normal(3.5, 0.5, n_samples)
    wheel_temp = np.random.normal(25, 2, n_samples)
    wheel_rpm = np.random.normal(3500, 100, n_samples)
 
    for i in np.random.choice(n_samples, 25, replace=False):
        battery_temp[i] += np.random.uniform(10, 20)
        voltage[i] += np.random.uniform(5, 10)
        wheel_rpm[i] -= np.random.uniform(1000, 2000)
    
    df = pd.DataFrame({
        'battery_temp': battery_temp,
        'voltage': voltage,
        'current': current,
        'wheel_temp': wheel_temp,
        'wheel_rpm': wheel_rpm
    })
    
    df.to_csv('data.csv', index=False)
    print(f"✓ Created {len(df)} records in data.csv")

if __name__ == "__main__":
    generate_data()