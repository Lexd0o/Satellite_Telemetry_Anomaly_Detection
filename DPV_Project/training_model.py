import pandas as pd
from sklearn.ensemble import IsolationForest
from sklearn.model_selection import train_test_split
import joblib

def train_model():
    """Train simple anomaly detection model"""
    
    
    df = pd.read_csv('data.csv')
    
    
    X_train, X_test = train_test_split(df, test_size=0.3, random_state=42)
    
    model = IsolationForest(contamination=0.05, random_state=42)
    model.fit(X_train)
    
    
    predictions = model.predict(X_test)
    n_anomalies = (predictions == -1).sum()
    
    print(f"✓ Model trained")
    print(f"✓ Found {n_anomalies} anomalies in test set")
    
    
    joblib.dump(model, 'model.pkl')
    print(f"✓ Model saved")

if __name__ == "__main__":
    train_model()