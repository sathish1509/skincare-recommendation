"""
Random Forest Model for Skincare Recommendation System
"""

import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score
import joblib
import os

def main():
    # Load dataset
    data_path = os.path.join(os.path.dirname(__file__), '..', 'data', 'raw', 'skincare_dataset.csv')
    
    try:
        df = pd.read_csv(data_path)
        print(f"Dataset loaded successfully. Shape: {df.shape}")
    except FileNotFoundError:
        print(f"Dataset not found at {data_path}")
        return
    
    # Preprocess categorical columns
    le_skin_type = LabelEncoder()
    le_skin_concern = LabelEncoder()
    le_product = LabelEncoder()
    
    df['Skin_Type_encoded'] = le_skin_type.fit_transform(df['Skin_Type'])
    df['Skin_Concern_encoded'] = le_skin_concern.fit_transform(df['Skin_Concern'])
    df['Product_Name_encoded'] = le_product.fit_transform(df['Product_Name'])
    
    # Features and target
    X = df[['Skin_Type_encoded', 'Skin_Concern_encoded']]
    y = df['Product_Name_encoded']
    
    # Split data
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
    
    # Train model
    model = RandomForestClassifier(n_estimators=100, random_state=42)
    model.fit(X_train, y_train)
    
    # Predict and evaluate
    y_pred = model.predict(X_test)
    accuracy = accuracy_score(y_test, y_pred)
    print(f"Random Forest Accuracy: {accuracy:.4f}")
    
    # Save model
    model_path = os.path.join(os.path.dirname(__file__), 'randomforest_model.pkl')
    joblib.dump(model, model_path)
    print(f"Model saved to {model_path}")
    
    # Save label encoders
    encoders = {
        'skin_type': le_skin_type,
        'skin_concern': le_skin_concern,
        'product': le_product
    }
    encoders_path = os.path.join(os.path.dirname(__file__), 'randomforest_encoders.pkl')
    joblib.dump(encoders, encoders_path)
    print(f"Encoders saved to {encoders_path}")

if __name__ == "__main__":
    main()