#!/usr/bin/env python3
"""
Model Evaluation Script for AI-Based Skincare Recommendation System

This script:
1. Loads all three trained models
2. Preprocesses the dataset consistently
3. Evaluates each model with comprehensive metrics
4. Selects the best model based on F1-score
5. Saves the best model as skin_model.pkl
"""

import pandas as pd
import numpy as np
import joblib
import os
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score
from sklearn.metrics import classification_report
import warnings
warnings.filterwarnings('ignore')

def load_dataset(filepath):
    """Load and return the skincare dataset"""
    print(f"📊 Loading dataset from: {filepath}")
    
    if not os.path.exists(filepath):
        raise FileNotFoundError(f"Dataset not found: {filepath}")
    
    df = pd.read_csv(filepath)
    print(f"✅ Dataset loaded successfully. Shape: {df.shape}")
    return df

def preprocess_data(df):
    """Preprocess the data with LabelEncoding and StandardScaling"""
    print("\n🔧 Starting data preprocessing...")
    
    # Create a copy to avoid modifying original data
    df_processed = df.copy()
    
    # Initialize encoders and scaler
    label_encoders = {}
    scaler = StandardScaler()
    
    # Define feature columns and target column
    feature_columns = ['Age', 'Skin_Type', 'Skin_Concern']
    target_column = 'Product_Name'
    
    print(f"Features: {feature_columns}")
    print(f"Target: {target_column}")
    
    # Handle missing values if any
    print("Handling missing values...")
    for col in df_processed.columns:
        if df_processed[col].isnull().sum() > 0:
            if df_processed[col].dtype == 'object':
                df_processed[col].fillna(df_processed[col].mode()[0], inplace=True)
            else:
                df_processed[col].fillna(df_processed[col].median(), inplace=True)
    
    # Encode categorical features
    print("Encoding categorical features...")
    categorical_features = ['Skin_Type', 'Skin_Concern']
    
    for col in categorical_features:
        if col in df_processed.columns:
            label_encoders[col] = LabelEncoder()
            df_processed[col] = label_encoders[col].fit_transform(df_processed[col])
            print(f"  ✅ Encoded {col}: {len(label_encoders[col].classes_)} unique values")
    
    # Encode target variable
    print("Encoding target variable...")
    if target_column in df_processed.columns:
        label_encoders[target_column] = LabelEncoder()
        df_processed[target_column] = label_encoders[target_column].fit_transform(df_processed[target_column])
        print(f"  ✅ Encoded {target_column}: {len(label_encoders[target_column].classes_)} unique products")
    
    # Prepare features and target
    X = df_processed[feature_columns]
    y = df_processed[target_column]
    
    # Split the data
    print("Splitting data into train/test sets...")
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )
    
    # Scale features
    print("Scaling features...")
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)
    
    print(f"✅ Preprocessing completed!")
    print(f"  Training set: {X_train_scaled.shape}")
    print(f"  Test set: {X_test_scaled.shape}")
    print(f"  Number of classes: {len(np.unique(y))}")
    
    return X_train_scaled, X_test_scaled, y_train, y_test, label_encoders, scaler

def load_trained_models():
    """Load all trained models from the models directory"""
    print("\n🤖 Loading trained models...")
    
    models_dir = 'models'
    model_files = {
        'Logistic Regression': 'logistic_regression_model.pkl',
        'Random Forest': 'random_forest_model.pkl',
        'XGBoost': 'xgboost_model.pkl'
    }
    
    loaded_models = {}
    
    for model_name, filename in model_files.items():
        filepath = os.path.join(models_dir, filename)
        
        if os.path.exists(filepath):
            try:
                model = joblib.load(filepath)
                loaded_models[model_name] = model
                print(f"  ✅ Loaded {model_name}")
            except Exception as e:
                print(f"  ❌ Error loading {model_name}: {e}")
        else:
            print(f"  ❌ Model file not found: {filepath}")
    
    if not loaded_models:
        raise FileNotFoundError("No trained models found! Please train models first.")
    
    print(f"✅ Successfully loaded {len(loaded_models)} models")
    return loaded_models

def evaluate_model(model, X_test, y_test, model_name):
    """Evaluate a single model and return metrics"""
    print(f"\n📈 Evaluating {model_name}...")
    
    try:
        # Make predictions
        y_pred = model.predict(X_test)
        
        # Calculate metrics
        accuracy = accuracy_score(y_test, y_pred)
        precision = precision_score(y_test, y_pred, average='weighted', zero_division=0)
        recall = recall_score(y_test, y_pred, average='weighted', zero_division=0)
        f1 = f1_score(y_test, y_pred, average='weighted', zero_division=0)
        
        metrics = {
            'Model': model_name,
            'Accuracy': accuracy,
            'Precision': precision,
            'Recall': recall,
            'F1-Score': f1
        }
        
        print(f"  Accuracy:  {accuracy:.4f}")
        print(f"  Precision: {precision:.4f}")
        print(f"  Recall:    {recall:.4f}")
        print(f"  F1-Score:  {f1:.4f}")
        
        return metrics, model
        
    except Exception as e:
        print(f"  ❌ Error evaluating {model_name}: {e}")
        return None, None

def print_comparison_table(results):
    """Print a formatted comparison table of all models"""
    print("\n" + "="*80)
    print("📊 MODEL COMPARISON TABLE")
    print("="*80)
    
    # Create DataFrame for better formatting
    df_results = pd.DataFrame(results)
    df_results = df_results.sort_values('F1-Score', ascending=False)
    
    # Print formatted table
    print(f"{'Model':<20} {'Accuracy':<10} {'Precision':<10} {'Recall':<10} {'F1-Score':<10}")
    print("-" * 80)
    
    for _, row in df_results.iterrows():
        print(f"{row['Model']:<20} {row['Accuracy']:<10.4f} {row['Precision']:<10.4f} {row['Recall']:<10.4f} {row['F1-Score']:<10.4f}")
    
    print("="*80)
    
    return df_results

def select_best_model(results, models):
    """Select the best model based on highest F1-score"""
    print("\n🏆 SELECTING BEST MODEL...")
    
    # Find model with highest F1-score
    best_result = max(results, key=lambda x: x['F1-Score'])
    best_model_name = best_result['Model']
    best_f1_score = best_result['F1-Score']
    
    print(f"🥇 Best Model: {best_model_name}")
    print(f"🎯 Best F1-Score: {best_f1_score:.4f}")
    print(f"📊 Best Accuracy: {best_result['Accuracy']:.4f}")
    
    # Get the actual model object
    best_model = models[best_model_name]
    
    return best_model, best_model_name, best_f1_score

def save_best_model(model, model_name, f1_score):
    """Save the best model as skin_model.pkl"""
    print(f"\n💾 Saving best model...")
    
    models_dir = 'models'
    os.makedirs(models_dir, exist_ok=True)
    
    output_path = os.path.join(models_dir, 'skin_model.pkl')
    
    try:
        joblib.dump(model, output_path)
        print(f"✅ Best model saved successfully!")
        print(f"   Model: {model_name}")
        print(f"   F1-Score: {f1_score:.4f}")
        print(f"   Saved to: {output_path}")
        
        # Verify the file was created
        if os.path.exists(output_path):
            file_size = os.path.getsize(output_path) / 1024  # KB
            print(f"   File size: {file_size:.2f} KB")
        
    except Exception as e:
        print(f"❌ Error saving model: {e}")

def main():
    """Main function to run the complete evaluation pipeline"""
    print("🧴 AI-Based Skincare Recommendation System")
    print("🔍 Model Evaluation Script")
    print("="*60)
    
    try:
        # Step 1: Load dataset
        dataset_path = 'data/raw/skincare_dataset.csv'
        df = load_dataset(dataset_path)
        
        # Step 2: Preprocess data
        X_train, X_test, y_train, y_test, encoders, scaler = preprocess_data(df)
        
        # Step 3: Load trained models
        models = load_trained_models()
        
        # Step 4: Evaluate all models
        print("\n🔬 EVALUATING ALL MODELS...")
        print("-" * 40)
        
        results = []
        evaluated_models = {}
        
        for model_name, model in models.items():
            metrics, evaluated_model = evaluate_model(model, X_test, y_test, model_name)
            if metrics:
                results.append(metrics)
                evaluated_models[model_name] = evaluated_model
        
        if not results:
            print("❌ No models could be evaluated successfully!")
            return
        
        # Step 5: Print comparison table
        df_comparison = print_comparison_table(results)
        
        # Step 6: Select best model
        best_model, best_model_name, best_f1_score = select_best_model(results, evaluated_models)
        
        # Step 7: Save best model
        save_best_model(best_model, best_model_name, best_f1_score)
        
        # Final summary
        print("\n" + "="*60)
        print("✅ MODEL EVALUATION COMPLETED SUCCESSFULLY!")
        print("="*60)
        print(f"📊 Total models evaluated: {len(results)}")
        print(f"🏆 Best model: {best_model_name}")
        print(f"🎯 Best F1-Score: {best_f1_score:.4f}")
        print(f"💾 Best model saved as: models/skin_model.pkl")
        print("\n🚀 Ready for deployment! Use skin_model.pkl in your application.")
        
    except Exception as e:
        print(f"\n❌ Error in evaluation pipeline: {e}")
        print("Please check your model files and dataset.")

if __name__ == "__main__":
    main()