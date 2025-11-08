"""
Model training module for the Skincare Recommendation System
Trains multiple ML models and saves them for comparison
"""

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from xgboost import XGBClassifier
from sklearn.metrics import accuracy_score, classification_report
from typing import Dict, Any, Tuple
import os
import joblib
import os

class ModelTrainer:
    """
    Class to handle training of multiple machine learning models
    """
    
    def __init__(self):
        self.models = {}
        self.trained_models = {}
        self.model_paths = {
            'logistic_regression': 'models/logistic_regression_model.pkl',
            'random_forest': 'models/random_forest_model.pkl',
            'xgboost': 'models/xgboost_model.pkl'
        }
    
    def initialize_models(self) -> None:
        """
        Initialize all machine learning models with their parameters
        """
        self.models = {
            'logistic_regression': LogisticRegression(
                random_state=42,
                max_iter=1000,
                multi_class='ovr'
            ),
            'random_forest': RandomForestClassifier(
                n_estimators=100,
                random_state=42,
                max_depth=10,
                min_samples_split=5,
                min_samples_leaf=2
            ),
            'xgboost': XGBClassifier(
                random_state=42,
                n_estimators=100,
                max_depth=6,
                learning_rate=0.1,
                eval_metric='mlogloss'
            )
        }
        
        print("Models initialized:")
        for name in self.models.keys():
            print(f"  - {name}")
    
    def train_logistic_regression(self, X_train: np.ndarray, y_train: np.ndarray) -> Any:
        """
        Train Logistic Regression model
        
        Args:
            X_train: Training features
            y_train: Training target
            
        Returns:
            Trained Logistic Regression model
        """
        print("Training Logistic Regression...")
        
        model = self.models['logistic_regression']
        model.fit(X_train, y_train)
        
        print("✓ Logistic Regression training completed")
        return model
    
    def train_random_forest(self, X_train: np.ndarray, y_train: np.ndarray) -> Any:
        """
        Train Random Forest model
        
        Args:
            X_train: Training features
            y_train: Training target
            
        Returns:
            Trained Random Forest model
        """
        print("Training Random Forest...")
        
        model = self.models['random_forest']
        model.fit(X_train, y_train)
        
        print("✓ Random Forest training completed")
        return model
    
    def train_xgboost(self, X_train: np.ndarray, y_train: np.ndarray) -> Any:
        """
        Train XGBoost model
        
        Args:
            X_train: Training features
            y_train: Training target
            
        Returns:
            Trained XGBoost model
        """
        print("Training XGBoost...")
        
        model = self.models['xgboost']
        model.fit(X_train, y_train)
        
        print("✓ XGBoost training completed")
        return model
    
    def train_all_models(self, X_train: np.ndarray, y_train: np.ndarray) -> Dict[str, Any]:
        """
        Train all models
        
        Args:
            X_train: Training features
            y_train: Training target
            
        Returns:
            Dictionary of trained models
        """
        print("=== Starting Model Training ===")
        
        # Initialize models
        self.initialize_models()
        
        # Train each model
        self.trained_models['logistic_regression'] = self.train_logistic_regression(X_train, y_train)
        self.trained_models['random_forest'] = self.train_random_forest(X_train, y_train)
        self.trained_models['xgboost'] = self.train_xgboost(X_train, y_train)
        
        print("=== All Models Trained Successfully ===")
        return self.trained_models
    
    def evaluate_model(self, model: Any, X_test: np.ndarray, y_test: np.ndarray, 
                      model_name: str) -> Dict[str, Any]:
        """
        Evaluate a single model
        
        Args:
            model: Trained model
            X_test: Test features
            y_test: Test target
            model_name: Name of the model
            
        Returns:
            Dictionary with evaluation metrics
        """
        # Make predictions
        y_pred = model.predict(X_test)
        
        # Calculate metrics
        accuracy = accuracy_score(y_test, y_pred)
        
        # Get classification report
        report = classification_report(y_test, y_pred, output_dict=True)
        
        results = {
            'model_name': model_name,
            'accuracy': accuracy,
            'precision': report['weighted avg']['precision'],
            'recall': report['weighted avg']['recall'],
            'f1_score': report['weighted avg']['f1-score'],
            'support': report['weighted avg']['support']
        }
        
        print(f"\n{model_name} Results:")
        print(f"  Accuracy: {accuracy:.4f}")
        print(f"  Precision: {results['precision']:.4f}")
        print(f"  Recall: {results['recall']:.4f}")
        print(f"  F1-Score: {results['f1_score']:.4f}")
        
        return results
    
    def evaluate_all_models(self, X_test: np.ndarray, y_test: np.ndarray) -> Dict[str, Dict[str, Any]]:
        """
        Evaluate all trained models
        
        Args:
            X_test: Test features
            y_test: Test target
            
        Returns:
            Dictionary with all model evaluation results
        """
        print("=== Starting Model Evaluation ===")
        
        all_results = {}
        
        for model_name, model in self.trained_models.items():
            results = self.evaluate_model(model, X_test, y_test, model_name)
            all_results[model_name] = results
        
        print("=== Model Evaluation Completed ===")
        return all_results
    
    def save_all_models(self) -> None:
        """
        Save all trained models to disk
        """
        print("=== Saving Models ===")
        
        models_dir = 'models'
        os.makedirs(models_dir, exist_ok=True)
        
        for model_name, model in self.trained_models.items():
            model_path = os.path.join(models_dir, self.model_paths[model_name])
            joblib.dump(model, model_path)
            print(f"Model saved to {model_path}")
        
        print("=== All Models Saved ===")
    
    def get_feature_importance(self, model_name: str) -> Dict[str, float]:
        """
        Get feature importance for tree-based models
        
        Args:
            model_name: Name of the model
            
        Returns:
            Dictionary with feature importance
        """
        if model_name not in self.trained_models:
            print(f"Model {model_name} not found")
            return {}
        
        model = self.trained_models[model_name]
        
        if hasattr(model, 'feature_importances_'):
            feature_names = ['Age', 'Skin_Type', 'Skin_Concern']
            importance_dict = dict(zip(feature_names, model.feature_importances_))
            
            print(f"\nFeature Importance for {model_name}:")
            for feature, importance in sorted(importance_dict.items(), 
                                            key=lambda x: x[1], reverse=True):
                print(f"  {feature}: {importance:.4f}")
            
            return importance_dict
        else:
            print(f"Model {model_name} does not support feature importance")
            return {}
    
    def train_and_save_pipeline(self, X_train: np.ndarray, y_train: np.ndarray, 
                               X_test: np.ndarray, y_test: np.ndarray) -> Dict[str, Dict[str, Any]]:
        """
        Complete training pipeline: train, evaluate, and save models
        
        Args:
            X_train: Training features
            y_train: Training target
            X_test: Test features
            y_test: Test target
            
        Returns:
            Dictionary with all model evaluation results
        """
        # Train all models
        self.train_all_models(X_train, y_train)
        
        # Evaluate all models
        results = self.evaluate_all_models(X_test, y_test)
        
        # Save all models
        self.save_all_models()
        
        # Get feature importance for tree-based models
        self.get_feature_importance('random_forest')
        self.get_feature_importance('xgboost')
        
        return results

def main():
    """
    Main function to run model training pipeline
    """
    # This would typically be called from a notebook or main script
    print("Model training module loaded successfully")
    print("Use ModelTrainer class to train models")

if __name__ == "__main__":
    main()