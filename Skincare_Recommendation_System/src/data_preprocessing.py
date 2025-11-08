"""
Data preprocessing module for the Skincare Recommendation System
Handles data cleaning, encoding, and feature scaling
"""

import pandas as pd
import numpy as np
from sklearn.preprocessing import LabelEncoder, StandardScaler, OneHotEncoder
from sklearn.model_selection import train_test_split
from typing import Tuple, Dict, Any
import os

class DataPreprocessor:
    """
    Class to handle all data preprocessing tasks
    """
    
    def __init__(self):
        self.label_encoders = {}
        self.scaler = StandardScaler()
        self.feature_columns = []
        self.target_column = 'Product_Name'
        
    def load_data(self, filepath: str) -> pd.DataFrame:
        """
        Load dataset from CSV file
        
        Args:
            filepath: Path to the CSV file
            
        Returns:
            Loaded DataFrame
        """
        try:
            if not os.path.exists(filepath):
                print(f"Dataset file not found: {filepath}")
                return pd.DataFrame()
            
            df = pd.read_csv(filepath)
            print(f"Dataset loaded successfully. Shape: {df.shape}")
            return df
            
        except Exception as e:
            print(f"Error loading data: {str(e)}")
            return pd.DataFrame()
    
    def explore_data(self, df: pd.DataFrame) -> Dict[str, Any]:
        """
        Perform basic data exploration
        
        Args:
            df: Input DataFrame
            
        Returns:
            Dictionary with exploration results
        """
        exploration = {
            'shape': df.shape,
            'columns': df.columns.tolist(),
            'dtypes': df.dtypes.to_dict(),
            'missing_values': df.isnull().sum().to_dict(),
            'unique_values': {col: df[col].nunique() for col in df.columns},
            'sample_data': df.head().to_dict()
        }
        
        print("=== Data Exploration ===")
        print(f"Dataset shape: {exploration['shape']}")
        print(f"Columns: {exploration['columns']}")
        print(f"Missing values: {sum(exploration['missing_values'].values())}")
        
        return exploration
    
    def handle_missing_values(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Handle missing values in the dataset
        
        Args:
            df: Input DataFrame
            
        Returns:
            DataFrame with missing values handled
        """
        df_clean = df.copy()
        
        # Handle missing values for numerical columns
        numerical_cols = df_clean.select_dtypes(include=[np.number]).columns
        for col in numerical_cols:
            if df_clean[col].isnull().sum() > 0:
                df_clean[col].fillna(df_clean[col].median(), inplace=True)
                print(f"Filled missing values in {col} with median")
        
        # Handle missing values for categorical columns
        categorical_cols = df_clean.select_dtypes(include=['object']).columns
        for col in categorical_cols:
            if df_clean[col].isnull().sum() > 0:
                df_clean[col].fillna(df_clean[col].mode()[0], inplace=True)
                print(f"Filled missing values in {col} with mode")
        
        print(f"Missing values after cleaning: {df_clean.isnull().sum().sum()}")
        return df_clean
    
    def encode_categorical_features(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Encode categorical features using Label Encoding
        
        Args:
            df: Input DataFrame
            
        Returns:
            DataFrame with encoded categorical features
        """
        df_encoded = df.copy()
        
        # Define categorical columns to encode (excluding target)
        categorical_cols = ['Skin_Type', 'Skin_Concern']
        
        for col in categorical_cols:
            if col in df_encoded.columns:
                self.label_encoders[col] = LabelEncoder()
                df_encoded[col] = self.label_encoders[col].fit_transform(df_encoded[col])
                print(f"Encoded {col}: {len(self.label_encoders[col].classes_)} unique values")
        
        return df_encoded
    
    def encode_target_variable(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Encode target variable (Product_Name)
        
        Args:
            df: Input DataFrame
            
        Returns:
            DataFrame with encoded target variable
        """
        df_encoded = df.copy()
        
        if self.target_column in df_encoded.columns:
            self.label_encoders[self.target_column] = LabelEncoder()
            df_encoded[self.target_column] = self.label_encoders[self.target_column].fit_transform(
                df_encoded[self.target_column]
            )
            print(f"Encoded target variable: {len(self.label_encoders[self.target_column].classes_)} unique products")
        
        return df_encoded
    
    def scale_features(self, X_train: pd.DataFrame, X_test: pd.DataFrame = None) -> Tuple[np.ndarray, np.ndarray]:
        """
        Scale numerical features using StandardScaler
        
        Args:
            X_train: Training features
            X_test: Testing features (optional)
            
        Returns:
            Scaled training and testing features
        """
        # Identify numerical columns
        numerical_cols = X_train.select_dtypes(include=[np.number]).columns
        
        if len(numerical_cols) > 0:
            X_train_scaled = X_train.copy()
            X_train_scaled[numerical_cols] = self.scaler.fit_transform(X_train[numerical_cols])
            
            if X_test is not None:
                X_test_scaled = X_test.copy()
                X_test_scaled[numerical_cols] = self.scaler.transform(X_test[numerical_cols])
                return X_train_scaled.values, X_test_scaled.values
            
            return X_train_scaled.values, None
        
        return X_train.values, X_test.values if X_test is not None else None
    
    def prepare_features_and_target(self, df: pd.DataFrame) -> Tuple[pd.DataFrame, pd.Series]:
        """
        Separate features and target variable
        
        Args:
            df: Input DataFrame
            
        Returns:
            Features DataFrame and target Series
        """
        # Define feature columns
        self.feature_columns = ['Age', 'Skin_Type', 'Skin_Concern']
        
        # Extract features
        X = df[self.feature_columns].copy()
        
        # Extract target
        y = df[self.target_column].copy()
        
        print(f"Features shape: {X.shape}")
        print(f"Target shape: {y.shape}")
        
        return X, y
    
    def split_data(self, X: pd.DataFrame, y: pd.Series, test_size: float = 0.2, 
                   random_state: int = 42) -> Tuple[pd.DataFrame, pd.DataFrame, pd.Series, pd.Series]:
        """
        Split data into training and testing sets
        
        Args:
            X: Features
            y: Target
            test_size: Proportion of test set
            random_state: Random seed
            
        Returns:
            X_train, X_test, y_train, y_test
        """
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=test_size, random_state=random_state, stratify=y
        )
        
        print(f"Training set size: {X_train.shape[0]}")
        print(f"Testing set size: {X_test.shape[0]}")
        
        return X_train, X_test, y_train, y_test
    
    def preprocess_pipeline(self, filepath: str) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """
        Complete preprocessing pipeline
        
        Args:
            filepath: Path to dataset
            
        Returns:
            Processed X_train, X_test, y_train, y_test
        """
        print("=== Starting Data Preprocessing Pipeline ===")
        
        # Load data
        df = self.load_data(filepath)
        
        # Explore data
        self.explore_data(df)
        
        # Handle missing values
        df_clean = self.handle_missing_values(df)
        
        # Encode categorical features
        df_encoded = self.encode_categorical_features(df_clean)
        
        # Encode target variable
        df_final = self.encode_target_variable(df_encoded)
        
        # Prepare features and target
        X, y = self.prepare_features_and_target(df_final)
        
        # Split data
        X_train, X_test, y_train, y_test = self.split_data(X, y)
        
        # Scale features
        X_train_scaled, X_test_scaled = self.scale_features(X_train, X_test)
        
        print("=== Preprocessing Pipeline Completed ===")
        
        return X_train_scaled, X_test_scaled, y_train.values, y_test.valuesd, y_train.values, y_test.values
    
    def transform_new_data(self, age: int, skin_type: str, skin_concern: str) -> np.ndarray:
        """
        Transform new data point for prediction
        
        Args:
            age: User's age
            skin_type: User's skin type
            skin_concern: User's skin concern
            
        Returns:
            Transformed feature array
        """
        # Create DataFrame with new data
        new_data = pd.DataFrame({
            'Age': [age],
            'Skin_Type': [skin_type],
            'Skin_Concern': [skin_concern]
        })
        
        # Encode categorical features
        for col in ['Skin_Type', 'Skin_Concern']:
            if col in self.label_encoders:
                try:
                    new_data[col] = self.label_encoders[col].transform(new_data[col])
                except ValueError:
                    # Handle unseen categories
                    print(f"Warning: Unseen category '{new_data[col].iloc[0]}' in {col}")
                    new_data[col] = 0  # Default to first category
        
        # Scale features
        numerical_cols = new_data.select_dtypes(include=[np.number]).columns
        if len(numerical_cols) > 0:
            new_data[numerical_cols] = self.scaler.transform(new_data[numerical_cols])
        
        return new_data.values