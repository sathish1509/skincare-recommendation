"""
Utility functions for the Skincare Recommendation System
"""

import joblib
import os
import pandas as pd
import numpy as np
from typing import Any, Dict, List, Optional

def save_model(model: Any, filepath: str) -> None:
    """
    Save a trained model to disk using joblib
    
    Args:
        model: Trained machine learning model
        filepath: Path where to save the model
    """
    try:
        # Create directory if it doesn't exist
        os.makedirs(os.path.dirname(filepath), exist_ok=True)
        
        # Save the model
        joblib.dump(model, filepath)
        print(f"Model saved successfully to {filepath}")
        
    except Exception as e:
        print(f"Error saving model: {str(e)}")

def load_model(filepath: str) -> Any:
    """
    Load a trained model from disk
    
    Args:
        filepath: Path to the saved model
        
    Returns:
        Loaded machine learning model
    """
    try:
        if not os.path.exists(filepath):
            raise FileNotFoundError(f"Model file not found: {filepath}")
            
        model = joblib.load(filepath)
        print(f"Model loaded successfully from {filepath}")
        return model
        
    except Exception as e:
        print(f"Error loading model: {str(e)}")
        return None

def create_sample_data(n_samples: int = 1000) -> pd.DataFrame:
    """
    Create sample skincare dataset for testing purposes
    
    Args:
        n_samples: Number of samples to generate
        
    Returns:
        DataFrame with sample skincare data
    """
    np.random.seed(42)
    
    # Define possible values
    ages = np.random.randint(18, 65, n_samples)
    skin_types = np.random.choice(['Oily', 'Dry', 'Combination', 'Sensitive', 'Normal'], n_samples)
    skin_concerns = np.random.choice(['Acne', 'Aging', 'Pigmentation', 'Dryness', 'Sensitivity'], n_samples)
    
    # Sample products for each concern
    products = {
        'Acne': ['Salicylic Acid Cleanser', 'Benzoyl Peroxide Treatment', 'Tea Tree Oil Serum'],
        'Aging': ['Retinol Cream', 'Vitamin C Serum', 'Hyaluronic Acid Moisturizer'],
        'Pigmentation': ['Niacinamide Serum', 'Vitamin C Brightening Cream', 'Alpha Arbutin Treatment'],
        'Dryness': ['Ceramide Moisturizer', 'Hyaluronic Acid Serum', 'Squalane Oil'],
        'Sensitivity': ['Gentle Cleanser', 'Aloe Vera Gel', 'Fragrance-Free Moisturizer']
    }
    
    brands = ['CeraVe', 'The Ordinary', 'Neutrogena', 'La Roche-Posay', 'Olay', 'Clinique']
    
    # Generate data
    data = []
    for i in range(n_samples):
        concern = skin_concerns[i]
        product = np.random.choice(products[concern])
        brand = np.random.choice(brands)
        rating = np.random.uniform(3.5, 5.0)
        price = np.random.uniform(10, 100)
        
        data.append({
            'Age': ages[i],
            'Skin_Type': skin_types[i],
            'Skin_Concern': concern,
            'Product_Name': product,
            'Brand': brand,
            'Rating': round(rating, 1),
            'Price': round(price, 2)
        })
    
    return pd.DataFrame(data)

def validate_input(age: int, skin_type: str, skin_concern: str) -> Dict[str, Any]:
    """
    Validate user input for recommendation
    
    Args:
        age: User's age
        skin_type: User's skin type
        skin_concern: User's skin concern
        
    Returns:
        Dictionary with validation results
    """
    errors = []
    
    # Validate age
    if not isinstance(age, int) or age < 13 or age > 100:
        errors.append("Age must be between 13 and 100")
    
    # Validate skin type
    valid_skin_types = ['Oily', 'Dry', 'Combination', 'Sensitive', 'Normal']
    if skin_type not in valid_skin_types:
        errors.append(f"Skin type must be one of: {', '.join(valid_skin_types)}")
    
    # Validate skin concern
    valid_concerns = ['Acne', 'Aging', 'Pigmentation', 'Dryness', 'Sensitivity']
    if skin_concern not in valid_concerns:
        errors.append(f"Skin concern must be one of: {', '.join(valid_concerns)}")
    
    return {
        'is_valid': len(errors) == 0,
        'errors': errors
    }

def format_price(price: float) -> str:
    """
    Format price for display
    
    Args:
        price: Price value
        
    Returns:
        Formatted price string
    """
    return f"${price:.2f}"

def format_rating(rating: float) -> str:
    """
    Format rating for display
    
    Args:
        rating: Rating value
        
    Returns:
        Formatted rating string with stars
    """
    stars = "⭐" * int(rating)
    return f"{stars} ({rating}/5.0)"

def get_project_root() -> str:
    """
    Get the project root directory
    
    Returns:
        Path to project root
    """
    current_dir = os.path.dirname(os.path.abspath(__file__))
    return os.path.dirname(current_dir)

def ensure_directory_exists(filepath: str) -> None:
    """
    Ensure that the directory for a given filepath exists
    
    Args:
        filepath: Path to file
    """
    directory = os.path.dirname(filepath)
    if directory and not os.path.exists(directory):
        os.makedirs(directory, exist_ok=True)