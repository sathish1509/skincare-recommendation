"""
Recommendation engine for the Skincare Recommendation System
Provides personalized product recommendations based on user profile
"""

import numpy as np
import pandas as pd
from typing import List, Dict, Any, Tuple
import os
import joblib, validate_input, format_price, format_rating

class SkinCareRecommender:
    """
    Main recommendation engine class
    """
    
    def __init__(self):
        self.model = None
        self.preprocessor = None
        self.product_database = None
        self.model_path = 'models/skin_model.pkl'
        self.load_model()
        self.create_product_database()
    
    def load_model(self) -> None:
        """
        Load the best trained model
        """
        project_root = get_project_root()
        full_path = os.path.join(project_root, self.model_path)
        
        self.model = joblib.load(full_path)
        
        if self.model is None:
            print("Warning: Best model not found. Using fallback recommendation logic.")
    
    def create_product_database(self) -> None:
        """
        Create a comprehensive product database for recommendations
        """
        self.product_database = {
            # Acne products
            'Salicylic Acid Cleanser': {
                'brand': 'CeraVe',
                'rating': 4.5,
                'price': 12.99,
                'skin_types': ['Oily', 'Combination'],
                'concerns': ['Acne'],
                'description': 'Gentle foaming cleanser with salicylic acid to unclog pores'
            },
            'Benzoyl Peroxide Treatment': {
                'brand': 'Neutrogena',
                'rating': 4.2,
                'price': 8.99,
                'skin_types': ['Oily', 'Combination'],
                'concerns': ['Acne'],
                'description': 'Spot treatment for acne-prone skin'
            },
            'Tea Tree Oil Serum': {
                'brand': 'The Ordinary',
                'rating': 4.0,
                'price': 7.90,
                'skin_types': ['Oily', 'Combination'],
                'concerns': ['Acne'],
                'description': 'Natural antibacterial serum for blemish-prone skin'
            },
            
            # Anti-aging products
            'Retinol Cream': {
                'brand': 'Olay',
                'rating': 4.6,
                'price': 24.99,
                'skin_types': ['Normal', 'Dry', 'Combination'],
                'concerns': ['Aging'],
                'description': 'Anti-aging night cream with retinol'
            },
            'Vitamin C Serum': {
                'brand': 'La Roche-Posay',
                'rating': 4.7,
                'price': 39.99,
                'skin_types': ['All'],
                'concerns': ['Aging', 'Pigmentation'],
                'description': 'Brightening serum with 20% Vitamin C'
            },
            'Hyaluronic Acid Moisturizer': {
                'brand': 'Clinique',
                'rating': 4.4,
                'price': 32.00,
                'skin_types': ['All'],
                'concerns': ['Aging', 'Dryness'],
                'description': 'Intensive hydrating moisturizer'
            },
            
            # Pigmentation products
            'Niacinamide Serum': {
                'brand': 'The Ordinary',
                'rating': 4.3,
                'price': 6.90,
                'skin_types': ['All'],
                'concerns': ['Pigmentation', 'Acne'],
                'description': '10% Niacinamide + 1% Zinc serum'
            },
            'Vitamin C Brightening Cream': {
                'brand': 'Olay',
                'rating': 4.1,
                'price': 18.99,
                'skin_types': ['Normal', 'Dry'],
                'concerns': ['Pigmentation'],
                'description': 'Daily brightening moisturizer'
            },
            'Alpha Arbutin Treatment': {
                'brand': 'The Ordinary',
                'rating': 4.2,
                'price': 8.90,
                'skin_types': ['All'],
                'concerns': ['Pigmentation'],
                'description': 'Targeted pigmentation treatment'
            },
            
            # Dryness products
            'Ceramide Moisturizer': {
                'brand': 'CeraVe',
                'rating': 4.8,
                'price': 16.99,
                'skin_types': ['Dry', 'Sensitive'],
                'concerns': ['Dryness'],
                'description': 'Rich moisturizer with essential ceramides'
            },
            'Hyaluronic Acid Serum': {
                'brand': 'The Ordinary',
                'rating': 4.5,
                'price': 7.90,
                'skin_types': ['All'],
                'concerns': ['Dryness', 'Aging'],
                'description': 'Intense hydration serum'
            },
            'Squalane Oil': {
                'brand': 'The Ordinary',
                'rating': 4.3,
                'price': 9.90,
                'skin_types': ['Dry', 'Normal'],
                'concerns': ['Dryness'],
                'description': 'Lightweight hydrating facial oil'
            },
            
            # Sensitive skin products
            'Gentle Cleanser': {
                'brand': 'Cetaphil',
                'rating': 4.6,
                'price': 11.99,
                'skin_types': ['Sensitive', 'Dry'],
                'concerns': ['Sensitivity'],
                'description': 'Gentle, non-foaming cleanser'
            },
            'Aloe Vera Gel': {
                'brand': 'Nature Republic',
                'rating': 4.4,
                'price': 8.99,
                'skin_types': ['Sensitive', 'All'],
                'concerns': ['Sensitivity'],
                'description': 'Soothing and calming gel'
            },
            'Fragrance-Free Moisturizer': {
                'brand': 'Vanicream',
                'rating': 4.5,
                'price': 13.99,
                'skin_types': ['Sensitive'],
                'concerns': ['Sensitivity', 'Dryness'],
                'description': 'Gentle moisturizer for sensitive skin'
            }
        }
    
    def get_rule_based_recommendations(self, age: int, skin_type: str, 
                                     skin_concern: str, top_n: int = 3) -> List[Dict[str, Any]]:
        """
        Get recommendations using rule-based logic (fallback method)
        
        Args:
            age: User's age
            skin_type: User's skin type
            skin_concern: User's skin concern
            top_n: Number of recommendations to return
            
        Returns:
            List of recommended products
        """
        recommendations = []
        
        # Filter products based on skin type and concern
        for product_name, product_info in self.product_database.items():
            # Check if product matches skin concern
            if skin_concern in product_info['concerns']:
                # Check if product is suitable for skin type
                if skin_type in product_info['skin_types'] or 'All' in product_info['skin_types']:
                    recommendations.append({
                        'product_name': product_name,
                        'brand': product_info['brand'],
                        'rating': product_info['rating'],
                        'price': product_info['price'],
                        'description': product_info['description'],
                        'match_score': self.calculate_match_score(age, skin_type, skin_concern, product_info)
                    })
        
        # Sort by match score and rating
        recommendations.sort(key=lambda x: (x['match_score'], x['rating']), reverse=True)
        
        return recommendations[:top_n]
    
    def calculate_match_score(self, age: int, skin_type: str, skin_concern: str, 
                            product_info: Dict[str, Any]) -> float:
        """
        Calculate how well a product matches user profile
        
        Args:
            age: User's age
            skin_type: User's skin type
            skin_concern: User's skin concern
            product_info: Product information
            
        Returns:
            Match score (0-1)
        """
        score = 0.0
        
        # Base score for concern match
        if skin_concern in product_info['concerns']:
            score += 0.5
        
        # Bonus for skin type match
        if skin_type in product_info['skin_types'] or 'All' in product_info['skin_types']:
            score += 0.3
        
        # Age-based adjustments
        if age < 25:
            # Younger users might prefer gentler, affordable products
            if product_info['price'] < 15:
                score += 0.1
        elif age > 40:
            # Older users might prefer premium anti-aging products
            if 'Aging' in product_info['concerns'] and product_info['price'] > 20:
                score += 0.1
        
        # Rating bonus
        score += (product_info['rating'] - 4.0) * 0.1
        
        return min(score, 1.0)
    
    def get_ml_recommendations(self, age: int, skin_type: str, skin_concern: str, 
                             top_n: int = 3) -> List[Dict[str, Any]]:
        """
        Get recommendations using trained ML model
        
        Args:
            age: User's age
            skin_type: User's skin type
            skin_concern: User's skin concern
            top_n: Number of recommendations to return
            
        Returns:
            List of recommended products
        """
        if self.model is None or self.preprocessor is None:
            print("ML model not available, using rule-based recommendations")
            return self.get_rule_based_recommendations(age, skin_type, skin_concern, top_n)
        
        try:
            # Transform input data
            X_new = self.preprocessor.transform_new_data(age, skin_type, skin_concern)
            
            # Get prediction probabilities
            if hasattr(self.model, 'predict_proba'):
                probabilities = self.model.predict_proba(X_new)[0]
                
                # Get top predictions
                top_indices = np.argsort(probabilities)[-top_n:][::-1]
                
                # Convert predictions to product recommendations
                recommendations = []
                for idx in top_indices:
                    product_name = self.preprocessor.label_encoders['Product_Name'].inverse_transform([idx])[0]
                    
                    if product_name in self.product_database:
                        product_info = self.product_database[product_name]
                        recommendations.append({
                            'product_name': product_name,
                            'brand': product_info['brand'],
                            'rating': product_info['rating'],
                            'price': product_info['price'],
                            'description': product_info['description'],
                            'confidence': probabilities[idx]
                        })
                
                return recommendations
            else:
                # Fallback to single prediction
                prediction = self.model.predict(X_new)[0]
                product_name = self.preprocessor.label_encoders['Product_Name'].inverse_transform([prediction])[0]
                
                if product_name in self.product_database:
                    product_info = self.product_database[product_name]
                    return [{
                        'product_name': product_name,
                        'brand': product_info['brand'],
                        'rating': product_info['rating'],
                        'price': product_info['price'],
                        'description': product_info['description'],
                        'confidence': 1.0
                    }]
        
        except Exception as e:
            print(f"Error in ML prediction: {str(e)}")
            return self.get_rule_based_recommendations(age, skin_type, skin_concern, top_n)
        
        return []
    
    def recommend_products(self, age: int, skin_type: str, skin_concern: str, 
                          top_n: int = 3, use_ml: bool = True) -> List[Dict[str, Any]]:
        """
        Main recommendation function
        
        Args:
            age: User's age
            skin_type: User's skin type
            skin_concern: User's skin concern
            top_n: Number of recommendations to return
            use_ml: Whether to use ML model (if available)
            
        Returns:
            List of recommended products
        """
        # Validate input
        validation = validate_input(age, skin_type, skin_concern)
        if not validation['is_valid']:
            print("Invalid input:")
            for error in validation['errors']:
                print(f"  - {error}")
            return []
        
        print(f"Getting recommendations for:")
        print(f"  Age: {age}")
        print(f"  Skin Type: {skin_type}")
        print(f"  Skin Concern: {skin_concern}")
        
        # Get recommendations
        if use_ml and self.model is not None:
            recommendations = self.get_ml_recommendations(age, skin_type, skin_concern, top_n)
        else:
            recommendations = self.get_rule_based_recommendations(age, skin_type, skin_concern, top_n)
        
        # Format recommendations for display
        formatted_recommendations = []
        for i, rec in enumerate(recommendations, 1):
            formatted_rec = {
                'rank': i,
                'product_name': rec['product_name'],
                'brand': rec['brand'],
                'rating_display': format_rating(rec['rating']),
                'price_display': format_price(rec['price']),
                'description': rec['description'],
                'rating': rec['rating'],
                'price': rec['price']
            }
            
            if 'confidence' in rec:
                formatted_rec['confidence'] = f"{rec['confidence']:.2%}"
            elif 'match_score' in rec:
                formatted_rec['match_score'] = f"{rec['match_score']:.2f}"
            
            formatted_recommendations.append(formatted_rec)
        
        return formatted_recommendations
    
    def get_product_details(self, product_name: str) -> Dict[str, Any]:
        """
        Get detailed information about a specific product
        
        Args:
            product_name: Name of the product
            
        Returns:
            Product details dictionary
        """
        if product_name in self.product_database:
            product_info = self.product_database[product_name]
            return {
                'product_name': product_name,
                'brand': product_info['brand'],
                'rating': product_info['rating'],
                'price': product_info['price'],
                'description': product_info['description'],
                'suitable_skin_types': product_info['skin_types'],
                'addresses_concerns': product_info['concerns'],
                'rating_display': format_rating(product_info['rating']),
                'price_display': format_price(product_info['price'])
            }
        else:
            return {'error': 'Product not found in database'}
    
    def get_all_products(self) -> List[Dict[str, Any]]:
        """
        Get all products in the database
        
        Returns:
            List of all products
        """
        all_products = []
        for product_name, product_info in self.product_database.items():
            all_products.append({
                'product_name': product_name,
                'brand': product_info['brand'],
                'rating': product_info['rating'],
                'price': product_info['price'],
                'description': product_info['description'],
                'rating_display': format_rating(product_info['rating']),
                'price_display': format_price(product_info['price'])
            })
        
        return sorted(all_products, key=lambda x: x['rating'], reverse=True)

def main():
    """
    Main function to test the recommendation engine
    """
    recommender = SkinCareRecommender()
    
    # Test recommendations
    test_cases = [
        (25, 'Oily', 'Acne'),
        (35, 'Dry', 'Aging'),
        (28, 'Sensitive', 'Sensitivity')
    ]
    
    for age, skin_type, concern in test_cases:
        print(f"\n=== Test Case: Age {age}, {skin_type} skin, {concern} ===")
        recommendations = recommender.recommend_products(age, skin_type, concern)
        
        for rec in recommendations:
            print(f"{rec['rank']}. {rec['product_name']} by {rec['brand']}")
            print(f"   Rating: {rec['rating_display']}")
            print(f"   Price: {rec['price_display']}")
            print(f"   {rec['description']}")

if __name__ == "__main__":
    main()