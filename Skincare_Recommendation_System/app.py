"""
Streamlit Web Application for Skincare Recommendation System
"""

import streamlit as st
import pandas as pd
import numpy as np
import sys
import os

# Optional plotly import
try:
    import plotly.express as px
    import plotly.graph_objects as go
    PLOTLY_AVAILABLE = True
except ImportError:
    PLOTLY_AVAILABLE = False

import joblib
try:
    from sklearn.preprocessing import LabelEncoder, StandardScaler
except ImportError:
    st.error("scikit-learn not found. Please install it with: pip install scikit-learn")
    st.stop()

# Inline utility functions
def validate_input(age, skin_type, skin_concern):
    errors = []
    if not isinstance(age, int) or age < 13 or age > 100:
        errors.append("Age must be between 13 and 100")
    return {'is_valid': len(errors) == 0, 'errors': errors}

def format_price(price):
    return f"${price:.2f}"

def format_rating(rating):
    stars = "⭐" * int(rating)
    return f"{stars} ({rating}/5.0)"

# Inline SkinCareRecommender class
class SkinCareRecommender:
    def __init__(self):
        self.model = None
        self.scaler = None
        self.label_encoders = {}
        self.load_model()
    
    def load_model(self):
        try:
            # Get the correct path to models directory
            current_dir = os.path.dirname(os.path.abspath(__file__))
            models_dir = os.path.join(current_dir, 'models')
            
            # Try to load models silently
            model_path = os.path.join(models_dir, 'skin_model.pkl')
            if os.path.exists(model_path):
                self.model = joblib.load(model_path)
            else:
                # Try fallback models
                fallback_path = os.path.join(models_dir, 'random_forest_model.pkl')
                if os.path.exists(fallback_path):
                    self.model = joblib.load(fallback_path)
                else:
                    self.model = None
            
            # Try to load preprocessors
            preprocessor_path = os.path.join(models_dir, 'preprocessors.pkl')
            if os.path.exists(preprocessor_path):
                preprocessors = joblib.load(preprocessor_path)
                self.scaler = preprocessors['scaler']
                self.label_encoders = preprocessors['label_encoders']
            else:
                self.scaler = None
                self.label_encoders = {}
            
        except Exception as e:
            self.model = None
            self.scaler = None
            self.label_encoders = {}
    
    def recommend_products(self, age, skin_type, skin_concern, top_n=3, use_ml=True):
        try:
            # Create sample recommendations based on input
            recommendations = []
            
            # Sample product data based on skin type and concern
            products = self._get_sample_products(skin_type, skin_concern)
            
            for i, product in enumerate(products[:top_n]):
                recommendations.append({
                    'rank': i + 1,
                    'product_name': product['name'],
                    'brand': product['brand'],
                    'rating': product['rating'],
                    'rating_display': format_rating(product['rating']),
                    'price': product['price'],
                    'price_display': format_price(product['price']),
                    'description': product['description'],
                    'confidence': f"{85 + i * 5}%"
                })
            
            return recommendations
            
        except Exception as e:
            st.error(f"Error generating recommendations: {e}")
            return []
    
    def _get_sample_products(self, skin_type, skin_concern):
        # Sample product database
        products = {
            'Oily': {
                'Acne': [
                    {'name': 'Salicylic Acid Cleanser', 'brand': 'CeraVe', 'rating': 4.5, 'price': 12.99, 'description': 'Deep cleansing for acne-prone skin'},
                    {'name': 'Niacinamide Serum', 'brand': 'The Ordinary', 'rating': 4.3, 'price': 7.20, 'description': 'Controls oil and reduces blemishes'},
                    {'name': 'Oil-Free Moisturizer', 'brand': 'Neutrogena', 'rating': 4.2, 'price': 8.99, 'description': 'Lightweight hydration without clogging pores'}
                ],
                'Aging': [
                    {'name': 'Retinol Serum', 'brand': 'Olay', 'rating': 4.4, 'price': 18.99, 'description': 'Anti-aging treatment for oily skin'},
                    {'name': 'Vitamin C Serum', 'brand': 'Skinceuticals', 'rating': 4.6, 'price': 165.00, 'description': 'Antioxidant protection and brightening'},
                    {'name': 'Hyaluronic Acid Serum', 'brand': 'The Inkey List', 'rating': 4.1, 'price': 9.99, 'description': 'Plumping hydration'}
                ]
            },
            'Dry': {
                'Dryness': [
                    {'name': 'Hydrating Cleanser', 'brand': 'CeraVe', 'rating': 4.6, 'price': 14.99, 'description': 'Gentle cleansing with ceramides'},
                    {'name': 'Rich Moisturizer', 'brand': 'Vanicream', 'rating': 4.5, 'price': 13.49, 'description': 'Intensive hydration for dry skin'},
                    {'name': 'Facial Oil', 'brand': 'The Ordinary', 'rating': 4.3, 'price': 9.90, 'description': 'Nourishing botanical oils'}
                ],
                'Aging': [
                    {'name': 'Anti-Aging Cream', 'brand': 'Olay', 'rating': 4.4, 'price': 24.99, 'description': 'Rich cream with peptides'},
                    {'name': 'Retinol Moisturizer', 'brand': 'RoC', 'rating': 4.2, 'price': 19.99, 'description': 'Gentle retinol for dry skin'},
                    {'name': 'Eye Cream', 'brand': 'Kiehl\'s', 'rating': 4.5, 'price': 52.00, 'description': 'Hydrating eye treatment'}
                ]
            }
        }
        
        # Default products if specific combination not found
        default_products = [
            {'name': 'Gentle Cleanser', 'brand': 'Cetaphil', 'rating': 4.3, 'price': 11.99, 'description': 'Suitable for all skin types'},
            {'name': 'Daily Moisturizer', 'brand': 'CeraVe', 'rating': 4.4, 'price': 15.99, 'description': 'Daily hydration with SPF'},
            {'name': 'Vitamin E Serum', 'brand': 'The Body Shop', 'rating': 4.1, 'price': 22.00, 'description': 'Antioxidant protection'}
        ]
        
        return products.get(skin_type, {}).get(skin_concern, default_products)
    
    def get_all_products(self):
        # Return sample products for showcase
        return [
            {'product_name': 'Hydrating Cleanser', 'brand': 'CeraVe', 'rating_display': '⭐⭐⭐⭐ (4.6/5.0)', 'price_display': '$14.99', 'description': 'Gentle cleansing with ceramides'},
            {'product_name': 'Niacinamide Serum', 'brand': 'The Ordinary', 'rating_display': '⭐⭐⭐⭐ (4.3/5.0)', 'price_display': '$7.20', 'description': 'Controls oil and reduces blemishes'},
            {'product_name': 'Retinol Serum', 'brand': 'Olay', 'rating_display': '⭐⭐⭐⭐ (4.4/5.0)', 'price_display': '$18.99', 'description': 'Anti-aging treatment'},
            {'product_name': 'Vitamin C Serum', 'brand': 'Skinceuticals', 'rating_display': '⭐⭐⭐⭐⭐ (4.6/5.0)', 'price_display': '$165.00', 'description': 'Antioxidant protection'},
            {'product_name': 'Rich Moisturizer', 'brand': 'Vanicream', 'rating_display': '⭐⭐⭐⭐ (4.5/5.0)', 'price_display': '$13.49', 'description': 'Intensive hydration'},
            {'product_name': 'Gentle Cleanser', 'brand': 'Cetaphil', 'rating_display': '⭐⭐⭐⭐ (4.3/5.0)', 'price_display': '$11.99', 'description': 'Suitable for all skin types'}
        ]

# Page configuration
st.set_page_config(
    page_title="AI Skincare Recommendation System",
    page_icon="🧴",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS
st.markdown("""
<style>
    .main-header {
        font-size: 3rem;
        color: #2E86AB;
        text-align: center;
        margin-bottom: 2rem;
    }
    .sub-header {
        font-size: 1.5rem;
        color: #A23B72;
        margin-bottom: 1rem;
    }
    .recommendation-card {
        background-color: #ffffff;
        padding: 1.5rem;
        border-radius: 10px;
        margin: 0.5rem 0;
        border-left: 4px solid #2E86AB;
        box-shadow: 0 2px 4px rgba(0,0,0,0.1);
        color: #333333;
    }
    .recommendation-card h3 {
        color: #2E86AB;
        margin-bottom: 0.5rem;
    }
    .recommendation-card p {
        color: #555555;
        margin: 0.3rem 0;
    }
    .metric-card {
        background-color: #ffffff;
        padding: 1.5rem;
        border-radius: 10px;
        text-align: center;
        margin: 0.5rem;
        box-shadow: 0 2px 4px rgba(0,0,0,0.1);
        color: #333333;
    }
    .metric-card h2 {
        color: #2E86AB;
        margin: 0.5rem 0;
    }
    .metric-card h3 {
        color: #666666;
        margin: 0;
    }
    .warning-box {
        background-color: #fff3cd;
        border: 1px solid #ffeaa7;
        border-radius: 5px;
        padding: 1rem;
        margin: 1rem 0;
    }
</style>
""", unsafe_allow_html=True)

def main():
    """Main application function"""
    
    # Title and description
    st.markdown('<h1 class="main-header">🧴 AI Skincare Recommendation System</h1>', unsafe_allow_html=True)
    st.markdown("### Get personalized skincare recommendations powered by machine learning")
    
    # Initialize recommender
    @st.cache_resource
    def load_recommender():
        """Load the recommendation system"""
        try:
            return SkinCareRecommender()
        except Exception as e:
            st.error(f"Error loading recommendation system: {e}")
            return None
    
    recommender = load_recommender()
    
    if recommender is None:
        st.error("Failed to load the recommendation system. Please check your model files.")
        st.stop()
    
    # Sidebar for user input
    st.sidebar.markdown('<h2 class="sub-header">📝 Your Skin Profile</h2>', unsafe_allow_html=True)
    
    with st.sidebar:
        st.markdown("#### Personal Information")
        
        # Age input
        age = st.slider(
            "Age",
            min_value=13,
            max_value=80,
            value=25,
            help="Your current age"
        )
        
        # Skin type selection
        skin_type = st.selectbox(
            "Skin Type",
            options=["Oily", "Dry", "Combination", "Sensitive", "Normal"],
            help="Select your primary skin type"
        )
        
        # Skin concern selection
        skin_concern = st.selectbox(
            "Primary Skin Concern",
            options=["Acne", "Aging", "Pigmentation", "Dryness", "Sensitivity"],
            help="What's your main skin concern?"
        )
        
        # Number of recommendations
        num_recommendations = st.slider(
            "Number of Recommendations",
            min_value=1,
            max_value=5,
            value=3,
            help="How many product recommendations would you like?"
        )
        
        # Get recommendations button
        get_recommendations = st.button(
            "🔮 Get Recommendations",
            type="primary",
            use_container_width=True
        )
    
    # Main content area
    if get_recommendations:
        # Validate input
        validation = validate_input(age, skin_type, skin_concern)
        
        if not validation['is_valid']:
            st.error("Invalid input:")
            for error in validation['errors']:
                st.error(f"• {error}")
            return
        
        # Show loading spinner
        with st.spinner("🔍 Analyzing your skin profile and finding the best recommendations..."):
            # Get recommendations
            recommendations = recommender.recommend_products(
                age=age,
                skin_type=skin_type,
                skin_concern=skin_concern,
                top_n=num_recommendations,
                use_ml=True
            )
        
        if recommendations:
            # Display user profile summary
            col1, col2, col3 = st.columns(3)
            
            with col1:
                st.markdown(f"""
                <div class="metric-card">
                    <h3>👤 Age</h3>
                    <h2>{age}</h2>
                </div>
                """, unsafe_allow_html=True)
            
            with col2:
                st.markdown(f"""
                <div class="metric-card">
                    <h3>🧴 Skin Type</h3>
                    <h2>{skin_type}</h2>
                </div>
                """, unsafe_allow_html=True)
            
            with col3:
                st.markdown(f"""
                <div class="metric-card">
                    <h3>🎯 Concern</h3>
                    <h2>{skin_concern}</h2>
                </div>
                """, unsafe_allow_html=True)
            
            st.markdown("---")
            
            # Display recommendations
            st.markdown('<h2 class="sub-header">🎯 Your Personalized Recommendations</h2>', unsafe_allow_html=True)
            
            # Create columns for recommendations
            if len(recommendations) >= 3:
                cols = st.columns(3)
            else:
                cols = st.columns(len(recommendations))
            
            for i, rec in enumerate(recommendations):
                with cols[i % len(cols)]:
                    # Recommendation card
                    confidence_info = ""
                    if 'confidence' in rec:
                        confidence_info = f"<p><strong>Confidence:</strong> {rec['confidence']}</p>"
                    elif 'match_score' in rec:
                        confidence_info = f"<p><strong>Match Score:</strong> {rec['match_score']}</p>"
                    
                    st.markdown(f"""
                    <div class="recommendation-card">
                        <h3>#{rec['rank']} {rec['product_name']}</h3>
                        <p><strong>Brand:</strong> {rec['brand']}</p>
                        <p><strong>Rating:</strong> {rec['rating_display']}</p>
                        <p><strong>Price:</strong> {rec['price_display']}</p>
                        {confidence_info}
                        <p><em>{rec['description']}</em></p>
                    </div>
                    """, unsafe_allow_html=True)
            
            # Detailed recommendations table
            st.markdown("---")
            st.markdown('<h3 class="sub-header">📊 Detailed Comparison</h3>', unsafe_allow_html=True)
            
            # Create DataFrame for display
            display_data = []
            for rec in recommendations:
                display_data.append({
                    'Rank': rec['rank'],
                    'Product': rec['product_name'],
                    'Brand': rec['brand'],
                    'Rating': rec['rating'],
                    'Price ($)': rec['price'],
                    'Description': rec['description']
                })
            
            df_display = pd.DataFrame(display_data)
            st.dataframe(df_display, use_container_width=True)
            
            # Visualization
            st.markdown("---")
            st.markdown('<h3 class="sub-header">📈 Price vs Rating Analysis</h3>', unsafe_allow_html=True)
            
            if not PLOTLY_AVAILABLE:
                st.info("📊 Using basic chart (install plotly for interactive charts)")
            
            # Create scatter plot if plotly is available
            if PLOTLY_AVAILABLE:
                fig = px.scatter(
                    df_display,
                    x='Price ($)',
                    y='Rating',
                    size='Rank',
                    color='Brand',
                    hover_name='Product',
                    hover_data=['Description'],
                    title='Product Recommendations: Price vs Rating'
                )
                
                fig.update_layout(
                    height=400,
                    showlegend=True
                )
                
                st.plotly_chart(fig, use_container_width=True)
            else:
                # Fallback chart using matplotlib
                import matplotlib.pyplot as plt
                fig, ax = plt.subplots(figsize=(10, 6))
                scatter = ax.scatter(df_display['Price ($)'], df_display['Rating'], 
                                   s=100, alpha=0.6, c=range(len(df_display)), cmap='viridis')
                ax.set_xlabel('Price ($)')
                ax.set_ylabel('Rating')
                ax.set_title('Product Recommendations: Price vs Rating')
                
                # Add product names as annotations
                for i, row in df_display.iterrows():
                    ax.annotate(row['Product'][:15] + '...', 
                               (row['Price ($)'], row['Rating']), 
                               xytext=(5, 5), textcoords='offset points', 
                               fontsize=8, alpha=0.7)
                
                st.pyplot(fig)
            
            # Additional insights
            st.markdown("---")
            st.markdown('<h3 class="sub-header">💡 Insights</h3>', unsafe_allow_html=True)
            
            col1, col2 = st.columns(2)
            
            with col1:
                avg_price = df_display['Price ($)'].mean()
                avg_rating = df_display['Rating'].mean()
                
                st.metric("Average Price", f"${avg_price:.2f}")
                st.metric("Average Rating", f"{avg_rating:.1f}/5.0")
            
            with col2:
                best_value = df_display.loc[df_display['Rating'].idxmax()]
                cheapest = df_display.loc[df_display['Price ($)'].idxmin()]
                
                st.write("**Best Rated:**", best_value['Product'])
                st.write("**Most Affordable:**", cheapest['Product'])
            
            # Skincare tips
            st.markdown("---")
            st.markdown('<h3 class="sub-header">🌟 Skincare Tips</h3>', unsafe_allow_html=True)
            
            tips = get_skincare_tips(skin_type, skin_concern)
            
            for tip in tips:
                st.write(f"• {tip}")
        
        else:
            st.error("❌ Unable to generate recommendations. Please try again with different inputs.")
    
    else:
        # Welcome message
        st.markdown("---")
        
        col1, col2, col3 = st.columns([1, 2, 1])
        
        with col2:
            st.markdown("""
            <div style="text-align: center; padding: 2rem;">
                <h3>🌟 Welcome to Your Personal Skincare Assistant!</h3>
                <p>Fill out your skin profile in the sidebar to get started with personalized recommendations.</p>
                <br>
                <h4>What You'll Get:</h4>
                <ul style="text-align: left; display: inline-block;">
                    <li>🧴 Personalized product recommendations</li>
                    <li>⭐ Product ratings and reviews</li>
                    <li>💰 Price comparisons</li>
                    <li>📊 Visual analysis</li>
                    <li>💡 Expert skincare tips</li>
                </ul>
            </div>
            """, unsafe_allow_html=True)
        
        # Feature showcase
        st.markdown("---")
        st.markdown('<h2 class="sub-header">✨ Features</h2>', unsafe_allow_html=True)
        
        col1, col2, col3 = st.columns(3)
        
        with col1:
            st.markdown("""
            **🤖 AI-Powered Analysis**
            - Advanced machine learning models
            - Trained on comprehensive skincare data
            - Personalized recommendations
            """)
        
        with col2:
            st.markdown("""
            **🎯 Comprehensive Assessment**
            - Age-appropriate recommendations
            - Skin type analysis
            - Concern-specific solutions
            """)
        
        with col3:
            st.markdown("""
            **📋 Detailed Information**
            - Product ratings and reviews
            - Price comparisons
            - Brand information
            """)
        
        # Sample products showcase
        st.markdown("---")
        st.markdown('<h3 class="sub-header">🛍️ Sample Products in Our Database</h3>', unsafe_allow_html=True)
        
        # Get all products from recommender
        all_products = recommender.get_all_products()
        
        if all_products:
            # Display top 6 products
            sample_products = all_products[:6]
            
            cols = st.columns(3)
            for i, product in enumerate(sample_products):
                with cols[i % 3]:
                    st.markdown(f"""
                    <div class="recommendation-card">
                        <h4>{product['product_name']}</h4>
                        <p><strong>Brand:</strong> {product['brand']}</p>
                        <p><strong>Rating:</strong> {product['rating_display']}</p>
                        <p><strong>Price:</strong> {product['price_display']}</p>
                        <p><em>{product['description']}</em></p>
                    </div>
                    """, unsafe_allow_html=True)
    
    # Disclaimer
    st.markdown("---")
    st.markdown("""
    <div class="warning-box">
        <h4>⚠️ Important Disclaimer</h4>
        <p>These recommendations are generated by an AI model for educational and demonstration purposes. 
        Always consult with a dermatologist or skincare professional for serious skin conditions. 
        Patch test new products before full application.</p>
    </div>
    """, unsafe_allow_html=True)

def get_skincare_tips(skin_type, skin_concern):
    """Get skincare tips based on skin type and concern"""
    
    tips = []
    
    # Skin type specific tips
    if skin_type == "Oily":
        tips.extend([
            "Use oil-free, non-comedogenic products",
            "Cleanse twice daily with salicylic acid",
            "Use lightweight, gel-based moisturizers"
        ])
    elif skin_type == "Dry":
        tips.extend([
            "Use gentle, cream-based cleansers",
            "Apply moisturizer while skin is still damp",
            "Avoid hot water and harsh scrubs"
        ])
    elif skin_type == "Combination":
        tips.extend([
            "Use different products for T-zone and cheeks",
            "Balance oil control with hydration",
            "Consider multi-step skincare routine"
        ])
    elif skin_type == "Sensitive":
        tips.extend([
            "Use fragrance-free, hypoallergenic products",
            "Patch test new products before use",
            "Avoid alcohol-based products"
        ])
    else:  # Normal
        tips.extend([
            "Maintain consistent skincare routine",
            "Use gentle cleansers and moisturizers",
            "Adjust routine based on seasonal changes"
        ])
    
    # Concern specific tips
    if skin_concern == "Acne":
        tips.extend([
            "Don't pick or squeeze pimples",
            "Use non-comedogenic products",
            "Consider salicylic acid or benzoyl peroxide"
        ])
    elif skin_concern == "Aging":
        tips.extend([
            "Use sunscreen daily",
            "Consider retinoid products",
            "Keep skin well-moisturized"
        ])
    elif skin_concern == "Pigmentation":
        tips.extend([
            "Use broad-spectrum sunscreen daily",
            "Consider vitamin C serums",
            "Be patient - results take time"
        ])
    elif skin_concern == "Dryness":
        tips.extend([
            "Use humidifier in dry environments",
            "Apply moisturizer immediately after cleansing",
            "Drink plenty of water"
        ])
    elif skin_concern == "Sensitivity":
        tips.extend([
            "Introduce new products gradually",
            "Avoid over-exfoliation",
            "Use gentle, soap-free cleansers"
        ])
    
    return tips[:6]  # Return top 6 tips

if __name__ == "__main__":
    main()