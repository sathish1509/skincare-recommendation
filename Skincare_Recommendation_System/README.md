# Skincare Recommendation System

A machine learning-powered skincare recommendation system built with Streamlit.

## Project Structure

```
Skincare_Recommendation_System/
├── app.py                    # Main Streamlit application
├── requirements.txt          # Python dependencies
├── README.md                # Project documentation
├── .gitignore               # Git ignore rules
│
├── data/                    # Dataset storage
│   ├── raw/                 # Original datasets
│   └── processed/           # Cleaned/processed datasets
│
├── models/                  # ML models and training scripts
│   ├── model_logistic.py    # Logistic regression training
│   ├── model_randomforest.py # Random forest training
│   ├── model_xgboost.py     # XGBoost training
│   └── *.pkl               # Trained model files
│
├── src/                     # Source code modules
│   ├── data_preprocessing.py # Data cleaning utilities
│   ├── model_training.py    # Model training utilities
│   ├── model_evaluation.py  # Model evaluation utilities
│   ├── recommend.py         # Recommendation engine
│   └── utils.py            # Helper functions
│
└── notebooks/              # Jupyter notebooks for analysis
    ├── 01_data_cleaning.ipynb
    ├── 02_model_training.ipynb
    └── 03_model_selection_fixed.ipynb
```

## Quick Start

1. Install dependencies:
   ```bash
   pip install -r requirements.txt
   ```

2. Train models:
   ```bash
   python models/model_randomforest.py
   ```

3. Run the app:
   ```bash
   streamlit run app.py
   ```

## Features

- **Multi-Model Support**: Logistic Regression, Random Forest, XGBoost
- **Interactive Web Interface**: Built with Streamlit
- **Data Pipeline**: Automated preprocessing and model training
- **Recommendation Engine**: Personalized skincare product suggestions