import pandas as pd
import numpy as np
import os
from pathlib import Path
import joblib
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.decomposition import PCA
from xgboost import XGBClassifier

BASE_DIR = Path(__file__).resolve().parent.parent
DATA_PATH = BASE_DIR / 'Data' / 'arrhythmia.csv'
MODEL_DIR = BASE_DIR / 'models'
MODEL_PATH = MODEL_DIR / 'xgboost_pipeline.pkl'
ENCODER_PATH = MODEL_DIR / 'label_encoder.joblib'

def train():
    print("Loading data...")
    if not DATA_PATH.exists():
        print(f"Dataset not found at {DATA_PATH}. Skipping training.")
        return

    # Read data, treating '?' as NaN
    df = pd.read_csv(DATA_PATH, header=None, na_values=['?'])

    # Target is the last column
    X = df.iloc[:, :-1]
    y_raw = df.iloc[:, -1].astype(int)

    # Map non-contiguous UCI Arrhythmia classes (e.g., {1..10, 14..16}) to contiguous 0..K-1
    label_encoder = LabelEncoder()
    y = label_encoder.fit_transform(y_raw)

    # Define production-grade pipeline
    pipeline = Pipeline([
        ('imputer', SimpleImputer(strategy='median')),
        ('scaler', StandardScaler()),
        ('pca', PCA(n_components=0.95, random_state=42)), # Keep 95% variance
        ('classifier', XGBClassifier(
            objective='multi:softprob',
            eval_metric='mlogloss',
            n_estimators=150,
            max_depth=5,
            learning_rate=0.1,
            random_state=42
        ))
    ])

    print("Training XGBoost Pipeline (Imputer -> Scaler -> PCA -> XGBoost)...")
    pipeline.fit(X, y)

    # Save the pipeline bundle and label encoder
    os.makedirs(MODEL_DIR, exist_ok=True)
    joblib.dump({"pipeline": pipeline, "label_encoder": label_encoder}, MODEL_PATH)
    joblib.dump(label_encoder, ENCODER_PATH)
    print(f"Pipeline saved to {MODEL_PATH}")

if __name__ == '__main__':
    train()
