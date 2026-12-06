import os
import pathlib

BASE_DIR = pathlib.Path(__file__).parent.parent
DATA_DIR = os.path.join(BASE_DIR, "data")
RAW_DATA_PATH = os.path.join(DATA_DIR, "raw", "Loan Prediction Dataset.csv")
PROCESSED_DATA_PATH = os.path.join(DATA_DIR, "processed", "loan_processed.parquet")
MODEL_OUTPUT_PATH = os.path.join(BASE_DIR, "models", "loan_prediction_model")

NUMERICAL_COLS = ['ApplicantIncome', 'CoapplicantIncome', 'LoanAmount', 'Loan_Amount_Term']
CATEGORICAL_COLS = ['Gender', 'Married', 'Dependents', 'Self_Employed', 'Credit_History', 'Education', 'Property_Area']
