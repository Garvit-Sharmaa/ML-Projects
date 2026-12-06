import os
import sys
import pathlib
from pyspark.sql import SparkSession
import pyspark.sql.functions as F

# Add project root to sys.path
sys.path.append(str(pathlib.Path(__file__).parent.parent.parent))

from src.config import RAW_DATA_PATH, PROCESSED_DATA_PATH, NUMERICAL_COLS, CATEGORICAL_COLS

def run_etl():
    print("Starting ETL Job...")
    spark = SparkSession.builder.appName("LoanPredictionETL").getOrCreate()
    
    # 1. Extract
    print(f"Reading raw data from {RAW_DATA_PATH}")
    df = spark.read.csv(RAW_DATA_PATH, header=True, sep=',', inferSchema=True)
    
    # 2. Transform - Handle Nulls
    for col in ['LoanAmount', 'Loan_Amount_Term']:
        mean_val = df.select(F.mean(df[col])).collect()[0][0]
        if mean_val is not None:
            df = df.na.fill(mean_val, [col])
            
    # For categorical features, fill with mode (filtering out nulls first)
    for c in ['Gender', 'Married', 'Dependents', 'Self_Employed', 'Credit_History']:
        mode_row = (
            df.filter(F.col(c).isNotNull())
            .groupBy(c)
            .count()
            .orderBy("count", ascending=False)
            .first()
        )
        if mode_row is not None and mode_row[0] is not None:
            df = df.na.fill(mode_row[0], [c])
            
    # Feature Engineering
    df = df.withColumn('TotalIncome', F.col('ApplicantIncome') + F.col('CoapplicantIncome'))
    
    # Drop rows where Loan_Status is null (our target variable)
    df = df.na.drop(subset=['Loan_Status'])
    
    # 3. Load (Save to processed)
    print(f"Writing processed data to {PROCESSED_DATA_PATH}")
    # Write as parquet for efficient reading later
    df.write.mode("overwrite").parquet(PROCESSED_DATA_PATH)
    print("ETL Job Completed.")
    spark.stop()

if __name__ == "__main__":
    run_etl()
