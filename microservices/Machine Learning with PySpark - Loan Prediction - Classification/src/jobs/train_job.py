import os
import sys
import pathlib
from pyspark.sql import SparkSession
from pyspark.ml.feature import StringIndexer, VectorAssembler, StandardScaler
from pyspark.ml.classification import RandomForestClassifier
from pyspark.ml.evaluation import BinaryClassificationEvaluator
from pyspark.ml import Pipeline
import mlflow
import mlflow.spark

sys.path.append(str(pathlib.Path(__file__).parent.parent.parent))
from src.config import PROCESSED_DATA_PATH, MODEL_OUTPUT_PATH, CATEGORICAL_COLS

def run_training():
    print("Starting Training Job...")
    spark = SparkSession.builder.appName("LoanPredictionTrain").getOrCreate()
    
    df = spark.read.parquet(PROCESSED_DATA_PATH)
    
    # Preprocessing Pipeline Steps
    indexers = [
        StringIndexer(inputCol=c, outputCol=f"{c}_idx", handleInvalid="keep")
        for c in CATEGORICAL_COLS
    ]
    
    # Target Variable
    label_indexer = StringIndexer(inputCol="Loan_Status", outputCol="label")
    
    # Assemble Features
    feature_cols = [f"{c}_idx" for c in CATEGORICAL_COLS] + ['TotalIncome', 'LoanAmount', 'Loan_Amount_Term']
    assembler = VectorAssembler(inputCols=feature_cols, outputCol="raw_features", handleInvalid="keep")
    scaler = StandardScaler(inputCol="raw_features", outputCol="features")
    
    # Model
    rf = RandomForestClassifier(featuresCol="features", labelCol="label", numTrees=50, maxDepth=5)
    
    # Construct Pipeline
    pipeline_stages = indexers + [label_indexer, assembler, scaler, rf]
    pipeline = Pipeline(stages=pipeline_stages)
    
    train_data, test_data = df.randomSplit([0.8, 0.2], seed=42)
    
    mlflow.set_tracking_uri(os.getenv("MLFLOW_TRACKING_URI", "http://mlflow:5000"))
    mlflow.set_experiment("Loan_Prediction_PySpark")
    
    with mlflow.start_run():
        print("Training Model...")
        model = pipeline.fit(train_data)
        
        print("Evaluating Model...")
        predictions = model.transform(test_data)
        evaluator = BinaryClassificationEvaluator(labelCol="label", rawPredictionCol="rawPrediction", metricName="areaUnderROC")
        auc = evaluator.evaluate(predictions)
        
        print(f"Test Area Under ROC: {auc}")
        
        # Log to MLflow
        mlflow.log_param("numTrees", 50)
        mlflow.log_param("maxDepth", 5)
        mlflow.log_metric("roc_auc", auc)
        mlflow.spark.log_model(model, "random_forest_pipeline")
        
        # Save local copy
        model.write().overwrite().save(MODEL_OUTPUT_PATH)
        print(f"Model saved locally to {MODEL_OUTPUT_PATH}")

    spark.stop()

if __name__ == "__main__":
    run_training()
