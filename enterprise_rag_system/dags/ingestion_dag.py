import sys
import os
from datetime import datetime, timedelta

# Airflow imports
from airflow import DAG
from airflow.operators.python import PythonOperator

# Add the src directory to the Python path so Airflow can find our modules
sys.path.append(os.path.join(os.path.dirname(os.path.dirname(__file__)), "src"))

# Import our ingestion function
from vector_db import ingest_data_to_qdrant

# --- DAG Configuration ---
default_args = {
    'owner': 'data_engineering_team',
    'depends_on_past': False,
    'email_on_failure': True, # In production, this alerts the team if ingestion fails
    'email_on_retry': False,
    'retries': 2,
    'retry_delay': timedelta(minutes=5),
}

# Define the DAG
# This DAG will run every night at midnight to ingest any new documents
dag = DAG(
    'enterprise_rag_ingestion',
    default_args=default_args,
    description='Nightly ingestion of documents into Qdrant for RAG',
    schedule='0 0 * * *', # Cron expression for midnight daily
    start_date=datetime(2023, 1, 1),
    catchup=False,
    tags=['rag', 'ingestion', 'qdrant'],
)

# Define the ingestion task
ingestion_task = PythonOperator(
    task_id='run_qdrant_ingestion',
    python_callable=ingest_data_to_qdrant,
    dag=dag,
)

# If we had multiple steps (e.g., download from S3 -> extract -> ingest), 
# we would chain them here using bitshift operators (task1 >> task2).
# For now, it's just the single task.

if __name__ == "__main__":
    # Test script to compile the DAG locally and ensure no import errors
    print("DAG compiled successfully. Tasks:")
    for task in dag.tasks:
        print(f"- {task.task_id}")
