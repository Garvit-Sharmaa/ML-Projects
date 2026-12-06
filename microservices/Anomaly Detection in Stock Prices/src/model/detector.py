import yfinance as yf
import pandas as pd
import numpy as np
from sklearn.ensemble import IsolationForest
from datetime import datetime, timedelta

class AnomalyDetector:
    def __init__(self, contamination=0.05):
        self.contamination = contamination
        
    def fetch_data(self, ticker: str, years=2):
        end_date = datetime.now()
        start_date = end_date - timedelta(days=years*365)
        
        try:
            df = yf.download(ticker, start=start_date.strftime('%Y-%m-%d'), end=end_date.strftime('%Y-%m-%d'), interval='1d')
            if df.empty:
                raise ValueError(f"No data found for ticker {ticker}")
            
            # Extract closing prices
            df = df[['Close']].copy()
            # If multi-index columns (happens sometimes in newer yfinance), flatten
            if isinstance(df.columns, pd.MultiIndex):
                df.columns = ['value']
            else:
                df = df.rename(columns={'Close': 'value'})
                
            df.index.name = 'Date'
            return df
        except Exception as e:
            raise ValueError(f"Failed to fetch data for {ticker}: {str(e)}")

    def detect_anomalies(self, df: pd.DataFrame):
        # We need to reshape the data for sklearn
        data = df[['value']].values
        
        # Train Isolation Forest on the fly
        model = IsolationForest(contamination=self.contamination, random_state=42)
        model.fit(data)
        
        # Predict (-1 is anomaly, 1 is normal)
        predictions = model.predict(data)
        
        # Calculate anomaly score (lower is more anomalous)
        scores = model.decision_function(data)
        
        df['anomaly'] = predictions
        df['score'] = scores
        
        # Filter only the anomalies
        anomalies_df = df[df['anomaly'] == -1].copy()
        
        # Format results
        results = []
        for date, row in anomalies_df.iterrows():
            results.append({
                "date": date.strftime('%Y-%m-%d'),
                "price": float(row['value']),
                "anomaly_score": float(row['score'])
            })
            
        return results
