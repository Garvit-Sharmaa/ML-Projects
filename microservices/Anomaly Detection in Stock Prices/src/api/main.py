import re
from fastapi import FastAPI, HTTPException, Query
from pydantic import BaseModel
from typing import List
from src.model.detector import AnomalyDetector

app = FastAPI(title="Anomaly Detection API")

TICKER_RE = re.compile(r"^[A-Za-z0-9.\-^=]{1,15}$")

class AnomalyResult(BaseModel):
    date: str
    price: float
    anomaly_score: float

class DetectionResponse(BaseModel):
    ticker: str
    total_days_analyzed: int
    total_anomalies_found: int
    anomalies: List[AnomalyResult]

@app.get("/health")
async def health():
    return {"status": "ok"}

@app.get("/detect/{ticker}", response_model=DetectionResponse)
async def detect_anomalies(
    ticker: str,
    years: int = Query(default=2, ge=1, le=20),
    contamination: float = Query(default=0.05, gt=0.0, lt=0.5),
):
    """
    Fetches historical stock data for the given ticker and runs an Isolation Forest
    to detect anomalous price movements.
    """
    if not TICKER_RE.fullmatch(ticker):
        raise HTTPException(
            status_code=400,
            detail="Invalid ticker format. Provide a single valid ticker symbol without spaces or commas.",
        )

    try:
        detector = AnomalyDetector(contamination=contamination)
        df = detector.fetch_data(ticker, years=years)
        anomalies = detector.detect_anomalies(df)
        
        return DetectionResponse(
            ticker=ticker.upper(),
            total_days_analyzed=len(df),
            total_anomalies_found=len(anomalies),
            anomalies=anomalies
        )
    except ValueError as ve:
        raise HTTPException(status_code=404, detail=str(ve))
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))
