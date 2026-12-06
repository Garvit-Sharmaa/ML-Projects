from contextlib import asynccontextmanager
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
from typing import List, Dict
import torch
import torch.nn as nn
import numpy as np
import pickle
import os
import pathlib
from src.model.network import MoAMLP

BASE_DIR = pathlib.Path(__file__).parent.parent.parent
DATA_DIR = os.path.join(BASE_DIR, "data")

# Global variables to hold the model and target mappings
model = None
target_cols = None
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

def load_artifacts():
    global model, target_cols
    
    weights_path = os.path.join(DATA_DIR, "moa_model.pth")
    cols_path = os.path.join(DATA_DIR, "target_cols.pkl")
    
    if os.path.exists(weights_path) and os.path.exists(cols_path):
        with open(cols_path, "rb") as f:
            target_cols = pickle.load(f)
            
        # We know we have 872 features based on the training script
        model = MoAMLP(num_features=872, num_targets=len(target_cols))
        model.load_state_dict(torch.load(weights_path, map_location=device))
        model.to(device)
        model.eval()
        print("Successfully loaded PyTorch model and targets.")
    else:
        print("Warning: Model weights or target columns not found. Run train.py first.")

@asynccontextmanager
async def lifespan(app: FastAPI):
    load_artifacts()
    yield

app = FastAPI(title="MoA Multi-Label Prediction API", lifespan=lifespan)

class InferenceRequest(BaseModel):
    # Expects a flat list of exactly 872 float values (gene expressions + cell viabilities)
    features: List[float]

class PredictionResult(BaseModel):
    drug_name: str
    probability: float

class InferenceResponse(BaseModel):
    predictions: List[PredictionResult]

@app.get("/health")
async def health():
    return {"status": "ok", "model_loaded": model is not None}

@app.post("/predict", response_model=InferenceResponse)
async def predict_moa(request: InferenceRequest, threshold: float = 0.5):
    """
    Takes 872 biological features, runs a forward pass through the PyTorch MLP,
    applies a Sigmoid activation, and returns drugs with probabilities above the threshold.
    """
    if model is None:
        raise HTTPException(status_code=500, detail="Model is not loaded. Ensure train.py has been run.")
        
    if len(request.features) != 872:
        raise HTTPException(status_code=400, detail=f"Expected exactly 872 features, got {len(request.features)}.")
        
    try:
        # Convert to tensor and add batch dimension
        x = torch.tensor(request.features, dtype=torch.float).unsqueeze(0).to(device)
        
        with torch.no_grad():
            logits = model(x)
            # Apply sigmoid to convert raw logits into probabilities [0, 1]
            probs = torch.sigmoid(logits).squeeze(0).cpu().numpy()
            
        # Filter by threshold
        results = []
        for i, prob in enumerate(probs):
            if prob >= threshold:
                results.append(PredictionResult(
                    drug_name=target_cols[i],
                    probability=float(prob)
                ))
                
        # Sort by highest probability
        results.sort(key=lambda r: r.probability, reverse=True)
        return InferenceResponse(predictions=results)
        
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))
