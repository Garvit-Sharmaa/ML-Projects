from fastapi import FastAPI, UploadFile, File, HTTPException
from fastapi.responses import HTMLResponse
import joblib
import os
from pathlib import Path
import pandas as pd
import io

BASE_DIR = Path(__file__).resolve().parent.parent.parent
MODEL_PATH = BASE_DIR / "models" / "xgboost_pipeline.pkl"
ENCODER_PATH = BASE_DIR / "models" / "label_encoder.joblib"

app = FastAPI(title="Cardiology Diagnostic API", description="Clinical ECG Metrics Analysis")

# Class mapping based on UCI Arrhythmia dataset (original 1-indexed class IDs)
CLASS_MAP = {
    1: "Normal",
    2: "Ischemic changes (Coronary Artery Disease)",
    3: "Old Anterior Myocardial Infarction",
    4: "Old Inferior Myocardial Infarction",
    5: "Sinus tachycardy",
    6: "Sinus bradycardy",
    7: "Ventricular Premature Contraction (PVC)",
    8: "Supraventricular Premature Contraction",
    9: "Left bundle branch block",
    10: "Right bundle branch block",
    11: "1. degree AtrioVentricular block",
    12: "2. degree AV block",
    13: "3. degree AV block",
    14: "Left ventricule hypertrophy",
    15: "Atrial Fibrillation or Flutter",
    16: "Others"
}

# Load the pipeline and label encoder globally
pipeline = None
label_encoder = None
if MODEL_PATH.exists():
    loaded = joblib.load(MODEL_PATH)
    if isinstance(loaded, dict):
        pipeline = loaded.get("pipeline")
        label_encoder = loaded.get("label_encoder")
    else:
        pipeline = loaded
        if ENCODER_PATH.exists():
            label_encoder = joblib.load(ENCODER_PATH)
    print("Loaded XGBoost Diagnostic Pipeline.")
else:
    print("Warning: Model pipeline not found.")

@app.get("/", response_class=HTMLResponse)
async def get_index():
    return """
    <!DOCTYPE html>
    <html lang="en">
    <head>
        <meta charset="UTF-8">
        <title>Cardiology Diagnostics</title>
        <style>
            body { font-family: 'Segoe UI', Tahoma, Geneva, Verdana, sans-serif; background-color: #0f172a; color: #f8fafc; text-align: center; margin: 0; padding: 20px; }
            h1 { color: #38bdf8; font-weight: 600; }
            .container { max-width: 800px; margin: 0 auto; background: #1e293b; padding: 30px; border-radius: 12px; box-shadow: 0 10px 25px rgba(0,0,0,0.5); }
            .upload-btn { background-color: #0284c7; color: #fff; font-weight: 600; cursor: pointer; padding: 12px 24px; border: none; border-radius: 6px; font-size: 1.1rem; transition: background 0.3s; }
            .upload-btn:hover { background-color: #0369a1; }
            input[type="file"] { display: none; }
            .custom-file-upload { display: inline-block; padding: 12px 24px; cursor: pointer; background: #334155; border-radius: 6px; margin-bottom: 20px; transition: background 0.3s; border: 1px solid #475569; }
            .custom-file-upload:hover { background: #475569; }
            .result-box { margin-top: 30px; padding: 25px; background: #0f172a; border-radius: 10px; display: none; text-align: left; border-left: 5px solid #38bdf8; }
            .alert-normal { color: #10b981; font-size: 1.8rem; font-weight: bold; }
            .alert-warning { color: #f59e0b; font-size: 1.8rem; font-weight: bold; }
            .alert-critical { color: #ef4444; font-size: 1.8rem; font-weight: bold; }
            .details { margin-top: 15px; color: #cbd5e1; font-size: 1.1rem; }
            .instructions { color: #94a3b8; margin-bottom: 30px; }
        </style>
    </head>
    <body>
        <div class="container">
            <h1>Clinical Cardiology Diagnostics</h1>
            <p class="instructions">Upload a patient's ECG Metrics CSV file (279 parameters) for instant Arrhythmia classification powered by Extreme Gradient Boosting.</p>
            
            <form id="upload-form">
                <label class="custom-file-upload">
                    <input type="file" id="csv-input" accept=".csv" required>
                    Select Patient ECG CSV
                </label>
                <br>
                <button type="submit" class="upload-btn">Run Diagnostics</button>
            </form>
            
            <div id="result" class="result-box">
                <div id="class-text"></div>
                <div id="prob-text" class="details"></div>
            </div>
        </div>

        <script>
            document.getElementById('upload-form').addEventListener('submit', async (e) => {
                e.preventDefault();
                const file = document.getElementById('csv-input').files[0];
                const formData = new FormData();
                formData.append('file', file);
                
                const resultBox = document.getElementById('result');
                const classText = document.getElementById('class-text');
                const probText = document.getElementById('prob-text');
                
                classText.innerHTML = "Processing Clinical Data...";
                probText.innerHTML = "";
                resultBox.style.display = 'block';
                
                try {
                    const res = await fetch('/diagnose', {
                        method: 'POST',
                        body: formData
                    });
                    const data = await res.json();
                    if (!res.ok) {
                        classText.textContent = data.detail || "Diagnostic engine error.";
                        return;
                    }
                    
                    let alertClass = "alert-critical";
                    if (data.diagnosis === "Normal") {
                        alertClass = "alert-normal";
                    } else if (data.diagnosis.includes("Others") || data.diagnosis.includes("block")) {
                        alertClass = "alert-warning";
                    }
                    
                    classText.innerHTML = `<span class="${alertClass}">Diagnosis: ${data.diagnosis}</span>`;
                    probText.innerHTML = `Model Confidence: ${(data.confidence * 100).toFixed(2)}%`;
                    
                } catch (err) {
                    classText.innerHTML = "Error connecting to Diagnostic Engine.";
                }
            });
        </script>
    </body>
    </html>
    """

@app.post("/diagnose")
async def diagnose_ecg(file: UploadFile = File(...)):
    if pipeline is None:
        raise HTTPException(status_code=503, detail="Diagnostic pipeline is not loaded on the server.")

    try:
        contents = await file.read()
        df = pd.read_csv(io.StringIO(contents.decode('utf-8')), header=None, na_values=['?'])

        if df.empty or df.shape[1] < 279:
            raise HTTPException(status_code=400, detail="CSV must contain at least 1 row and 279 ECG feature columns.")

        # Expect 279 features if no target, or 280 if target is included.
        # Just take first 279 columns.
        X = df.iloc[:, :279]

        # Run pipeline
        probs = pipeline.predict_proba(X)[0]
        pred_encoded = int(pipeline.predict(X)[0])

        confidence = float(probs[pred_encoded])
        if label_encoder is not None:
            class_id = int(label_encoder.inverse_transform([pred_encoded])[0])
        else:
            class_id = pred_encoded + 1

        diagnosis = CLASS_MAP.get(class_id, "Unknown Condition")

        return {
            "diagnosis": diagnosis,
            "confidence": confidence,
            "class_index": class_id
        }
    except HTTPException:
        raise
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Failed to process ECG data: {str(e)}")
