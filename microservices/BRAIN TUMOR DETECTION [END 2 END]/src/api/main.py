import os
import pathlib
from fastapi import FastAPI, UploadFile, File, Request
from fastapi.responses import HTMLResponse
from fastapi.staticfiles import StaticFiles
from fastapi.templating import Jinja2Templates
from pydantic import BaseModel
from src.model.inference import BrainTumorClassifier

app = FastAPI(title="Brain Tumor Detection API")

BASE_DIR = pathlib.Path(__file__).parent.parent.parent
MODEL_PATH = os.path.join(BASE_DIR, "models", "bt_resnet50_model.pt")

# Initialize classifier on startup
classifier = BrainTumorClassifier(MODEL_PATH)

# Mount static files and templates
static_dir = os.path.join(BASE_DIR, "static")
if os.path.exists(static_dir):
    app.mount("/static", StaticFiles(directory=static_dir), name="static")

templates_dir = os.path.join(BASE_DIR, "templates")
if os.path.exists(templates_dir):
    templates = Jinja2Templates(directory=templates_dir)

class PredictionResponse(BaseModel):
    class_id: int
    class_name: str

@app.get("/", response_class=HTMLResponse)
async def index(request: Request):
    if os.path.exists(templates_dir):
        return templates.TemplateResponse("Diseasedet.html", {"request": request})
    return HTMLResponse(content="<h1>Brain Tumor API Running</h1><p>UI not found</p>")

@app.get("/uimg", response_class=HTMLResponse)
async def uimg_get(request: Request):
    if os.path.exists(templates_dir):
        return templates.TemplateResponse("uimg.html", {"request": request})
    return HTMLResponse(content="Upload UI not found")

@app.post("/uimg", response_class=HTMLResponse)
async def uimg_post(request: Request, file: UploadFile = File(...)):
    img_bytes = await file.read()
    class_id, class_name = classifier.predict(img_bytes)
    
    if os.path.exists(templates_dir):
        return templates.TemplateResponse("pred.html", {"request": request, "result": class_name, "file": file.filename})
    return HTMLResponse(content=f"Prediction: {class_name}")

@app.post("/api/predict", response_model=PredictionResponse)
async def api_predict(file: UploadFile = File(...)):
    """API endpoint for direct JSON predictions without UI."""
    img_bytes = await file.read()
    class_id, class_name = classifier.predict(img_bytes)
    return PredictionResponse(class_id=class_id, class_name=class_name)
