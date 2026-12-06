from fastapi import FastAPI, Request
from fastapi.responses import HTMLResponse
from fastapi.staticfiles import StaticFiles
from fastapi.templating import Jinja2Templates
import json
import os
import pathlib

from src.api.schemas import PredictRequest, PredictResponse
from src.model.inference import ChatbotInference

app = FastAPI(title="Medical Chatbot API")

BASE_DIR = pathlib.Path(__file__).parent.parent.parent
inference = ChatbotInference(str(BASE_DIR))

# Mount static files and templates if they exist
static_dir = os.path.join(BASE_DIR, "static")
if os.path.exists(static_dir):
    app.mount("/static", StaticFiles(directory=static_dir), name="static")

templates_dir = os.path.join(BASE_DIR, "templates")
if os.path.exists(templates_dir):
    templates = Jinja2Templates(directory=templates_dir)

@app.get("/", response_class=HTMLResponse)
async def index(request: Request):
    data = []
    try:
        with open(os.path.join(static_dir, "assets", "files", "ds_symptoms.txt"), "r") as file:
            all_symptoms = file.readlines()
            for s in all_symptoms:
                data.append(s.replace("'", "").replace("_", " ").replace(",\n", ""))
    except Exception as e:
        print(f"Error loading symptoms: {e}")
        
    data_json = json.dumps(data)
    if os.path.exists(templates_dir):
        return templates.TemplateResponse("index.html", {"request": request, "data": data_json})
    return HTMLResponse(content="<h1>Medical Chatbot API Running</h1><p>UI not found</p>")


@app.post("/symptom", response_model=PredictResponse)
async def predict_symptom(req: PredictRequest):
    sentence = req.sentence
    user_symptoms = set(req.user_symptoms)
    
    if sentence.replace(".", "").replace("!", "").lower().strip() == "done":
        response_sentence = inference.predict_disease(list(user_symptoms))
        user_symptoms.clear()
    else:
        symptom, prob = inference.get_symptom(sentence)
        if prob > .5:
            response_sentence = f"Hmm, I'm {(prob * 100):.2f}% sure this is {symptom}."
            user_symptoms.add(symptom)
        else:
            response_sentence = "I'm sorry, but I don't understand you."
            
    # Replace underscores for readability
    response_sentence = response_sentence.replace("_", " ")

    return PredictResponse(
        response=response_sentence,
        updated_symptoms=list(user_symptoms)
    )
