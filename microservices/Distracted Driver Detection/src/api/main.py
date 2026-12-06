from fastapi import FastAPI, UploadFile, File
from fastapi.responses import HTMLResponse
import torch
from torchvision import transforms
from PIL import Image
import io
import os
import pathlib
import sys

# Ensure model module can be imported
BASE_DIR = pathlib.Path(__file__).parent.parent
sys.path.append(str(BASE_DIR))
from model.network import DistractedDriverModel

app = FastAPI(title="Distracted Driver API", description="Fleet Safety Monitoring Microservice")

# Mapping of classes based on State Farm dataset
CLASS_MAP = {
    0: "Safe driving",
    1: "Texting - right",
    2: "Talking on the phone - right",
    3: "Texting - left",
    4: "Talking on the phone - left",
    5: "Operating the radio",
    6: "Drinking",
    7: "Reaching behind",
    8: "Hair and makeup",
    9: "Talking to passenger"
}

device = torch.device('cpu')
model = DistractedDriverModel(num_classes=10)

# Load weights if available, else run untrained for demo
MODEL_PATH = os.path.join(BASE_DIR.parent, "models", "driver_resnet50.pth")
if os.path.exists(MODEL_PATH):
    model.load_state_dict(torch.load(MODEL_PATH, map_location=device))
    print("Loaded trained model weights.")
else:
    print("Warning: Model weights not found. Using untrained ResNet50 for demonstration.")
    
model.eval().to(device)

transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406],
                         std=[0.229, 0.224, 0.225])
])

@app.get("/", response_class=HTMLResponse)
async def get_index():
    return """
    <!DOCTYPE html>
    <html lang="en">
    <head>
        <meta charset="UTF-8">
        <title>Distracted Driver Detection</title>
        <style>
            body { font-family: 'Segoe UI', Tahoma, Geneva, Verdana, sans-serif; background-color: #121212; color: #fff; text-align: center; margin: 0; padding: 20px; }
            h1 { color: #00ffcc; }
            .container { max-width: 800px; margin: 0 auto; background: #1e1e1e; padding: 30px; border-radius: 10px; border: 1px solid #333; }
            .upload-btn { background-color: #00ffcc; color: #000; font-weight: bold; cursor: pointer; padding: 10px 20px; border: none; border-radius: 5px; font-size: 1.1rem; }
            .upload-btn:hover { background-color: #00ccaa; }
            input[type="file"] { display: none; }
            .custom-file-upload { display: inline-block; padding: 10px 20px; cursor: pointer; background: #333; border-radius: 5px; margin-bottom: 20px; }
            #preview { max-width: 100%; max-height: 400px; margin-top: 20px; border-radius: 10px; display: none; }
            .result-box { margin-top: 30px; padding: 20px; background: #000; border-radius: 10px; display: none; }
            .alert-safe { color: #00ff88; font-size: 1.5rem; font-weight: bold; }
            .alert-danger { color: #ff3333; font-size: 1.5rem; font-weight: bold; }
        </style>
    </head>
    <body>
        <div class="container">
            <h1>Fleet Safety Monitoring</h1>
            <p>Upload a dashcam image of the driver to detect dangerous behavior.</p>
            
            <form id="upload-form">
                <label class="custom-file-upload">
                    <input type="file" id="image-input" accept="image/*" onchange="previewImage(event)" required>
                    Select Dashcam Image
                </label>
                <br>
                <button type="submit" class="upload-btn">Analyze Driver Status</button>
            </form>
            
            <img id="preview" />
            
            <div id="result" class="result-box">
                <div id="class-text"></div>
                <div id="prob-text" style="color: #aaa; margin-top: 10px;"></div>
            </div>
        </div>

        <script>
            function previewImage(event) {
                const reader = new FileReader();
                reader.onload = function() {
                    const output = document.getElementById('preview');
                    output.src = reader.result;
                    output.style.display = 'inline-block';
                }
                reader.readAsDataURL(event.target.files[0]);
            }

            document.getElementById('upload-form').addEventListener('submit', async (e) => {
                e.preventDefault();
                const file = document.getElementById('image-input').files[0];
                const formData = new FormData();
                formData.append('file', file);
                
                const resultBox = document.getElementById('result');
                const classText = document.getElementById('class-text');
                const probText = document.getElementById('prob-text');
                
                classText.innerHTML = "Analyzing...";
                probText.innerHTML = "";
                resultBox.style.display = 'block';
                
                try {
                    const res = await fetch('/analyze', {
                        method: 'POST',
                        body: formData
                    });
                    const data = await res.json();
                    
                    if (data.is_distracted) {
                        classText.innerHTML = `<span class="alert-danger">WARNING: ${data.action}</span>`;
                    } else {
                        classText.innerHTML = `<span class="alert-safe">OK: ${data.action}</span>`;
                    }
                    probText.innerHTML = `Confidence: ${(data.confidence * 100).toFixed(1)}%`;
                    
                } catch (err) {
                    classText.innerHTML = "Error analyzing image.";
                }
            });
        </script>
    </body>
    </html>
    """

@app.post("/analyze")
async def analyze_image(file: UploadFile = File(...)):
    contents = await file.read()
    image = Image.open(io.BytesIO(contents)).convert('RGB')
    
    # Preprocess
    input_tensor = transform(image).unsqueeze(0).to(device)
    
    # Inference
    with torch.no_grad():
        outputs = model(input_tensor)
        probs = torch.nn.functional.softmax(outputs[0], dim=0)
        
    confidence, predicted_idx = torch.max(probs, 0)
    idx = predicted_idx.item()
    
    action = CLASS_MAP.get(idx, "Unknown")
    is_distracted = (idx != 0) # 0 is Safe Driving
    
    return {
        "action": action,
        "is_distracted": is_distracted,
        "confidence": confidence.item()
    }
