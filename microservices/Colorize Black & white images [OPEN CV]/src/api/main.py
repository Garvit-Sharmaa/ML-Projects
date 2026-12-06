from fastapi import FastAPI, UploadFile, File, HTTPException
from fastapi.responses import HTMLResponse, StreamingResponse
from pathlib import Path
import cv2
import numpy as np
import io

app = FastAPI(title="AI Colorization API", description="Neural Image Restoration Microservice")

BASE_DIR = Path(__file__).resolve().parent.parent.parent
MODELS_DIR = BASE_DIR / "models"

print("Loading OpenCV DNN Colorization Model...")
PROTOTXT = str(MODELS_DIR / "colorization_deploy_v2.prototxt")
MODEL = str(MODELS_DIR / "colorization_release_v2.caffemodel")
POINTS_PATH = MODELS_DIR / "pts_in_hull.npy"
if not POINTS_PATH.exists():
    POINTS_PATH = BASE_DIR / "pts_in_hull.npy"
POINTS = str(POINTS_PATH)

net = cv2.dnn.readNetFromCaffe(PROTOTXT, MODEL)
pts = np.load(POINTS)

# Add the cluster centers as 1x1 convolutions to the model
class8 = net.getLayerId("class8_ab")
conv8 = net.getLayerId("conv8_313_rh")
pts = pts.transpose().reshape(2, 313, 1, 1)
net.getLayer(class8).blobs = [pts.astype("float32")]
net.getLayer(conv8).blobs = [np.full([1, 313], 2.606, dtype="float32")]
print("Model loaded successfully.")

@app.get("/", response_class=HTMLResponse)
async def get_index():
    return """
    <!DOCTYPE html>
    <html lang="en">
    <head>
        <meta charset="UTF-8">
        <title>AI Photo Restoration Studio</title>
        <style>
            body { font-family: 'Segoe UI', Tahoma, Geneva, Verdana, sans-serif; background-color: #262626; color: #f5f5f5; text-align: center; margin: 0; padding: 20px; }
            h1 { color: #facc15; font-weight: 600; margin-bottom: 5px; }
            .container { max-width: 1000px; margin: 0 auto; background: #333333; padding: 30px; border-radius: 12px; box-shadow: 0 10px 25px rgba(0,0,0,0.5); }
            
            .upload-btn { background-color: #facc15; color: #171717; font-weight: 700; cursor: pointer; padding: 12px 24px; border: none; border-radius: 6px; font-size: 1.1rem; transition: background 0.2s; margin-top: 15px; }
            .upload-btn:hover { background-color: #eab308; }
            input[type="file"] { display: none; }
            .custom-file-upload { display: inline-block; padding: 12px 24px; cursor: pointer; background: #525252; color: #f5f5f5; border-radius: 6px; margin: 10px; transition: background 0.3s; border: 1px solid #737373; font-weight: 600; }
            .custom-file-upload:hover { background: #737373; }
            
            .layout-split { display: flex; flex-direction: row; gap: 20px; margin-top: 30px; align-items: stretch; justify-content: center; }
            .pane { flex: 1; background: #262626; border-radius: 8px; padding: 20px; border: 1px solid #525252; display: flex; flex-direction: column; align-items: center; justify-content: center; min-height: 400px; }
            
            img { max-width: 100%; max-height: 500px; border-radius: 6px; box-shadow: 0 4px 6px rgba(0,0,0,0.3); display: none; }
            
            .status { font-style: italic; color: #a3a3a3; margin-top: 15px; }
            .instructions { color: #a3a3a3; margin-bottom: 30px; font-size: 0.95rem; }
        </style>
    </head>
    <body>
        <div class="container">
            <h1>AI Photo Restoration</h1>
            <p class="instructions">Upload a historical black & white photograph. The Convolutional Neural Network will predict and restore the colors entirely offline.</p>
            
            <form id="color-form">
                <label class="custom-file-upload">
                    <input type="file" id="image-upload" accept="image/*" onchange="previewImage(event)" required>
                    📷 Select B&W Photo
                </label>
                <br>
                <button type="submit" class="upload-btn">✨ Colorize Image</button>
            </form>
            
            <div class="status" id="status-text">Waiting for upload...</div>
            
            <div class="layout-split">
                <div class="pane">
                    <h3 style="margin-top:0; color:#a3a3a3;">Original (Grayscale)</h3>
                    <img id="original-preview" />
                </div>
                <div class="pane">
                    <h3 style="margin-top:0; color:#facc15;">Restored (Colorized)</h3>
                    <div id="loading" style="display:none; color: #facc15;">Running Convolutional Network...</div>
                    <img id="colorized-preview" />
                </div>
            </div>
        </div>

        <script>
            function previewImage(event) {
                const reader = new FileReader();
                reader.onload = function() {
                    const output = document.getElementById('original-preview');
                    output.src = reader.result;
                    output.style.display = 'block';
                    document.getElementById('colorized-preview').style.display = 'none';
                }
                reader.readAsDataURL(event.target.files[0]);
                document.getElementById('status-text').innerText = "Image loaded. Ready for restoration.";
            }

            document.getElementById('color-form').addEventListener('submit', async (e) => {
                e.preventDefault();
                const file = document.getElementById('image-upload').files[0];
                if (!file) return;
                
                const statusText = document.getElementById('status-text');
                const resultImg = document.getElementById('colorized-preview');
                const loading = document.getElementById('loading');
                
                statusText.innerText = "Processing tensor inference... Please wait.";
                resultImg.style.display = 'none';
                loading.style.display = 'block';
                
                const formData = new FormData();
                formData.append('file', file);
                
                try {
                    const res = await fetch('/colorize', {
                        method: 'POST',
                        body: formData
                    });
                    
                    if (res.ok) {
                        const blob = await res.blob();
                        const url = window.URL.createObjectURL(blob);
                        resultImg.src = url;
                        loading.style.display = 'none';
                        resultImg.style.display = 'block';
                        statusText.innerText = "Restoration Complete!";
                    } else {
                        loading.style.display = 'none';
                        statusText.innerText = "Error colorizing image.";
                    }
                } catch (err) {
                    loading.style.display = 'none';
                    statusText.innerText = "Network Error.";
                }
            });
        </script>
    </body>
    </html>
    """

@app.post("/colorize")
async def colorize_image(file: UploadFile = File(...)):
    try:
        contents = await file.read()
        nparr = np.frombuffer(contents, np.uint8)
        image = cv2.imdecode(nparr, cv2.IMREAD_COLOR)
        if image is None:
            raise HTTPException(status_code=400, detail="Invalid or corrupted image file.")
        
        # Scale and convert to LAB
        scaled = image.astype("float32") / 255.0
        lab = cv2.cvtColor(scaled, cv2.COLOR_BGR2LAB)
        
        # Resize to 224x224 for network input
        resized = cv2.resize(lab, (224, 224))
        L = cv2.split(resized)[0]
        L -= 50 # Subtract mean
        
        # Run inference
        net.setInput(cv2.dnn.blobFromImage(L))
        ab = net.forward()[0, :, :, :].transpose((1, 2, 0))
        
        # Resize output back to original size
        ab = cv2.resize(ab, (image.shape[1], image.shape[0]))
        
        # Extract original L channel (without resizing)
        L = cv2.split(lab)[0]
        
        # Merge Original L + Predicted AB
        colorized = np.concatenate((L[:, :, np.newaxis], ab), axis=2)
        
        # Convert back to BGR
        colorized = cv2.cvtColor(colorized, cv2.COLOR_LAB2BGR)
        colorized = np.clip(colorized, 0, 1)
        colorized = (255 * colorized).astype("uint8")
        
        # Encode as JPEG
        _, encoded_img = cv2.imencode('.jpg', colorized)
        
        return StreamingResponse(io.BytesIO(encoded_img.tobytes()), media_type="image/jpeg")
        
    except HTTPException:
        raise
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))
