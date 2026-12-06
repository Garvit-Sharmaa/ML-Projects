from fastapi import FastAPI, WebSocket, WebSocketDisconnect, UploadFile, File, Form, Request
from fastapi.responses import HTMLResponse
from fastapi.templating import Jinja2Templates
from fastapi.staticfiles import StaticFiles
import torch
from facenet_pytorch import MTCNN, InceptionResnetV1
import cv2
import numpy as np
import base64
import os
import pathlib
import io
from PIL import Image

BASE_DIR = pathlib.Path(__file__).parent
DATA_DIR = os.path.join(BASE_DIR.parent.parent, "data")
os.makedirs(DATA_DIR, exist_ok=True)

app = FastAPI(title="Real-Time Face Recognition API")
templates = Jinja2Templates(directory=os.path.join(BASE_DIR, "templates"))

# Initialize models
device = torch.device('cuda:0' if torch.cuda.is_available() else 'cpu')
print(f"Loading FaceNet on {device}...")
mtcnn = MTCNN(keep_all=True, device=device)
resnet = InceptionResnetV1(pretrained='vggface2').eval().to(device)
print("Models loaded successfully.")

# Target Database (In-memory for demonstration, normally would be a DB with pgvector)
target_embeddings = {}

def get_embedding(img: Image.Image):
    # Detect face
    faces = mtcnn(img)
    if faces is None:
        return None
    # Just take the first face for registration
    face = faces[0].unsqueeze(0).to(device)
    # Calculate embedding
    embedding = resnet(face).detach().cpu().numpy()[0]
    return embedding

@app.get("/", response_class=HTMLResponse)
async def get_index(request: Request):
    return templates.TemplateResponse("index.html", {"request": request})

@app.post("/register")
async def register_target(name: str = Form(...), file: UploadFile = File(...)):
    contents = await file.read()
    img = Image.open(io.BytesIO(contents)).convert('RGB')
    
    embedding = get_embedding(img)
    if embedding is None:
        return {"status": "error", "message": "No face detected in the uploaded image."}
        
    target_embeddings[name] = embedding
    return {"status": "success", "message": f"Successfully registered target: {name}"}

@app.websocket("/ws/stream")
async def websocket_endpoint(websocket: WebSocket):
    await websocket.accept()
    print("Client connected to surveillance stream.")
    
    try:
        while True:
            data = await websocket.receive_text()
            
            # The client sends a base64 encoded jpeg image
            # Strip the data:image/jpeg;base64, prefix
            header, encoded = data.split(",", 1)
            img_bytes = base64.b64decode(encoded)
            
            # Convert bytes to numpy array for OpenCV
            nparr = np.frombuffer(img_bytes, np.uint8)
            frame = cv2.imdecode(nparr, cv2.IMREAD_COLOR)
            if frame is None:
                continue

            # Convert for MTCNN
            rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            img_pil = Image.fromarray(rgb_frame)

            # Detect faces
            boxes, _ = mtcnn.detect(img_pil)
            faces = mtcnn(img_pil)

            if boxes is not None and faces is not None and len(boxes) > 0 and len(faces) > 0:
                # Calculate embeddings for all faces in frame
                embeddings = resnet(faces.to(device)).detach().cpu().numpy()

                for box, _, face_emb in zip(boxes, faces, embeddings):
                    x1, y1, x2, y2 = [int(b) for b in box]
                    
                    label = "Unknown"
                    color = (0, 0, 255) # Red for unknown
                    min_dist = 1.0 # Distance threshold for matching
                    
                    # Compare with all registered targets
                    for target_name, target_emb in target_embeddings.items():
                        # L2 distance
                        dist = np.linalg.norm(face_emb - target_emb)
                        if dist < min_dist:
                            min_dist = dist
                            label = target_name
                            color = (0, 255, 0) # Green for recognized target
                            
                    # Draw box and label
                    cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)
                    cv2.putText(frame, f"{label} ({min_dist:.2f})", (x1, y1 - 10), 
                                cv2.FONT_HERSHEY_SIMPLEX, 0.9, color, 2)
            
            # Encode annotated frame back to base64
            _, buffer = cv2.imencode('.jpg', frame)
            out_b64 = base64.b64encode(buffer).decode('utf-8')
            
            # Send back to client
            await websocket.send_text(f"data:image/jpeg;base64,{out_b64}")
            
    except WebSocketDisconnect:
        print("Client disconnected.")
    except Exception as e:
        print(f"WebSocket error: {str(e)}")
