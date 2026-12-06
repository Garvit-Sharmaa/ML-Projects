from fastapi import FastAPI, WebSocket, WebSocketDisconnect
from fastapi.responses import HTMLResponse
import cv2
import numpy as np
import base64
import json
import os
from pathlib import Path
from tensorflow.keras.models import load_model

app = FastAPI(title="Drowsiness Detection API", description="Real-Time Driver Monitoring WebSockets Microservice")

BASE_DIR = Path(__file__).resolve().parent.parent.parent
MODEL_PATH = BASE_DIR / "models" / "cnnCat2.h5"
HAAR_DIR = BASE_DIR / "haar_cascade_files"
if not HAAR_DIR.exists():
    HAAR_DIR = BASE_DIR / "haar cascade files"
ALARM_PATH = BASE_DIR / "alarm.wav"

print("Loading Models...")
model = load_model(str(MODEL_PATH))
face_cascade = cv2.CascadeClassifier(str(HAAR_DIR / "haarcascade_frontalface_alt.xml"))
leye_cascade = cv2.CascadeClassifier(str(HAAR_DIR / "haarcascade_lefteye_2splits.xml"))
reye_cascade = cv2.CascadeClassifier(str(HAAR_DIR / "haarcascade_righteye_2splits.xml"))
print("Models loaded successfully.")

@app.get("/", response_class=HTMLResponse)
async def get_index():
    return """
    <!DOCTYPE html>
    <html lang="en">
    <head>
        <meta charset="UTF-8">
        <title>Fleet Monitoring - Drowsiness Detection</title>
        <style>
            body { font-family: 'Segoe UI', Tahoma, Geneva, Verdana, sans-serif; background-color: #0f172a; color: #f8fafc; text-align: center; margin: 0; padding: 20px; }
            h1 { color: #38bdf8; font-weight: 600; margin-bottom: 5px; }
            .container { max-width: 900px; margin: 0 auto; background: #1e293b; padding: 30px; border-radius: 12px; box-shadow: 0 10px 25px rgba(0,0,0,0.5); }
            
            .btn { color: #fff; font-weight: 700; cursor: pointer; padding: 12px 24px; border: none; border-radius: 6px; font-size: 1.1rem; transition: background 0.2s; margin: 15px; }
            .btn-start { background-color: #0284c7; }
            .btn-start:hover { background-color: #0369a1; }
            .btn-stop { background-color: #b91c1c; }
            .btn-stop:hover { background-color: #991b1b; }
            
            .video-container { position: relative; width: 640px; height: 480px; margin: 0 auto; border: 2px solid #334155; border-radius: 8px; overflow: hidden; background: #000; }
            video { width: 100%; height: 100%; object-fit: cover; transform: scaleX(-1); }
            canvas { position: absolute; top: 0; left: 0; width: 100%; height: 100%; transform: scaleX(-1); }
            
            .hud { display: flex; justify-content: space-between; margin-top: 20px; padding: 15px; background: #0f172a; border-radius: 8px; border: 1px solid #334155; }
            .hud-item { font-size: 1.2rem; font-weight: bold; }
            .status-safe { color: #22c55e; }
            .status-danger { color: #ef4444; animation: pulse 1s infinite; }
            
            @keyframes pulse { 0% { opacity: 1; } 50% { opacity: 0.5; } 100% { opacity: 1; } }
            
            .danger-overlay { position: absolute; top: 0; left: 0; width: 100%; height: 100%; background: rgba(239, 68, 68, 0.4); display: none; pointer-events: none; }
        </style>
    </head>
    <body>
        <div class="container">
            <h1>Fleet Monitoring Dashboard</h1>
            <p style="color: #94a3b8;">Real-Time Keras CNN Driver Drowsiness Detection</p>
            
            <div>
                <button id="start-btn" class="btn btn-start">▶ Start Engine (Webcam)</button>
                <button id="stop-btn" class="btn btn-stop" style="display:none;">⏹ Stop Engine</button>
            </div>
            
            <div class="video-container">
                <video id="video" autoplay playsinline></video>
                <canvas id="overlay"></canvas>
                <div id="danger-overlay" class="danger-overlay"></div>
            </div>
            
            <div class="hud">
                <div class="hud-item">Eye State: <span id="eye-state" class="status-safe">Unknown</span></div>
                <div class="hud-item">Drowsiness Score: <span id="drowsiness-score">0</span></div>
                <div class="hud-item">System Status: <span id="system-status" class="status-safe">SAFE</span></div>
            </div>
        </div>
        
        <!-- Audio for alarm -->
        <audio id="alarm-audio" src="/alarm.wav" preload="auto" loop></audio>

        <script>
            const video = document.getElementById('video');
            const overlay = document.getElementById('overlay');
            const ctx = overlay.getContext('2d');
            const startBtn = document.getElementById('start-btn');
            const stopBtn = document.getElementById('stop-btn');
            const dangerOverlay = document.getElementById('danger-overlay');
            const alarmAudio = document.getElementById('alarm-audio');
            
            let stream = null;
            let ws = null;
            let trackingInterval = null;
            
            startBtn.addEventListener('click', async () => {
                try {
                    stream = await navigator.mediaDevices.getUserMedia({ video: { width: 640, height: 480 } });
                    video.srcObject = stream;
                    video.play();
                    
                    overlay.width = 640;
                    overlay.height = 480;
                    
                    startBtn.style.display = 'none';
                    stopBtn.style.display = 'inline-block';
                    
                    connectWebSocket();
                } catch (err) {
                    alert("Cannot access webcam.");
                }
            });
            
            stopBtn.addEventListener('click', () => {
                if (stream) {
                    stream.getTracks().forEach(track => track.stop());
                }
                if (ws) {
                    ws.close();
                }
                if (trackingInterval) {
                    clearInterval(trackingInterval);
                }
                ctx.clearRect(0, 0, overlay.width, overlay.height);
                dangerOverlay.style.display = 'none';
                alarmAudio.pause();
                alarmAudio.currentTime = 0;
                
                startBtn.style.display = 'inline-block';
                stopBtn.style.display = 'none';
                
                document.getElementById('eye-state').innerText = "Unknown";
                document.getElementById('drowsiness-score').innerText = "0";
                document.getElementById('system-status').innerText = "OFFLINE";
                document.getElementById('system-status').className = "";
            });
            
            function connectWebSocket() {
                const protocol = window.location.protocol === "https:" ? "wss:" : "ws:";
                ws = new WebSocket(`${protocol}//${window.location.host}/ws`);
                
                ws.onopen = () => {
                    // Send frame every 200ms
                    trackingInterval = setInterval(() => {
                        const tempCanvas = document.createElement('canvas');
                        tempCanvas.width = 640;
                        tempCanvas.height = 480;
                        const tctx = tempCanvas.getContext('2d');
                        tctx.drawImage(video, 0, 0, 640, 480);
                        const dataURL = tempCanvas.toDataURL('image/jpeg', 0.7);
                        if (ws.readyState === WebSocket.OPEN) {
                            ws.send(dataURL.split(',')[1]); // send base64 data
                        }
                    }, 200);
                };
                
                ws.onmessage = (event) => {
                    const data = JSON.parse(event.data);
                    
                    // Update HUD
                    document.getElementById('eye-state').innerText = data.eye_state;
                    document.getElementById('drowsiness-score').innerText = data.score;
                    
                    if (data.alarm) {
                        document.getElementById('system-status').innerText = "WARNING: DROWSY";
                        document.getElementById('system-status').className = "status-danger";
                        document.getElementById('eye-state').className = "status-danger";
                        dangerOverlay.style.display = 'block';
                        
                        // Play alarm
                        if (alarmAudio.paused) {
                            alarmAudio.play().catch(e => console.log("Audio play prevented by browser"));
                        }
                    } else {
                        document.getElementById('system-status').innerText = "SAFE";
                        document.getElementById('system-status').className = "status-safe";
                        document.getElementById('eye-state').className = "status-safe";
                        dangerOverlay.style.display = 'none';
                        alarmAudio.pause();
                    }
                    
                    // Draw bounding boxes
                    ctx.clearRect(0, 0, overlay.width, overlay.height);
                    ctx.lineWidth = 2;
                    
                    // Faces
                    ctx.strokeStyle = "#38bdf8";
                    data.faces.forEach(box => {
                        ctx.strokeRect(box[0], box[1], box[2], box[3]);
                    });
                    
                    // Eyes
                    ctx.strokeStyle = "#facc15";
                    data.left_eyes.forEach(box => {
                        ctx.strokeRect(box[0], box[1], box[2], box[3]);
                    });
                    data.right_eyes.forEach(box => {
                        ctx.strokeRect(box[0], box[1], box[2], box[3]);
                    });
                };
            }
        </script>
    </body>
    </html>
    """

@app.get("/alarm.wav")
async def get_alarm():
    from fastapi.responses import FileResponse
    return FileResponse(str(ALARM_PATH), media_type="audio/wav")

@app.websocket("/ws")
async def websocket_endpoint(websocket: WebSocket):
    await websocket.accept()
    score = 0
    
    try:
        while True:
            # Receive base64 image
            data = await websocket.receive_text()
            img_data = base64.b64decode(data)
            nparr = np.frombuffer(img_data, np.uint8)
            frame = cv2.imdecode(nparr, cv2.IMREAD_COLOR)
            
            if frame is None:
                continue
                
            gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
            
            faces = face_cascade.detectMultiScale(gray, minNeighbors=5, scaleFactor=1.1, minSize=(25,25))
            left_eyes = leye_cascade.detectMultiScale(gray)
            right_eyes = reye_cascade.detectMultiScale(gray)
            
            rpred = [99]
            lpred = [99]
            
            # Predict right eye
            for (x, y, w, h) in right_eyes:
                r_eye = frame[y:y+h, x:x+w]
                r_eye = cv2.cvtColor(r_eye, cv2.COLOR_BGR2GRAY)
                r_eye = cv2.resize(r_eye, (24,24))
                r_eye = r_eye / 255.0
                r_eye = r_eye.reshape(24, 24, -1)
                r_eye = np.expand_dims(r_eye, axis=0)
                
                # 1 = Open, 0 = Closed
                rpred = np.argmax(model.predict(r_eye, verbose=0), axis=-1)
                break
                
            # Predict left eye
            for (x, y, w, h) in left_eyes:
                l_eye = frame[y:y+h, x:x+w]
                l_eye = cv2.cvtColor(l_eye, cv2.COLOR_BGR2GRAY)
                l_eye = cv2.resize(l_eye, (24,24))
                l_eye = l_eye / 255.0
                l_eye = l_eye.reshape(24, 24, -1)
                l_eye = np.expand_dims(l_eye, axis=0)
                
                lpred = np.argmax(model.predict(l_eye, verbose=0), axis=-1)
                break
                
            # Calculate drowsiness logic
            # 1 = Open, 0 = Closed, 99 = Eye not detected
            if rpred[0] == 0 and lpred[0] == 0:
                score += 1
                eye_state = "Closed"
            elif (rpred[0] == 0 and lpred[0] == 99) or (lpred[0] == 0 and rpred[0] == 99):
                score += 1
                eye_state = "Closed"
            elif len(faces) > 0 and len(left_eyes) == 0 and len(right_eyes) == 0:
                # Face detected but neither eye detected (e.g., eyes closed)
                score += 1
                eye_state = "Closed"
            elif len(faces) == 0 and len(left_eyes) == 0 and len(right_eyes) == 0:
                eye_state = "No Face Detected"
            else:
                score -= 1
                eye_state = "Open"
                
            if score < 0:
                score = 0
                
            alarm = bool(score > 10)
            
            # Build payload
            payload = {
                "score": score,
                "eye_state": eye_state,
                "alarm": alarm,
                "faces": [[int(v) for v in f] for f in faces],
                "left_eyes": [[int(v) for v in e] for e in left_eyes],
                "right_eyes": [[int(v) for v in e] for e in right_eyes]
            }
            
            await websocket.send_json(payload)
            
    except WebSocketDisconnect:
        print("Client disconnected")
    except Exception as e:
        print(f"Error: {e}")
