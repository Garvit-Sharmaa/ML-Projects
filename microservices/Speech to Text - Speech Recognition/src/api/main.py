from fastapi import FastAPI, UploadFile, File, HTTPException
from fastapi.responses import HTMLResponse
from transformers import pipeline
import torch
import os
import re
import shutil
import uuid

app = FastAPI(title="Speech Recognition API", description="Offline OpenAI Whisper Microservice")

print("Loading Whisper ASR Model (this may take a moment)...")
# Initialize the Whisper pipeline
# We use chunk_length_s to handle long audio files
asr_pipeline = pipeline(
    "automatic-speech-recognition",
    model="openai/whisper-tiny",
    chunk_length_s=30,
    device="cpu"
)
print("Whisper Model loaded successfully.")

@app.get("/", response_class=HTMLResponse)
async def get_index():
    return """
    <!DOCTYPE html>
    <html lang="en">
    <head>
        <meta charset="UTF-8">
        <title>Voice AI Transcription</title>
        <style>
            body { font-family: 'Segoe UI', Tahoma, Geneva, Verdana, sans-serif; background-color: #1a1a2e; color: #e0e0e0; text-align: center; margin: 0; padding: 20px; }
            h1 { color: #e94560; font-weight: 600; margin-bottom: 5px; }
            .container { max-width: 800px; margin: 0 auto; background: #16213e; padding: 30px; border-radius: 12px; box-shadow: 0 4px 15px rgba(0,0,0,0.5); }
            .btn { color: #fff; font-weight: 600; cursor: pointer; padding: 12px 24px; border: none; border-radius: 6px; font-size: 1.1rem; transition: background 0.2s; margin: 10px; }
            .btn-primary { background-color: #e94560; }
            .btn-primary:hover { background-color: #d13d56; }
            .btn-secondary { background-color: #0f3460; border: 1px solid #e94560; }
            .btn-secondary:hover { background-color: #1a4a82; }
            .btn-recording { background-color: #ff0000; animation: pulse 1.5s infinite; }
            @keyframes pulse { 0% { transform: scale(1); } 50% { transform: scale(1.05); } 100% { transform: scale(1); } }
            
            input[type="file"] { display: none; }
            .custom-file-upload { display: inline-block; padding: 12px 24px; cursor: pointer; background: #0f3460; border-radius: 6px; margin: 10px; transition: background 0.3s; border: 1px solid #e94560; font-weight: 600; color: white; }
            .custom-file-upload:hover { background: #1a4a82; }
            
            .result-box { margin-top: 30px; text-align: left; background: #0f3460; padding: 20px; border-radius: 8px; border-left: 5px solid #e94560; min-height: 100px; }
            .transcription-text { font-size: 1.1rem; line-height: 1.6; color: #fff; }
            .status { margin-top: 15px; font-style: italic; color: #a0a0a0; }
            .instructions { color: #a0a0a0; margin-bottom: 30px; font-size: 0.95rem; }
        </style>
    </head>
    <body>
        <div class="container">
            <h1>Offline Whisper ASR</h1>
            <p class="instructions">Record audio from your microphone or upload an audio file for state-of-the-art offline transcription powered by OpenAI's Whisper.</p>
            
            <div>
                <button id="record-btn" class="btn btn-primary">🎤 Start Recording</button>
                <label class="custom-file-upload">
                    <input type="file" id="audio-upload" accept="audio/*">
                    📁 Upload Audio File
                </label>
            </div>
            
            <div class="status" id="status-text">Ready.</div>
            
            <div class="result-box">
                <div class="transcription-text" id="transcription">Transcription will appear here...</div>
            </div>
        </div>

        <script>
            let mediaRecorder;
            let audioChunks = [];
            const recordBtn = document.getElementById('record-btn');
            const statusText = document.getElementById('status-text');
            const transcriptionDiv = document.getElementById('transcription');
            const audioUpload = document.getElementById('audio-upload');

            // Handle file upload
            audioUpload.addEventListener('change', async (e) => {
                const file = e.target.files[0];
                if (!file) return;
                
                await sendAudioToAPI(file);
            });

            // Handle Recording
            recordBtn.addEventListener('click', async () => {
                if (mediaRecorder && mediaRecorder.state === 'recording') {
                    // Stop recording
                    mediaRecorder.stop();
                    recordBtn.innerText = "🎤 Start Recording";
                    recordBtn.className = "btn btn-primary";
                    statusText.innerText = "Processing audio...";
                } else {
                    // Start recording
                    try {
                        const stream = await navigator.mediaDevices.getUserMedia({ audio: true });
                        mediaRecorder = new MediaRecorder(stream);
                        
                        mediaRecorder.ondataavailable = event => {
                            audioChunks.push(event.data);
                        };
                        
                        mediaRecorder.onstop = async () => {
                            stream.getTracks().forEach(track => track.stop());
                            const audioBlob = new Blob(audioChunks, { type: 'audio/webm' });
                            audioChunks = [];
                            // Convert blob to File object
                            const file = new File([audioBlob], "recording.webm", { type: 'audio/webm' });
                            await sendAudioToAPI(file);
                        };
                        
                        mediaRecorder.start();
                        recordBtn.innerText = "⏹ Stop Recording";
                        recordBtn.className = "btn btn-recording";
                        statusText.innerText = "Recording... (speak clearly)";
                    } catch (err) {
                        alert("Microphone access denied or not available.");
                    }
                }
            });

            async function sendAudioToAPI(file) {
                statusText.innerText = "Running Whisper Inference...";
                transcriptionDiv.innerText = "Transcribing...";
                
                const formData = new FormData();
                formData.append('file', file);
                
                try {
                    const res = await fetch('/transcribe', {
                        method: 'POST',
                        body: formData
                    });
                    
                    const data = await res.json();
                    
                    if (res.ok) {
                        transcriptionDiv.innerText = data.text;
                        statusText.innerText = `Transcription Complete.`;
                    } else {
                        transcriptionDiv.innerText = "Error: " + (data.detail || data.error || "Transcription failed");
                        statusText.innerText = "Failed.";
                    }
                } catch (err) {
                    transcriptionDiv.innerText = "Network Error.";
                    statusText.innerText = "Failed to connect to API.";
                }
            }
        </script>
    </body>
    </html>
    """

@app.post("/transcribe")
async def transcribe_audio(file: UploadFile = File(...)):
    # Save the uploaded file temporarily using a safe unique filename
    raw_name = os.path.basename(file.filename or "")
    ext = os.path.splitext(raw_name)[1].lower()
    if not re.fullmatch(r"\.[a-z0-9]{1,10}", ext):
        ext = ".tmp"
    temp_file_path = os.path.join("/tmp", f"{uuid.uuid4().hex}{ext}")
    
    try:
        with open(temp_file_path, "wb") as buffer:
            shutil.copyfileobj(file.file, buffer)
            
        # Run Whisper Pipeline
        # pipeline accepts path to audio file, taking care of ffmpeg loading internally
        result = asr_pipeline(temp_file_path)
        
        return {"text": result["text"].strip()}
        
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))
        
    finally:
        # Cleanup
        if os.path.exists(temp_file_path):
            os.remove(temp_file_path)
