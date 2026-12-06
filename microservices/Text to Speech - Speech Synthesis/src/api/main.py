from fastapi import FastAPI, HTTPException
from fastapi.responses import HTMLResponse, StreamingResponse
from pydantic import BaseModel
from transformers import VitsModel, AutoTokenizer
import torch
import scipy.io.wavfile
import io

app = FastAPI(title="Neural TTS API", description="Offline VITS Speech Synthesis Microservice")

print("Loading VITS Neural TTS Model...")
model_name = "kakao-enterprise/vits-ljs"
tokenizer = AutoTokenizer.from_pretrained(model_name)
model = VitsModel.from_pretrained(model_name)
print("Model loaded successfully.")

class TTSRequest(BaseModel):
    text: str

@app.get("/", response_class=HTMLResponse)
async def get_index():
    return """
    <!DOCTYPE html>
    <html lang="en">
    <head>
        <meta charset="UTF-8">
        <title>Neural Voice Studio</title>
        <style>
            body { font-family: 'Segoe UI', Tahoma, Geneva, Verdana, sans-serif; background-color: #0b0f19; color: #e2e8f0; text-align: center; margin: 0; padding: 20px; }
            h1 { color: #facc15; font-weight: 600; margin-bottom: 5px; }
            .container { max-width: 800px; margin: 0 auto; background: #1e293b; padding: 30px; border-radius: 12px; box-shadow: 0 4px 15px rgba(0,0,0,0.5); }
            textarea { width: 100%; height: 120px; background: #0f172a; border: 1px solid #334155; color: #e2e8f0; padding: 15px; border-radius: 6px; font-size: 1.1rem; margin-bottom: 20px; resize: vertical; box-sizing: border-box; font-family: inherit; }
            textarea:focus { outline: none; border-color: #facc15; }
            .btn { background-color: #ca8a04; color: #fff; font-weight: 600; cursor: pointer; padding: 12px 24px; border: none; border-radius: 6px; font-size: 1.1rem; transition: background 0.2s; }
            .btn:hover { background-color: #eab308; }
            
            .result-box { margin-top: 30px; text-align: center; background: #0f172a; padding: 30px; border-radius: 8px; border-left: 5px solid #facc15; display: none; }
            audio { width: 100%; margin-top: 15px; outline: none; }
            .status { margin-bottom: 15px; font-style: italic; color: #94a3b8; }
            .instructions { color: #94a3b8; margin-bottom: 30px; font-size: 0.95rem; }
            
            /* Custom Audio Player Styling for Webkit */
            audio::-webkit-media-controls-panel { background-color: #1e293b; }
            audio::-webkit-media-controls-play-button { background-color: #facc15; border-radius: 50%; }
        </style>
    </head>
    <body>
        <div class="container">
            <h1>Neural Voice Studio</h1>
            <p class="instructions">Type a script below to synthesize hyper-realistic speech entirely offline using a PyTorch VITS Neural Network.</p>
            
            <form id="tts-form">
                <textarea id="text-input" placeholder="Enter text to synthesize... (e.g., Hello, welcome to the neural voice studio.)" required></textarea>
                <br>
                <button type="submit" class="btn">🎙️ Generate Audio</button>
            </form>
            
            <div id="result" class="result-box">
                <div class="status" id="status-text">Synthesizing Voice...</div>
                <audio id="audio-player" controls></audio>
            </div>
        </div>

        <script>
            document.getElementById('tts-form').addEventListener('submit', async (e) => {
                e.preventDefault();
                const text = document.getElementById('text-input').value;
                const resultBox = document.getElementById('result');
                const statusText = document.getElementById('status-text');
                const audioPlayer = document.getElementById('audio-player');
                
                resultBox.style.display = 'block';
                statusText.innerText = "Running VITS Neural Network Inference...";
                audioPlayer.style.display = 'none';
                
                try {
                    const res = await fetch('/synthesize', {
                        method: 'POST',
                        headers: { 'Content-Type': 'application/json' },
                        body: JSON.stringify({ text: text })
                    });
                    
                    if (res.ok) {
                        const blob = await res.blob();
                        const url = window.URL.createObjectURL(blob);
                        audioPlayer.src = url;
                        audioPlayer.style.display = 'block';
                        statusText.innerText = "Synthesis Complete!";
                        audioPlayer.play();
                    } else {
                        const errorData = await res.json();
                        statusText.innerText = "Error: " + (errorData.detail || errorData.error || "Synthesis failed");
                    }
                } catch (err) {
                    statusText.innerText = "Network Error.";
                }
            });
        </script>
    </body>
    </html>
    """

@app.post("/synthesize")
async def synthesize_speech(req: TTSRequest):
    try:
        # Preprocess text
        inputs = tokenizer(req.text, return_tensors="pt")
        
        # Forward pass
        with torch.no_grad():
            output = model(**inputs).waveform
            
        # Extract audio numpy array
        audio_data = output.squeeze().numpy()
        
        # VITS sample rate is 22050
        sample_rate = model.config.sampling_rate
        
        # Write to in-memory wav file
        buffer = io.BytesIO()
        scipy.io.wavfile.write(buffer, rate=sample_rate, data=audio_data)
        buffer.seek(0)
        
        return StreamingResponse(buffer, media_type="audio/wav")
        
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))
