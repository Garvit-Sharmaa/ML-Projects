from fastapi import FastAPI, HTTPException
from fastapi.responses import HTMLResponse
from pydantic import BaseModel
from transformers import pipeline
import torch

app = FastAPI(title="Summarization API", description="Abstractive Text Summarization Microservice")

print("Loading HuggingFace BART Summarization Model...")
# Use pipeline for easy batching/inference
summarizer = pipeline("summarization", model="sshleifer/distilbart-cnn-12-6")
print("Model loaded successfully.")

class SummaryRequest(BaseModel):
    text: str

@app.get("/", response_class=HTMLResponse)
async def get_index():
    return """
    <!DOCTYPE html>
    <html lang="en">
    <head>
        <meta charset="UTF-8">
        <title>Content Intelligence</title>
        <style>
            body { font-family: 'Segoe UI', Tahoma, Geneva, Verdana, sans-serif; background-color: #0d1117; color: #c9d1d9; text-align: center; margin: 0; padding: 20px; }
            h1 { color: #d2a8ff; font-weight: 600; margin-bottom: 5px; }
            .container { max-width: 1000px; margin: 0 auto; background: #161b22; padding: 30px; border-radius: 12px; border: 1px solid #30363d; box-shadow: 0 4px 15px rgba(0,0,0,0.5); }
            
            .layout-split { display: flex; flex-direction: row; gap: 20px; margin-top: 30px; align-items: stretch; }
            .pane { flex: 1; display: flex; flex-direction: column; }
            
            textarea { width: 100%; flex: 1; min-height: 350px; background: #0d1117; border: 1px solid #30363d; color: #c9d1d9; padding: 15px; border-radius: 6px; font-size: 1rem; resize: vertical; box-sizing: border-box; font-family: inherit; line-height: 1.5; }
            textarea:focus { outline: none; border-color: #d2a8ff; }
            
            .summary-box { flex: 1; background: #0d1117; border: 1px solid #30363d; padding: 20px; border-radius: 6px; text-align: left; overflow-y: auto; font-size: 1.05rem; line-height: 1.6; border-top: 4px solid #d2a8ff; }
            
            .btn { background-color: #8957e5; color: #fff; font-weight: 600; cursor: pointer; padding: 12px 24px; border: none; border-radius: 6px; font-size: 1.1rem; transition: background 0.2s; margin-top: 20px; width: 100%; }
            .btn:hover { background-color: #a371f7; }
            
            .status { font-style: italic; color: #8b949e; margin-top: 15px; }
            .instructions { color: #8b949e; margin-bottom: 30px; font-size: 0.95rem; }
        </style>
    </head>
    <body>
        <div class="container">
            <h1>Content Intelligence Dashboard</h1>
            <p class="instructions">Paste a large text, article, or document. The PyTorch BART Neural Network will generate a highly accurate, abstractive summary.</p>
            
            <form id="summary-form">
                <div class="layout-split">
                    <div class="pane">
                        <h3 style="margin-top:0; color:#c9d1d9;">Original Text</h3>
                        <textarea id="text-input" placeholder="Paste your article here..." required></textarea>
                    </div>
                    <div class="pane">
                        <h3 style="margin-top:0; color:#c9d1d9;">AI Summary</h3>
                        <div id="result" class="summary-box">
                            <span style="color:#8b949e;">Summarized output will appear here...</span>
                        </div>
                    </div>
                </div>
                <button type="submit" class="btn">⚡ Generate Abstractive Summary</button>
            </form>
            
            <div class="status" id="status-text">Ready.</div>
        </div>

        <script>
            document.getElementById('summary-form').addEventListener('submit', async (e) => {
                e.preventDefault();
                const text = document.getElementById('text-input').value;
                const resultBox = document.getElementById('result');
                const statusText = document.getElementById('status-text');
                
                statusText.innerText = "Running PyTorch BART Inference... Please wait.";
                resultBox.innerHTML = `<span style="color:#8957e5;">Summarizing...</span>`;
                
                try {
                    const res = await fetch('/summarize', {
                        method: 'POST',
                        headers: { 'Content-Type': 'application/json' },
                        body: JSON.stringify({ text: text })
                    });
                    
                    const data = await res.json();
                    
                    if (res.ok) {
                        resultBox.innerText = data.summary;
                        statusText.innerText = "Summarization Complete.";
                    } else {
                        resultBox.innerHTML = `<span style="color:#ff7b72;">Error generating summary.</span>`;
                        statusText.innerText = "Error: " + (data.detail || data.error || "Summarization failed");
                    }
                } catch (err) {
                    resultBox.innerHTML = `<span style="color:#ff7b72;">Network Error.</span>`;
                    statusText.innerText = "Failed to connect to API.";
                }
            });
        </script>
    </body>
    </html>
    """

@app.post("/summarize")
async def summarize_text(req: SummaryRequest):
    try:
        # BART needs a min/max length. If text is short, we adjust to prevent crashing.
        input_length = len(req.text.split())
        if input_length < 20:
            return {"summary": "Text is too short to summarize."}
            
        max_length = min(130, input_length)
        min_length = min(30, int(input_length / 2))
        
        # Run inference
        result = summarizer(req.text, max_length=max_length, min_length=min_length, do_sample=False, truncation=True)
        
        return {"summary": result[0]['summary_text']}
        
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))
