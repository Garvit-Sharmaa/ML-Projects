from fastapi import FastAPI, Form
from fastapi.responses import HTMLResponse
from pydantic import BaseModel
from transformers import pipeline
import torch

app = FastAPI(title="Content Moderation API", description="HuggingFace Auto-Moderation Microservice")

print("Loading HuggingFace Toxic-BERT Model...")
# Use pipeline, force return_all_scores=True to get prob for all 6 classes
# Note: In newer transformers versions, return_all_scores is deprecated in favor of top_k=None
classifier = pipeline("text-classification", model="unitary/toxic-bert", top_k=None)
print("Model loaded successfully.")

class ModerationRequest(BaseModel):
    text: str

@app.get("/", response_class=HTMLResponse)
async def get_index():
    return """
    <!DOCTYPE html>
    <html lang="en">
    <head>
        <meta charset="UTF-8">
        <title>Content Moderation</title>
        <style>
            body { font-family: 'Inter', 'Segoe UI', Tahoma, Geneva, Verdana, sans-serif; background-color: #0d1117; color: #c9d1d9; text-align: center; margin: 0; padding: 20px; }
            h1 { color: #58a6ff; font-weight: 600; margin-bottom: 5px; }
            .container { max-width: 800px; margin: 0 auto; background: #161b22; padding: 30px; border-radius: 12px; border: 1px solid #30363d; box-shadow: 0 4px 15px rgba(0,0,0,0.5); }
            textarea { width: 100%; height: 120px; background: #0d1117; border: 1px solid #30363d; color: #c9d1d9; padding: 15px; border-radius: 6px; font-size: 1rem; margin-bottom: 20px; resize: vertical; box-sizing: border-box; font-family: inherit; }
            textarea:focus { outline: none; border-color: #58a6ff; }
            .upload-btn { background-color: #238636; color: #fff; font-weight: 600; cursor: pointer; padding: 12px 24px; border: none; border-radius: 6px; font-size: 1.1rem; transition: background 0.2s; }
            .upload-btn:hover { background-color: #2ea043; }
            .result-box { margin-top: 30px; text-align: left; display: none; }
            .progress-container { margin-bottom: 15px; }
            .progress-label { display: flex; justify-content: space-between; margin-bottom: 5px; font-weight: 600; font-size: 0.95rem; }
            .progress-bar { width: 100%; height: 10px; background: #30363d; border-radius: 5px; overflow: hidden; }
            .progress-fill { height: 100%; background: #238636; border-radius: 5px; transition: width 0.5s ease, background-color 0.5s ease; }
            .alert-box { padding: 15px; border-radius: 6px; font-weight: bold; font-size: 1.2rem; text-align: center; margin-bottom: 20px; }
            .alert-safe { background: rgba(46, 160, 67, 0.15); border: 1px solid #2ea043; color: #3fb950; }
            .alert-danger { background: rgba(248, 81, 73, 0.15); border: 1px solid #f85149; color: #ff7b72; }
            .instructions { color: #8b949e; margin-bottom: 30px; font-size: 0.95rem; }
        </style>
    </head>
    <body>
        <div class="container">
            <h1>Auto-Moderation AI</h1>
            <p class="instructions">Type a comment below to test the Transformer's toxicity classification in real-time.</p>
            
            <form id="mod-form">
                <textarea id="comment-input" placeholder="Enter a comment to analyze..." required></textarea>
                <br>
                <button type="submit" class="upload-btn">Run Moderation Filter</button>
            </form>
            
            <div id="result" class="result-box">
                <div id="alert-banner" class="alert-box alert-safe">Content is Safe</div>
                <div id="bars"></div>
            </div>
        </div>

        <script>
            document.getElementById('mod-form').addEventListener('submit', async (e) => {
                e.preventDefault();
                const text = document.getElementById('comment-input').value;
                const resultBox = document.getElementById('result');
                const barsContainer = document.getElementById('bars');
                const alertBanner = document.getElementById('alert-banner');
                
                resultBox.style.display = 'block';
                barsContainer.innerHTML = "<p style='text-align:center;'>Running transformer inference...</p>";
                alertBanner.style.display = 'none';
                
                try {
                    const res = await fetch('/moderate', {
                        method: 'POST',
                        headers: { 'Content-Type': 'application/json' },
                        body: JSON.stringify({ text: text })
                    });
                    const data = await res.json();
                    
                    alertBanner.style.display = 'block';
                    if (data.requires_moderation) {
                        alertBanner.className = "alert-box alert-danger";
                        alertBanner.innerText = "⚠️ Content Flagged for Moderation";
                    } else {
                        alertBanner.className = "alert-box alert-safe";
                        alertBanner.innerText = "✅ Content is Safe";
                    }
                    
                    barsContainer.innerHTML = "";
                    
                    // Sort scores highest to lowest
                    data.scores.sort((a, b) => b.score - a.score);
                    
                    data.scores.forEach(item => {
                        const prob = (item.score * 100).toFixed(2);
                        
                        let color = "#3fb950"; // Green
                        if (item.score > 0.8) color = "#ff7b72"; // Red
                        else if (item.score > 0.4) color = "#d29922"; // Yellow
                        
                        const html = `
                            <div class="progress-container">
                                <div class="progress-label">
                                    <span>${item.label.toUpperCase()}</span>
                                    <span style="color:${color}">${prob}%</span>
                                </div>
                                <div class="progress-bar">
                                    <div class="progress-fill" style="width: ${prob}%; background-color: ${color};"></div>
                                </div>
                            </div>
                        `;
                        barsContainer.innerHTML += html;
                    });
                    
                } catch (err) {
                    barsContainer.innerHTML = "<p style='color:#ff7b72'>Error connecting to Moderation Engine.</p>";
                }
            });
        </script>
    </body>
    </html>
    """

@app.post("/moderate")
async def moderate_text(req: ModerationRequest):
    # Run inference
    results = classifier(req.text, truncation=True)
    
    # In some transformers versions, it returns a list of lists.
    scores = results[0] if isinstance(results[0], list) else results
    
    # Check if any toxicity score exceeds threshold (e.g. 0.8)
    # The labels in unitary/toxic-bert usually include: toxic, severe_toxic, obscene, threat, insult, identity_hate
    requires_mod = any(item['score'] > 0.8 for item in scores)
    
    return {
        "requires_moderation": requires_mod,
        "scores": scores
    }
