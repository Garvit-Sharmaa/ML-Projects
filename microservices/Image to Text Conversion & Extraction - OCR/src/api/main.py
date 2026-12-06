from fastapi import FastAPI, UploadFile, File, HTTPException
from fastapi.responses import HTMLResponse
import easyocr
import io
import numpy as np
from PIL import Image

app = FastAPI(title="Document AI API", description="Intelligent Document Processing using EasyOCR (PyTorch)")

print("Loading EasyOCR Neural Network Models...")
# Initialize reader with English. GPU=False for generic CPU docker containers.
reader = easyocr.Reader(['en'], gpu=False)
print("EasyOCR Engine initialized.")

@app.get("/", response_class=HTMLResponse)
async def get_index():
    return """
    <!DOCTYPE html>
    <html lang="en">
    <head>
        <meta charset="UTF-8">
        <title>Document AI Studio</title>
        <style>
            body { font-family: 'Segoe UI', Tahoma, Geneva, Verdana, sans-serif; background-color: #f8fafc; color: #334155; text-align: center; margin: 0; padding: 20px; }
            h1 { color: #2563eb; font-weight: 600; margin-bottom: 5px; }
            .container { max-width: 900px; margin: 0 auto; background: #ffffff; padding: 30px; border-radius: 12px; box-shadow: 0 10px 25px rgba(0,0,0,0.1); }
            
            .upload-btn { background-color: #3b82f6; color: #fff; font-weight: 600; cursor: pointer; padding: 12px 24px; border: none; border-radius: 6px; font-size: 1.1rem; transition: background 0.2s; margin-top: 15px; }
            .upload-btn:hover { background-color: #2563eb; }
            input[type="file"] { display: none; }
            .custom-file-upload { display: inline-block; padding: 12px 24px; cursor: pointer; background: #e2e8f0; color: #475569; border-radius: 6px; margin: 10px; transition: background 0.3s; border: 1px solid #cbd5e1; font-weight: 600; }
            .custom-file-upload:hover { background: #cbd5e1; }
            
            .layout-split { display: flex; flex-direction: row; gap: 20px; margin-top: 30px; align-items: flex-start; }
            .image-pane, .text-pane { flex: 1; background: #f1f5f9; border-radius: 8px; padding: 20px; min-height: 400px; border: 1px solid #e2e8f0; }
            
            #preview { max-width: 100%; max-height: 500px; border-radius: 6px; display: none; box-shadow: 0 4px 6px rgba(0,0,0,0.1); }
            
            .text-pane { text-align: left; overflow-y: auto; max-height: 500px; }
            .extracted-block { padding: 10px; border-bottom: 1px solid #cbd5e1; font-size: 1.05rem; display: flex; justify-content: space-between; align-items: center; }
            .confidence-badge { background: #dcfce7; color: #166534; padding: 4px 8px; border-radius: 12px; font-size: 0.8rem; font-weight: bold; }
            
            .status { font-style: italic; color: #64748b; margin-top: 15px; }
            .instructions { color: #64748b; margin-bottom: 30px; font-size: 0.95rem; }
        </style>
    </head>
    <body>
        <div class="container">
            <h1>Intelligent Document Extraction</h1>
            <p class="instructions">Upload a receipt, invoice, or handwritten document. The PyTorch EasyOCR engine will digitize the text.</p>
            
            <form id="ocr-form">
                <label class="custom-file-upload">
                    <input type="file" id="image-upload" accept="image/*" onchange="previewImage(event)" required>
                    🖼️ Select Document Image
                </label>
                <br>
                <button type="submit" class="upload-btn">Process Document</button>
            </form>
            
            <div class="status" id="status-text">Waiting for upload...</div>
            
            <div class="layout-split">
                <div class="image-pane">
                    <h3 style="margin-top:0; color:#475569;">Document View</h3>
                    <img id="preview" />
                </div>
                <div class="text-pane" id="text-results">
                    <h3 style="margin-top:0; color:#475569;">Digitized Data</h3>
                    <div style="color: #94a3b8; text-align:center; margin-top: 50px;">Extraction results will appear here.</div>
                </div>
            </div>
        </div>

        <script>
            function previewImage(event) {
                const reader = new FileReader();
                reader.onload = function() {
                    const output = document.getElementById('preview');
                    output.src = reader.result;
                    output.style.display = 'block';
                }
                reader.readAsDataURL(event.target.files[0]);
                document.getElementById('status-text').innerText = "Image loaded. Ready for processing.";
            }

            document.getElementById('ocr-form').addEventListener('submit', async (e) => {
                e.preventDefault();
                const file = document.getElementById('image-upload').files[0];
                if (!file) return;
                
                const statusText = document.getElementById('status-text');
                const textResults = document.getElementById('text-results');
                
                statusText.innerText = "Running PyTorch Neural OCR... Please wait.";
                textResults.innerHTML = `<h3 style="margin-top:0; color:#475569;">Digitized Data</h3><div style="color: #3b82f6; text-align:center; margin-top: 50px;">Analyzing document layout and running text recognition...</div>`;
                
                const formData = new FormData();
                formData.append('file', file);
                
                try {
                    const res = await fetch('/extract', {
                        method: 'POST',
                        body: formData
                    });
                    
                    if (res.ok) {
                        const data = await res.json();
                        statusText.innerText = `Extraction Complete: Found ${data.extractions.length} text blocks.`;
                        
                        textResults.replaceChildren();
                        const heading = document.createElement('h3');
                        heading.style.marginTop = '0';
                        heading.style.color = '#475569';
                        heading.textContent = 'Digitized Data';
                        textResults.appendChild(heading);

                        data.extractions.forEach(block => {
                            const conf = (block.confidence * 100).toFixed(1);
                            const row = document.createElement('div');
                            row.className = 'extracted-block';

                            const textSpan = document.createElement('span');
                            textSpan.textContent = block.text;

                            const confSpan = document.createElement('span');
                            confSpan.className = 'confidence-badge';
                            confSpan.textContent = `${conf}%`;

                            row.appendChild(textSpan);
                            row.appendChild(confSpan);
                            textResults.appendChild(row);
                        });
                        
                        if (data.extractions.length === 0) {
                            const emptyDiv = document.createElement('div');
                            emptyDiv.style.textAlign = 'center';
                            emptyDiv.style.marginTop = '20px';
                            emptyDiv.style.color = '#ef4444';
                            emptyDiv.textContent = 'No text found in document.';
                            textResults.appendChild(emptyDiv);
                        }
                    } else {
                        statusText.innerText = "Error extracting document.";
                    }
                } catch (err) {
                    statusText.innerText = "Network Error.";
                }
            });
        </script>
    </body>
    </html>
    """

@app.post("/extract")
async def extract_text(file: UploadFile = File(...)):
    try:
        contents = await file.read()
        image = Image.open(io.BytesIO(contents)).convert('RGB')
        
        # Convert PIL Image to OpenCV format (numpy array)
        img_np = np.array(image)
        
        # EasyOCR expects BGR format usually, but RGB works as well
        # run inference
        results = reader.readtext(img_np)
        
        # Parse results
        # format of easyocr result: [([[x,y], [x,y], [x,y], [x,y]], text, confidence)]
        parsed = []
        for bbox, text, conf in results:
            parsed.append({
                "text": text,
                "confidence": float(conf),
                "bounding_box": [[int(coord) for coord in pt] for pt in bbox]
            })
            
        return {"extractions": parsed}
        
    except HTTPException:
        raise
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))
