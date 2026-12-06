import os
import re
import shutil
import time
import uuid
from fastapi import FastAPI, UploadFile, File, Request, HTTPException
from fastapi.responses import HTMLResponse, StreamingResponse, FileResponse
import tempfile
import asyncio

# The legacy code expects these imports to work
from src.lstm import ActionClassificationLSTM
from src.video_analyzer import analyse_video, stream_video

# Detectron2 imports
from detectron2 import model_zoo
from detectron2.engine import DefaultPredictor
from detectron2.config import get_cfg

app = FastAPI(title="Action Recognition API", description="Deep Learning Video Analytics Microservice")

_SCRIPT_BASE_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
BASE_DIR = _SCRIPT_BASE_DIR if os.path.exists(os.path.join(_SCRIPT_BASE_DIR, "models")) else "/app"

UPLOAD_DIR = "/tmp/action_uploads"
os.makedirs(UPLOAD_DIR, exist_ok=True)

SAFE_FILENAME_RE = re.compile(r"^[A-Za-z0-9._-]+$")


def _validate_filename(filename: str) -> str:
    if not filename or "/" in filename or "\\" in filename or ".." in filename:
        raise HTTPException(status_code=400, detail="Invalid filename.")
    clean_name = os.path.basename(filename)
    if clean_name != filename or clean_name in {".", ".."} or not SAFE_FILENAME_RE.fullmatch(clean_name):
        raise HTTPException(status_code=400, detail="Invalid filename.")
    return clean_name


def _safe_join(base_dir: str, filename: str) -> str:
    base_real = os.path.realpath(base_dir)
    target_real = os.path.realpath(os.path.join(base_real, filename))
    if os.path.commonpath([base_real, target_real]) != base_real or target_real == base_real:
        raise HTTPException(status_code=400, detail="Invalid file path.")
    return target_real


print("Loading Detectron2 Model...")
cfg = get_cfg()
# Force CPU
cfg.MODEL.DEVICE = "cpu"
cfg.merge_from_file(model_zoo.get_config_file("COCO-Keypoints/keypoint_rcnn_R_50_FPN_3x.yaml"))
cfg.MODEL.ROI_HEADS.SCORE_THRESH_TEST = 0.5
cfg.MODEL.WEIGHTS = model_zoo.get_checkpoint_url("COCO-Keypoints/keypoint_rcnn_R_50_FPN_3x.yaml")
pose_detector = DefaultPredictor(cfg)
print("Detectron2 loaded.")

print("Loading LSTM Classifier...")
# The legacy code expects ActionClassificationLSTM to have load_from_checkpoint
lstm_classifier = ActionClassificationLSTM.load_from_checkpoint(os.path.join(BASE_DIR, "models", "saved_model.ckpt"))
lstm_classifier.eval()
print("LSTM loaded successfully.")


@app.get("/", response_class=HTMLResponse)
async def get_index():
    return """
    <!DOCTYPE html>
    <html lang="en">
    <head>
        <meta charset="UTF-8">
        <title>Action Intelligence Dashboard</title>
        <style>
            body { font-family: 'Segoe UI', Tahoma, Geneva, Verdana, sans-serif; background-color: #0f172a; color: #f8fafc; text-align: center; margin: 0; padding: 20px; }
            h1 { color: #f43f5e; font-weight: 600; margin-bottom: 5px; }
            .container { max-width: 1000px; margin: 0 auto; background: #1e293b; padding: 30px; border-radius: 12px; box-shadow: 0 10px 25px rgba(0,0,0,0.5); }
            
            .upload-btn { background-color: #f43f5e; color: #fff; font-weight: 700; cursor: pointer; padding: 12px 24px; border: none; border-radius: 6px; font-size: 1.1rem; transition: background 0.2s; margin-top: 15px; }
            .upload-btn:hover { background-color: #e11d48; }
            .upload-btn:disabled { background-color: #475569; cursor: not-allowed; }
            input[type="file"] { display: none; }
            .custom-file-upload { display: inline-block; padding: 12px 24px; cursor: pointer; background: #334155; color: #f8fafc; border-radius: 6px; margin: 10px; transition: background 0.3s; border: 1px solid #475569; font-weight: 600; }
            .custom-file-upload:hover { background: #475569; }
            
            .progress-container { width: 100%; background-color: #334155; border-radius: 6px; margin-top: 20px; display: none; overflow: hidden; }
            .progress-bar { width: 0%; height: 20px; background-color: #10b981; transition: width 0.3s; }
            
            .video-player { width: 100%; max-width: 800px; margin: 30px auto; border: 2px solid #334155; border-radius: 8px; display: none; background: #000; }
            
            .status { font-style: italic; color: #94a3b8; margin-top: 15px; }
            .instructions { color: #94a3b8; margin-bottom: 30px; font-size: 0.95rem; }
        </style>
    </head>
    <body>
        <div class="container">
            <h1>Action Intelligence Surveillance</h1>
            <p class="instructions">Upload a surveillance video. The Detectron2 R-CNN will extract skeletal wireframes, and the temporal PyTorch LSTM will classify the human actions.</p>
            
            <form id="upload-form">
                <label class="custom-file-upload">
                    <input type="file" id="video-upload" accept="video/mp4" required>
                    🎥 Select Video File
                </label>
                <br>
                <button type="submit" id="submit-btn" class="upload-btn">⚡ Run Action Analysis</button>
            </form>
            
            <div class="status" id="status-text">Waiting for video stream...</div>
            
            <div class="progress-container" id="progress-container">
                <div class="progress-bar" id="progress-bar"></div>
            </div>
            
            <video id="result-video" class="video-player" controls autoplay loop></video>
            
            <!-- Sample Video fallback -->
            <div style="margin-top: 40px; padding-top: 20px; border-top: 1px solid #334155;">
                <p style="color: #94a3b8;">Or run the system on the default Sample Video:</p>
                <button onclick="runSample()" class="upload-btn" style="background-color: #0284c7;">▶ Run Sample Video</button>
            </div>
        </div>

        <script>
            document.getElementById('video-upload').addEventListener('change', function(e) {
                if(e.target.files.length > 0) {
                    document.getElementById('status-text').innerText = `Selected: ${e.target.files[0].name}. Ready for inference.`;
                }
            });

            async function processVideo(formData) {
                const statusText = document.getElementById('status-text');
                const btn = document.getElementById('submit-btn');
                const progressContainer = document.getElementById('progress-container');
                const progressBar = document.getElementById('progress-bar');
                const resultVideo = document.getElementById('result-video');
                
                btn.disabled = true;
                statusText.innerText = "Uploading tensor chunks to memory...";
                progressContainer.style.display = 'block';
                progressBar.style.width = '0%';
                resultVideo.style.display = 'none';
                
                try {
                    // 1. Upload Video
                    const uploadRes = await fetch('/upload-video', { method: 'POST', body: formData });
                    const uploadData = await uploadRes.json();
                    
                    if (!uploadRes.ok) throw new Error("Upload failed.");
                    
                    const filename = uploadData.filename;
                    statusText.innerText = "Running Detectron2 R-CNN & LSTM Pipeline...";
                    
                    // 2. Stream SSE progress from the analysis endpoint
                    const eventSource = new EventSource(`/analyze/${encodeURIComponent(filename)}`);
                    
                    eventSource.onmessage = function(event) {
                        const progress = parseInt(event.data);
                        progressBar.style.width = progress + '%';
                        statusText.innerText = `Analyzing Deep Learning Frames: ${progress}%`;
                        
                        if (progress >= 100) {
                            eventSource.close();
                            statusText.innerText = "Analysis Complete. Streaming Result.";
                            resultVideo.src = `/result_video/${encodeURIComponent(filename)}`;
                            resultVideo.style.display = 'block';
                            btn.disabled = false;
                        }
                    };
                    
                    eventSource.onerror = function(err) {
                        eventSource.close();
                        statusText.innerText = "Error during analysis stream.";
                        btn.disabled = false;
                    };
                    
                } catch (err) {
                    statusText.innerText = "Network Error.";
                    btn.disabled = false;
                }
            }

            document.getElementById('upload-form').addEventListener('submit', (e) => {
                e.preventDefault();
                const file = document.getElementById('video-upload').files[0];
                if (!file) return;
                
                const formData = new FormData();
                formData.append('file', file);
                processVideo(formData);
            });
            
            function runSample() {
                // The sample video is already on disk at /app/sample_video.mp4
                // We'll mimic the upload process by hitting a special route
                fetch('/use-sample', { method: 'POST' })
                    .then(res => res.json())
                    .then(data => {
                        const formData = new FormData(); // fake
                        processVideo_withFilename(data.filename);
                    });
            }
            
            async function processVideo_withFilename(filename) {
                const statusText = document.getElementById('status-text');
                const btn = document.getElementById('submit-btn');
                const progressContainer = document.getElementById('progress-container');
                const progressBar = document.getElementById('progress-bar');
                const resultVideo = document.getElementById('result-video');
                
                btn.disabled = true;
                progressContainer.style.display = 'block';
                progressBar.style.width = '0%';
                resultVideo.style.display = 'none';
                
                statusText.innerText = "Running Detectron2 R-CNN & LSTM Pipeline on Sample...";
                
                const eventSource = new EventSource(`/analyze/${encodeURIComponent(filename)}`);
                
                eventSource.onmessage = function(event) {
                    const progress = parseInt(event.data);
                    progressBar.style.width = progress + '%';
                    statusText.innerText = `Analyzing Deep Learning Frames: ${progress}%`;
                    
                    if (progress >= 100) {
                        eventSource.close();
                        statusText.innerText = "Analysis Complete. Streaming Result.";
                        resultVideo.src = `/result_video/${encodeURIComponent(filename)}`;
                        resultVideo.style.display = 'block';
                        btn.disabled = false;
                    }
                };
            }
        </script>
    </body>
    </html>
    """

@app.post("/upload-video")
async def upload_video(file: UploadFile = File(...)):
    raw_filename = file.filename or ""
    if not raw_filename or "/" in raw_filename or "\\" in raw_filename or ".." in raw_filename:
        raise HTTPException(status_code=400, detail="Invalid filename.")

    base_name = os.path.basename(raw_filename)
    stem, ext = os.path.splitext(base_name)
    safe_stem = re.sub(r"[^A-Za-z0-9_-]", "_", stem)[:50] or "video"
    ext = ext.lower()
    safe_ext = ext if re.fullmatch(r"\.[a-z0-9]{1,5}", ext) else ".mp4"
    filename = _validate_filename(f"{uuid.uuid4().hex}_{safe_stem}{safe_ext}")
    filepath = _safe_join(UPLOAD_DIR, filename)

    with open(filepath, "wb") as f:
        f.write(await file.read())

    return {"filename": filename}

@app.post("/use-sample")
async def use_sample():
    sample_src = os.path.join(BASE_DIR, "sample_video.mp4")
    if not os.path.exists(sample_src):
        raise HTTPException(status_code=404, detail="Sample video not found.")
    dest_path = _safe_join(UPLOAD_DIR, "sample_video.mp4")
    shutil.copy(sample_src, dest_path)
    return {"filename": "sample_video.mp4"}

@app.get("/analyze/{filename}")
async def analyze(filename: str):
    # The legacy analyse_video writes 'res_{file_name}' into the CWD (BASE_DIR in Docker).
    safe_name = _validate_filename(filename)
    filepath = _safe_join(UPLOAD_DIR, safe_name)
    if not os.path.exists(filepath):
        raise HTTPException(status_code=404, detail="Uploaded video not found.")

    # analyse_video is a generator yielding SSE events like 'data:100\n\n'
    return StreamingResponse(analyse_video(pose_detector, lstm_classifier, filepath), media_type="text/event-stream")

@app.get("/result_video/{filename}")
async def get_result_video(filename: str):
    # Legacy code writes 'res_{basename}' to the current working directory (BASE_DIR in Docker).
    safe_name = _validate_filename(filename)
    res_name = f"res_{safe_name}"
    res_file = _safe_join(BASE_DIR, res_name)
    if not os.path.exists(res_file):
        cwd_candidate = _safe_join(os.getcwd(), res_name)
        if os.path.exists(cwd_candidate):
            res_file = cwd_candidate
    if os.path.exists(res_file):
        return FileResponse(res_file, media_type="video/mp4")
    raise HTTPException(status_code=404, detail="File not found.")
