from fastapi import FastAPI, UploadFile, File, HTTPException
from fastapi.responses import HTMLResponse, StreamingResponse
import cv2
import numpy as np
import io

app = FastAPI(title="Autopilot Vision API", description="Autonomous Driving Lane Detection Microservice")

def region_of_interest(img, vertices):
    # Define a blank matrix that matches the image height/width.
    mask = np.zeros_like(img)
    # Fill inside the polygon
    cv2.fillPoly(mask, vertices, 255)
    # Returning the image only where mask pixels match
    masked_image = cv2.bitwise_and(img, mask)
    return masked_image

def draw_the_lines(img, lines):
    # Create a blank image that matches the original image
    line_image = np.zeros((img.shape[0], img.shape[1], 3), dtype=np.uint8)
    if lines is not None:
        for line in lines:
            for x1, y1, x2, y2 in line:
                # Draw thick green lines
                cv2.line(line_image, (x1, y1), (x2, y2), (0, 255, 0), thickness=6)
    
    # Merge the line image with original image
    img = cv2.addWeighted(img, 0.8, line_image, 1, 0.0)
    return img

@app.get("/", response_class=HTMLResponse)
async def get_index():
    return """
    <!DOCTYPE html>
    <html lang="en">
    <head>
        <meta charset="UTF-8">
        <title>Autopilot Vision Studio</title>
        <style>
            body { font-family: 'Segoe UI', Tahoma, Geneva, Verdana, sans-serif; background-color: #111827; color: #f3f4f6; text-align: center; margin: 0; padding: 20px; }
            h1 { color: #10b981; font-weight: 600; margin-bottom: 5px; }
            .container { max-width: 1000px; margin: 0 auto; background: #1f2937; padding: 30px; border-radius: 12px; box-shadow: 0 10px 25px rgba(0,0,0,0.5); }
            
            .upload-btn { background-color: #10b981; color: #fff; font-weight: 700; cursor: pointer; padding: 12px 24px; border: none; border-radius: 6px; font-size: 1.1rem; transition: background 0.2s; margin-top: 15px; }
            .upload-btn:hover { background-color: #059669; }
            input[type="file"] { display: none; }
            .custom-file-upload { display: inline-block; padding: 12px 24px; cursor: pointer; background: #374151; color: #f3f4f6; border-radius: 6px; margin: 10px; transition: background 0.3s; border: 1px solid #4b5563; font-weight: 600; }
            .custom-file-upload:hover { background: #4b5563; }
            
            .layout-split { display: flex; flex-direction: row; gap: 20px; margin-top: 30px; align-items: stretch; justify-content: center; }
            .pane { flex: 1; background: #111827; border-radius: 8px; padding: 20px; border: 1px solid #374151; display: flex; flex-direction: column; align-items: center; justify-content: center; min-height: 400px; }
            
            img { max-width: 100%; max-height: 500px; border-radius: 6px; box-shadow: 0 4px 6px rgba(0,0,0,0.3); display: none; }
            
            .status { font-style: italic; color: #9ca3af; margin-top: 15px; }
            .instructions { color: #9ca3af; margin-bottom: 30px; font-size: 0.95rem; }
        </style>
    </head>
    <body>
        <div class="container">
            <h1>Autopilot Vision Engine</h1>
            <p class="instructions">Upload a raw dashcam frame. The Computer Vision pipeline will execute Edge Detection and Hough Transforms to map the driving path.</p>
            
            <form id="vision-form">
                <label class="custom-file-upload">
                    <input type="file" id="image-upload" accept="image/*" onchange="previewImage(event)" required>
                    📷 Select Dashcam Frame
                </label>
                <br>
                <button type="submit" class="upload-btn">⚡ Run Autopilot Analysis</button>
            </form>
            
            <div class="status" id="status-text">Waiting for telemetry...</div>
            
            <div class="layout-split">
                <div class="pane">
                    <h3 style="margin-top:0; color:#9ca3af;">Raw Sensor Data</h3>
                    <img id="original-preview" />
                </div>
                <div class="pane">
                    <h3 style="margin-top:0; color:#10b981;">Lane Mapping Augmented</h3>
                    <div id="loading" style="display:none; color: #10b981;">Processing matrices...</div>
                    <img id="processed-preview" />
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
                    document.getElementById('processed-preview').style.display = 'none';
                }
                reader.readAsDataURL(event.target.files[0]);
                document.getElementById('status-text').innerText = "Telemetry loaded. Ready for analysis.";
            }

            document.getElementById('vision-form').addEventListener('submit', async (e) => {
                e.preventDefault();
                const file = document.getElementById('image-upload').files[0];
                if (!file) return;
                
                const statusText = document.getElementById('status-text');
                const resultImg = document.getElementById('processed-preview');
                const loading = document.getElementById('loading');
                
                statusText.innerText = "Running Hough Transform Inference... Please wait.";
                resultImg.style.display = 'none';
                loading.style.display = 'block';
                
                const formData = new FormData();
                formData.append('file', file);
                
                try {
                    const res = await fetch('/detect-lanes', {
                        method: 'POST',
                        body: formData
                    });
                    
                    if (res.ok) {
                        const blob = await res.blob();
                        const url = window.URL.createObjectURL(blob);
                        resultImg.src = url;
                        loading.style.display = 'none';
                        resultImg.style.display = 'block';
                        statusText.innerText = "Autopilot Mapping Complete!";
                    } else {
                        loading.style.display = 'none';
                        statusText.innerText = "Error mapping lanes.";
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

@app.post("/detect-lanes")
async def detect_lanes(file: UploadFile = File(...)):
    try:
        contents = await file.read()
        nparr = np.frombuffer(contents, np.uint8)
        image = cv2.imdecode(nparr, cv2.IMREAD_COLOR)
        if image is None:
            raise HTTPException(status_code=400, detail="Invalid or corrupted image file.")
        
        height = image.shape[0]
        width = image.shape[1]
        
        # 1. Grayscale
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        
        # 2. Gaussian Blur
        blur = cv2.GaussianBlur(gray, (5, 5), 0)
        
        # 3. Canny Edge Detection
        canny = cv2.Canny(blur, 50, 150)
        
        # 4. Region of Interest Masking
        # Define a trapezoid covering the bottom half of the image
        region_of_interest_vertices = [
            (0, height),
            (width // 2, int(height * 0.55)),
            (width, height)
        ]
        cropped_image = region_of_interest(canny, np.array([region_of_interest_vertices], np.int32))
        
        # 5. Hough Transform
        lines = cv2.HoughLinesP(cropped_image,
                                rho=2,
                                theta=np.pi/180,
                                threshold=50,
                                lines=np.array([]),
                                minLineLength=40,
                                maxLineGap=100)
        
        # 6. Draw lines over original image
        image_with_lines = draw_the_lines(image, lines)
        
        # Encode as JPEG
        _, encoded_img = cv2.imencode('.jpg', image_with_lines)
        
        return StreamingResponse(io.BytesIO(encoded_img.tobytes()), media_type="image/jpeg")
        
    except HTTPException:
        raise
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))
