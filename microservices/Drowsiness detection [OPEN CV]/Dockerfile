FROM python:3.10-slim

WORKDIR /app

# Install libGL required for OpenCV
RUN apt-get update && apt-get install -y libgl1 libglib2.0-0 && rm -rf /var/lib/apt/lists/*

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY models/ /app/models/
COPY ["haar cascade files/", "/app/haar_cascade_files/"]
COPY src/ /app/src/
COPY alarm.wav /app/alarm.wav

EXPOSE 8000

CMD ["uvicorn", "src.api.main:app", "--host", "0.0.0.0", "--port", "8000"]
