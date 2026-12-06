FROM python:3.10-slim

WORKDIR /app

# Install libGL required for OpenCV (which easyocr uses)
RUN apt-get update && apt-get install -y libgl1 libglib2.0-0 && rm -rf /var/lib/apt/lists/*

COPY requirements.txt .
RUN pip install --no-cache-dir torch==2.2.0+cpu torchvision==0.17.0+cpu --index-url https://download.pytorch.org/whl/cpu && \
    grep -vE '^(torch|torchvision)([=<>!~]|$)' requirements.txt > /tmp/requirements-notorch.txt && \
    pip install --no-cache-dir --extra-index-url https://download.pytorch.org/whl/cpu -r /tmp/requirements-notorch.txt && \
    rm -f /tmp/requirements-notorch.txt

# Pre-download the easyocr english model
RUN python -c "import easyocr; reader = easyocr.Reader(['en'], gpu=False)"

COPY src/ /app/src/

EXPOSE 8000

CMD ["uvicorn", "src.api.main:app", "--host", "0.0.0.0", "--port", "8000"]
