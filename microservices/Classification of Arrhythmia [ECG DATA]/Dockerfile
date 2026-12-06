FROM python:3.10-slim

WORKDIR /app

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY Data/ /app/Data/
COPY src/ /app/src/

EXPOSE 8000

CMD sh -c "python src/train.py && uvicorn src.api.main:app --host 0.0.0.0 --port 8000"
