FROM python:3.11-slim
RUN apt-get update && apt-get install -y --no-install-recommends ffmpeg && rm -rf /var/lib/apt/lists/*
WORKDIR /app
COPY requirements.txt /app/
RUN pip install --no-cache-dir -r requirements.txt
COPY app.py /app/
ENV WHISPER_MODEL=small
ENV COMPUTE_TYPE=int8
EXPOSE 8080
CMD uvicorn app:app --host 0.0.0.0 --port 8080 --workers 1
