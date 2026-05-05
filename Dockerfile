FROM python:3.11-slim

# Install system dependencies (ffmpeg for audio processing)
RUN apt-get update && \
    apt-get install -y --no-install-recommends ffmpeg && \
    rm -rf /var/lib/apt/lists/*

WORKDIR /app

# Copy requirements first for Docker layer caching
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# Copy source code
COPY . .

# Create data directory
RUN mkdir -p data

# Expose Gradio port
EXPOSE 7860

# Set environment defaults
ENV PYTHONUNBUFFERED=1
ENV DB_PATH=/app/data/calls.db
ENV WHISPER_MODEL_SIZE=tiny

CMD ["python", "app.py"]
