# Use Python 3.10 slim image
FROM python:3.10-slim

# Set working directory
WORKDIR /app

# Install system dependencies for OpenCV and other packages
RUN apt-get update && apt-get install -y \
    libgl1-mesa-glx \
    libglib2.0-0 \
    && rm -rf /var/lib/apt/lists/*

# Copy requirements and install
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# Create a directory for keras caching to prevent permission issues
ENV KERAS_HOME=/app/.keras
RUN mkdir -p /app/.keras && chmod 777 /app/.keras

# Copy the rest of the application
COPY . .

# Ensure all files are readable by the non-root user (Hugging Face runs as user 1000)
RUN chmod -R 777 /app

# Run the FastAPI server on port 7860 (Hugging Face default)
CMD ["uvicorn", "src.inference.api:app", "--host", "0.0.0.0", "--port", "7860"]
