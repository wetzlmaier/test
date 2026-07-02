# Use a valid Microsoft devcontainer Ubuntu base image
FROM mcr.microsoft.com/devcontainers/base:ubuntu-22.04

# Set working directory
WORKDIR /app

# Install system dependencies, Python, and pip
RUN apt-get update && apt-get install -y \
    python3 \
    python3-pip \
    git \
    curl \
    && rm -rf /var/lib/apt/lists/*

# Copy requirements first for better caching
COPY requirements.txt .

# Install Python dependencies
RUN python3 -m pip install --no-cache-dir -r requirements.txt

# Copy the application code
COPY app.py .

# Create a non-root user for security
RUN useradd --create-home --shell /bin/bash appuser

# Create knowledge base directory and set permissions
RUN mkdir -p /kb && chown -R appuser:appuser /kb && chown -R appuser:appuser /app

USER appuser

# Expose the port the app runs on
EXPOSE 8000

# Health check
HEALTHCHECK --interval=30s --timeout=10s --start-period=5s --retries=3 \
    CMD curl -f http://localhost:8000/ || exit 1

# Run the application
CMD ["uvicorn", "app:app", "--host", "0.0.0.0", "--port", "8000"]