# Production Container definition for Continuous-Time ODE-RNN Sepsis Predictor
FROM python:3.10-slim

WORKDIR /app

# Install system dependencies
RUN apt-get update && apt-get install -y --no-install-recommends \
    build-essential \
    && rm -rf /var/lib/apt/lists/*

# Copy dependency configs
COPY requirements.txt pyproject.toml README.md ./

# Install Python requirements
RUN pip install --no-cache-dir -r requirements.txt

# Copy source code and pre-exported models
COPY src/ ./src/
COPY models/ ./models/

EXPOSE 8000

CMD ["uvicorn", "src.serving.app:app", "--host", "0.0.0.0", "--port", "8000"]
