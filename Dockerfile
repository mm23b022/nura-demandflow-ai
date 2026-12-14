# Single-container deployment: builds the React dashboard, then serves it + the API with uvicorn.
#   docker build -t nura-demandflow-ai .
#   docker run -p 8000:8000 nura-demandflow-ai      ->  http://localhost:8000
FROM node:22-slim AS web
WORKDIR /web
COPY web/package.json web/package-lock.json ./
RUN npm ci
COPY web/ ./
RUN npm run build

FROM python:3.13-slim
WORKDIR /app
ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1
RUN apt-get update && apt-get install -y --no-install-recommends libgomp1 && rm -rf /var/lib/apt/lists/*
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt
COPY . .
COPY --from=web /web/dist ./web/dist
# Generate data and train models at build time if they are missing
RUN test -f data/synthetic/bookings.csv || python generate_synthetic_data.py
RUN test -f models/demand_forecaster.joblib || python scripts/train_models.py
EXPOSE 8000
CMD ["sh", "-c", "uvicorn server.main:app --host 0.0.0.0 --port ${PORT:-8000}"]
