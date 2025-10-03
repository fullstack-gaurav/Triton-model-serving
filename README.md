# Triton + FastAPI End-to-End Demo

Two-repo layout for serving model predictions through NVIDIA Triton:

| Repo / folder | Role |
|---|---|
| `fastapi-gateway/` | Accepts HTTP payloads and forwards inference to Triton |
| `triton-model-repo/` | Triton model repository with a dummy Python backend classifier |

## Architecture

```mermaid
flowchart LR
    Client -->|POST /predict| FastAPI
    FastAPI -->|HTTP infer| Triton
    Triton -->|probabilities| FastAPI
    FastAPI -->|JSON response| Client
```

## Dummy model

The `dummy_classifier` model accepts a 4-dimensional `FP32` vector and returns 2-class softmax probabilities:

- Class 0 score = `features[0] + features[1]`
- Class 1 score = `features[2] + features[3]`

Sample payload (`data/sample_request.json`):

```json
{
  "features": [0.5, 0.3, 0.8, 0.1]
}
```

## Quick start (Docker)

```bash
docker compose up --build
```

Wait until both services are healthy, then run:

```bash
chmod +x scripts/test_e2e.sh
./scripts/test_e2e.sh
```

Or call the API directly:

```bash
curl -X POST http://localhost:8080/predict \
  -H "Content-Type: application/json" \
  -d @data/sample_request.json
```

Expected response shape:

```json
{
  "model_name": "dummy_classifier",
  "model_version": "1",
  "predicted_class": 1,
  "probabilities": [0.31, 0.69],
  "raw_output": [[0.31, 0.69]]
}
```

## Local development (without Docker)

### 1. Start Triton

```bash
docker run --rm -p 8000:8000 -p 8001:8001 \
  -v "$(pwd)/triton-model-repo:/models" \
  nvcr.io/nvidia/tritonserver:24.12-py3 \
  tritonserver --model-repository=/models --strict-model-config=false
```

### 2. Start FastAPI

```bash
cd fastapi-gateway
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
export TRITON_URL=localhost:8000
uvicorn app.main:app --reload --port 8080
```

### 3. Test

```bash
python scripts/test_client.py
```

## API endpoints

| Method | Path | Description |
|---|---|---|
| `GET` | `/health` | Gateway health + Triton readiness |
| `POST` | `/predict` | Run inference via Triton |

## Project structure

```
.
├── docker-compose.yml
├── data/
│   ├── sample_request.json
│   └── sample_batch.csv
├── fastapi-gateway/
│   ├── app/
│   │   ├── main.py
│   │   ├── schemas.py
│   │   └── triton_client.py
│   ├── Dockerfile
│   └── requirements.txt
├── triton-model-repo/
│   └── dummy_classifier/
│       ├── config.pbtxt
│       └── 1/model.py
└── scripts/
    ├── test_e2e.sh
    └── test_client.py
```

## Ports

| Service | Port |
|---|---|
| FastAPI gateway | 8080 |
| Triton HTTP | 8000 |
| Triton gRPC | 8001 |
| Triton metrics | 8002 |
