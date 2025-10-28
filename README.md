# Triton + FastAPI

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
