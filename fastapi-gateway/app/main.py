from fastapi import FastAPI, HTTPException

from app.schemas import PredictionRequest, PredictionResponse
from app.triton_client import TritonClient

app = FastAPI(
    title="Triton Prediction Gateway",
    description="FastAPI service that forwards inference requests to NVIDIA Triton",
    version="1.0.0",
)

triton = TritonClient()


@app.get("/health")
def health():
    ready = triton.is_ready()
    return {
        "status": "ok" if ready else "degraded",
        "triton_ready": ready,
    }


@app.post("/predict", response_model=PredictionResponse)
def predict(payload: PredictionRequest):
    try:
        result = triton.predict(payload.features)
        return PredictionResponse(**result)
    except Exception as exc:
        raise HTTPException(
            status_code=502,
            detail=f"Triton inference failed: {exc}",
        ) from exc
