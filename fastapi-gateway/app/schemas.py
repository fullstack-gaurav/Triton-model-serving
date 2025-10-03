from pydantic import BaseModel, Field


class PredictionRequest(BaseModel):
    """Client payload accepted by the FastAPI gateway."""

    features: list[float] = Field(
        ...,
        min_length=4,
        max_length=4,
        description="Four numeric features for the dummy classifier",
        examples=[[0.5, 0.3, 0.8, 0.1]],
    )


class PredictionResponse(BaseModel):
    model_name: str
    model_version: str
    predicted_class: int
    probabilities: list[float]
    raw_output: list[list[float]]
