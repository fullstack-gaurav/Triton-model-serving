import os

import numpy as np
import tritonclient.http as httpclient
from tritonclient.utils import InferenceServerException


TRITON_URL = os.getenv("TRITON_URL", "localhost:8000")
MODEL_NAME = os.getenv("TRITON_MODEL_NAME", "dummy_classifier")
INPUT_NAME = "input"
OUTPUT_NAME = "output"


class TritonClient:
    def __init__(self, url: str = TRITON_URL, model_name: str = MODEL_NAME):
        self.url = url
        self.model_name = model_name
        self._client = httpclient.InferenceServerClient(url=url, verbose=False)

    def is_ready(self) -> bool:
        try:
            return self._client.is_server_ready() and self._client.is_model_ready(
                self.model_name
            )
        except InferenceServerException:
            return False

    def predict(self, features: list[float]) -> dict:
        input_array = np.array([features], dtype=np.float32)

        inputs = [
            httpclient.InferInput(INPUT_NAME, input_array.shape, "FP32")
        ]
        inputs[0].set_data_from_numpy(input_array)

        outputs = [httpclient.InferRequestedOutput(OUTPUT_NAME)]

        response = self._client.infer(
            model_name=self.model_name,
            inputs=inputs,
            outputs=outputs,
        )

        probabilities = response.as_numpy(OUTPUT_NAME)
        predicted_class = int(np.argmax(probabilities[0]))

        return {
            "model_name": self.model_name,
            "model_version": response.get_response().get("model_version", "1"),
            "predicted_class": predicted_class,
            "probabilities": probabilities[0].tolist(),
            "raw_output": probabilities.tolist(),
        }
