import json
import numpy as np
import triton_python_backend_utils as pb_utils


class TritonPythonModel:
    """Dummy classifier: maps 4-dim input to 2-class softmax scores."""

    def initialize(self, args):
        self.model_config = json.loads(args["model_config"])
        output_config = pb_utils.get_output_config_by_name(
            self.model_config, "output"
        )
        self.output_dtype = pb_utils.triton_string_to_numpy(
            output_config["data_type"]
        )

    def execute(self, requests):
        responses = []

        for request in requests:
            input_tensor = pb_utils.get_input_tensor_by_name(request, "input")
            input_data = input_tensor.as_numpy()

            # Dummy logic: class scores from weighted sum of features
            scores = np.zeros((input_data.shape[0], 2), dtype=np.float32)
            scores[:, 0] = input_data[:, 0] + input_data[:, 1]
            scores[:, 1] = input_data[:, 2] + input_data[:, 3]

            # Softmax
            exp_scores = np.exp(scores - np.max(scores, axis=1, keepdims=True))
            probabilities = exp_scores / np.sum(exp_scores, axis=1, keepdims=True)

            output_tensor = pb_utils.Tensor(
                "output", probabilities.astype(self.output_dtype)
            )
            responses.append(pb_utils.InferenceResponse(output_tensors=[output_tensor]))

        return responses

    def finalize(self):
        pass
