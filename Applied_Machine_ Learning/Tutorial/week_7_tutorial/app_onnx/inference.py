import os
import numpy as np
import onnxruntime as ort
from flask import Flask, request, jsonify

MODEL_PATH = os.environ.get("MODEL_PATH", "model/MyAgent.onnx")

app = Flask(__name__)

session = ort.InferenceSession(MODEL_PATH, providers=["CPUExecutionProvider"])

input_infos = session.get_inputs()
output_infos = session.get_outputs()

input_names = [i.name for i in input_infos]
output_names = [o.name for o in output_infos]

print(f"Loaded ONNX model from {MODEL_PATH}")

print("Model inputs:")
for input_info in input_infos:
    print(f"  Input name: {input_info.name}, shape: {input_info.shape}, type: {input_info.type}")

print("Model outputs:")
for output_info in output_infos:
    print(f"  Output name: {output_info.name}, shape: {output_info.shape}, type: {output_info.type}")


def make_tensor_shape(shape):
    """
    Convert ONNX dynamic shapes like ['batch', 44] into concrete shapes like [1, 44].
    """
    concrete_shape = []
    for dim in shape:
        if isinstance(dim, int):
            concrete_shape.append(dim)
        else:
            concrete_shape.append(1)
    return concrete_shape


@app.route("/health", methods=["GET"])
def health():
    return jsonify({"status": "ok"})


@app.route("/predict", methods=["POST"])
def predict():
    data = request.get_json(force=True)

    if "observation" not in data:
        return jsonify({"error": "'observation' field required"}), 400

    observation = np.array(data["observation"], dtype=np.float32)

    if observation.shape[0] != 44:
        return jsonify({
            "error": f"Expected 44 observation values, got {observation.shape[0]}"
        }), 400

    input_feed = {}

    for input_info in input_infos:
        name = input_info.name
        shape = make_tensor_shape(input_info.shape)

        if name == "obs_0":
            input_feed[name] = observation.reshape(1, 44).astype(np.float32)

        elif name == "action_masks":
            # ML-Agents discrete action masks.
            # Zero normally means no action is masked, so all actions are allowed.
            input_feed[name] = np.zeros(shape, dtype=np.float32)

        else:
            # Fallback for any other unexpected input.
            input_feed[name] = np.zeros(shape, dtype=np.float32)

    try:
        outputs = session.run(output_names, input_feed)
    except Exception as e:
        return jsonify({"error": str(e)}), 500

    output_dict = {}
    for name, value in zip(output_names, outputs):
        output_dict[name] = np.array(value).tolist()

    action = None

    if "deterministic_discrete_actions" in output_dict:
        action_array = np.array(output_dict["deterministic_discrete_actions"]).flatten()
        action = int(action_array[0])

    elif "discrete_actions" in output_dict:
        action_array = np.array(output_dict["discrete_actions"]).flatten()
        action = int(action_array[0])

    return jsonify({
        "action": action,
        "discrete_actions": output_dict.get("discrete_actions"),
        "deterministic_discrete_actions": output_dict.get("deterministic_discrete_actions"),
        "all_outputs": output_dict
    })


if __name__ == "__main__":
    port = int(os.environ.get("PORT", 8080))
    app.run(host="0.0.0.0", port=port)