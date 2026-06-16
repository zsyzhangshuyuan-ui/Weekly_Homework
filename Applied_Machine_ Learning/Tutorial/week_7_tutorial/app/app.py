# app.py  Flask inference server for MNIST digit classification
# Endpoint: POST /predict
#   Request body: {"pixels": [float, ...]}   784 normalised pixel values
#   Response:     {"predicted_digit": int, "confidence": float}

import os
import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
from flask import Flask, request, jsonify

# Model definition (must match train.py exactly)
class SimpleCNN(nn.Module):
    def __init__(self):
        super().__init__()
        self.conv1 = nn.Conv2d(1, 16, kernel_size=3, padding=1)
        self.conv2 = nn.Conv2d(16, 32, kernel_size=3, padding=1)
        self.fc1   = nn.Linear(32 * 7 * 7, 128)
        self.fc2   = nn.Linear(128, 10)

    def forward(self, x):
        x = F.max_pool2d(F.relu(self.conv1(x)), 2)
        x = F.max_pool2d(F.relu(self.conv2(x)), 2)
        x = x.view(x.size(0), -1)
        x = F.relu(self.fc1(x))
        return self.fc2(x)

# Load model at startup 
CHECKPOINT = os.environ.get("MODEL_PATH", "model/mnist_cnn.pt")
device = torch.device("cpu")
model  = SimpleCNN().to(device)
model.load_state_dict(torch.load(CHECKPOINT, map_location=device))
model.eval()
print(f"Model loaded from {CHECKPOINT}")

# Flask application 
app = Flask(__name__)

@app.route("/health", methods=["GET"])
def health():
    """Health check endpoint — Cloud Run uses this to verify the container is ready."""
    return jsonify({"status": "ok"})

@app.route("/predict", methods=["POST"])
def predict():
    """
    Accepts a JSON body with a 'pixels' key: a flat list of 784 normalised
    float values representing a 28×28 greyscale MNIST digit.
    Returns the predicted digit class (0–9) and the model's confidence.
    """
    data = request.get_json(force=True)

    if "pixels" not in data:
        return jsonify({"error": "'pixels' field required"}), 400

    pixels = np.array(data["pixels"], dtype=np.float32)
    if pixels.shape[0] != 784:
        return jsonify({"error": f"Expected 784 values, got {pixels.shape[0]}"}), 400

    # Reshape: (784,)  (1, 1, 28, 28)  [batch, channel, height, width]
    tensor = torch.from_numpy(pixels).view(1, 1, 28, 28)

    with torch.no_grad():
        logits      = model(tensor)                          # raw scores
        probs       = F.softmax(logits, dim=1).squeeze()    # probabilities
        predicted   = int(probs.argmax().item())
        confidence  = float(probs[predicted].item())

    return jsonify({"predicted_digit": predicted, "confidence": round(confidence, 4)})

if __name__ == "__main__":
    port = int(os.environ.get("PORT", 8080))
    app.run(host="0.0.0.0", port=port)