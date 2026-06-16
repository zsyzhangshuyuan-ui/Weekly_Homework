import requests
import numpy as np

payload = {
    "pixels": np.zeros(784).tolist()
}

response = requests.post("http://localhost:8080/predict", json=payload)

print(response.json())