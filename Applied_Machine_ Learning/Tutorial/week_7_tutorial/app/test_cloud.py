import requests
from torchvision import datasets, transforms

SERVICE_URL = "https://mnist-api-995363442131.europe-west2.run.app"

transform = transforms.Compose([
    transforms.ToTensor(),
    transforms.Normalize((0.1307,), (0.3081,))
])

test_dataset = datasets.MNIST('./data', train=False, download=True, transform=transform)

image, true_label = test_dataset[42]

payload = {
    "pixels": image.flatten().tolist()
}

response = requests.post(f"{SERVICE_URL}/predict", json=payload)

result = response.json()

print(f"True label:      {true_label}")
print(f"Predicted digit: {result['predicted_digit']}")
print(f"Confidence:      {result['confidence']:.1%}")
print(f"Correct:         {'✓' if result['predicted_digit'] == true_label else '✗'}")