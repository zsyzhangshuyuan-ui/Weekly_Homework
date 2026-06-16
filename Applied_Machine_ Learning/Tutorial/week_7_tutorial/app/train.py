# train.py   
# Run this once to produce model/mnist_cnn.pt before building the Docker image.

import os
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
from torchvision import datasets, transforms
from torch.utils.data import DataLoader

# Configuration 
EPOCHS     = 5
BATCH_SIZE = 64
LR         = 0.001
SAVE_PATH  = "model/mnist_cnn.pt"
DEVICE     = torch.device("cpu")

# Data 
# Same transform as last term: convert to tensor and normalise with MNIST stats
transform = transforms.Compose([
    transforms.ToTensor(),
    transforms.Normalize((0.1307,), (0.3081,))
])

train_dataset = datasets.MNIST(root='./data', train=True, download=True, transform=transform)
test_dataset  = datasets.MNIST(root='./data', train=False, download=True, transform=transform)
train_loader  = DataLoader(train_dataset, batch_size=BATCH_SIZE, shuffle=True)
test_loader   = DataLoader(test_dataset,  batch_size=1000, shuffle=False)

# Model Architecture 
# SimpleCNN from Week 7: two conv blocks followed by fully-connected layers
class SimpleCNN(nn.Module):
    def __init__(self):
        super().__init__()
        self.conv1 = nn.Conv2d(1, 16, kernel_size=3, padding=1)   # (1,28,28) to (16,28,28)
        self.conv2 = nn.Conv2d(16, 32, kernel_size=3, padding=1)  # (16,14,14) to (32,14,14)
        self.fc1   = nn.Linear(32 * 7 * 7, 128)
        self.fc2   = nn.Linear(128, 10)   # 10 digit classes

    def forward(self, x):
        x = F.max_pool2d(F.relu(self.conv1(x)), 2)  #  (16,14,14)
        x = F.max_pool2d(F.relu(self.conv2(x)), 2)  #  (32,7,7)
        x = x.view(x.size(0), -1)                    # flatten
        x = F.relu(self.fc1(x))
        return self.fc2(x)                            # raw logits

model     = SimpleCNN().to(DEVICE)
criterion = nn.CrossEntropyLoss()
optimizer = optim.Adam(model.parameters(), lr=LR)

# Training Loop 
print(f"Training for {EPOCHS} epochs on {DEVICE}...")
model.train()
for epoch in range(EPOCHS):
    running_loss = 0.0
    for data, target in train_loader:
        optimizer.zero_grad()
        loss = criterion(model(data), target)
        loss.backward()
        optimizer.step()
        running_loss += loss.item()
    avg = running_loss / len(train_loader)
    print(f"  Epoch {epoch+1}/{EPOCHS}  avg loss: {avg:.4f}")

# Validation 
model.eval()
correct = 0
with torch.no_grad():
    for data, target in test_loader:
        pred = model(data).argmax(dim=1)
        correct += pred.eq(target).sum().item()
print(f"\nTest accuracy: {100 * correct / len(test_dataset):.2f}%")

# Save Checkpoint 
os.makedirs(os.path.dirname(SAVE_PATH), exist_ok=True)
torch.save(model.state_dict(), SAVE_PATH)
print(f"Checkpoint saved → {SAVE_PATH}")