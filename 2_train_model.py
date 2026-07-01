import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
import torch.nn.functional as F
import cv2

print("1. Loading raw images (X.npy)...")
X = np.load("X.npy")
Y = np.load("Y.npy")

if len(Y.shape) > 1 and Y.shape[1] > 1:
    Y = np.argmax(Y, axis=1)

print("2. Converting Dataset to Pure Binary Silhouettes...")
X_silhouettes = []
for img in X:
    if img.max() <= 1.0:
        img = (img * 255).astype(np.uint8)
    
    # Otsu's Thresholding automatically finds the hand and turns it into a solid white silhouette
    _, binary = cv2.threshold(img, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    X_silhouettes.append(binary)

# Normalize the silhouettes and format for PyTorch [Batch, 1 Channel, 64, 64]
X = np.array(X_silhouettes)
X = X.reshape(-1, 1, 64, 64) / 255.0

X_train = torch.tensor(X, dtype=torch.float32)
y_train = torch.tensor(Y, dtype=torch.long)

class SignCNN(nn.Module):
    def __init__(self):
        super(SignCNN, self).__init__()
        self.conv1 = nn.Conv2d(1, 16, kernel_size=3, padding=1)
        self.pool = nn.MaxPool2d(2, 2)
        self.conv2 = nn.Conv2d(16, 32, kernel_size=3, padding=1)
        self.fc1 = nn.Linear(32 * 16 * 16, 128)
        self.fc2 = nn.Linear(128, 10) 

    def forward(self, x):
        x = self.pool(F.relu(self.conv1(x))) 
        x = self.pool(F.relu(self.conv2(x))) 
        x = x.view(-1, 32 * 16 * 16)         
        x = F.relu(self.fc1(x))
        x = self.fc2(x)
        return x

print("3. Training PyTorch CNN on Silhouettes...")
model = SignCNN()
optimizer = optim.Adam(model.parameters(), lr=0.002)
criterion = nn.CrossEntropyLoss()

for epoch in range(25):
    optimizer.zero_grad()
    loss = criterion(model(X_train), y_train)
    loss.backward()
    optimizer.step()
    if (epoch+1) % 5 == 0:
        print(f"Epoch {epoch+1}/25 | Loss: {loss.item():.4f}")

print("\n4. Exporting ONNX Graph...")
model.eval()
dummy_input = torch.randn(1, 1, 64, 64)
torch.onnx.export(model, dummy_input, "vision_engine.onnx", 
                  input_names=['input'], output_names=['output'])
print("SUCCESS: Silhouette-trained graph saved to vision_engine.onnx")