import torch
from dataloader import get_dataloaders
from models.cnn_model import SimpleCNN
from models.custom_model import BasicMLP, BipolarModel, HybridViT
import engine

# --- CONFIGURATION ---
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
IMG_SIZE = 28 
BATCH_SIZE = 64
EPOCHS = 5
LEARNING_RATE = 0.001

# 1. Setup Data
train_loader, test_loader = get_dataloaders(BATCH_SIZE, IMG_SIZE)

# 2. Setup Model (Easy to swap)
# model = SimpleCNN(img_size=IMG_SIZE).to(DEVICE)
model = BasicMLP(img_size=IMG_SIZE).to(DEVICE)

# 3. Setup Loss/Optimizer
optimizer = torch.optim.Adam(model.parameters(), lr=LEARNING_RATE)
# optimizer = torch.optim.SGD(model.parameters(), lr=0.01)
criterion = torch.nn.CrossEntropyLoss()

# 4. Loop
for epoch in range(EPOCHS):
    train_loss = engine.train_step(model, train_loader, optimizer, criterion, DEVICE)
    acc = engine.test_step(model, test_loader, criterion, DEVICE)
    print(f"Epoch {epoch+1} | Loss: {train_loss:.4f} | Acc: {acc:.4f}")