import torch
from torch.utils.data import DataLoader
from torchvision import datasets, transforms

# 1. Define transformations
# MNIST images are grayscale (0-255). We need to convert them to Tensors 
# and normalize them so the pixel values are between -1 and 1.
transform = transforms.Compose([
    transforms.ToTensor(),
    transforms.Normalize((0.1307,), (0.3081,)) # Mean and Std Dev for MNIST
])

# 2. Download and load the training data
train_set = datasets.MNIST(
    root='./data', 
    train=True, 
    download=True, 
    transform=transform
)

# 3. Download and load the test data
test_set = datasets.MNIST(
    root='./data', 
    train=False, 
    download=True, 
    transform=transform
)

# 4. Create DataLoaders
# This handles batching, shuffling, and multi-process loading.
train_loader = DataLoader(train_set, batch_size=64, shuffle=True)
test_loader = DataLoader(test_set, batch_size=1000, shuffle=False)

print(f"Loaded {len(train_set)} training images and {len(test_set)} test images.")