import torch
import torch.nn as nn
import random

class BipolarModel(nn.Module):
    def __init__(self, img_size=16):
        super().__init__()
        self.img_size = img_size
        flattened_dim = img_size * img_size
        
        # Brain A: The "Lazy" Brain (Standard Linear)
        self.brain_a = nn.Linear(flattened_dim, 10)
        
        # Brain B: The "Overthinker" Brain (Deep and narrow)
        self.brain_b = nn.Sequential(
            nn.Linear(flattened_dim, 256),
            nn.ReLU(),
            nn.Linear(256, 10)
        )
        
        # The common "Voice" (A parameter both have to use)
        self.final_bias = nn.Parameter(torch.zeros(10))

    def forward(self, x):
        # Flatten the image: (Batch, 1, 16, 16) -> (Batch, 256)
        x = x.view(x.size(0), -1)
        
        # The Coin Flip
        if random.random() < 0.5:
            # Brain A takes the wheel
            out = self.brain_a(x)
        else:
            # Brain B takes the wheel
            out = self.brain_b(x)
            
        return out + self.final_bias
    
class BasicMLP(nn.Module):
    def __init__(self, img_size=16):
        super().__init__()
        self.img_size = img_size
        flattened_dim = img_size * img_size
        
        # A simple MLP with one hidden layer
        # 256 -> 128 -> relu -> 10
        self.layer1 = nn.Linear(flattened_dim, 128)
        self.relu = nn.ReLU()
        self.layer2 = nn.Linear(128, 10)


    def forward(self, x):

        x = x.view(x.size(0), -1)  # Flatten the image

        x = self.layer1(x)
        x = self.relu(x)
        x = self.layer2(x)

        return x

import torch
import torch.nn as nn

class HybridViT(nn.Module):
    def __init__(self, img_size=28, num_classes=10):
        super().__init__()
        
        # 1. The CNN "Stem" - Extracts spatial features
        # This reduces 28x28 to 7x7, but with 32 "feature channels"
        self.stem = nn.Sequential(
            nn.Conv2d(1, 16, kernel_size=3, stride=2, padding=1), # 28 -> 14
            nn.ReLU(),
            nn.Conv2d(16, 32, kernel_size=3, stride=2, padding=1), # 14 -> 7
            nn.ReLU()
        )
        
        # 2. The Transformer "Brain"
        # We treat the 7x7 grid (49 locations) as our "Tokens"
        encoder_layer = nn.TransformerEncoderLayer(d_model=32, nhead=4, batch_first=True)
        self.transformer = nn.TransformerEncoder(encoder_layer, num_layers=2)
        
        # 3. The MLP Head
        self.classifier = nn.Linear(32 * 7 * 7, num_classes)

    def forward(self, x):
        # x: (Batch, 1, 28, 28)
        x = self.stem(x) # (Batch, 32, 7, 7)
        
        # Flatten spatial dimensions into "Sequence Length"
        # (Batch, 32, 49)
        x = x.flatten(2) 
        
        # Swap axes for Transformer: (Batch, Seq_Len, Features)
        # (Batch, 49, 32)
        x = x.permute(0, 2, 1) 
        
        # Let the Transformer look at how the 49 spots relate to each other
        x = self.transformer(x)
        
        # Final classification
        x = x.flatten(1)
        return self.classifier(x)