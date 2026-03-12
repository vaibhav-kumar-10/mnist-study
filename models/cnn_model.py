import torch.nn as nn
import torch.nn.functional as F

class SimpleCNN(nn.Module):
    def __init__(self, img_size=28):
        super().__init__()
        # Note: if you change img_size, the linear layer input features change!
        self.conv1 = nn.Conv2d(1, 10, kernel_size=5)
        self.conv2 = nn.Conv2d(10, 20, kernel_size=5)
        
        # Helper to calculate flatten size:
        self.flatten_size = self._get_flatten_size(img_size)
        self.fc1 = nn.Linear(self.flatten_size, 50)
        self.fc2 = nn.Linear(50, 10)

    def _get_flatten_size(self, size):
        # Quick trick: pass a dummy tensor to see what comes out of conv layers
        import torch
        x = torch.zeros(1, 1, size, size)
        x = F.max_pool2d(self.conv1(x), 2)
        x = F.max_pool2d(self.conv2(x), 2)
        return x.numel()

    def forward(self, x):
        x = F.relu(F.max_pool2d(self.conv1(x), 2))
        x = F.relu(F.max_pool2d(self.conv2(x), 2))
        x = x.view(-1, self.flatten_size)
        x = F.relu(self.fc1(x))
        return self.fc2(x)