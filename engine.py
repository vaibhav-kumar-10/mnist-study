import torch

def train_step(model, loader, optimizer, criterion, device):
    model.train()
    total_loss = 0
    for batch, (X, y) in enumerate(loader):
        X, y = X.to(device), y.to(device) # MOVE TO GPU HERE
        
        optimizer.zero_grad()
        outputs = model(X)
        loss = criterion(outputs, y)
        loss.backward()
        optimizer.step()
        total_loss += loss.item()
    return total_loss / len(loader)

def test_step(model, loader, criterion, device):
    model.eval()
    correct = 0
    with torch.no_grad():
        for X, y in loader:
            X, y = X.to(device), y.to(device)
            outputs = model(X)
            correct += (outputs.argmax(1) == y).type(torch.float).sum().item()
    return correct / len(loader.dataset)