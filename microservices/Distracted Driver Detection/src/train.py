import torch
import torch.nn as nn
import torch.optim as optim
from torchvision import transforms, datasets
from torch.utils.data import DataLoader
import os
from pathlib import Path
import sys

SRC_DIR = Path(__file__).resolve().parent
PROJECT_DIR = SRC_DIR.parent
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from model.network import DistractedDriverModel

# Training configurations
BATCH_SIZE = 32
EPOCHS = 10
LEARNING_RATE = 1e-4
DATA_DIR = str(PROJECT_DIR / 'data' / 'driver_imgs') # Assume data is here if actually training
MODEL_DIR = str(PROJECT_DIR / 'models')
MODEL_SAVE_PATH = str(PROJECT_DIR / 'models' / 'driver_resnet50.pth')

def train():
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Using device: {device}")
    
    # Standard ImageNet normalization since we use pretrained ResNet50
    transform = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.RandomHorizontalFlip(),
        transforms.RandomRotation(15),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406],
                             std=[0.229, 0.224, 0.225])
    ])
    
    # In a real scenario, datasets.ImageFolder would be used here
    # For demonstration, we simply define the pipeline logic
    if not os.path.exists(DATA_DIR):
        print(f"Data directory {DATA_DIR} not found. Skipping actual training loop.")
        print("Saving untrained architecture weights for API demonstration.")
        os.makedirs(MODEL_DIR, exist_ok=True)
        model = DistractedDriverModel(num_classes=10)
        torch.save(model.state_dict(), MODEL_SAVE_PATH)
        return

    dataset = datasets.ImageFolder(root=DATA_DIR, transform=transform)
    dataloader = DataLoader(dataset, batch_size=BATCH_SIZE, shuffle=True)
    
    model = DistractedDriverModel(num_classes=10).to(device)
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.parameters(), lr=LEARNING_RATE)
    
    model.train()
    for epoch in range(EPOCHS):
        running_loss = 0.0
        for i, (inputs, labels) in enumerate(dataloader):
            inputs, labels = inputs.to(device), labels.to(device)
            
            optimizer.zero_grad()
            outputs = model(inputs)
            loss = criterion(outputs, labels)
            loss.backward()
            optimizer.step()
            
            running_loss += loss.item()
            if i % 10 == 9:
                print(f"[Epoch {epoch+1}, Batch {i+1}] Loss: {running_loss / 10:.3f}")
                running_loss = 0.0
                
    os.makedirs(MODEL_DIR, exist_ok=True)
    torch.save(model.state_dict(), MODEL_SAVE_PATH)
    print("Training complete. Model saved.")

if __name__ == '__main__':
    train()
