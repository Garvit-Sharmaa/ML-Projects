import os
import pathlib
import pandas as pd
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
try:
    from .model.network import MoAMLP
except ImportError:
    from model.network import MoAMLP
import pickle

BASE_DIR = pathlib.Path(__file__).parent.parent
DATA_DIR = os.path.join(BASE_DIR, "data")

class MoADataset(Dataset):
    def __init__(self, features, targets=None):
        self.features = features
        self.targets = targets
        
    def __len__(self):
        return self.features.shape[0]
        
    def __getitem__(self, idx):
        x = torch.tensor(self.features[idx], dtype=torch.float)
        if self.targets is not None:
            y = torch.tensor(self.targets[idx], dtype=torch.float)
            return x, y
        return x

def create_dummy_data_if_missing():
    """Generates a small dummy dataset to ensure the pipeline is 'runnable' instantly."""
    os.makedirs(DATA_DIR, exist_ok=True)
    features_path = os.path.join(DATA_DIR, "train_features.csv")
    targets_path = os.path.join(DATA_DIR, "train_targets.csv")
    
    if not os.path.exists(features_path) or not os.path.exists(targets_path):
        print("Creating dummy MoA data...")
        num_samples = 1000
        num_features = 872
        num_targets = 206
        
        # Generate random biological features (gene expressions and cell viability)
        features = np.random.randn(num_samples, num_features)
        feature_cols = [f'g-{i}' for i in range(772)] + [f'c-{i}' for i in range(100)]
        df_features = pd.DataFrame(features, columns=feature_cols)
        df_features.to_csv(features_path, index=False)
        
        # Generate random multi-label targets (sparse ones and zeros)
        targets = np.random.choice([0, 1], size=(num_samples, num_targets), p=[0.95, 0.05])
        target_cols = [f'drug_{i}' for i in range(num_targets)]
        df_targets = pd.DataFrame(targets, columns=target_cols)
        df_targets.to_csv(targets_path, index=False)
        
        # Save columns for inference mapping
        with open(os.path.join(DATA_DIR, "target_cols.pkl"), "wb") as f:
            pickle.dump(target_cols, f)
            
    return features_path, targets_path

def train_model():
    features_path, targets_path = create_dummy_data_if_missing()
    
    print("Loading data...")
    df_features = pd.read_csv(features_path)
    df_targets = pd.read_csv(targets_path)
    
    # Save the target column names so the API knows what it's predicting
    target_cols = df_targets.columns.tolist()
    with open(os.path.join(DATA_DIR, "target_cols.pkl"), "wb") as f:
        pickle.dump(target_cols, f)
    
    features = df_features.values
    targets = df_targets.values
    
    dataset = MoADataset(features, targets)
    dataloader = DataLoader(dataset, batch_size=128, shuffle=True)
    
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Training on {device}")
    
    model = MoAMLP(num_features=features.shape[1], num_targets=targets.shape[1])
    model.to(device)
    
    # Multi-label classification requires BCEWithLogitsLoss
    criterion = nn.BCEWithLogitsLoss()
    optimizer = optim.Adam(model.parameters(), lr=1e-3, weight_decay=1e-5)
    
    num_epochs = 5
    print("Starting training loop...")
    for epoch in range(num_epochs):
        model.train()
        running_loss = 0.0
        for x, y in dataloader:
            x, y = x.to(device), y.to(device)
            
            optimizer.zero_grad()
            outputs = model(x)
            loss = criterion(outputs, y)
            
            loss.backward()
            optimizer.step()
            
            running_loss += loss.item() * x.size(0)
            
        epoch_loss = running_loss / len(dataset)
        print(f"Epoch {epoch+1}/{num_epochs} - Loss: {epoch_loss:.4f}")
        
    print("Saving model weights...")
    torch.save(model.state_dict(), os.path.join(DATA_DIR, "moa_model.pth"))
    print("Training complete!")

if __name__ == "__main__":
    train_model()
