import torch
import torch.nn as nn
from torchvision.models import resnet50, ResNet50_Weights

class DistractedDriverModel(nn.Module):
    def __init__(self, num_classes=10):
        super(DistractedDriverModel, self).__init__()
        # Load pre-trained ResNet50
        self.model = resnet50(weights=ResNet50_Weights.IMAGENET1K_V2)
        
        # Replace the final fully connected layer for our 10 classes
        in_features = self.model.fc.in_features
        self.model.fc = nn.Sequential(
            nn.Dropout(p=0.5),
            nn.Linear(in_features, num_classes)
        )
        
    def forward(self, x):
        return self.model(x)
