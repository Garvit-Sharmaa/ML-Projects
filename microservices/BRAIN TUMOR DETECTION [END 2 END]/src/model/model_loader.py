import torch
from torch.nn import Sequential, Linear, SELU, Dropout, LogSigmoid
from torchvision.models import resnet50

def get_resnet_model():
    """Builds and returns the custom ResNet50 model architecture."""
    resnet_model = resnet50(pretrained=False)
    
    n_inputs = resnet_model.fc.in_features
    resnet_model.fc = Sequential(
        Linear(n_inputs, 2048),
        SELU(),
        Dropout(p=0.4),
        Linear(2048, 2048),
        SELU(),
        Dropout(p=0.4),
        Linear(2048, 4),
        LogSigmoid()
    )
    return resnet_model
