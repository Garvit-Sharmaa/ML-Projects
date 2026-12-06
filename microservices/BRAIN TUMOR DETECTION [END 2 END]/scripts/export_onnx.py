import os
import torch
import sys
import pathlib

# Add the project root to sys.path
BASE_DIR = pathlib.Path(__file__).parent.parent
sys.path.append(str(BASE_DIR))

from src.model.model_loader import get_resnet_model

def export_to_onnx(pt_model_path: str, onnx_output_path: str):
    print(f"Loading PyTorch model from {pt_model_path}...")
    device = torch.device("cpu")
    
    model = get_resnet_model()
    model.load_state_dict(torch.load(pt_model_path, map_location=device))
    model.eval()
    
    # Create a dummy input tensor with the expected input shape for ResNet50
    # Shape: (batch_size, channels, height, width)
    dummy_input = torch.randn(1, 3, 512, 512)
    
    print(f"Exporting to ONNX format at {onnx_output_path}...")
    torch.onnx.export(
        model, 
        dummy_input, 
        onnx_output_path,
        export_params=True,
        opset_version=11,          
        do_constant_folding=True, 
        input_names=['input'],    
        output_names=['output'],
        dynamic_axes={'input': {0: 'batch_size'}, 'output': {0: 'batch_size'}}
    )
    print("Export successful!")

if __name__ == "__main__":
    pt_path = os.path.join(BASE_DIR, "models", "bt_resnet50_model.pt")
    onnx_path = os.path.join(BASE_DIR, "models", "bt_resnet50_model.onnx")
    
    if os.path.exists(pt_path):
        export_to_onnx(pt_path, onnx_path)
    else:
        print(f"Error: Model not found at {pt_path}")
