import torch
from io import BytesIO
from PIL import Image
from torchvision.transforms import Compose, ToTensor, Resize
from .model_loader import get_resnet_model

LABELS = ['None', 'Meningioma', 'Glioma', 'Pituitary']

class BrainTumorClassifier:
    def __init__(self, model_path: str):
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.model = get_resnet_model()
        
        # Load weights
        try:
            self.model.load_state_dict(torch.load(model_path, map_location=self.device))
        except Exception as e:
            print(f"Warning: Could not load model weights from {model_path}. Error: {e}")
            
        self.model.to(self.device)
        self.model.eval()
        
        self.transform = Compose([
            Resize((512, 512)), 
            ToTensor()
        ])

    def preprocess(self, image_bytes: bytes):
        img = Image.open(BytesIO(image_bytes)).convert('RGB')
        return self.transform(img).unsqueeze(0)

    def predict(self, image_bytes: bytes):
        tensor = self.preprocess(image_bytes)
        
        with torch.no_grad():
            y_hat = self.model(tensor.to(self.device))
            class_id = torch.argmax(y_hat.data, dim=1).item()
            
        return int(class_id), LABELS[int(class_id)]
