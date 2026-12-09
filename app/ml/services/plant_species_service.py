"""
SmartCrop AI - Plant Species Identification Service
Performs PyTorch CNN inference on flower/leaf images,
returns common name, scientific name, confidence score, and botanical description.
"""

import os
import io
import json
import torch
import torch.nn as nn
import numpy as np
from PIL import Image

from app.schemas.features import PlantSpeciesResponse

_MODEL = None
_SPECIES_LOOKUP = None
_CLASS_NAMES = None

class SimpleSpeciesCNN(nn.Module):
    def __init__(self, num_classes=10):
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(3, 32, kernel_size=3, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2, 2),

            nn.Conv2d(32, 64, kernel_size=3, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2, 2),

            nn.Conv2d(64, 128, kernel_size=3, padding=1),
            nn.BatchNorm2d(128),
            nn.ReLU(inplace=True),
            nn.AdaptiveAvgPool2d((7, 7))
        )
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Dropout(0.3),
            nn.Linear(128 * 7 * 7, 128),
            nn.ReLU(inplace=True),
            nn.Linear(128, num_classes)
        )

    def forward(self, x):
        return self.classifier(self.features(x))

def _load_species_model():
    global _MODEL, _SPECIES_LOOKUP, _CLASS_NAMES
    if _MODEL is None:
        model_path = os.path.join("models", "plant_species_model.pt")
        if os.path.exists(model_path):
            checkpoint = torch.load(model_path, map_location='cpu', weights_only=False)
            _CLASS_NAMES = checkpoint.get('class_names', [
                'Marigold', 'Rose', 'Sunflower', 'Daisy', 'Tulip',
                'Dandelion', 'Lotus', 'Jasmine', 'Hibiscus', 'Lavender'
            ])
            _MODEL = SimpleSpeciesCNN(num_classes=len(_CLASS_NAMES))
            _MODEL.load_state_dict(checkpoint['state_dict'])
            _MODEL.eval()
        else:
            raise RuntimeError(f"Plant species model artifact not found at {model_path}.")

    if _SPECIES_LOOKUP is None:
        know_path = os.path.join("models", "species_info.json")
        if os.path.exists(know_path):
            with open(know_path, 'r', encoding='utf-8') as f:
                _SPECIES_LOOKUP = json.load(f)
        else:
            _SPECIES_LOOKUP = {}

def predict_species(image_bytes: bytes) -> PlantSpeciesResponse:
    _load_species_model()

    pil_img = Image.open(io.BytesIO(image_bytes)).convert('RGB')
    resized = pil_img.resize((224, 224))

    arr = np.array(resized).astype(np.float32) / 255.0
    mean = np.array([0.485, 0.456, 0.406])
    std = np.array([0.229, 0.224, 0.225])
    norm_arr = (arr - mean) / std
    tensor_img = torch.tensor(norm_arr.transpose(2, 0, 1), dtype=torch.float32).unsqueeze(0)

    with torch.no_grad():
        outputs = _MODEL(tensor_img)
        probs = torch.softmax(outputs, dim=1)[0].numpy()

    pred_idx = int(np.argmax(probs))
    conf = float(round(probs[pred_idx], 4))
    species_name = _CLASS_NAMES[pred_idx]

    info = _SPECIES_LOOKUP.get(species_name, {})
    return PlantSpeciesResponse(
        common_name=info.get('common_name', species_name),
        scientific_name=info.get('scientific_name', f"Plantae {species_name}"),
        family=info.get('family', 'Angiosperms'),
        confidence=conf,
        description=info.get('description', 'Flora specimen identified via convolutional feature analysis.')
    )
