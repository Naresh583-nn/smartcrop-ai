"""
SmartCrop AI - Pest & Weed Control Classification Service
Performs PyTorch CNN inference on insect/weed photos,
determines organism category (Pest vs Weed), symptoms, and integrated pest management (IPM) controls.
"""

import os
import io
import json
import torch
import torch.nn as nn
import numpy as np
from PIL import Image

from app.schemas.features import PestWeedResponse

_MODEL = None
_PEST_WEED_LOOKUP = None
_CLASS_NAMES = None

class PestWeedCNN(nn.Module):
    def __init__(self, num_classes=8):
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

def _load_pest_model():
    global _MODEL, _PEST_WEED_LOOKUP, _CLASS_NAMES
    if _MODEL is None:
        model_path = os.path.join("models", "pest_weed_model.pt")
        if os.path.exists(model_path):
            checkpoint = torch.load(model_path, map_location='cpu', weights_only=False)
            _CLASS_NAMES = checkpoint.get('class_names', [
                'Pest_Aphid', 'Pest_Armyworm', 'Pest_Bollworm', 'Pest_Whitefly',
                'Weed_Parthenium', 'Weed_Lantana', 'Weed_Nutgrass', 'Weed_Amaranthus'
            ])
            _MODEL = PestWeedCNN(num_classes=len(_CLASS_NAMES))
            _MODEL.load_state_dict(checkpoint['state_dict'])
            _MODEL.eval()
        else:
            raise RuntimeError(f"Pest/Weed model weights not found at {model_path}.")

    if _PEST_WEED_LOOKUP is None:
        know_path = os.path.join("models", "pest_weed_lookup.json")
        if os.path.exists(know_path):
            with open(know_path, 'r', encoding='utf-8') as f:
                _PEST_WEED_LOOKUP = json.load(f)
        else:
            _PEST_WEED_LOOKUP = {}

def predict_pest_weed(image_bytes: bytes) -> PestWeedResponse:
    _load_pest_model()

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
    class_key = _CLASS_NAMES[pred_idx]

    info = _PEST_WEED_LOOKUP.get(class_key, {})
    return PestWeedResponse(
        type=info.get('type', 'Pest' if 'Pest' in class_key else 'Weed'),
        name=info.get('name', class_key.replace('_', ' ')),
        scientific_name=info.get('scientific_name', 'Insecta/Plantae sp.'),
        confidence=conf,
        description=info.get('description', 'Organism detected via CNN vision classification.'),
        damage_symptoms=info.get('damage_symptoms', 'Inspect crop foliage for feeding punctures or chlorosis.'),
        control_methods=info.get('control_methods', [
            'Practice clean cultivation and crop rotation.',
            'Apply recommended biological or chemical IPM controls.'
        ])
    )
