"""
SmartCrop AI - Plant Disease Detection & Grad-CAM Visualization Service
Performs PyTorch CNN inference on uploaded leaf images,
generates transparent Grad-CAM activation heatmap overlay (base64 encoded),
and retrieves curative fertilizer and treatment guidelines.
"""

import os
import io
import json
import base64
import torch
import torch.nn as nn
import numpy as np
from PIL import Image

from app.schemas.features import DiseaseDetectionResponse

_MODEL = None
_DISEASE_LOOKUP = None
_CLASS_NAMES = None

class ConvGradCAMNet(nn.Module):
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
            nn.MaxPool2d(2, 2),

            nn.Conv2d(128, 128, kernel_size=3, padding=1),
            nn.BatchNorm2d(128),
            nn.ReLU(inplace=True),
            nn.AdaptiveAvgPool2d((7, 7))
        )
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Dropout(0.3),
            nn.Linear(128 * 7 * 7, 256),
            nn.ReLU(inplace=True),
            nn.Dropout(0.2),
            nn.Linear(256, num_classes)
        )

    def forward(self, x):
        feat = self.features(x)
        out = self.classifier(feat)
        return out

def _load_disease_model():
    global _MODEL, _DISEASE_LOOKUP, _CLASS_NAMES
    if _MODEL is None:
        model_path = os.path.join("models", "plant_disease_model.pt")
        if os.path.exists(model_path):
            checkpoint = torch.load(model_path, map_location='cpu', weights_only=False)
            _CLASS_NAMES = checkpoint.get('class_names', [
                'Tomato_Late_blight', 'Tomato_Early_blight', 'Potato_Late_blight',
                'Potato_Early_blight', 'Apple_Scab', 'Corn_Common_rust',
                'Rice_Bacterial_blight', 'Healthy_Leaf'
            ])
            _MODEL = ConvGradCAMNet(num_classes=len(_CLASS_NAMES))
            _MODEL.load_state_dict(checkpoint['state_dict'])
            _MODEL.eval()
        else:
            raise RuntimeError(f"Disease model weights not found at {model_path}.")

    if _DISEASE_LOOKUP is None:
        know_path = os.path.join("models", "disease_knowledge.json")
        if os.path.exists(know_path):
            with open(know_path, 'r', encoding='utf-8') as f:
                _DISEASE_LOOKUP = json.load(f)
        else:
            _DISEASE_LOOKUP = {}

def _generate_gradcam(model, tensor_img, pil_img, target_class):
    """Generates Grad-CAM activation heatmap superimposed on original PIL image."""
    gradients = []
    activations = []

    def backward_hook(module, grad_input, grad_output):
        gradients.append(grad_output[0])

    def forward_hook(module, input, output):
        activations.append(output)

    # Hook the last convolutional block before global pooling
    target_layer = model.features[12]  # Conv2d(128, 128)
    handle_b = target_layer.register_full_backward_hook(backward_hook)
    handle_f = target_layer.register_forward_hook(forward_hook)

    model.zero_grad()
    output = model(tensor_img)
    score = output[0, target_class]
    score.backward()

    handle_b.remove()
    handle_f.remove()

    if not gradients or not activations:
        return None

    # Global average pooling of gradients
    grads_val = gradients[0].cpu().data.numpy()[0]  # (128, 7, 7)
    acts_val = activations[0].cpu().data.numpy()[0]  # (128, 7, 7)
    weights = np.mean(grads_val, axis=(1, 2))  # (128,)

    cam = np.zeros(acts_val.shape[1:], dtype=np.float32)  # (7, 7)
    for i, w in enumerate(weights):
        cam += w * acts_val[i, :, :]

    cam = np.maximum(cam, 0)
    if np.max(cam) > 0:
        cam = cam / np.max(cam)
    else:
        cam = np.ones_like(cam) * 0.5

    # Resize CAM to match PIL image size
    cam_img = Image.fromarray(np.uint8(255 * cam)).resize(pil_img.size, Image.BILINEAR)
    cam_arr = np.array(cam_img) / 255.0

    # Apply pure-NumPy Jet colormap (avoids heavy matplotlib runtime dependency)
    r = np.clip(1.5 - np.abs(4.0 * cam_arr - 3.0), 0.0, 1.0)
    g = np.clip(1.5 - np.abs(4.0 * cam_arr - 2.0), 0.0, 1.0)
    b = np.clip(1.5 - np.abs(4.0 * cam_arr - 1.0), 0.0, 1.0)
    heatmap = np.stack([r, g, b], axis=-1).astype(np.float32)  # (H, W, 3) in [0, 1]

    orig_arr = np.array(pil_img).astype(np.float32) / 255.0
    overlay = 0.55 * orig_arr + 0.45 * heatmap
    overlay = np.clip(overlay * 255.0, 0, 255).astype(np.uint8)

    buf = io.BytesIO()
    Image.fromarray(overlay).save(buf, format="JPEG", quality=90)
    b64_str = base64.b64encode(buf.getvalue()).decode("utf-8")
    return f"data:image/jpeg;base64,{b64_str}"

def predict_disease(image_bytes: bytes) -> DiseaseDetectionResponse:
    _load_disease_model()

    pil_img = Image.open(io.BytesIO(image_bytes)).convert('RGB')
    resized = pil_img.resize((224, 224))

    # Preprocessing
    arr = np.array(resized).astype(np.float32) / 255.0
    mean = np.array([0.485, 0.456, 0.406])
    std = np.array([0.229, 0.224, 0.225])
    norm_arr = (arr - mean) / std
    tensor_img = torch.tensor(norm_arr.transpose(2, 0, 1), dtype=torch.float32).unsqueeze(0)

    # Forward
    with torch.no_grad():
        outputs = _MODEL(tensor_img)
        probs = torch.softmax(outputs, dim=1)[0].numpy()

    pred_idx = int(np.argmax(probs))
    conf = float(round(probs[pred_idx], 4))
    disease_key = _CLASS_NAMES[pred_idx]

    # Generate Grad-CAM heatmap
    gradcam_b64 = None
    try:
        gradcam_b64 = _generate_gradcam(_MODEL, tensor_img, resized, pred_idx)
    except Exception as e:
        pass

    info = _DISEASE_LOOKUP.get(disease_key, {})
    return DiseaseDetectionResponse(
        disease_name=disease_key,
        display_name=info.get('display_name', disease_key.replace('_', ' ')),
        confidence=conf,
        severity=info.get('severity', 'Moderate'),
        recommended_fertilizer=info.get('recommended_fertilizer', 'Balanced NPK nutrition.'),
        chemical_treatment=info.get('chemical_treatment', 'Consult local agricultural extension center.'),
        organic_treatment=info.get('organic_treatment', 'Neem oil foliar spray (3000 ppm).'),
        preventive_measures=info.get('preventive_measures', 'Maintain clean weeding and proper aeration.'),
        gradcam_heatmap_base64=gradcam_b64
    )
