# inference_ultra_simple.py
import torch
from models.unet import Unet
from torchvision import transforms
from PIL import Image
import os
import numpy as np

# CONFIG
IMAGE = "test/Frame00431-org.jpg"
MODEL = "models/unet.pth"

# 1. Charger modèle
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
model = Unet(3, 2).to(device)
model.load_state_dict(torch.load(MODEL, map_location=device))
model.eval()

# 2. Charger image
img = Image.open(IMAGE).convert('RGB')
size = img.size

# 3. Transformer
transform = transforms.Compose([
    transforms.Resize((256, 256)),
    transforms.ToTensor(),
    transforms.Normalize((0.5, 0.5, 0.5), (0.5, 0.5, 0.5))
])
img_tensor = transform(img).unsqueeze(0).to(device)

# 4. Prédire
with torch.no_grad():
    pred = torch.argmax(model(img_tensor), dim=1)
    mask_np = pred[0].cpu().numpy().astype(np.uint8) * 255
    mask = Image.fromarray(mask_np).resize(size, Image.NEAREST)

# 5. Sauvegarder
os.makedirs("output", exist_ok=True)
name = os.path.splitext(os.path.basename(IMAGE))[0]
mask.save(f"output/{name}_mask.png")

print(f" Masque sauvegardé: output/{name}_mask.png")