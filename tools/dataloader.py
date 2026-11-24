import torch
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms
from PIL import Image, ImageFilter
from sklearn.model_selection import train_test_split
import os
import numpy as np
import random

class SegmentationDataset(Dataset): 
    def __init__(self, root_dir, transforms=None, transforms_mask=None, augmentation_prob=0.5):
        self.root_dir = root_dir
        self.transforms = transforms
        self.transforms_mask = transforms_mask
        self.augmentation_prob = augmentation_prob  # Probabilité d'appliquer l'augmentation
        self.image_files = [f for f in os.listdir(os.path.join(root_dir,'images')) if f.endswith('.jpg')]

    def __len__(self):
        return len(self.image_files)

    def apply_augmentations(self, image, mask):
        """
        Applique différentes augmentations aux paires image/mask
        """
        
        # 1. FLIP HORIZONTAL (votre code existant)
        if np.random.rand() < self.augmentation_prob:
            image = image.transpose(Image.FLIP_LEFT_RIGHT)
            mask = mask.transpose(Image.FLIP_LEFT_RIGHT)
        
        # 2. ROTATION ALEATOIRE
        if np.random.rand() < self.augmentation_prob:
            angle = np.random.uniform(-15, 15)  # Rotation entre -15° et +15°
            image = image.rotate(angle, expand=False, resample=Image.BILINEAR)
            mask = mask.rotate(angle, expand=False, resample=Image.NEAREST)  # NEAREST pour masques
        
        # 3. ZOOM ALEATOIRE (crop + resize)
        if np.random.rand() < self.augmentation_prob:
            zoom_factor = np.random.uniform(0.8, 1.2)  # 80% à 120%
            w, h = image.size
            new_w, new_h = int(w * zoom_factor), int(h * zoom_factor)
            
            # Calculer les offsets pour garder le centre
            left = (w - new_w) // 2
            top = (h - new_h) // 2
            right = left + new_w
            bottom = top + new_h
            
            # S'assurer que les coordonnées sont dans l'image
            left = max(0, left)
            top = max(0, top)
            right = min(w, right)
            bottom = min(h, bottom)
            
            image = image.crop((left, top, right, bottom)).resize((w, h), Image.BILINEAR)
            mask = mask.crop((left, top, right, bottom)).resize((w, h), Image.NEAREST)
        
        # 4. TRANSLATION ALEATOIRE
        if np.random.rand() < self.augmentation_prob:
            w, h = image.size
            max_shift = int(0.1 * w)  # Déplacement max de 10%
            shift_x = np.random.randint(-max_shift, max_shift)
            shift_y = np.random.randint(-max_shift, max_shift)
            
            # Créer de nouvelles images avec translation
            image_translated = Image.new('RGB', (w, h))
            mask_translated = Image.new('L', (w, h), 0)  # Fond noir pour masque
            
            # Coller l'image décalée
            image_translated.paste(image, (shift_x, shift_y))
            mask_translated.paste(mask, (shift_x, shift_y))
            
            image = image_translated
            mask = mask_translated
        
        # 5. AJUSTEMENT DE LUMINOSITÉ/CONTRASTE
        if np.random.rand() < self.augmentation_prob:
            # Convertir en numpy pour manipulation
            img_np = np.array(image).astype(np.float32)
            
            # Variation de luminosité (±20%)
            brightness_factor = np.random.uniform(0.8, 1.2)
            img_np = img_np * brightness_factor
            
            # Variation de contraste
            contrast_factor = np.random.uniform(0.8, 1.2)
            mean = np.mean(img_np, axis=(0, 1), keepdims=True)
            img_np = mean + contrast_factor * (img_np - mean)
            
            # Revenir dans [0,255]
            img_np = np.clip(img_np, 0, 255).astype(np.uint8)
            image = Image.fromarray(img_np)
        
        return image, mask
    
    def add_gaussian_noise(self, image, mean=0, std=25):
        """
        Ajoute un bruit gaussien à l'image
        """
        img_np = np.array(image).astype(np.float32)
        noise = np.random.normal(mean, std, img_np.shape)
        img_np = img_np + noise
        img_np = np.clip(img_np, 0, 255).astype(np.uint8)
        return Image.fromarray(img_np)
    
    def add_salt_pepper_noise(self, image, prob=0.02):
        """
        Ajoute un bruit sel et poivre à l'image
        prob: probabilité qu'un pixel soit affecté
        """
        img_np = np.array(image)
        
        # Générer un masque de bruit
        salt_pepper_mask = np.random.random(img_np.shape[:2])
        
        # Sel (pixel blanc)
        salt_mask = salt_pepper_mask < prob/2
        img_np[salt_mask] = 255
        
        # Poivre (pixel noir)
        pepper_mask = (salt_pepper_mask > 1 - prob/2) & (salt_pepper_mask < 1)
        img_np[pepper_mask] = 0
        
        return Image.fromarray(img_np)
    
    def add_blur(self, image, radius=1.0):
        """
        Ajoute un flou gaussien à l'image
        """
        return image.filter(ImageFilter.GaussianBlur(radius=radius))
    
    def add_color_jitter(self, image):
        """
        Ajuste aléatoirement teinte, saturation, luminosité
        """
        img_np = np.array(image).astype(np.float32)
        
        # Conversion RGB ↔ HSV (simplifiée)
        # Variation de teinte
        if np.random.rand() < 0.5:
            # Rotation simple des canaux RGB (simule changement de teinte)
            channels = np.random.permutation(3)
            img_np = img_np[:, :, channels]
        
        # Variation de saturation
        if np.random.rand() < 0.5:
            saturation_factor = np.random.uniform(0.5, 1.5)
            # Convertir en niveaux de gris pour simuler désaturation
            gray = np.mean(img_np, axis=2, keepdims=True)
            img_np = gray + saturation_factor * (img_np - gray)
        
        img_np = np.clip(img_np, 0, 255).astype(np.uint8)
        return Image.fromarray(img_np)
    
    def apply_noise_augmentations(self, image):
        """
        Applique des bruits uniquement à l'image (pas au masque)
        """
        # Bruit gaussien
        if np.random.rand() < self.augmentation_prob:
            image = self.add_gaussian_noise(image, std=np.random.uniform(10, 30))
        
        # Bruit sel et poivre
        if np.random.rand() < self.augmentation_prob:
            image = self.add_salt_pepper_noise(image, prob=np.random.uniform(0.01, 0.03))
        
        # Flou
        if np.random.rand() < self.augmentation_prob:
            image = self.add_blur(image, radius=np.random.uniform(0.5, 1.5))
        
        # Jitter couleur
        if np.random.rand() < self.augmentation_prob:
            image = self.add_color_jitter(image)
        
        return image

    def __getitem__(self, idx):
        # Charger image et masque
        image = Image.open(os.path.join(self.root_dir,'images', self.image_files[idx]))
        mask = Image.open(os.path.join(self.root_dir,'masks', self.image_files[idx].replace('-org.jpg','-gt.pbm')))
        
        # Appliquer les augmentations géométriques (image ET masque)
        image, mask = self.apply_augmentations(image, mask)
        
        # Appliquer les bruits (image SEULEMENT)
        image = self.apply_noise_augmentations(image)
        
        if self.transforms:
            image = self.transforms(image)
            mask = torch.squeeze(self.transforms_mask(mask)).long()
        
        return image, mask


def get_dataloaders(root_dir, batch_size=9, valid_size=0.1, num_workers=0, augmentation_prob=0.5):
    """
    Fonction mise à jour avec paramètre d'augmentation
    """
    # Définir les transformations à appliquer aux images
    transform = transforms.Compose([transforms.Resize((256,256)),
                                transforms.ToTensor(),
                                transforms.Normalize((0.5,0.5,0.5), (0.5,0.5,0.5))])
    
    transform_mask = transforms.Compose([transforms.Resize((256,256)),
                                transforms.ToTensor()])
    
                                    
    dataset = SegmentationDataset(
        root_dir, 
        transforms=transform, 
        transforms_mask=transform_mask,
        augmentation_prob=augmentation_prob
    )

    # Séparer les données en ensemble d'entraînement et ensemble de validation
    if (valid_size):
        train_data, val_data = train_test_split(dataset, test_size=valid_size, random_state=42)
    else:
        train_data = dataset
        val_data = []

    # Créer les dataloaders
    train_loader = DataLoader(train_data, batch_size=batch_size, shuffle=True, num_workers=num_workers)
    val_loader = DataLoader(val_data, batch_size=1, shuffle=False, num_workers=num_workers)

    return train_loader, val_loader