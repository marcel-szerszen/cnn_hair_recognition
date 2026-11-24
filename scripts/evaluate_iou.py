import torch
from models.unet import Unet
from torchvision import transforms
from PIL import Image
import os
import numpy as np

# ================= CONFIGURATION =================
DOSSIER_IMAGES = "dataset/Figaro1k/test/images"  # Vos images
DOSSIER_MASQUES = "dataset/Figaro1k/test/masks"   # Masques ground truth
MODELE_PATH = "models/unet.pth"
# ================================================

def calculer_iou(mask_pred, mask_true):
    """
    Calcule l'IoU (Intersection over Union) entre deux masques
    
    IoU = TP / (TP + FP + FN)
    où:
    - TP: pixels correctement classés comme cheveux
    - FP: pixels fond classés comme cheveux
    - FN: pixels cheveux classés comme fond
    """
    # Convertir en binaire (0/1)
    pred = (np.array(mask_pred) > 127).astype(bool)
    true = (np.array(mask_true) > 0).astype(bool)
    
    # Calcul des composantes
    TP = np.sum((pred == 1) & (true == 1))  # Vrais Positifs
    FP = np.sum((pred == 1) & (true == 0))  # Faux Positifs
    FN = np.sum((pred == 0) & (true == 1))  # Faux Négatifs
    
    # Éviter division par zéro
    epsilon = 1e-7
    
    # IoU
    iou = TP / (TP + FP + FN + epsilon)
    
    return iou, TP, FP, FN

def main():
    print("="*60)
    print("🔍 CALCUL DE L'IOU POUR SEGMENTATION CHEVEUX")
    print("="*60)
    
    # 1. Vérifier les dossiers
    if not os.path.exists(DOSSIER_IMAGES):
        print(f"❌ Dossier images introuvable: {DOSSIER_IMAGES}")
        return
    if not os.path.exists(DOSSIER_MASQUES):
        print(f"❌ Dossier masques introuvable: {DOSSIER_MASQUES}")
        return
    
    # 2. Setup
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"\n💻 Device: {device}")
    
    # 3. Charger modèle
    try:
        model = Unet(in_channels=3, out_channels=2).to(device)
        model.load_state_dict(torch.load(MODELE_PATH, map_location=device))
        model.eval()
        print(f"✅ Modèle chargé: {MODELE_PATH}")
    except Exception as e:
        print(f"❌ Erreur chargement modèle: {e}")
        return
    
    # 4. Transformations
    transform = transforms.Compose([
        transforms.Resize((256, 256)),
        transforms.ToTensor(),
        transforms.Normalize((0.5, 0.5, 0.5), (0.5, 0.5, 0.5))
    ])
    
    # 5. Lister les images
    images = [f for f in os.listdir(DOSSIER_IMAGES) if f.endswith(('.jpg', '.jpeg', '.png'))]
    print(f"\n📊 {len(images)} images trouvées")
    
    if len(images) == 0:
        print("❌ Aucune image à traiter")
        return
    
    # 6. Traiter chaque image
    iou_list = []
    
    for i, img_file in enumerate(images):
        print(f"\n[{i+1}/{len(images)}] {img_file}")
        
        # Chemins
        img_path = os.path.join(DOSSIER_IMAGES, img_file)
        base = os.path.splitext(img_file)[0]
        
        # Chercher le masque correspondant
        mask_path = None
        
        # Essayer différentes extensions
        for ext in ['.pbm', '.png', '.jpg']:
            test_path = os.path.join(DOSSIER_MASQUES, f"{base}{ext}")
            if os.path.exists(test_path):
                mask_path = test_path
                break
        
        # Essayer format Figaro1k (avec -gt)
        if mask_path is None and '-org' in base:
            base_gt = base.replace('-org', '-gt')
            test_path = os.path.join(DOSSIER_MASQUES, f"{base_gt}.pbm")
            if os.path.exists(test_path):
                mask_path = test_path
        
        if mask_path is None:
            print(f"   ⚠️  Masque non trouvé, ignoré")
            continue
        
        try:
            # Charger et prédire l'image
            img = Image.open(img_path).convert('RGB')
            size_orig = img.size
            img_tensor = transform(img).unsqueeze(0).to(device)
            
            with torch.no_grad():
                output = model(img_tensor)
                pred = torch.argmax(output, dim=1)
                pred_np = pred[0].cpu().numpy().astype(np.uint8) * 255
                pred_pil = Image.fromarray(pred_np).resize(size_orig, Image.NEAREST)
            
            # Charger masque vrai
            mask_true = Image.open(mask_path).convert('L')
            mask_true = mask_true.resize(size_orig, Image.NEAREST)
            
            # Calculer IoU
            iou, TP, FP, FN = calculer_iou(pred_pil, mask_true)
            iou_list.append(iou)
            
            # Afficher résultat
            print(f"   IoU = {iou:.4f}")
            print(f"   TP={TP}, FP={FP}, FN={FN}")
            
        except Exception as e:
            print(f"   ❌ Erreur: {e}")
    
    # 7. Résumé final
    if iou_list:
        print("\n" + "="*60)
        print("📊 RÉSULTAT FINAL")
        print("="*60)
        print(f"Images traitées: {len(iou_list)}/{len(images)}")
        print(f"IoU moyen:       {np.mean(iou_list):.4f}")
        print(f"IoU médian:      {np.median(iou_list):.4f}")
        print(f"IoU min:         {np.min(iou_list):.4f}")
        print(f"IoU max:         {np.max(iou_list):.4f}")
        print(f"Écart-type:      {np.std(iou_list):.4f}")
        
        # Distribution
        print("\n📈 Distribution:")
        print(f"  IoU ≥ 0.9: {sum(1 for i in iou_list if i >= 0.9)} images")
        print(f"  0.7 ≤ IoU < 0.9: {sum(1 for i in iou_list if 0.7 <= i < 0.9)} images")
        print(f"  0.5 ≤ IoU < 0.7: {sum(1 for i in iou_list if 0.5 <= i < 0.7)} images")
        print(f"  IoU < 0.5: {sum(1 for i in iou_list if i < 0.5)} images")
        
        # Sauvegarder les résultats dans un fichier texte
        with open("resultats_iou.txt", "w") as f:
            f.write("RÉSULTATS IoU\n")
            f.write("="*50 + "\n")
            for i, iou in enumerate(iou_list):
                f.write(f"Image {i+1}: IoU = {iou:.4f}\n")
            f.write("="*50 + "\n")
            f.write(f"MOYENNE: {np.mean(iou_list):.4f}\n")
        
        print(f"\n💾 Résultats sauvegardés dans: resultats_iou.txt")
    else:
        print("\n❌ Aucune image n'a pu être évaluée")

if __name__ == "__main__":
    main()