import os
import shutil
from PIL import Image
import numpy as np
from tqdm import tqdm

# ================= CONFIGURATION =================
# Sources
FIGARO_TRAIN_IMG = "dataset/Figaro1k/train/images"
FIGARO_TRAIN_MASK = "dataset/Figaro1k/train/masks"
FIGARO_TEST_IMG = "dataset/Figaro1k/test/images"
FIGARO_TEST_MASK = "dataset/Figaro1k/test/masks"

CELEBA_IMG = "dataset2/CelebAMask-HQ/CelebAMask-HQ/CelebA-HQ-img"
CELEBA_MASK = "dataset2/CelebAMask-HQ/CelebAMask-HQ/CelebAMask-HQ-mask-anno"

# Destination
FUSION_PATH = "dataset_fusion"
# ================================================

def preparer_dossier_destination():
    """Crée la structure de dossiers pour la fusion"""
    os.makedirs(os.path.join(FUSION_PATH, "images"), exist_ok=True)
    os.makedirs(os.path.join(FUSION_PATH, "masks"), exist_ok=True)
    print(f"📁 Dossier de destination créé: {FUSION_PATH}")

def trouver_mask_celeba(numero_image):
    """
    Trouve le chemin du masque cheveux pour une image CelebA
    Les images 0-1999 → dossier 0
    Les images 2000-3999 → dossier 1, etc.
    """
    numero = int(numero_image)
    dossier = numero // 2000
    mask_name = f"{str(numero).zfill(5)}_hair.png"
    return os.path.join(CELEBA_MASK, str(dossier), mask_name)

def copier_figaro():
    """Copie et renomme les fichiers Figaro1k"""
    print("\n" + "="*60)
    print("📁 TRAITEMENT DE FIGARO1k")
    print("="*60)
    
    stats = {'images': 0, 'masks': 0, 'erreurs': []}
    
    # === TRAIN ===
    print("\n🔹 Train:")
    if os.path.exists(FIGARO_TRAIN_IMG):
        images = [f for f in os.listdir(FIGARO_TRAIN_IMG) if f.endswith(('.jpg', '.jpeg', '.png'))]
        
        for img_file in tqdm(images, desc="Images train"):
            try:
                # Extraire le nom sans extension
                base = os.path.splitext(img_file)[0]
                new_name = f"figaro_train_{base}.jpg"
                
                # Copier image
                src_img = os.path.join(FIGARO_TRAIN_IMG, img_file)
                dst_img = os.path.join(FUSION_PATH, "images", new_name)
                shutil.copy2(src_img, dst_img)
                stats['images'] += 1
                
                # Chercher le masque correspondant
                mask_found = False
                for ext in ['.pbm', '.png', '.jpg']:
                    mask_name = f"{base}{ext}"
                    mask_path = os.path.join(FIGARO_TRAIN_MASK, mask_name)
                    
                    if os.path.exists(mask_path):
                        new_mask_name = f"figaro_train_{base}.pbm"
                        dst_mask = os.path.join(FUSION_PATH, "masks", new_mask_name)
                        
                        # Convertir en PBM si nécessaire
                        if ext != '.pbm':
                            mask = Image.open(mask_path).convert('L')
                            mask_array = np.array(mask)
                            mask_bin = (mask_array > 127).astype(np.uint8) * 255
                            mask_pbm = Image.fromarray(mask_bin)
                            mask_pbm.save(dst_mask)
                        else:
                            shutil.copy2(mask_path, dst_mask)
                        
                        stats['masks'] += 1
                        mask_found = True
                        break
                
                if not mask_found:
                    stats['erreurs'].append(f"Train: pas de masque pour {img_file}")
                    
            except Exception as e:
                stats['erreurs'].append(f"Train {img_file}: {str(e)}")
    
    # === TEST ===
    print("\n🔹 Test:")
    if os.path.exists(FIGARO_TEST_IMG):
        images = [f for f in os.listdir(FIGARO_TEST_IMG) if f.endswith(('.jpg', '.jpeg', '.png'))]
        
        for img_file in tqdm(images, desc="Images test"):
            try:
                base = os.path.splitext(img_file)[0]
                new_name = f"figaro_test_{base}.jpg"
                
                src_img = os.path.join(FIGARO_TEST_IMG, img_file)
                dst_img = os.path.join(FUSION_PATH, "images", new_name)
                shutil.copy2(src_img, dst_img)
                stats['images'] += 1
                
                mask_found = False
                for ext in ['.pbm', '.png', '.jpg']:
                    mask_name = f"{base}{ext}"
                    mask_path = os.path.join(FIGARO_TEST_MASK, mask_name)
                    
                    if os.path.exists(mask_path):
                        new_mask_name = f"figaro_test_{base}.pbm"
                        dst_mask = os.path.join(FUSION_PATH, "masks", new_mask_name)
                        
                        if ext != '.pbm':
                            mask = Image.open(mask_path).convert('L')
                            mask_array = np.array(mask)
                            mask_bin = (mask_array > 127).astype(np.uint8) * 255
                            mask_pbm = Image.fromarray(mask_bin)
                            mask_pbm.save(dst_mask)
                        else:
                            shutil.copy2(mask_path, dst_mask)
                        
                        stats['masks'] += 1
                        mask_found = True
                        break
                
                if not mask_found:
                    stats['erreurs'].append(f"Test: pas de masque pour {img_file}")
                    
            except Exception as e:
                stats['erreurs'].append(f"Test {img_file}: {str(e)}")
    
    return stats

def copier_celeba():
    """Copie et convertit les fichiers CelebAMask-HQ"""
    print("\n" + "="*60)
    print("📁 TRAITEMENT DE CELEBAMASK-HQ")
    print("="*60)
    
    stats = {'images': 0, 'masks': 0, 'erreurs': []}
    
    if not os.path.exists(CELEBA_IMG):
        print(f"❌ Dossier CelebA introuvable: {CELEBA_IMG}")
        return stats
    
    images = [f for f in os.listdir(CELEBA_IMG) if f.endswith('.jpg')]
    images.sort(key=lambda x: int(x.split('.')[0]))
    
    print(f"\n📊 {len(images)} images CelebA trouvées")
    
    for img_file in tqdm(images, desc="Images CelebA"):
        try:
            img_num = img_file.split('.')[0]
            new_name = f"celeba_{img_num}.jpg"
            
            # Copier image
            src_img = os.path.join(CELEBA_IMG, img_file)
            dst_img = os.path.join(FUSION_PATH, "images", new_name)
            shutil.copy2(src_img, dst_img)
            stats['images'] += 1
            
            # Chercher le masque cheveux
            mask_path = trouver_mask_celeba(img_num)
            
            if os.path.exists(mask_path):
                new_mask_name = f"celeba_{img_num}.pbm"
                dst_mask = os.path.join(FUSION_PATH, "masks", new_mask_name)
                
                # Charger et convertir en PBM
                mask_png = Image.open(mask_path).convert('L')
                mask_array = np.array(mask_png)
                mask_bin = (mask_array > 127).astype(np.uint8) * 255
                mask_pbm = Image.fromarray(mask_bin)
                mask_pbm.save(dst_mask)
                
                stats['masks'] += 1
            else:
                stats['erreurs'].append(f"CelebA {img_num}: masque cheveux non trouvé")
                
        except Exception as e:
            stats['erreurs'].append(f"CelebA {img_file}: {str(e)}")
    
    return stats

def verifier_fusion():
    """Vérifie que la fusion s'est bien passée"""
    print("\n" + "="*60)
    print("🔍 VÉRIFICATION DE LA FUSION")
    print("="*60)
    
    images_path = os.path.join(FUSION_PATH, "images")
    masks_path = os.path.join(FUSION_PATH, "masks")
    
    if os.path.exists(images_path):
        images = os.listdir(images_path)
        print(f"\n📊 Images trouvées: {len(images)}")
        
        # Compter par source
        figaro_train = [f for f in images if f.startswith('figaro_train_')]
        figaro_test = [f for f in images if f.startswith('figaro_test_')]
        celeba = [f for f in images if f.startswith('celeba_')]
        
        print(f"   - Figaro1k train: {len(figaro_train)}")
        print(f"   - Figaro1k test:  {len(figaro_test)}")
        print(f"   - CelebA:          {len(celeba)}")
    
    if os.path.exists(masks_path):
        masks = os.listdir(masks_path)
        print(f"\n📊 Masques trouvés: {len(masks)}")
        
        # Vérifier correspondance
        images_without_masks = []
        for img in images[:100]:  # Vérifier les 100 premières
            base = os.path.splitext(img)[0]
            mask_name = f"{base}.pbm"
            if mask_name not in masks:
                images_without_masks.append(img)
        
        if images_without_masks:
            print(f"⚠️  {len(images_without_masks)} images sans masque (sur 100 vérifiées)")
        else:
            print(f"✅ Correspondance image/masque OK (sur 100 vérifiées)")

def main():
    print("="*60)
    print("🔄 FUSION COMPLÈTE FIGARO1k + CELEBAMASK-HQ")
    print("="*60)
    
    # 1. Préparer la destination
    preparer_dossier_destination()
    
    # 2. Copier Figaro1k
    stats_figaro = copier_figaro()
    
    # 3. Copier CelebA
    stats_celeba = copier_celeba()
    
    # 4. Résumé global
    print("\n" + "="*60)
    print("📊 RÉSUMÉ GLOBAL DE LA FUSION")
    print("="*60)
    
    total_images = stats_figaro['images'] + stats_celeba['images']
    total_masks = stats_figaro['masks'] + stats_celeba['masks']
    
    print(f"\n📁 FIGARO1k:")
    print(f"   - Images: {stats_figaro['images']}")
    print(f"   - Masques: {stats_figaro['masks']}")
    print(f"   - Erreurs: {len(stats_figaro['erreurs'])}")
    
    print(f"\n📁 CELEBAMASK-HQ:")
    print(f"   - Images: {stats_celeba['images']}")
    print(f"   - Masques: {stats_celeba['masks']}")
    print(f"   - Erreurs: {len(stats_celeba['erreurs'])}")
    
    print(f"\n📊 TOTAL:")
    print(f"   - Images: {total_images}")
    print(f"   - Masques: {total_masks}")
    print(f"   - Ratio: {total_masks/total_images*100:.1f}%")
    
    if stats_figaro['erreurs'] or stats_celeba['erreurs']:
        print("\n⚠️  PREMIÈRES ERREURS:")
        for err in (stats_figaro['erreurs'][:5] + stats_celeba['erreurs'][:5]):
            print(f"   - {err}")
    
    # 5. Vérification finale
    verifier_fusion()
    
    print(f"\n✅ Fusion terminée!")
    print(f"📁 Dataset fusionné: {FUSION_PATH}/")
    print(f"   ├── images/ ({total_images} fichiers)")
    print(f"   └── masks/ ({total_masks} fichiers)")

if __name__ == "__main__":
    # Demander confirmation
    print("\n📋 SOURCES CONFIGURÉES:")
    print(f"  Figaro1k train images: {FIGARO_TRAIN_IMG}")
    print(f"  Figaro1k train masks: {FIGARO_TRAIN_MASK}")
    print(f"  Figaro1k test images: {FIGARO_TEST_IMG}")
    print(f"  Figaro1k test masks: {FIGARO_TEST_MASK}")
    print(f"  CelebA images: {CELEBA_IMG}")
    print(f"  CelebA masks: {CELEBA_MASK}")
    print(f"  Destination: {FUSION_PATH}")
    
    reponse = input("\n🚀 Lancer la fusion? (o/n): ")
    if reponse.lower() == 'o':
        main()
    else:
        print("Fusion annulée")