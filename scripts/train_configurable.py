import torch
from torch import nn
from torch.optim import Adam
from models.unetprog import Unet
from tools.dataloader2 import get_dataloaders
from tqdm import tqdm
from PIL import Image
import numpy as np
import os
from torch.utils.tensorboard import SummaryWriter
import datetime

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# === CONFIGURATION DE L'ARCHITECTURE ===
FEATURES_START = 64        # ← Changez ici (32, 64, 128)
DEPTH = 4                   # ← Changez ici (3, 4, 5, 6)
# =====================================

# === TENSORBOARD ===
timestamp = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
log_dir = f"runs/unetprog_f{FEATURES_START}_d{DEPTH}_{timestamp}"
writer = SummaryWriter(log_dir)
print(f"📊 TensorBoard: {log_dir}")

loss_fn = nn.CrossEntropyLoss()

train = 1

if (train):
    #train_loader, val_loader = get_dataloaders('dataset/Figaro1k/train', batch_size=5, valid_size=0.3)
    train_loader, val_loader = get_dataloaders('dataset_fusion', batch_size=4, valid_size=0.2)
    print(f"Batches entraînement: {len(train_loader)}")
    print(f"Batches validation: {len(val_loader)}")

    # === MODÈLE AVEC PARAMÈTRES CONFIGURABLES ===
    model = Unet(
        in_channels=3, 
        out_channels=2,
        features_start=FEATURES_START,
        depth=DEPTH
    ).to(device)
    
    # Calcul du nombre de paramètres
    total_params = sum(p.numel() for p in model.parameters())
    
    print(f"\n📊 ARCHITECTURE UNETPROG:")
    print(f"   - Features start: {FEATURES_START}")
    print(f"   - Depth: {DEPTH}")
    print(f"   - Paramètres totaux: {total_params:,}")
    print(f"   - Taille approx: {total_params * 4 / (1024**2):.2f} MB")
    
    optimizer = Adam(model.parameters(), lr=1e-4)
    num_epochs =100

    # Graph du modèle
    dummy_input = torch.randn(1, 3, 256, 256).to(device)
    writer.add_graph(model, dummy_input)

    # === SUIVI DU MEILLEUR MODÈLE UNIQUEMENT ===
    best_val_acc = 0.0
    best_epoch = -1
    best_model_path = f'models/unetprog_f{FEATURES_START}_d{DEPTH}_best_new_data.pth'

    for epoch in range(num_epochs):
        # ===== ENTRAÎNEMENT =====
        model.train()
        print(f'\nEpoch {epoch+1}/{num_epochs}')
        
        train_loss = 0
        train_acc = 0
        nb_train = 0
        
        for images, labels in tqdm(train_loader):
            images = images.to(device)
            labels = labels.to(device)

            optimizer.zero_grad()
            outputs = model(images)
            loss = loss_fn(outputs, labels)
            
            _, preds = torch.max(outputs, 1)
            acc = (preds == labels).float().mean()
            
            loss.backward()
            optimizer.step()
            
            train_loss += loss.item()
            train_acc += acc.item()
            nb_train += 1
        
        train_loss_avg = train_loss / nb_train
        train_acc_avg = train_acc / nb_train
        
        writer.add_scalar('Loss/train', train_loss_avg, epoch)
        writer.add_scalar('Accuracy/train', train_acc_avg, epoch)
        writer.add_scalar('Learning_rate', optimizer.param_groups[0]['lr'], epoch)
        
        # ===== VALIDATION =====
        model.eval()
        with torch.no_grad():
            val_loss = 0
            val_acc = 0
            nb_val = 0
            i = 0
            
            for images, labels in tqdm(val_loader):
                images = images.to(device)
                labels = labels.to(device)

                outputs = model(images)
                loss = loss_fn(outputs, labels)
                
                _, preds = torch.max(outputs, 1)
                acc = (preds == labels).float().mean()
                
                val_loss += loss.item()
                val_acc += acc.item()
                nb_val += 1
                
                # Sauvegarde des fichiers (optionnel)
                for ii in range(images.shape[0]):
                    img = images[ii].detach().cpu().numpy()
                    img = img.transpose((1, 2, 0))
                    img = ((img * 0.5 + 0.5) * 255).astype(np.uint8)
                    img = Image.fromarray(img)
                    img.save(f"res/res{i}.png")

                    label = labels[ii].detach().cpu().numpy()
                    label = (label * 255).astype(np.uint8)
                    label = Image.fromarray(label)
                    label.save(f"res/res{i}_gt.png")

                    label = preds[ii].detach().cpu().numpy()
                    label = (label * 255).astype(np.uint8)
                    label = Image.fromarray(label)
                    label.save(f"res/res{i}_pred.png")

                    i += 1
            
            val_loss_avg = val_loss / nb_val
            val_acc_avg = val_acc / nb_val
            
            writer.add_scalar('Loss/validation', val_loss_avg, epoch)
            writer.add_scalar('Accuracy/validation', val_acc_avg, epoch)
            
            print(f'Train Loss: {train_loss_avg:.4f} | Train Acc: {train_acc_avg:.4f} | LR: {optimizer.param_groups[0]["lr"]:.2e}')
            print(f'Val Loss: {val_loss_avg:.4f} | Val Acc: {val_acc_avg:.4f}')
            
            # === SAUVEGARDE UNIQUEMENT SI MEILLEUR ===
            if val_acc_avg > best_val_acc:
                best_val_acc = val_acc_avg
                best_epoch = epoch
                torch.save(model.state_dict(), best_model_path)
                print(f"✨ NOUVEAU MEILLEUR MODÈLE! (Epoch {epoch+1}, Val Acc: {val_acc_avg:.4f})")
                print(f"   → Sauvegardé: {best_model_path}")
    
    # === RÉSUMÉ FINAL ===
    print("\n" + "="*60)
    print("📊 RÉSUMÉ DE L'ENTRAÎNEMENT")
    print("="*60)
    print(f"Configuration: features_start={FEATURES_START}, depth={DEPTH}")
    print(f"Paramètres: {total_params:,}")
    print(f"Meilleure epoch: {best_epoch+1}")
    print(f"Meilleure accuracy validation: {best_val_acc:.4f}")
    print(f"📁 Modèle sauvegardé: {best_model_path}")
    print("="*60)
    
    writer.close()
    print(f"\n✅ Entraînement terminé!")
    print(f"📊 TensorBoard: tensorboard --logdir={log_dir}")