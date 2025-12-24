"""
evaluation.py
Prédiction sur mini-ensemble test, calcul d'accuracy et génération d'attention maps (Grad-CAM ou CLS token).
"""
import torch
from vit_model import MultiTaskViT
from data_loader import ChestXray14Dataset
from torch.utils.data import DataLoader
import utils

# Fonction d'accuracy simple
def accuracy(preds, labels):
    return (preds.argmax(dim=1) == labels).float().mean().item()

# Exemple d'évaluation sur ChestX-ray14
if __name__ == "__main__":
    dataset = ChestXray14Dataset("./chestxray14_test")
    loader = DataLoader(dataset, batch_size=2)
    model = MultiTaskViT()
    model.eval()
    with torch.no_grad():
        for imgs, labels in loader:
            outputs = model(imgs, "chestxray")
            acc = accuracy(outputs, labels)
            print(f"Accuracy: {acc:.2f}")
            # Génération d'attention map (token CLS)
            attn_map = utils.generate_attention_map(model, imgs, "chestxray")
            utils.display_attention_map(imgs[0], attn_map)
            break
