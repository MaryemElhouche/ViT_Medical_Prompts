"""
training.py
Boucle d'entraînement multi-tâches avec mini-batch streaming.
Optimise uniquement les prompts et têtes de classification/segmentation.
"""
import torch
import torch.optim as optim
from vit_model import MultiTaskViT
from data_loader import ChestXray14Dataset
from torch.utils.data import DataLoader

# Exemple d'entraînement sur ChestX-ray14
if __name__ == "__main__":
    # Préparation des données
    dataset = ChestXray14Dataset("./chestxray14_test")
    loader = DataLoader(dataset, batch_size=2, shuffle=True)
    # Initialisation du modèle
    model = MultiTaskViT()
    # Optimise uniquement prompts et têtes
    params = list(model.prompts.parameters()) + list(model.heads.parameters())
    optimizer = optim.Adam(params, lr=1e-3)
    criterion = torch.nn.CrossEntropyLoss()
    model.train()
    for imgs, labels in loader:
        optimizer.zero_grad()
        outputs = model(imgs, "chestxray")
        loss = criterion(outputs, labels)
        loss.backward()
        optimizer.step()
        print(f"Loss: {loss.item():.4f}")
        break  # Mini-batch streaming: traiter lot par lot
    print("Entraînement mini-batch terminé.")
