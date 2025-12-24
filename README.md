# ViT-Medical-Prompts

Projet de diagnostic médical multi-tâches basé sur Vision Transformer (ViT) et Visual Prompt Learning.

## Structure des modules
- `data_loader.py` : Téléchargement, prétraitement et DataLoader PyTorch pour chaque dataset.
- `vit_model.py` : Modèle ViT-B/16 pré-entraîné, prompts visuels et têtes de classification/segmentation.
- `training.py` : Boucle d'entraînement multi-tâches avec mini-batch streaming.
- `evaluation.py` : Prédiction, calcul d'accuracy et génération d'attention maps.
- `utils.py` : Fonctions utilitaires (affichage, visualisation, sauvegarde).

## Exécution indépendante
Chaque module peut être testé séparément :
- Lancer `data_loader.py` pour tester le téléchargement et le DataLoader.
- Lancer `vit_model.py` pour vérifier le forward pass et les prompts.
- Lancer `training.py` pour entraîner sur un mini-batch.
- Lancer `evaluation.py` pour prédire et visualiser une attention map.

## Visualisation
Les fonctions de `utils.py` permettent d'afficher les images et les attention maps.

## Dépendances
- Python >= 3.8
- torch
- torchvision
- matplotlib
- requests

Installez les dépendances avec :
```
pip install torch torchvision matplotlib requests
```

## Remarques
- Les datasets complets doivent être téléchargés via Kaggle ou les liens officiels.
- Les modules sont commentés pour faciliter la prise en main par des débutants.
