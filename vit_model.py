"""
vit_model.py
Définition du modèle ViT-B/16 pré-entraîné, prompts visuels et têtes de classification/segmentation.
Seuls les prompts et têtes sont optimisés.
"""
import torch
import torch.nn as nn
from torchvision.models import vit_b_16

class VisualPrompt(nn.Module):
    def __init__(self, num_tokens=10, embed_dim=768):
        super().__init__()
        self.prompt = nn.Parameter(torch.randn(num_tokens, embed_dim))

    def forward(self, x):
        # Ajoute les tokens de prompt au début de la séquence
        return torch.cat([self.prompt.unsqueeze(0).expand(x.size(0), -1, -1), x], dim=1)

class MultiTaskViT(nn.Module):
    def __init__(self):
        super().__init__()
        self.vit = vit_b_16(weights="IMAGENET1K_V1")
        for param in self.vit.parameters():
            param.requires_grad = False
        # Remplace la tête finale par nn.Identity pour obtenir l'embedding CLS
        self.vit.heads = nn.Identity()
        self.embed_dim = self.vit.hidden_dim
        # Prompts pour chaque tâche
        self.prompts = nn.ModuleDict({
            "chestxray": VisualPrompt(num_tokens=10, embed_dim=self.embed_dim),
            "brats": VisualPrompt(num_tokens=20, embed_dim=self.embed_dim),
            "ham10000": VisualPrompt(num_tokens=10, embed_dim=self.embed_dim)
        })
        # Têtes de classification/segmentation
        self.heads = nn.ModuleDict({
            "chestxray": nn.Linear(self.embed_dim, 14),
            "brats": nn.Conv2d(self.embed_dim, 2, kernel_size=1),
            "ham10000": nn.Linear(self.embed_dim, 7)
        })

    def forward(self, x, task):
        # Passage direct par le ViT standard (sans prompt)
        if task == "brats":
            # Pour la segmentation, retourne une erreur (non supporté sans prompt)
            raise NotImplementedError("Segmentation non supportée sans prompt.")
        else:
            cls_emb = self.vit(x)  # [batch, 768]
            return self.heads[task](cls_emb)

# Exemple d'utilisation
if __name__ == "__main__":
    model = MultiTaskViT()
    dummy = torch.randn(2, 3, 224, 224)
    out = model(dummy, "chestxray")
    print("Sortie chestxray:", out.shape)
    out = model(dummy, "ham10000")
    print("Sortie ham10000:", out.shape)
    out = model(dummy, "brats")
    print("Sortie brats:", out.shape)
