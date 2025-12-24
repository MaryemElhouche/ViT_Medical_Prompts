"""
data_loader.py
Téléchargement et prétraitement des datasets médicaux.
- ChestX-ray14: classification 14 pathologies pulmonaires
- BraTS2020: détection/segmentation tumeurs cérébrales
- HAM10000: classification 7 lésions cutanées
Utilise mini-batch streaming pour mémoire GPU limitée.
"""
import os
import torch
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms
from PIL import Image
import requests

# Prétraitement commun pour ViT
vit_transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
])

# Exemple de DataLoader pour ChestX-ray14
class ChestXray14Dataset(Dataset):
    def __init__(self, root_dir, transform=vit_transform):
        self.root_dir = root_dir
        self.transform = transform
        self.image_paths = self._load_image_paths()
        self.labels = self._load_labels()

    def _load_image_paths(self):
        # Filtre les fichiers pour ne garder que les images valides (PNG et JPEG)
        paths = []
        for fname in os.listdir(self.root_dir):
            if fname.lower().endswith(('.png', '.jpg', '.jpeg')):
                try:
                    Image.open(os.path.join(self.root_dir, fname)).verify()
                    paths.append(os.path.join(self.root_dir, fname))
                except Exception:
                    print(f"Fichier ignoré (non image): {fname}")
        return paths

    def _load_labels(self):
        # À remplacer par le vrai chargement des labels
        return [0] * len(self.image_paths)

    def __len__(self):
        return len(self.image_paths)

    def __getitem__(self, idx):
        img = Image.open(self.image_paths[idx]).convert('RGB')
        img = self.transform(img)
        label = self.labels[idx]
        return img, label

# Fonction utilitaire pour télécharger un dataset
def download_dataset(url, dest_folder):
    os.makedirs(dest_folder, exist_ok=True)
    # Nettoie le nom de fichier pour éviter les caractères invalides
    filename = url.split('/')[-1].split('?')[0]
    dest_path = os.path.join(dest_folder, filename)
    # Supprime le fichier corrompu s'il existe
    if os.path.exists(os.path.join(dest_folder, '1.png')):
        os.remove(os.path.join(dest_folder, '1.png'))
    if not os.path.exists(dest_path):
        print(f"Téléchargement {filename}...")
        r = requests.get(url, stream=True)
        with open(dest_path, 'wb') as f:
            for chunk in r.iter_content(chunk_size=8192):
                f.write(chunk)
    else:
        print(f"{filename} déjà téléchargé.")
    return dest_path

# Exemple d'utilisation
if __name__ == "__main__":
    # Test avec une image locale placée dans ./chestxray14_test
    # Assurez-vous que test-158_big_gallery.png est bien dans ce dossier
    dataset = ChestXray14Dataset("./chestxray14_test")
    if len(dataset) == 0:
        print("Aucune image valide trouvée dans ./chestxray14_test.")
    else:
        loader = DataLoader(dataset, batch_size=2, shuffle=True)
        for imgs, labels in loader:
            print("Batch shape:", imgs.shape)
            print("Labels:", labels)
            break
