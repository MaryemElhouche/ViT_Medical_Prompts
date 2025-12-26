# Loader for ChestX-ray14 dataset
import os
import torch
from torch.utils.data import Dataset
from torchvision import transforms
from PIL import Image

# Prétraitement commun pour ViT
vit_transform = transforms.Compose([
	transforms.Resize((224, 224)),
	transforms.ToTensor(),
	transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
])

class ChestXray14Dataset(Dataset):
	def __init__(self, root_dir, transform=vit_transform):
		self.root_dir = root_dir
		self.transform = transform
		self.image_paths = self._load_image_paths()
		self.labels = self._load_labels()

	def _load_image_paths(self):
		paths = []
		for fname in os.listdir(self.root_dir):
			if fname.lower().endswith((".png", ".jpg", ".jpeg")):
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
