# Baseline fine-tuning training script
import torch
import torch.optim as optim
from models.vit_backbone import MultiTaskViT
from data.chestxray_loader import ChestXray14Dataset
from torch.utils.data import DataLoader

if __name__ == "__main__":
	dataset = ChestXray14Dataset("./chestxray14_test")
	loader = DataLoader(dataset, batch_size=2, shuffle=True)
	model = MultiTaskViT()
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
		break
	print("Entraînement mini-batch terminé.")
