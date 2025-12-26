# ViT backbone definition
import torch
import torch.nn as nn
from torchvision.models import vit_b_16
from .visual_prompt import VisualPrompt

class MultiTaskViT(nn.Module):
	def __init__(self):
		super().__init__()
		self.vit = vit_b_16(weights="IMAGENET1K_V1")
		for param in self.vit.parameters():
			param.requires_grad = False
		self.vit.heads = nn.Identity()
		self.embed_dim = self.vit.hidden_dim
		self.prompts = nn.ModuleDict({
			"chestxray": VisualPrompt(num_tokens=10, embed_dim=self.embed_dim),
			"brats": VisualPrompt(num_tokens=20, embed_dim=self.embed_dim),
			"ham10000": VisualPrompt(num_tokens=10, embed_dim=self.embed_dim)
		})
		from .multi_task_head import get_heads
		self.heads = get_heads(self.embed_dim)

	def forward(self, x, task):
		if task == "brats":
			raise NotImplementedError("Segmentation non supportée sans prompt.")
		else:
			cls_emb = self.vit(x)
			return self.heads[task](cls_emb)
