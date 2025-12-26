# Visual prompt implementation
import torch
import torch.nn as nn

class VisualPrompt(nn.Module):
	def __init__(self, num_tokens=10, embed_dim=768):
		super().__init__()
		self.prompt = nn.Parameter(torch.randn(num_tokens, embed_dim))

	def forward(self, x):
		# Ajoute les tokens de prompt au début de la séquence
		return torch.cat([self.prompt.unsqueeze(0).expand(x.size(0), -1, -1), x], dim=1)
