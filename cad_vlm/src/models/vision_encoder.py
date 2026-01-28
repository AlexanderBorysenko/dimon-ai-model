import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import ViTMAEModel
from typing import Optional
from pathlib import Path

class VisionEncoder(nn.Module):
    def __init__(
        self,
        model_name: str = "facebook/vit-mae-base",
        d_model: int = 768,
        d_proj: int = 512,
        freeze_backbone: bool = False,
        pretrained_mae_path: Optional[Path] = None,
        dropout: float = 0.1,
    ):
        super().__init__()

        if pretrained_mae_path and pretrained_mae_path.exists():
            self.vit = ViTMAEModel.from_pretrained(pretrained_mae_path)
        else:
            self.vit = ViTMAEModel.from_pretrained(model_name)

        self.vit_hidden_size = self.vit.config.hidden_size
        self.num_patches = (self.vit.config.image_size // self.vit.config.patch_size) ** 2

        if freeze_backbone:
            for param in self.vit.parameters():
                param.requires_grad = False

        self.projection = nn.Sequential(
            nn.Linear(self.vit_hidden_size, d_model),
            nn.LayerNorm(d_model),
            nn.Dropout(dropout),
        )

        self.modality_embedding = nn.Parameter(torch.zeros(1, 1, d_model))
        nn.init.normal_(self.modality_embedding, std=0.02)

        self.contrastive_head = nn.Sequential(
            nn.Linear(d_model, d_model),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(d_model, d_proj),
        )

    def forward(self, pixel_values: torch.Tensor) -> dict:
        outputs = self.vit(pixel_values=pixel_values)
        hidden_states = outputs.last_hidden_state

        cls_token = hidden_states[:, 0]
        patch_tokens = hidden_states[:, 1:]

        vision_tokens = self.projection(patch_tokens)

        vision_tokens = vision_tokens + self.modality_embedding

        global_features = vision_tokens.mean(dim=1)

        contrastive_features = self.contrastive_head(global_features)
        contrastive_features = F.normalize(contrastive_features, dim=-1)

        return {
            "vision_tokens": vision_tokens,
            "contrastive_features": contrastive_features,
            "patch_embeddings": patch_tokens,
            "cls_token": cls_token,
        }
