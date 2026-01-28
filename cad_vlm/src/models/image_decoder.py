import torch
import torch.nn as nn
from typing import Optional, Tuple

class ImageDecoderLayer(nn.Module):
    def __init__(
        self,
        d_model: int,
        num_heads: int = 8,
        mlp_ratio: int = 4,
        dropout: float = 0.1,
    ):
        super().__init__()

        self.self_attn = nn.MultiheadAttention(
            d_model, num_heads, dropout=dropout, batch_first=True
        )
        self.cross_attn = nn.MultiheadAttention(
            d_model, num_heads, dropout=dropout, batch_first=True
        )

        self.norm1 = nn.LayerNorm(d_model)
        self.norm2 = nn.LayerNorm(d_model)
        self.norm3 = nn.LayerNorm(d_model)

        self.ffn = nn.Sequential(
            nn.Linear(d_model, d_model * mlp_ratio),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(d_model * mlp_ratio, d_model),
            nn.Dropout(dropout),
        )

    def forward(
        self,
        x: torch.Tensor,
        encoder_states: torch.Tensor,
        encoder_mask: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        x_norm = self.norm1(x)
        x = x + self.self_attn(x_norm, x_norm, x_norm)[0]

        x_norm = self.norm2(x)
        key_padding_mask = ~encoder_mask if encoder_mask is not None else None
        x = x + self.cross_attn(
            x_norm, encoder_states, encoder_states,
            key_padding_mask=key_padding_mask
        )[0]

        x = x + self.ffn(self.norm3(x))
        return x


class ImageDecoder(nn.Module):
    def __init__(
        self,
        d_model: int = 768,
        num_layers: int = 6,
        num_heads: int = 8,
        mlp_ratio: int = 4,
        num_patches: int = 196,
        patch_size: int = 16,
        dropout: float = 0.1,
    ):
        super().__init__()

        self.d_model = d_model
        self.num_patches = num_patches
        self.patch_size = patch_size
        self.patch_dim = 3 * patch_size * patch_size

        self.mask_token = nn.Parameter(torch.zeros(1, 1, d_model))
        nn.init.normal_(self.mask_token, std=0.02)

        self.pos_embed = nn.Parameter(torch.zeros(1, num_patches, d_model))
        nn.init.trunc_normal_(self.pos_embed, std=0.02)

        self.layers = nn.ModuleList([
            ImageDecoderLayer(d_model, num_heads, mlp_ratio, dropout)
            for _ in range(num_layers)
        ])

        self.norm = nn.LayerNorm(d_model)

        self.output_proj = nn.Linear(d_model, self.patch_dim)

    def forward(
        self,
        encoder_hidden_states: torch.Tensor,
        encoder_mask: torch.Tensor,
        visible_patch_embeddings: torch.Tensor,
        masked_indices: torch.Tensor,
        visible_indices: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        B = encoder_hidden_states.shape[0]
        device = encoder_hidden_states.device
        num_masked = masked_indices.shape[1]
        num_visible = visible_indices.shape[1]

        full_tokens = torch.zeros(B, self.num_patches, self.d_model, device=device)

        batch_idx = torch.arange(B, device=device).unsqueeze(1).expand(-1, num_visible)
        full_tokens[batch_idx, visible_indices] = visible_patch_embeddings

        mask_tokens = self.mask_token.expand(B, num_masked, -1)
        batch_idx = torch.arange(B, device=device).unsqueeze(1).expand(-1, num_masked)
        full_tokens[batch_idx, masked_indices] = mask_tokens

        x = full_tokens + self.pos_embed

        for layer in self.layers:
            x = layer(x, encoder_hidden_states, encoder_mask)

        x = self.norm(x)
        reconstructed = self.output_proj(x)

        mask = torch.zeros(B, self.num_patches, dtype=torch.bool, device=device)
        batch_idx = torch.arange(B, device=device).unsqueeze(1).expand(-1, num_masked)
        mask[batch_idx, masked_indices] = True

        return reconstructed, mask

    def patchify(self, images: torch.Tensor) -> torch.Tensor:
        B, C, H, W = images.shape
        p = self.patch_size
        h, w = H // p, W // p

        x = images.reshape(B, C, h, p, w, p)
        x = x.permute(0, 2, 4, 3, 5, 1)
        patches = x.reshape(B, h * w, p * p * C)
        return patches

    def unpatchify(self, patches: torch.Tensor, h: int, w: int) -> torch.Tensor:
        B = patches.shape[0]
        p = self.patch_size
        C = 3

        x = patches.reshape(B, h, w, p, p, C)
        x = x.permute(0, 5, 1, 3, 2, 4)
        images = x.reshape(B, C, h * p, w * p)
        return images
