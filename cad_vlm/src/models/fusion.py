import torch
import torch.nn as nn
from typing import Literal, Optional

class CrossAttentionLayer(nn.Module):
    def __init__(
        self,
        d_model: int,
        num_heads: int = 8,
        dropout: float = 0.1,
    ):
        super().__init__()
        self.cross_attn = nn.MultiheadAttention(
            d_model, num_heads, dropout=dropout, batch_first=True
        )
        self.self_attn = nn.MultiheadAttention(
            d_model, num_heads, dropout=dropout, batch_first=True
        )
        self.ffn = nn.Sequential(
            nn.Linear(d_model, d_model * 4),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(d_model * 4, d_model),
            nn.Dropout(dropout),
        )
        self.norm1 = nn.LayerNorm(d_model)
        self.norm2 = nn.LayerNorm(d_model)
        self.norm3 = nn.LayerNorm(d_model)

    def forward(
        self,
        x: torch.Tensor,
        context: torch.Tensor,
        context_mask: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        x_norm = self.norm1(x)
        x = x + self.self_attn(x_norm, x_norm, x_norm)[0]

        x_norm = self.norm2(x)
        key_padding_mask = ~context_mask if context_mask is not None else None
        x = x + self.cross_attn(
            x_norm, context, context,
            key_padding_mask=key_padding_mask
        )[0]

        x = x + self.ffn(self.norm3(x))
        return x


class ConcatFusion(nn.Module):
    def __init__(self, d_model: int, max_length: int = 1024):
        super().__init__()
        self.pos_embed = nn.Parameter(torch.zeros(1, max_length, d_model))
        nn.init.trunc_normal_(self.pos_embed, std=0.02)

    def forward(
        self,
        vision_tokens: torch.Tensor,
        text_tokens: torch.Tensor,
        vision_mask: Optional[torch.Tensor] = None,
        text_mask: Optional[torch.Tensor] = None,
    ) -> dict:
        B = vision_tokens.shape[0]

        fused = torch.cat([vision_tokens, text_tokens], dim=1)
        seq_len = fused.shape[1]

        fused = fused + self.pos_embed[:, :seq_len]

        if vision_mask is None:
            vision_mask = torch.ones(B, vision_tokens.shape[1], device=vision_tokens.device)
        if text_mask is None:
            text_mask = torch.ones(B, text_tokens.shape[1], device=text_tokens.device)
        fused_mask = torch.cat([vision_mask, text_mask], dim=1)

        return {"fused_tokens": fused, "fused_mask": fused_mask}


class CrossAttentionFusion(nn.Module):
    def __init__(
        self,
        d_model: int,
        num_layers: int = 2,
        num_heads: int = 8,
        dropout: float = 0.1,
        max_length: int = 1024,
    ):
        super().__init__()

        self.vision_to_text = nn.ModuleList([
            CrossAttentionLayer(d_model, num_heads, dropout)
            for _ in range(num_layers)
        ])

        self.text_to_vision = nn.ModuleList([
            CrossAttentionLayer(d_model, num_heads, dropout)
            for _ in range(num_layers)
        ])

        self.pos_embed = nn.Parameter(torch.zeros(1, max_length, d_model))
        nn.init.trunc_normal_(self.pos_embed, std=0.02)

    def forward(
        self,
        vision_tokens: torch.Tensor,
        text_tokens: torch.Tensor,
        vision_mask: Optional[torch.Tensor] = None,
        text_mask: Optional[torch.Tensor] = None,
    ) -> dict:
        B = vision_tokens.shape[0]

        v = vision_tokens
        t = text_tokens

        for v2t, t2v in zip(self.vision_to_text, self.text_to_vision):
            v_new = v2t(v, t, text_mask)
            t_new = t2v(t, v, vision_mask)
            v, t = v_new, t_new

        fused = torch.cat([v, t], dim=1)
        seq_len = fused.shape[1]
        fused = fused + self.pos_embed[:, :seq_len]

        if vision_mask is None:
            vision_mask = torch.ones(B, vision_tokens.shape[1], device=vision_tokens.device)
        if text_mask is None:
            text_mask = torch.ones(B, text_tokens.shape[1], device=text_tokens.device)
        fused_mask = torch.cat([vision_mask, text_mask], dim=1)

        return {"fused_tokens": fused, "fused_mask": fused_mask}


class QFormerFusion(nn.Module):
    def __init__(
        self,
        d_model: int,
        num_queries: int = 32,
        num_layers: int = 2,
        num_heads: int = 8,
        dropout: float = 0.1,
    ):
        super().__init__()

        self.queries = nn.Parameter(torch.zeros(1, num_queries, d_model))
        nn.init.trunc_normal_(self.queries, std=0.02)

        self.query_to_vision = nn.ModuleList([
            CrossAttentionLayer(d_model, num_heads, dropout)
            for _ in range(num_layers)
        ])

        self.query_to_text = nn.ModuleList([
            CrossAttentionLayer(d_model, num_heads, dropout)
            for _ in range(num_layers)
        ])

        self.output_proj = nn.Linear(d_model, d_model)

    def forward(
        self,
        vision_tokens: torch.Tensor,
        text_tokens: torch.Tensor,
        vision_mask: Optional[torch.Tensor] = None,
        text_mask: Optional[torch.Tensor] = None,
    ) -> dict:
        B = vision_tokens.shape[0]

        queries = self.queries.expand(B, -1, -1)

        q = queries
        for q2v, q2t in zip(self.query_to_vision, self.query_to_text):
            q = q2v(q, vision_tokens, vision_mask)
            q = q2t(q, text_tokens, text_mask)

        fused = self.output_proj(q)
        fused_mask = torch.ones(B, fused.shape[1], device=fused.device)

        return {"fused_tokens": fused, "fused_mask": fused_mask}


def get_fusion_module(
    fusion_type: Literal["concat", "cross_attention", "qformer"],
    d_model: int,
    **kwargs,
) -> nn.Module:
    if fusion_type == "concat":
        return ConcatFusion(d_model, **kwargs)
    elif fusion_type == "cross_attention":
        return CrossAttentionFusion(d_model, **kwargs)
    elif fusion_type == "qformer":
        return QFormerFusion(d_model, **kwargs)
    else:
        raise ValueError(f"Unknown fusion type: {fusion_type}")
