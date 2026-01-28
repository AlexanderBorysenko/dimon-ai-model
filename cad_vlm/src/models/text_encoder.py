import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import T5EncoderModel
from typing import Optional

class TextEncoder(nn.Module):
    def __init__(
        self,
        model_name: str = "Salesforce/codet5p-220m",
        d_model: int = 768,
        d_proj: int = 512,
        vocab_size: Optional[int] = None,
        freeze_backbone: bool = False,
        dropout: float = 0.1,
    ):
        super().__init__()

        self.encoder = T5EncoderModel.from_pretrained(model_name)
        self.encoder_hidden_size = self.encoder.config.hidden_size

        if vocab_size is not None:
            self.encoder.resize_token_embeddings(vocab_size)

        if freeze_backbone:
            for param in self.encoder.parameters():
                param.requires_grad = False

        self.projection = nn.Sequential(
            nn.Linear(self.encoder_hidden_size, d_model),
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

    def forward(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor,
    ) -> dict:
        vocab_size = self.encoder.config.vocab_size
        input_ids = torch.clamp(input_ids, 0, vocab_size - 1)

        outputs = self.encoder(
            input_ids=input_ids,
            attention_mask=attention_mask,
        )
        hidden_states = outputs.last_hidden_state

        text_tokens = self.projection(hidden_states)

        text_tokens = text_tokens + self.modality_embedding

        mask = attention_mask.unsqueeze(-1).float()
        pooled = (text_tokens * mask).sum(dim=1) / mask.sum(dim=1).clamp(min=1e-9)

        contrastive_features = self.contrastive_head(pooled)
        contrastive_features = F.normalize(contrastive_features, dim=-1)

        return {
            "text_tokens": text_tokens,
            "contrastive_features": contrastive_features,
        }
