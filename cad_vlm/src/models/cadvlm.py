import torch
import torch.nn as nn
from typing import Optional, Literal

from .vision_encoder import VisionEncoder
from .text_encoder import TextEncoder
from .fusion import get_fusion_module
from .text_decoder import TextDecoder
from .image_decoder import ImageDecoder

class CadVLM(nn.Module):
    def __init__(
        self,
        vit_model_name: str = "facebook/vit-mae-base",
        codet5_model_name: str = "Salesforce/codet5p-220m",
        d_model: int = 768,
        d_proj: int = 512,
        vocab_size: Optional[int] = None,
        fusion_type: Literal["concat", "cross_attention", "qformer"] = "cross_attention",
        fusion_num_layers: int = 2,
        fusion_num_heads: int = 8,
        fusion_num_queries: int = 32,
        image_decoder_num_layers: int = 6,
        image_decoder_num_heads: int = 8,
        freeze_vision: bool = False,
        freeze_text: bool = False,
        dropout: float = 0.1,
        pretrained_mae_path: Optional[str] = None,
    ):
        super().__init__()

        self.d_model = d_model
        self.d_proj = d_proj

        self.vision_encoder = VisionEncoder(
            model_name=vit_model_name,
            d_model=d_model,
            d_proj=d_proj,
            freeze_backbone=freeze_vision,
            pretrained_mae_path=pretrained_mae_path,
            dropout=dropout,
        )

        self.text_encoder = TextEncoder(
            model_name=codet5_model_name,
            d_model=d_model,
            d_proj=d_proj,
            vocab_size=vocab_size,
            freeze_backbone=freeze_text,
            dropout=dropout,
        )

        fusion_kwargs = {
            "num_layers": fusion_num_layers,
            "num_heads": fusion_num_heads,
            "dropout": dropout,
        }
        if fusion_type == "qformer":
            fusion_kwargs["num_queries"] = fusion_num_queries

        self.fusion = get_fusion_module(fusion_type, d_model, **fusion_kwargs)

        self.text_decoder = TextDecoder(
            model_name=codet5_model_name,
            d_model=d_model,
            vocab_size=vocab_size,
        )

        num_patches = self.vision_encoder.num_patches
        patch_size = self.vision_encoder.vit.config.patch_size

        self.image_decoder = ImageDecoder(
            d_model=d_model,
            num_layers=image_decoder_num_layers,
            num_heads=image_decoder_num_heads,
            num_patches=num_patches,
            patch_size=patch_size,
            dropout=dropout,
        )

        self.logit_scale = nn.Parameter(torch.tensor(2.6592))

    def encode(
        self,
        images: torch.Tensor,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor,
    ) -> dict:
        vision_out = self.vision_encoder(images)
        text_out = self.text_encoder(input_ids, attention_mask)

        fusion_out = self.fusion(
            vision_tokens=vision_out["vision_tokens"],
            text_tokens=text_out["text_tokens"],
            text_mask=attention_mask.bool(),
        )

        return {
            "fused_tokens": fusion_out["fused_tokens"],
            "fused_mask": fusion_out["fused_mask"],
            "vision_contrastive": vision_out["contrastive_features"],
            "text_contrastive": text_out["contrastive_features"],
            "patch_embeddings": vision_out["patch_embeddings"],
        }

    def forward_autocompletion(
        self,
        images: torch.Tensor,
        partial_ids: torch.Tensor,
        partial_mask: torch.Tensor,
        target_ids: torch.Tensor,
        target_mask: torch.Tensor,
        image_mask_ratio: float = 0.75,
    ) -> dict:
        enc_out = self.encode(images, partial_ids, partial_mask)

        decoder_input_ids = target_ids[:, :-1]
        decoder_mask = target_mask[:, :-1]
        labels = target_ids[:, 1:].clone()
        labels[~target_mask[:, 1:].bool()] = -100

        text_out = self.text_decoder(
            decoder_input_ids=decoder_input_ids,
            decoder_attention_mask=decoder_mask,
            encoder_hidden_states=enc_out["fused_tokens"],
            encoder_attention_mask=enc_out["fused_mask"],
            labels=labels,
        )

        B = images.shape[0]
        num_patches = self.image_decoder.num_patches
        device = images.device

        num_masked = int(num_patches * image_mask_ratio)
        num_visible = num_patches - num_masked

        masked_indices = []
        visible_indices = []
        for _ in range(B):
            perm = torch.randperm(num_patches, device=device)
            masked_indices.append(perm[:num_masked])
            visible_indices.append(perm[num_masked:])

        masked_indices = torch.stack(masked_indices)
        visible_indices = torch.stack(visible_indices)

        patch_emb = enc_out["patch_embeddings"]

        batch_idx = torch.arange(B, device=device).unsqueeze(1).expand(-1, num_visible)
        visible_emb = patch_emb[batch_idx, visible_indices]

        if patch_emb.shape[-1] != self.d_model:
            visible_emb = self.vision_encoder.projection(visible_emb)

        reconstructed, mask = self.image_decoder(
            encoder_hidden_states=enc_out["fused_tokens"],
            encoder_mask=enc_out["fused_mask"],
            visible_patch_embeddings=visible_emb,
            masked_indices=masked_indices,
            visible_indices=visible_indices,
        )

        target_patches = self.image_decoder.patchify(images)

        return {
            "logits": text_out["logits"],
            "lm_loss": text_out["loss"],
            "reconstructed_patches": reconstructed,
            "target_patches": target_patches,
            "patch_mask": mask,
            "vision_contrastive": enc_out["vision_contrastive"],
            "text_contrastive": enc_out["text_contrastive"],
            "logit_scale": self.logit_scale,
        }

    def forward_autoconstraint(
        self,
        images: torch.Tensor,
        primitive_ids: torch.Tensor,
        primitive_mask: torch.Tensor,
        constraint_ids: torch.Tensor,
        constraint_mask: torch.Tensor,
    ) -> dict:
        enc_out = self.encode(images, primitive_ids, primitive_mask)

        decoder_input_ids = constraint_ids[:, :-1]
        decoder_mask = constraint_mask[:, :-1]
        labels = constraint_ids[:, 1:].clone()
        labels[~constraint_mask[:, 1:].bool()] = -100

        text_out = self.text_decoder(
            decoder_input_ids=decoder_input_ids,
            decoder_attention_mask=decoder_mask,
            encoder_hidden_states=enc_out["fused_tokens"],
            encoder_attention_mask=enc_out["fused_mask"],
            labels=labels,
        )

        return {
            "logits": text_out["logits"],
            "lm_loss": text_out["loss"],
            "vision_contrastive": enc_out["vision_contrastive"],
            "text_contrastive": enc_out["text_contrastive"],
            "logit_scale": self.logit_scale,
        }

    def forward(self, task: str = "autocompletion", **kwargs) -> dict:
        if task == "autocompletion":
            return self.forward_autocompletion(**kwargs)
        elif task == "autoconstraint":
            return self.forward_autoconstraint(**kwargs)
        else:
            raise ValueError(f"Unknown task: {task}")

    @torch.no_grad()
    def generate(
        self,
        images: torch.Tensor,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor,
        max_length: int = 256,
        num_beams: int = 4,
        **kwargs,
    ) -> torch.Tensor:
        enc_out = self.encode(images, input_ids, attention_mask)

        return self.text_decoder.generate(
            encoder_hidden_states=enc_out["fused_tokens"],
            encoder_attention_mask=enc_out["fused_mask"],
            max_length=max_length,
            num_beams=num_beams,
            **kwargs,
        )
