# CAD-VLM: Multimodal Transformer for CAD Sketch Understanding

## Project Goal

Build a production-ready multimodal Vision-Language Model (VLM) for CAD sketch understanding that supports:

1. **Autocompletion**: Given a partial sketch image + partial sequence → complete the remaining primitives
2. **Autoconstraint**: Given a full sketch image + all primitives → generate geometric constraints

---

## 1. Current Infrastructure Overview

### 1.1 Data Format

**SketchGraphs Dataset** (`.npy` files):

- Sequences of `NodeOp` (primitives: Line, Arc, Circle, Point) and `EdgeOp` (constraints: Coincident, Parallel, Perpendicular, etc.)
- Each `NodeOp` has: `label` (entity type) + `parameters` (coordinates, radius, etc.)
- Each `EdgeOp` has: `label` (constraint type) + `references` (indices to nodes) + `parameters`

**Rendered Images**:

- 224×224 PNG images of sketches
- Named as `sketch_{idx:06d}.png`

### 1.2 Tokenization Scheme

Custom `CADTokenizer` extends CodeT5+ tokenizer with special tokens:

```
<NODE> <EDGE> <SEP>                           # Structure tokens
<ENT_Line> <ENT_Arc> <ENT_Circle> ...         # Entity types
<CON_Coincident> <CON_Parallel> ...           # Constraint types
<PAR_startX> <PAR_startY> <PAR_radius> ...    # Parameter names
<VAL_0> ... <VAL_63>                          # Quantized values (64 bins)
<REF_0> ... <REF_199>                         # Node references
<TRUE> <FALSE>                                # Boolean values
```

**Example tokenized sequence**:

```
<NODE> <ENT_Line> <PAR_startX> <VAL_32> <PAR_startY> <VAL_32> <PAR_endX> <VAL_48> <PAR_endY> <VAL_48> <SEP>
<NODE> <ENT_Circle> <PAR_xCenter> <VAL_40> <PAR_yCenter> <VAL_40> <PAR_radius> <VAL_10> <SEP>
<EDGE> <CON_Coincident> <REF_0> <REF_1> <SEP>
```

### 1.3 Current Architecture

```
┌─────────────────┐     ┌─────────────────┐
│  Vision Encoder │     │   Text Encoder  │
│  (ViT-MAE-Base) │     │  (CodeT5+ Enc)  │
│   224×224 → 49  │     │  tokens → L_t   │
│   patch tokens  │     │     tokens      │
└────────┬────────┘     └────────┬────────┘
         │                       │
         │  ┌─────────────────┐  │
         └──┤  Fusion Module  ├──┘
            │  (Concatenate)  │
            └────────┬────────┘
                     │
         ┌───────────┴───────────┐
         │                       │
┌────────▼────────┐     ┌────────▼────────┐
│  Text Decoder   │     │  Image Decoder  │
│ (CodeT5+ Dec)   │     │  (MAE-style)    │
│ → next tokens   │     │ → reconstruct   │
└─────────────────┘     └─────────────────┘
```

### 1.4 Training Objectives

| Loss      | Description                         | Formula                                |
| --------- | ----------------------------------- | -------------------------------------- |
| **L_ITC** | Image-Text Contrastive (CLIP-style) | Cross-entropy on similarity matrix     |
| **L_LM**  | Language Modeling                   | Cross-entropy on next token prediction |
| **L_IDL** | Image Decoding Loss                 | MSE on reconstructed patches           |

**Total Loss**: `L = λ_itc * L_ITC + λ_lm * L_LM + λ_idl * L_IDL`

---

## 2. Implementation Requirements

### 2.1 Project Structure

Create the following structure:

```
cad_vlm/
├── pyproject.toml              # UV/pip dependencies
├── README.md                   # Project documentation
├── configs/
│   ├── default.yaml            # Default hyperparameters
│   ├── autocompletion.yaml     # Task-specific config
│   └── autoconstraint.yaml
├── src/
│   ├── __init__.py
│   ├── config.py               # Pydantic config classes
│   ├── tokenizer.py            # CADTokenizer implementation
│   ├── models/
│   │   ├── __init__.py
│   │   ├── vision_encoder.py
│   │   ├── text_encoder.py
│   │   ├── fusion.py
│   │   ├── text_decoder.py
│   │   ├── image_decoder.py
│   │   └── cadvlm.py
│   ├── data/
│   │   ├── __init__.py
│   │   ├── dataset.py
│   │   ├── collate.py
│   │   ├── preprocessing.py
│   │   └── augmentation.py     # NEW: Data augmentation
│   ├── training/
│   │   ├── __init__.py
│   │   ├── losses.py
│   │   ├── metrics.py          # NEW: Evaluation metrics
│   │   ├── trainer.py
│   │   └── callbacks.py        # NEW: Training callbacks
│   ├── evaluation/
│   │   ├── __init__.py
│   │   ├── evaluator.py        # NEW: Evaluation pipeline
│   │   └── visualization.py    # NEW: Result visualization
│   └── utils/
│       ├── __init__.py
│       ├── logging.py          # NEW: Structured logging
│       └── distributed.py      # NEW: DDP utilities
├── scripts/
│   ├── train.py
│   ├── evaluate.py
│   ├── inference.py
│   └── prepare_data.py
└── tests/
    ├── test_tokenizer.py
    ├── test_model.py
    └── test_dataset.py
```

### 2.2 Dependencies

```toml
# pyproject.toml
[project]
name = "cad-vlm"
version = "0.1.0"
requires-python = ">=3.10"
dependencies = [
    "torch>=2.0.0",
    "transformers>=4.35.0",
    "torchvision>=0.15.0",
    "numpy>=1.24.0",
    "pillow>=10.0.0",
    "pydantic>=2.0.0",
    "pydantic-settings>=2.0.0",
    "omegaconf>=2.3.0",
    "wandb>=0.15.0",
    "tqdm>=4.65.0",
    "einops>=0.7.0",
    "safetensors>=0.4.0",
    "accelerate>=0.24.0",
    "sketchgraphs",  # CAD data library
]

[project.optional-dependencies]
dev = [
    "pytest>=7.0.0",
    "pytest-cov>=4.0.0",
    "black>=23.0.0",
    "ruff>=0.1.0",
]
```

---

## 3. Detailed Component Specifications

### 3.1 Configuration System

Use Pydantic for type-safe configs with YAML loading:

```python
# src/config.py
from pydantic import BaseModel, Field
from pydantic_settings import BaseSettings
from typing import Literal, Optional
from pathlib import Path

class ModelConfig(BaseModel):
    """Model architecture configuration."""
    d_model: int = 768
    d_proj: int = 512
    num_bins: int = 64

    # Vision encoder
    vit_model_name: str = "facebook/vit-mae-base"
    vit_freeze_backbone: bool = True
    vit_use_pretrained_mae: Optional[Path] = None  # Path to domain-adapted MAE

    # Text encoder/decoder
    codet5_model_name: str = "Salesforce/codet5p-220m"
    codet5_freeze_backbone: bool = True

    # Fusion
    fusion_type: Literal["concat", "cross_attention", "qformer"] = "cross_attention"
    fusion_num_layers: int = 2
    fusion_num_heads: int = 8
    fusion_num_queries: int = 32  # For Q-Former style

    # Image decoder
    image_decoder_num_layers: int = 6
    image_decoder_num_heads: int = 8

    # Regularization
    dropout: float = 0.1
    attention_dropout: float = 0.1

class TrainingConfig(BaseModel):
    """Training hyperparameters."""
    task: Literal["autocompletion", "autoconstraint"] = "autocompletion"

    # Optimization
    batch_size: int = 16
    gradient_accumulation_steps: int = 1
    learning_rate: float = 1e-4
    weight_decay: float = 0.01
    max_grad_norm: float = 1.0

    # Schedule
    num_epochs: int = 50
    warmup_ratio: float = 0.1
    lr_scheduler: Literal["cosine", "linear", "constant"] = "cosine"

    # Loss weights
    lambda_itc: float = 1.0
    lambda_lm: float = 1.0
    lambda_idl: float = 0.5

    # Masking (for autocompletion)
    masking_ratio_min: float = 0.2
    masking_ratio_max: float = 0.8
    image_masking_ratio: float = 0.75

    # Mixed precision
    mixed_precision: Literal["no", "fp16", "bf16"] = "fp16"

    # Checkpointing
    save_strategy: Literal["epoch", "steps"] = "epoch"
    save_total_limit: int = 3
    eval_strategy: Literal["epoch", "steps"] = "epoch"

    # Early stopping
    early_stopping_patience: int = 5
    early_stopping_metric: str = "val_loss"

class DataConfig(BaseModel):
    """Data configuration."""
    data_path: Path
    renders_dir: Path

    # Splits
    train_split: float = 0.8
    val_split: float = 0.1
    test_split: float = 0.1

    # Preprocessing
    image_size: int = 224
    max_seq_length: int = 512
    normalize_mean: tuple = (0.485, 0.456, 0.406)
    normalize_std: tuple = (0.229, 0.224, 0.225)

    # Augmentation
    augment_rotation: bool = True
    augment_scale: bool = True
    augment_noise: float = 0.0  # Coordinate noise std

    # Loading
    num_workers: int = 4
    pin_memory: bool = True
    prefetch_factor: int = 2

class Config(BaseSettings):
    """Main configuration."""
    model: ModelConfig = Field(default_factory=ModelConfig)
    training: TrainingConfig = Field(default_factory=TrainingConfig)
    data: DataConfig

    output_dir: Path = Path("outputs")
    experiment_name: str = "cad_vlm"
    seed: int = 42

    # Logging
    use_wandb: bool = True
    wandb_project: str = "cad-vlm"
    log_every_n_steps: int = 50

    class Config:
        env_prefix = "CADVLM_"
```

### 3.2 Vision Encoder

```python
# src/models/vision_encoder.py
import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import ViTMAEModel
from typing import Optional
from pathlib import Path

class VisionEncoder(nn.Module):
    """
    Vision encoder based on ViT-MAE.

    Outputs:
        - vision_tokens: [B, num_patches, d_model] for fusion
        - contrastive_features: [B, d_proj] for ITC loss
        - patch_embeddings: [B, num_patches, vit_hidden] for image reconstruction
    """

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

        # Load backbone
        if pretrained_mae_path and pretrained_mae_path.exists():
            self.vit = ViTMAEModel.from_pretrained(pretrained_mae_path)
        else:
            self.vit = ViTMAEModel.from_pretrained(model_name)

        self.vit_hidden_size = self.vit.config.hidden_size
        self.num_patches = (self.vit.config.image_size // self.vit.config.patch_size) ** 2

        # Freeze if requested
        if freeze_backbone:
            for param in self.vit.parameters():
                param.requires_grad = False

        # Projection to common dimension
        self.projection = nn.Sequential(
            nn.Linear(self.vit_hidden_size, d_model),
            nn.LayerNorm(d_model),
            nn.Dropout(dropout),
        )

        # Learnable modality embedding
        self.modality_embedding = nn.Parameter(torch.zeros(1, 1, d_model))
        nn.init.normal_(self.modality_embedding, std=0.02)

        # Contrastive head (for ITC loss)
        self.contrastive_head = nn.Sequential(
            nn.Linear(d_model, d_model),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(d_model, d_proj),
        )

    def forward(self, pixel_values: torch.Tensor) -> dict:
        """
        Args:
            pixel_values: [B, 3, H, W] normalized images

        Returns:
            dict with vision_tokens, contrastive_features, patch_embeddings
        """
        # Get ViT outputs (includes CLS token at position 0)
        outputs = self.vit(pixel_values=pixel_values)
        hidden_states = outputs.last_hidden_state  # [B, 1+num_patches, hidden]

        # Separate CLS and patch tokens
        cls_token = hidden_states[:, 0]  # [B, hidden]
        patch_tokens = hidden_states[:, 1:]  # [B, num_patches, hidden]

        # Project to common dimension
        vision_tokens = self.projection(patch_tokens)  # [B, num_patches, d_model]

        # Add modality embedding
        vision_tokens = vision_tokens + self.modality_embedding

        # Global features for contrastive learning (mean pool)
        global_features = vision_tokens.mean(dim=1)  # [B, d_model]

        # Contrastive projection
        contrastive_features = self.contrastive_head(global_features)
        contrastive_features = F.normalize(contrastive_features, dim=-1)

        return {
            "vision_tokens": vision_tokens,
            "contrastive_features": contrastive_features,
            "patch_embeddings": patch_tokens,  # For image decoder
            "cls_token": cls_token,
        }
```

### 3.3 Text Encoder

```python
# src/models/text_encoder.py
import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import T5EncoderModel

class TextEncoder(nn.Module):
    """
    Text encoder based on CodeT5+.

    Outputs:
        - text_tokens: [B, seq_len, d_model] for fusion
        - contrastive_features: [B, d_proj] for ITC loss
    """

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

        # Resize embeddings if vocab changed
        if vocab_size is not None:
            self.encoder.resize_token_embeddings(vocab_size)

        # Freeze if requested
        if freeze_backbone:
            for param in self.encoder.parameters():
                param.requires_grad = False

        # Projection to common dimension
        self.projection = nn.Sequential(
            nn.Linear(self.encoder_hidden_size, d_model),
            nn.LayerNorm(d_model),
            nn.Dropout(dropout),
        )

        # Learnable modality embedding
        self.modality_embedding = nn.Parameter(torch.zeros(1, 1, d_model))
        nn.init.normal_(self.modality_embedding, std=0.02)

        # Contrastive head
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
        """
        Args:
            input_ids: [B, seq_len]
            attention_mask: [B, seq_len]

        Returns:
            dict with text_tokens, contrastive_features
        """
        # Clamp input_ids to valid range
        vocab_size = self.encoder.config.vocab_size
        input_ids = torch.clamp(input_ids, 0, vocab_size - 1)

        # Encode
        outputs = self.encoder(
            input_ids=input_ids,
            attention_mask=attention_mask,
        )
        hidden_states = outputs.last_hidden_state  # [B, seq_len, hidden]

        # Project
        text_tokens = self.projection(hidden_states)

        # Add modality embedding
        text_tokens = text_tokens + self.modality_embedding

        # Masked mean pooling for global features
        mask = attention_mask.unsqueeze(-1).float()
        pooled = (text_tokens * mask).sum(dim=1) / mask.sum(dim=1).clamp(min=1e-9)

        # Contrastive projection
        contrastive_features = self.contrastive_head(pooled)
        contrastive_features = F.normalize(contrastive_features, dim=-1)

        return {
            "text_tokens": text_tokens,
            "contrastive_features": contrastive_features,
        }
```

### 3.4 Fusion Module (IMPROVED)

Implement multiple fusion strategies:

```python
# src/models/fusion.py
import torch
import torch.nn as nn
import torch.nn.functional as F
from einops import rearrange, repeat
from typing import Literal, Optional

class CrossAttentionLayer(nn.Module):
    """Cross-attention layer for multimodal fusion."""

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
        # Self-attention
        x_norm = self.norm1(x)
        x = x + self.self_attn(x_norm, x_norm, x_norm)[0]

        # Cross-attention to context
        x_norm = self.norm2(x)
        key_padding_mask = ~context_mask if context_mask is not None else None
        x = x + self.cross_attn(
            x_norm, context, context,
            key_padding_mask=key_padding_mask
        )[0]

        # FFN
        x = x + self.ffn(self.norm3(x))
        return x


class ConcatFusion(nn.Module):
    """Simple concatenation fusion (baseline)."""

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

        # Concatenate
        fused = torch.cat([vision_tokens, text_tokens], dim=1)
        seq_len = fused.shape[1]

        # Add positional embeddings
        fused = fused + self.pos_embed[:, :seq_len]

        # Create mask
        if vision_mask is None:
            vision_mask = torch.ones(B, vision_tokens.shape[1], device=vision_tokens.device)
        if text_mask is None:
            text_mask = torch.ones(B, text_tokens.shape[1], device=text_tokens.device)
        fused_mask = torch.cat([vision_mask, text_mask], dim=1)

        return {"fused_tokens": fused, "fused_mask": fused_mask}


class CrossAttentionFusion(nn.Module):
    """Cross-attention based fusion for better multimodal interaction."""

    def __init__(
        self,
        d_model: int,
        num_layers: int = 2,
        num_heads: int = 8,
        dropout: float = 0.1,
        max_length: int = 1024,
    ):
        super().__init__()

        # Vision attends to text
        self.vision_to_text = nn.ModuleList([
            CrossAttentionLayer(d_model, num_heads, dropout)
            for _ in range(num_layers)
        ])

        # Text attends to vision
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

        # Cross-attend
        v = vision_tokens
        t = text_tokens

        for v2t, t2v in zip(self.vision_to_text, self.text_to_vision):
            v_new = v2t(v, t, text_mask)
            t_new = t2v(t, v, vision_mask)
            v, t = v_new, t_new

        # Concatenate fused representations
        fused = torch.cat([v, t], dim=1)
        seq_len = fused.shape[1]
        fused = fused + self.pos_embed[:, :seq_len]

        # Mask
        if vision_mask is None:
            vision_mask = torch.ones(B, vision_tokens.shape[1], device=vision_tokens.device)
        if text_mask is None:
            text_mask = torch.ones(B, text_tokens.shape[1], device=text_tokens.device)
        fused_mask = torch.cat([vision_mask, text_mask], dim=1)

        return {"fused_tokens": fused, "fused_mask": fused_mask}


class QFormerFusion(nn.Module):
    """
    Q-Former style fusion (from BLIP-2).
    Uses learnable queries to extract information from both modalities.
    """

    def __init__(
        self,
        d_model: int,
        num_queries: int = 32,
        num_layers: int = 2,
        num_heads: int = 8,
        dropout: float = 0.1,
    ):
        super().__init__()

        # Learnable query tokens
        self.queries = nn.Parameter(torch.zeros(1, num_queries, d_model))
        nn.init.trunc_normal_(self.queries, std=0.02)

        # Query attends to vision
        self.query_to_vision = nn.ModuleList([
            CrossAttentionLayer(d_model, num_heads, dropout)
            for _ in range(num_layers)
        ])

        # Query attends to text
        self.query_to_text = nn.ModuleList([
            CrossAttentionLayer(d_model, num_heads, dropout)
            for _ in range(num_layers)
        ])

        # Final projection
        self.output_proj = nn.Linear(d_model, d_model)

    def forward(
        self,
        vision_tokens: torch.Tensor,
        text_tokens: torch.Tensor,
        vision_mask: Optional[torch.Tensor] = None,
        text_mask: Optional[torch.Tensor] = None,
    ) -> dict:
        B = vision_tokens.shape[0]

        # Expand queries for batch
        queries = self.queries.expand(B, -1, -1)

        # Queries attend to both modalities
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
    """Factory function for fusion modules."""
    if fusion_type == "concat":
        return ConcatFusion(d_model, **kwargs)
    elif fusion_type == "cross_attention":
        return CrossAttentionFusion(d_model, **kwargs)
    elif fusion_type == "qformer":
        return QFormerFusion(d_model, **kwargs)
    else:
        raise ValueError(f"Unknown fusion type: {fusion_type}")
```

### 3.5 Text Decoder

```python
# src/models/text_decoder.py
import torch
import torch.nn as nn
from transformers import T5ForConditionalGeneration
from typing import Optional

class TextDecoder(nn.Module):
    """
    Text decoder for autoregressive generation.
    Uses CodeT5+ decoder with cross-attention to fused encoder states.
    """

    def __init__(
        self,
        model_name: str = "Salesforce/codet5p-220m",
        d_model: int = 768,
        vocab_size: Optional[int] = None,
    ):
        super().__init__()

        self.model = T5ForConditionalGeneration.from_pretrained(model_name)
        self.decoder_hidden = self.model.config.d_model

        if vocab_size is not None:
            self.model.resize_token_embeddings(vocab_size)

        # Project encoder states if dimensions don't match
        if d_model != self.decoder_hidden:
            self.encoder_proj = nn.Linear(d_model, self.decoder_hidden)
        else:
            self.encoder_proj = nn.Identity()

    def forward(
        self,
        decoder_input_ids: torch.Tensor,
        decoder_attention_mask: torch.Tensor,
        encoder_hidden_states: torch.Tensor,
        encoder_attention_mask: torch.Tensor,
        labels: Optional[torch.Tensor] = None,
    ) -> dict:
        """
        Forward pass for training with teacher forcing.

        Args:
            decoder_input_ids: [B, tgt_len] - target sequence (shifted right)
            decoder_attention_mask: [B, tgt_len]
            encoder_hidden_states: [B, src_len, d_model] - fused encoder output
            encoder_attention_mask: [B, src_len]
            labels: [B, tgt_len] - target labels for loss computation

        Returns:
            dict with logits and optional loss
        """
        encoder_hidden_states = self.encoder_proj(encoder_hidden_states)

        outputs = self.model(
            decoder_input_ids=decoder_input_ids,
            decoder_attention_mask=decoder_attention_mask,
            encoder_outputs=(encoder_hidden_states,),
            encoder_attention_mask=encoder_attention_mask,
            labels=labels,
            return_dict=True,
        )

        return {
            "logits": outputs.logits,
            "loss": outputs.loss if labels is not None else None,
        }

    @torch.no_grad()
    def generate(
        self,
        encoder_hidden_states: torch.Tensor,
        encoder_attention_mask: torch.Tensor,
        max_length: int = 256,
        num_beams: int = 4,
        temperature: float = 1.0,
        top_k: int = 50,
        top_p: float = 0.95,
        do_sample: bool = False,
        bos_token_id: int = 0,
        eos_token_id: int = 1,
        pad_token_id: int = 0,
    ) -> torch.Tensor:
        """
        Autoregressive generation.

        Returns:
            generated_ids: [B, gen_len]
        """
        encoder_hidden_states = self.encoder_proj(encoder_hidden_states)

        # Use HuggingFace generate
        generated = self.model.generate(
            encoder_outputs=(encoder_hidden_states,),
            attention_mask=encoder_attention_mask,
            max_length=max_length,
            num_beams=num_beams,
            temperature=temperature,
            top_k=top_k,
            top_p=top_p,
            do_sample=do_sample,
            bos_token_id=bos_token_id,
            eos_token_id=eos_token_id,
            pad_token_id=pad_token_id,
        )

        return generated
```

### 3.6 Image Decoder (IMPROVED)

```python
# src/models/image_decoder.py
import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Optional, Tuple

class ImageDecoderLayer(nn.Module):
    """Transformer decoder layer for image reconstruction."""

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
        # Self-attention
        x_norm = self.norm1(x)
        x = x + self.self_attn(x_norm, x_norm, x_norm)[0]

        # Cross-attention
        x_norm = self.norm2(x)
        key_padding_mask = ~encoder_mask if encoder_mask is not None else None
        x = x + self.cross_attn(
            x_norm, encoder_states, encoder_states,
            key_padding_mask=key_padding_mask
        )[0]

        # FFN
        x = x + self.ffn(self.norm3(x))
        return x


class ImageDecoder(nn.Module):
    """
    MAE-style image decoder for auxiliary reconstruction loss.

    Key improvement: Properly handles masked vs visible patches.
    """

    def __init__(
        self,
        d_model: int = 768,
        num_layers: int = 6,
        num_heads: int = 8,
        mlp_ratio: int = 4,
        num_patches: int = 196,  # 14x14 for ViT-Base
        patch_size: int = 16,
        dropout: float = 0.1,
    ):
        super().__init__()

        self.d_model = d_model
        self.num_patches = num_patches
        self.patch_size = patch_size
        self.patch_dim = 3 * patch_size * patch_size  # RGB

        # Learnable mask token
        self.mask_token = nn.Parameter(torch.zeros(1, 1, d_model))
        nn.init.normal_(self.mask_token, std=0.02)

        # Positional embeddings for all patches
        self.pos_embed = nn.Parameter(torch.zeros(1, num_patches, d_model))
        nn.init.trunc_normal_(self.pos_embed, std=0.02)

        # Decoder layers
        self.layers = nn.ModuleList([
            ImageDecoderLayer(d_model, num_heads, mlp_ratio, dropout)
            for _ in range(num_layers)
        ])

        self.norm = nn.LayerNorm(d_model)

        # Output projection to pixel values
        self.output_proj = nn.Linear(d_model, self.patch_dim)

    def forward(
        self,
        encoder_hidden_states: torch.Tensor,
        encoder_mask: torch.Tensor,
        visible_patch_embeddings: torch.Tensor,
        masked_indices: torch.Tensor,
        visible_indices: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Reconstruct masked patches.

        Args:
            encoder_hidden_states: [B, enc_len, d_model] - fused encoder output
            encoder_mask: [B, enc_len] - attention mask
            visible_patch_embeddings: [B, num_visible, d_model] - embeddings of visible patches
            masked_indices: [B, num_masked] - indices of masked patches
            visible_indices: [B, num_visible] - indices of visible patches

        Returns:
            reconstructed_patches: [B, num_patches, patch_dim] - all patches reconstructed
            mask: [B, num_patches] - boolean mask (True = was masked)
        """
        B = encoder_hidden_states.shape[0]
        device = encoder_hidden_states.device
        num_masked = masked_indices.shape[1]
        num_visible = visible_indices.shape[1]

        # Create full sequence with mask tokens for masked positions
        # and visible embeddings for visible positions
        full_tokens = torch.zeros(B, self.num_patches, self.d_model, device=device)

        # Place visible tokens
        batch_idx = torch.arange(B, device=device).unsqueeze(1).expand(-1, num_visible)
        full_tokens[batch_idx, visible_indices] = visible_patch_embeddings

        # Place mask tokens
        mask_tokens = self.mask_token.expand(B, num_masked, -1)
        batch_idx = torch.arange(B, device=device).unsqueeze(1).expand(-1, num_masked)
        full_tokens[batch_idx, masked_indices] = mask_tokens

        # Add positional embeddings
        x = full_tokens + self.pos_embed

        # Decode
        for layer in self.layers:
            x = layer(x, encoder_hidden_states, encoder_mask)

        x = self.norm(x)
        reconstructed = self.output_proj(x)  # [B, num_patches, patch_dim]

        # Create mask tensor
        mask = torch.zeros(B, self.num_patches, dtype=torch.bool, device=device)
        batch_idx = torch.arange(B, device=device).unsqueeze(1).expand(-1, num_masked)
        mask[batch_idx, masked_indices] = True

        return reconstructed, mask

    def patchify(self, images: torch.Tensor) -> torch.Tensor:
        """
        Convert images to patches.

        Args:
            images: [B, 3, H, W]

        Returns:
            patches: [B, num_patches, patch_dim]
        """
        B, C, H, W = images.shape
        p = self.patch_size
        h, w = H // p, W // p

        x = images.reshape(B, C, h, p, w, p)
        x = x.permute(0, 2, 4, 3, 5, 1)  # [B, h, w, p, p, C]
        patches = x.reshape(B, h * w, p * p * C)
        return patches

    def unpatchify(self, patches: torch.Tensor, h: int, w: int) -> torch.Tensor:
        """
        Convert patches back to images.

        Args:
            patches: [B, num_patches, patch_dim]
            h, w: number of patches in height and width

        Returns:
            images: [B, 3, H, W]
        """
        B = patches.shape[0]
        p = self.patch_size
        C = 3

        x = patches.reshape(B, h, w, p, p, C)
        x = x.permute(0, 5, 1, 3, 2, 4)  # [B, C, h, p, w, p]
        images = x.reshape(B, C, h * p, w * p)
        return images
```

### 3.7 Full Model Wrapper

```python
# src/models/cadvlm.py
import torch
import torch.nn as nn
from typing import Optional, Literal
import random

from .vision_encoder import VisionEncoder
from .text_encoder import TextEncoder
from .fusion import get_fusion_module
from .text_decoder import TextDecoder
from .image_decoder import ImageDecoder

class CadVLM(nn.Module):
    """
    Complete CAD Vision-Language Model.

    Supports:
        - Autocompletion: partial sketch → complete primitives
        - Autoconstraint: full primitives → constraints
    """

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

        # Encoders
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

        # Fusion
        fusion_kwargs = {
            "num_layers": fusion_num_layers,
            "num_heads": fusion_num_heads,
            "dropout": dropout,
        }
        if fusion_type == "qformer":
            fusion_kwargs["num_queries"] = fusion_num_queries

        self.fusion = get_fusion_module(fusion_type, d_model, **fusion_kwargs)

        # Decoders
        self.text_decoder = TextDecoder(
            model_name=codet5_model_name,
            d_model=d_model,
            vocab_size=vocab_size,
        )

        # Get num_patches from vision encoder config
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

        # Learnable temperature for contrastive loss
        self.logit_scale = nn.Parameter(torch.tensor(2.6592))  # ln(1/0.07)

    def encode(
        self,
        images: torch.Tensor,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor,
    ) -> dict:
        """Encode image and text, fuse representations."""
        # Encode modalities
        vision_out = self.vision_encoder(images)
        text_out = self.text_encoder(input_ids, attention_mask)

        # Fuse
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
        """
        Forward pass for autocompletion task.

        Args:
            images: [B, 3, H, W]
            partial_ids: [B, src_len] - partial CAD sequence
            partial_mask: [B, src_len]
            target_ids: [B, tgt_len] - target completion
            target_mask: [B, tgt_len]
            image_mask_ratio: ratio of patches to mask for IDL

        Returns:
            dict with logits, reconstructed patches, contrastive features
        """
        # Encode
        enc_out = self.encode(images, partial_ids, partial_mask)

        # Decode text (with teacher forcing)
        # Shift target for causal LM
        decoder_input_ids = target_ids[:, :-1]
        decoder_mask = target_mask[:, :-1]
        labels = target_ids[:, 1:].clone()
        labels[~target_mask[:, 1:].bool()] = -100  # Ignore padding

        text_out = self.text_decoder(
            decoder_input_ids=decoder_input_ids,
            decoder_attention_mask=decoder_mask,
            encoder_hidden_states=enc_out["fused_tokens"],
            encoder_attention_mask=enc_out["fused_mask"],
            labels=labels,
        )

        # Image reconstruction
        B = images.shape[0]
        num_patches = self.image_decoder.num_patches
        device = images.device

        # Create random mask
        num_masked = int(num_patches * image_mask_ratio)
        num_visible = num_patches - num_masked

        # Generate random indices for each sample
        masked_indices = []
        visible_indices = []
        for _ in range(B):
            perm = torch.randperm(num_patches, device=device)
            masked_indices.append(perm[:num_masked])
            visible_indices.append(perm[num_masked:])

        masked_indices = torch.stack(masked_indices)
        visible_indices = torch.stack(visible_indices)

        # Get visible patch embeddings
        patch_emb = enc_out["patch_embeddings"]  # [B, num_patches, hidden]

        # Gather visible embeddings
        batch_idx = torch.arange(B, device=device).unsqueeze(1).expand(-1, num_visible)
        visible_emb = patch_emb[batch_idx, visible_indices]

        # Project to d_model if needed
        if patch_emb.shape[-1] != self.d_model:
            visible_emb = self.vision_encoder.projection(visible_emb)

        # Reconstruct
        reconstructed, mask = self.image_decoder(
            encoder_hidden_states=enc_out["fused_tokens"],
            encoder_mask=enc_out["fused_mask"],
            visible_patch_embeddings=visible_emb,
            masked_indices=masked_indices,
            visible_indices=visible_indices,
        )

        # Get ground truth patches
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
        """Forward pass for autoconstraint task."""
        # Encode
        enc_out = self.encode(images, primitive_ids, primitive_mask)

        # Decode constraints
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
        """Dispatch to task-specific forward."""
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
        """Generate completion/constraints autoregressively."""
        enc_out = self.encode(images, input_ids, attention_mask)

        return self.text_decoder.generate(
            encoder_hidden_states=enc_out["fused_tokens"],
            encoder_attention_mask=enc_out["fused_mask"],
            max_length=max_length,
            num_beams=num_beams,
            **kwargs,
        )
```

### 3.8 Loss Functions

```python
# src/training/losses.py
import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Optional

def contrastive_loss(
    text_features: torch.Tensor,
    image_features: torch.Tensor,
    logit_scale: torch.Tensor,
    label_smoothing: float = 0.0,
) -> torch.Tensor:
    """
    CLIP-style image-text contrastive loss.

    Args:
        text_features: [B, d_proj] - L2 normalized
        image_features: [B, d_proj] - L2 normalized
        logit_scale: learnable temperature (log scale)
        label_smoothing: label smoothing for soft targets

    Returns:
        Scalar loss
    """
    # Compute similarity matrix
    logits = logit_scale.exp() * text_features @ image_features.t()  # [B, B]

    # Labels are diagonal (matching pairs)
    batch_size = logits.shape[0]
    labels = torch.arange(batch_size, device=logits.device)

    # Symmetric loss
    loss_t2i = F.cross_entropy(logits, labels, label_smoothing=label_smoothing)
    loss_i2t = F.cross_entropy(logits.t(), labels, label_smoothing=label_smoothing)

    return (loss_t2i + loss_i2t) / 2


def image_reconstruction_loss(
    predicted: torch.Tensor,
    target: torch.Tensor,
    mask: torch.Tensor,
    norm_pix_loss: bool = True,
) -> torch.Tensor:
    """
    MAE-style image reconstruction loss.

    Args:
        predicted: [B, num_patches, patch_dim]
        target: [B, num_patches, patch_dim]
        mask: [B, num_patches] - True for masked patches
        norm_pix_loss: normalize target patches (MAE default)

    Returns:
        Scalar MSE loss on masked patches only
    """
    if norm_pix_loss:
        # Normalize per patch (as in original MAE)
        mean = target.mean(dim=-1, keepdim=True)
        var = target.var(dim=-1, keepdim=True)
        target = (target - mean) / (var + 1e-6).sqrt()

    # Compute MSE
    loss = (predicted - target) ** 2
    loss = loss.mean(dim=-1)  # [B, num_patches]

    # Only masked patches
    loss = (loss * mask.float()).sum() / mask.float().sum().clamp(min=1)

    return loss


class CadVLMLoss(nn.Module):
    """Combined loss for CAD-VLM training."""

    def __init__(
        self,
        lambda_itc: float = 1.0,
        lambda_lm: float = 1.0,
        lambda_idl: float = 0.5,
        label_smoothing: float = 0.0,
        norm_pix_loss: bool = True,
    ):
        super().__init__()
        self.lambda_itc = lambda_itc
        self.lambda_lm = lambda_lm
        self.lambda_idl = lambda_idl
        self.label_smoothing = label_smoothing
        self.norm_pix_loss = norm_pix_loss

    def forward(
        self,
        outputs: dict,
        task: str = "autocompletion",
    ) -> dict:
        """
        Compute total loss.

        Args:
            outputs: dict from model forward pass
            task: "autocompletion" or "autoconstraint"

        Returns:
            dict with total_loss and individual components
        """
        losses = {}

        # Contrastive loss
        loss_itc = contrastive_loss(
            outputs["text_contrastive"],
            outputs["vision_contrastive"],
            outputs["logit_scale"],
            self.label_smoothing,
        )
        losses["loss_itc"] = loss_itc

        # Language modeling loss (already computed in forward)
        loss_lm = outputs["lm_loss"]
        losses["loss_lm"] = loss_lm

        # Total
        total = self.lambda_itc * loss_itc + self.lambda_lm * loss_lm

        # Image reconstruction loss (only for autocompletion)
        if task == "autocompletion" and "reconstructed_patches" in outputs:
            loss_idl = image_reconstruction_loss(
                outputs["reconstructed_patches"],
                outputs["target_patches"],
                outputs["patch_mask"],
                self.norm_pix_loss,
            )
            losses["loss_idl"] = loss_idl
            total = total + self.lambda_idl * loss_idl

        losses["total_loss"] = total
        return losses
```

### 3.9 Evaluation Metrics

```python
# src/training/metrics.py
import torch
import numpy as np
from typing import List, Dict, Tuple
from collections import defaultdict

class CADMetrics:
    """
    Evaluation metrics for CAD generation tasks.
    """

    def __init__(self, tokenizer):
        self.tokenizer = tokenizer
        self.reset()

    def reset(self):
        self.predictions = []
        self.targets = []
        self.partial_inputs = []

    def update(
        self,
        pred_ids: torch.Tensor,
        target_ids: torch.Tensor,
        partial_ids: torch.Tensor = None,
    ):
        """Add batch of predictions."""
        for i in range(pred_ids.shape[0]):
            self.predictions.append(pred_ids[i].cpu().tolist())
            self.targets.append(target_ids[i].cpu().tolist())
            if partial_ids is not None:
                self.partial_inputs.append(partial_ids[i].cpu().tolist())

    def compute(self) -> Dict[str, float]:
        """Compute all metrics."""
        metrics = {}

        # Token-level accuracy
        metrics["token_accuracy"] = self._token_accuracy()

        # Sequence-level exact match
        metrics["exact_match"] = self._exact_match()

        # Entity/constraint type accuracy
        type_acc = self._type_accuracy()
        metrics.update(type_acc)

        # Parameter accuracy (for entities)
        param_acc = self._parameter_accuracy()
        metrics.update(param_acc)

        # BLEU score
        metrics["bleu"] = self._bleu_score()

        return metrics

    def _token_accuracy(self) -> float:
        """Per-token accuracy ignoring padding."""
        correct = 0
        total = 0
        pad_id = self.tokenizer.pad_token_id

        for pred, tgt in zip(self.predictions, self.targets):
            min_len = min(len(pred), len(tgt))
            for i in range(min_len):
                if tgt[i] != pad_id:
                    total += 1
                    if pred[i] == tgt[i]:
                        correct += 1

        return correct / max(total, 1)

    def _exact_match(self) -> float:
        """Sequence-level exact match (ignoring padding)."""
        matches = 0

        for pred, tgt in zip(self.predictions, self.targets):
            # Remove padding
            pred_clean = [t for t in pred if t != self.tokenizer.pad_token_id]
            tgt_clean = [t for t in tgt if t != self.tokenizer.pad_token_id]

            if pred_clean == tgt_clean:
                matches += 1

        return matches / max(len(self.predictions), 1)

    def _type_accuracy(self) -> Dict[str, float]:
        """Accuracy of entity/constraint type prediction."""
        # Extract type tokens from vocab
        entity_tokens = set()
        constraint_tokens = set()
        vocab = self.tokenizer.get_vocab()

        for token, idx in vocab.items():
            if token.startswith("<ENT_"):
                entity_tokens.add(idx)
            elif token.startswith("<CON_"):
                constraint_tokens.add(idx)

        entity_correct = 0
        entity_total = 0
        constraint_correct = 0
        constraint_total = 0

        for pred, tgt in zip(self.predictions, self.targets):
            pred_set = set(pred)
            tgt_set = set(tgt)

            for t in tgt:
                if t in entity_tokens:
                    entity_total += 1
                    if t in pred_set:
                        entity_correct += 1
                elif t in constraint_tokens:
                    constraint_total += 1
                    if t in pred_set:
                        constraint_correct += 1

        return {
            "entity_type_accuracy": entity_correct / max(entity_total, 1),
            "constraint_type_accuracy": constraint_correct / max(constraint_total, 1),
        }

    def _parameter_accuracy(self) -> Dict[str, float]:
        """Accuracy of parameter values within tolerance."""
        # For quantized values, check if within 1-2 bins
        value_tokens = {}
        vocab = self.tokenizer.get_vocab()

        for token, idx in vocab.items():
            if token.startswith("<VAL_"):
                bin_idx = int(token[5:-1])
                value_tokens[idx] = bin_idx

        exact_correct = 0
        within_1_correct = 0
        within_2_correct = 0
        total = 0

        for pred, tgt in zip(self.predictions, self.targets):
            for i, t in enumerate(tgt):
                if t in value_tokens and i < len(pred):
                    total += 1
                    tgt_bin = value_tokens[t]

                    if pred[i] in value_tokens:
                        pred_bin = value_tokens[pred[i]]
                        diff = abs(pred_bin - tgt_bin)

                        if diff == 0:
                            exact_correct += 1
                            within_1_correct += 1
                            within_2_correct += 1
                        elif diff <= 1:
                            within_1_correct += 1
                            within_2_correct += 1
                        elif diff <= 2:
                            within_2_correct += 1

        return {
            "param_exact_accuracy": exact_correct / max(total, 1),
            "param_within_1_accuracy": within_1_correct / max(total, 1),
            "param_within_2_accuracy": within_2_correct / max(total, 1),
        }

    def _bleu_score(self, max_n: int = 4) -> float:
        """Compute BLEU score."""
        from collections import Counter
        import math

        def get_ngrams(tokens, n):
            return [tuple(tokens[i:i+n]) for i in range(len(tokens)-n+1)]

        precisions = []

        for n in range(1, max_n + 1):
            matches = 0
            total = 0

            for pred, tgt in zip(self.predictions, self.targets):
                pred_clean = [t for t in pred if t != self.tokenizer.pad_token_id]
                tgt_clean = [t for t in tgt if t != self.tokenizer.pad_token_id]

                pred_ngrams = Counter(get_ngrams(pred_clean, n))
                tgt_ngrams = Counter(get_ngrams(tgt_clean, n))

                for ngram, count in pred_ngrams.items():
                    matches += min(count, tgt_ngrams.get(ngram, 0))
                    total += count

            precisions.append(matches / max(total, 1))

        # Geometric mean with brevity penalty
        if min(precisions) > 0:
            log_precisions = [math.log(p) for p in precisions]
            bleu = math.exp(sum(log_precisions) / len(log_precisions))
        else:
            bleu = 0.0

        return bleu
```

### 3.10 Trainer (IMPROVED)

```python
# src/training/trainer.py
import torch
import torch.nn as nn
from torch.cuda.amp import GradScaler, autocast
from torch.utils.data import DataLoader
from pathlib import Path
from tqdm import tqdm
import logging
from typing import Optional, Dict, Callable
import wandb

from .losses import CadVLMLoss
from .metrics import CADMetrics

logger = logging.getLogger(__name__)

class Trainer:
    """
    Training loop with:
    - Mixed precision support
    - Gradient accumulation
    - Validation evaluation
    - Early stopping
    - Checkpointing
    - WandB logging
    """

    def __init__(
        self,
        model: nn.Module,
        train_dataloader: DataLoader,
        val_dataloader: Optional[DataLoader],
        optimizer: torch.optim.Optimizer,
        scheduler: torch.optim.lr_scheduler._LRScheduler,
        loss_fn: CadVLMLoss,
        metrics_fn: CADMetrics,
        config,
        device: str = "cuda",
    ):
        self.model = model
        self.train_dataloader = train_dataloader
        self.val_dataloader = val_dataloader
        self.optimizer = optimizer
        self.scheduler = scheduler
        self.loss_fn = loss_fn
        self.metrics_fn = metrics_fn
        self.config = config
        self.device = device

        # Mixed precision
        self.use_amp = config.training.mixed_precision != "no"
        self.amp_dtype = torch.float16 if config.training.mixed_precision == "fp16" else torch.bfloat16
        self.scaler = GradScaler() if self.use_amp and config.training.mixed_precision == "fp16" else None

        # State
        self.global_step = 0
        self.epoch = 0
        self.best_val_loss = float("inf")
        self.patience_counter = 0

        # Output
        self.output_dir = Path(config.output_dir) / config.experiment_name
        self.output_dir.mkdir(parents=True, exist_ok=True)

        # WandB
        if config.use_wandb:
            wandb.init(
                project=config.wandb_project,
                name=config.experiment_name,
                config=config.model_dump(),
            )

    def train(self):
        """Main training loop."""
        for epoch in range(self.config.training.num_epochs):
            self.epoch = epoch

            # Train epoch
            train_metrics = self._train_epoch()
            logger.info(f"Epoch {epoch+1} - Train: {train_metrics}")

            # Validate
            if self.val_dataloader is not None:
                val_metrics = self._validate()
                logger.info(f"Epoch {epoch+1} - Val: {val_metrics}")

                # Early stopping
                val_loss = val_metrics["total_loss"]
                if val_loss < self.best_val_loss:
                    self.best_val_loss = val_loss
                    self.patience_counter = 0
                    self._save_checkpoint("best")
                else:
                    self.patience_counter += 1
                    if self.patience_counter >= self.config.training.early_stopping_patience:
                        logger.info(f"Early stopping at epoch {epoch+1}")
                        break

            # Save checkpoint
            if (epoch + 1) % self.config.training.save_every_n_epochs == 0:
                self._save_checkpoint(f"epoch_{epoch+1}")

            # Log to wandb
            if self.config.use_wandb:
                log_dict = {f"train/{k}": v for k, v in train_metrics.items()}
                if self.val_dataloader is not None:
                    log_dict.update({f"val/{k}": v for k, v in val_metrics.items()})
                log_dict["epoch"] = epoch + 1
                log_dict["lr"] = self.optimizer.param_groups[0]["lr"]
                wandb.log(log_dict, step=self.global_step)

        # Final save
        self._save_checkpoint("final")

        if self.config.use_wandb:
            wandb.finish()

    def _train_epoch(self) -> Dict[str, float]:
        """Train for one epoch."""
        self.model.train()

        total_losses = {}
        num_batches = 0

        progress_bar = tqdm(
            self.train_dataloader,
            desc=f"Epoch {self.epoch+1}",
            disable=not logger.isEnabledFor(logging.INFO),
        )

        self.optimizer.zero_grad()

        for step, batch in enumerate(progress_bar):
            # Move to device
            batch = {k: v.to(self.device) if isinstance(v, torch.Tensor) else v
                    for k, v in batch.items()}

            # Forward
            with autocast(enabled=self.use_amp, dtype=self.amp_dtype):
                outputs = self.model(task=self.config.training.task, **batch)
                losses = self.loss_fn(outputs, task=self.config.training.task)
                loss = losses["total_loss"] / self.config.training.gradient_accumulation_steps

            # Backward
            if self.scaler is not None:
                self.scaler.scale(loss).backward()
            else:
                loss.backward()

            # Accumulate losses
            for k, v in losses.items():
                total_losses[k] = total_losses.get(k, 0) + v.item()
            num_batches += 1

            # Optimizer step
            if (step + 1) % self.config.training.gradient_accumulation_steps == 0:
                if self.scaler is not None:
                    self.scaler.unscale_(self.optimizer)
                    torch.nn.utils.clip_grad_norm_(
                        self.model.parameters(),
                        self.config.training.max_grad_norm
                    )
                    self.scaler.step(self.optimizer)
                    self.scaler.update()
                else:
                    torch.nn.utils.clip_grad_norm_(
                        self.model.parameters(),
                        self.config.training.max_grad_norm
                    )
                    self.optimizer.step()

                self.optimizer.zero_grad()
                self.global_step += 1

                # Log
                if self.global_step % self.config.log_every_n_steps == 0:
                    avg_losses = {k: v / num_batches for k, v in total_losses.items()}
                    progress_bar.set_postfix(**{k: f"{v:.4f}" for k, v in avg_losses.items()})

                    if self.config.use_wandb:
                        wandb.log(
                            {f"train_step/{k}": v for k, v in avg_losses.items()},
                            step=self.global_step
                        )

        # Step scheduler (per epoch)
        self.scheduler.step()

        return {k: v / max(num_batches, 1) for k, v in total_losses.items()}

    @torch.no_grad()
    def _validate(self) -> Dict[str, float]:
        """Validation loop."""
        self.model.eval()
        self.metrics_fn.reset()

        total_losses = {}
        num_batches = 0

        for batch in tqdm(self.val_dataloader, desc="Validating"):
            batch = {k: v.to(self.device) if isinstance(v, torch.Tensor) else v
                    for k, v in batch.items()}

            with autocast(enabled=self.use_amp, dtype=self.amp_dtype):
                outputs = self.model(task=self.config.training.task, **batch)
                losses = self.loss_fn(outputs, task=self.config.training.task)

            for k, v in losses.items():
                total_losses[k] = total_losses.get(k, 0) + v.item()
            num_batches += 1

            # Generate for metrics
            generated = self.model.generate(
                images=batch["images"],
                input_ids=batch.get("partial_ids", batch.get("primitive_ids")),
                attention_mask=batch.get("partial_mask", batch.get("primitive_mask")),
                max_length=256,
            )

            self.metrics_fn.update(
                generated,
                batch.get("target_ids", batch.get("constraint_ids")),
            )

        # Compute metrics
        avg_losses = {k: v / max(num_batches, 1) for k, v in total_losses.items()}
        gen_metrics = self.metrics_fn.compute()

        return {**avg_losses, **gen_metrics}

    def _save_checkpoint(self, name: str):
        """Save checkpoint."""
        checkpoint_dir = self.output_dir / f"checkpoint-{name}"
        checkpoint_dir.mkdir(parents=True, exist_ok=True)

        # Model state
        model_state = self.model.module.state_dict() if hasattr(self.model, "module") else self.model.state_dict()

        torch.save({
            "epoch": self.epoch,
            "global_step": self.global_step,
            "model_state_dict": model_state,
            "optimizer_state_dict": self.optimizer.state_dict(),
            "scheduler_state_dict": self.scheduler.state_dict(),
            "best_val_loss": self.best_val_loss,
            "config": self.config.model_dump(),
        }, checkpoint_dir / "checkpoint.pt")

        logger.info(f"Saved checkpoint to {checkpoint_dir}")

    def load_checkpoint(self, checkpoint_path: str):
        """Load checkpoint."""
        checkpoint = torch.load(checkpoint_path, map_location=self.device)

        model = self.model.module if hasattr(self.model, "module") else self.model
        model.load_state_dict(checkpoint["model_state_dict"])

        self.optimizer.load_state_dict(checkpoint["optimizer_state_dict"])
        self.scheduler.load_state_dict(checkpoint["scheduler_state_dict"])
        self.epoch = checkpoint["epoch"]
        self.global_step = checkpoint["global_step"]
        self.best_val_loss = checkpoint.get("best_val_loss", float("inf"))

        logger.info(f"Loaded checkpoint from {checkpoint_path}")
```

### 3.11 Data Augmentation

```python
# src/data/augmentation.py
import torch
import numpy as np
from typing import List, Tuple, Optional
from sketchgraphs.data.sequence import NodeOp, EdgeOp
import random
import math

class CADAugmentation:
    """
    Data augmentation for CAD sequences.

    Supports:
    - Rotation
    - Scaling
    - Translation
    - Coordinate noise
    - Primitive reordering
    """

    def __init__(
        self,
        rotate: bool = True,
        scale: bool = True,
        translate: bool = True,
        noise_std: float = 0.0,
        reorder_primitives: bool = False,
        rotation_angles: List[float] = [0, 90, 180, 270],
        scale_range: Tuple[float, float] = (0.8, 1.2),
        translate_range: float = 0.1,
    ):
        self.rotate = rotate
        self.scale = scale
        self.translate = translate
        self.noise_std = noise_std
        self.reorder_primitives = reorder_primitives
        self.rotation_angles = rotation_angles
        self.scale_range = scale_range
        self.translate_range = translate_range

        # Coordinate parameter names
        self.x_params = {"xCenter", "startX", "endX"}
        self.y_params = {"yCenter", "startY", "endY"}
        self.radius_params = {"radius", "length"}
        self.angle_params = {"angle"}

    def __call__(
        self,
        sequence: List,
        image: Optional[torch.Tensor] = None,
    ) -> Tuple[List, Optional[torch.Tensor]]:
        """
        Apply augmentation to sequence and optionally to image.

        Note: Image augmentation should match sequence transformation.
        For training, typically augment sequences and use pre-rendered images.
        """
        # Separate primitives and constraints
        primitives = [op for op in sequence if isinstance(op, NodeOp)]
        constraints = [op for op in sequence if isinstance(op, EdgeOp)]

        # Collect transformations
        angle = 0
        scale_factor = 1.0
        tx, ty = 0, 0

        if self.rotate:
            angle = random.choice(self.rotation_angles)

        if self.scale:
            scale_factor = random.uniform(*self.scale_range)

        if self.translate:
            tx = random.uniform(-self.translate_range, self.translate_range)
            ty = random.uniform(-self.translate_range, self.translate_range)

        # Apply to primitives
        augmented_primitives = []
        for op in primitives:
            new_params = self._transform_params(
                op.parameters, angle, scale_factor, tx, ty
            )

            # Add noise
            if self.noise_std > 0:
                new_params = self._add_noise(new_params)

            augmented_primitives.append(NodeOp(label=op.label, parameters=new_params))

        # Optionally reorder primitives
        if self.reorder_primitives and len(augmented_primitives) > 1:
            # Create mapping from old to new indices
            old_indices = list(range(len(augmented_primitives)))
            new_indices = old_indices.copy()
            random.shuffle(new_indices)

            index_map = {old: new for old, new in zip(old_indices, new_indices)}

            # Reorder primitives
            reordered = [None] * len(augmented_primitives)
            for old_idx, prim in enumerate(augmented_primitives):
                reordered[index_map[old_idx]] = prim
            augmented_primitives = reordered

            # Update constraint references
            updated_constraints = []
            for edge in constraints:
                new_refs = [index_map.get(r, r) for r in edge.references]
                updated_constraints.append(
                    EdgeOp(label=edge.label, references=new_refs, parameters=edge.parameters)
                )
            constraints = updated_constraints

        # Combine back
        augmented_sequence = augmented_primitives + constraints

        # Transform image if provided
        if image is not None:
            image = self._transform_image(image, angle, scale_factor, tx, ty)

        return augmented_sequence, image

    def _transform_params(
        self,
        params: dict,
        angle: float,
        scale: float,
        tx: float,
        ty: float,
    ) -> dict:
        """Transform coordinate parameters."""
        new_params = params.copy()

        # Get coordinates
        x_vals = {}
        y_vals = {}

        for key, val in params.items():
            if key in self.x_params:
                x_vals[key] = val
            elif key in self.y_params:
                y_vals[key] = val

        # Apply rotation and scale
        angle_rad = math.radians(angle)
        cos_a, sin_a = math.cos(angle_rad), math.sin(angle_rad)

        # Center at 0.5, 0.5 for rotation
        cx, cy = 0.5, 0.5

        for x_key in x_vals:
            y_key = x_key.replace("X", "Y").replace("x", "y")
            if y_key not in y_vals:
                y_key = x_key.replace("startX", "startY").replace("endX", "endY")

            if y_key in y_vals:
                x, y = x_vals[x_key], y_vals[y_key]

                # Translate to origin
                x -= cx
                y -= cy

                # Scale
                x *= scale
                y *= scale

                # Rotate
                x_new = x * cos_a - y * sin_a
                y_new = x * sin_a + y * cos_a

                # Translate back + offset
                x_new += cx + tx
                y_new += cy + ty

                # Clip to [0, 1]
                new_params[x_key] = np.clip(x_new, 0, 1)
                new_params[y_key] = np.clip(y_new, 0, 1)

        # Scale radius/length
        for key in self.radius_params:
            if key in new_params:
                new_params[key] = new_params[key] * scale

        # Adjust angle
        for key in self.angle_params:
            if key in new_params:
                new_params[key] = (new_params[key] + angle) % 360

        return new_params

    def _add_noise(self, params: dict) -> dict:
        """Add Gaussian noise to coordinate parameters."""
        new_params = params.copy()

        coord_keys = self.x_params | self.y_params

        for key in coord_keys:
            if key in new_params and isinstance(new_params[key], (int, float)):
                noise = np.random.normal(0, self.noise_std)
                new_params[key] = np.clip(new_params[key] + noise, 0, 1)

        return new_params

    def _transform_image(
        self,
        image: torch.Tensor,
        angle: float,
        scale: float,
        tx: float,
        ty: float,
    ) -> torch.Tensor:
        """Apply same transformation to image."""
        import torchvision.transforms.functional as TF

        # Rotate
        if angle != 0:
            image = TF.rotate(image, angle)

        # Scale and translate via affine
        if scale != 1.0 or tx != 0 or ty != 0:
            # This is simplified - for proper implementation use affine transform
            pass

        return image
```

---

## 4. Training Script

```python
# scripts/train.py
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent.parent))

import argparse
import logging
import random
import numpy as np
import torch
from torch.utils.data import DataLoader
from omegaconf import OmegaConf

from src.config import Config
from src.tokenizer import CADTokenizer
from src.models.cadvlm import CadVLM
from src.data.dataset import CADDataset
from src.data.collate import get_collate_fn
from src.training.losses import CadVLMLoss
from src.training.metrics import CADMetrics
from src.training.trainer import Trainer

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(name)s - %(levelname)s - %(message)s"
)
logger = logging.getLogger(__name__)


def set_seed(seed: int):
    """Set random seeds for reproducibility."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=str, required=True, help="Path to config YAML")
    parser.add_argument("--resume", type=str, default=None, help="Path to checkpoint to resume")
    args = parser.parse_args()

    # Load config
    config_dict = OmegaConf.load(args.config)
    config = Config(**OmegaConf.to_container(config_dict))

    # Set seed
    set_seed(config.seed)

    # Device
    device = "cuda" if torch.cuda.is_available() else "cpu"
    logger.info(f"Using device: {device}")

    # Tokenizer
    tokenizer = CADTokenizer(
        base_model=config.model.codet5_model_name,
        num_bins=config.model.num_bins,
    )

    # Datasets
    train_dataset = CADDataset(
        data_path=config.data.data_path,
        renders_dir=config.data.renders_dir,
        tokenizer=tokenizer,
        split="train",
        config=config,
    )

    val_dataset = CADDataset(
        data_path=config.data.data_path,
        renders_dir=config.data.renders_dir,
        tokenizer=tokenizer,
        split="val",
        config=config,
    )

    logger.info(f"Train size: {len(train_dataset)}, Val size: {len(val_dataset)}")

    # DataLoaders
    collate_fn = get_collate_fn(config.training.task, tokenizer.pad_token_id)

    train_loader = DataLoader(
        train_dataset,
        batch_size=config.training.batch_size,
        shuffle=True,
        num_workers=config.data.num_workers,
        pin_memory=config.data.pin_memory,
        collate_fn=collate_fn,
    )

    val_loader = DataLoader(
        val_dataset,
        batch_size=config.training.batch_size,
        shuffle=False,
        num_workers=config.data.num_workers,
        pin_memory=config.data.pin_memory,
        collate_fn=collate_fn,
    )

    # Model
    model = CadVLM(
        vit_model_name=config.model.vit_model_name,
        codet5_model_name=config.model.codet5_model_name,
        d_model=config.model.d_model,
        d_proj=config.model.d_proj,
        vocab_size=tokenizer.vocab_size,
        fusion_type=config.model.fusion_type,
        fusion_num_layers=config.model.fusion_num_layers,
        fusion_num_heads=config.model.fusion_num_heads,
        fusion_num_queries=config.model.fusion_num_queries,
        image_decoder_num_layers=config.model.image_decoder_num_layers,
        image_decoder_num_heads=config.model.image_decoder_num_heads,
        freeze_vision=config.model.vit_freeze_backbone,
        freeze_text=config.model.codet5_freeze_backbone,
        dropout=config.model.dropout,
        pretrained_mae_path=config.model.vit_use_pretrained_mae,
    )

    model = model.to(device)

    # Log model size
    num_params = sum(p.numel() for p in model.parameters())
    num_trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    logger.info(f"Model params: {num_params:,} total, {num_trainable:,} trainable")

    # Optimizer
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=config.training.learning_rate,
        weight_decay=config.training.weight_decay,
    )

    # Scheduler
    num_training_steps = len(train_loader) * config.training.num_epochs
    num_warmup_steps = int(num_training_steps * config.training.warmup_ratio)

    from transformers import get_scheduler
    scheduler = get_scheduler(
        config.training.lr_scheduler,
        optimizer=optimizer,
        num_warmup_steps=num_warmup_steps,
        num_training_steps=num_training_steps,
    )

    # Loss and metrics
    loss_fn = CadVLMLoss(
        lambda_itc=config.training.lambda_itc,
        lambda_lm=config.training.lambda_lm,
        lambda_idl=config.training.lambda_idl,
    )

    metrics_fn = CADMetrics(tokenizer)

    # Trainer
    trainer = Trainer(
        model=model,
        train_dataloader=train_loader,
        val_dataloader=val_loader,
        optimizer=optimizer,
        scheduler=scheduler,
        loss_fn=loss_fn,
        metrics_fn=metrics_fn,
        config=config,
        device=device,
    )

    # Resume if checkpoint provided
    if args.resume:
        trainer.load_checkpoint(args.resume)

    # Train
    trainer.train()


if __name__ == "__main__":
    main()
```

---

## 5. Best Practices Checklist

### Code Quality

- [ ] Use type hints everywhere
- [ ] Add docstrings to all public methods
- [ ] Use `logging` instead of `print`
- [ ] Implement `__repr__` for config classes
- [ ] Use `dataclasses` or `pydantic` for configs

### Training

- [ ] Always use validation set for model selection
- [ ] Implement early stopping
- [ ] Use learning rate warmup
- [ ] Monitor gradient norms
- [ ] Use gradient clipping
- [ ] Save optimizer and scheduler state in checkpoints
- [ ] Log learning rate changes

### Memory Efficiency

- [ ] Use mixed precision (fp16/bf16)
- [ ] Enable gradient checkpointing for large models
- [ ] Use memory-efficient attention if needed
- [ ] Profile memory usage with `torch.cuda.memory_summary()`

### Reproducibility

- [ ] Set all random seeds
- [ ] Log all hyperparameters
- [ ] Save config with checkpoints
- [ ] Use deterministic algorithms when possible

### Testing

- [ ] Unit tests for tokenizer
- [ ] Unit tests for model forward pass
- [ ] Integration test for full training loop
- [ ] Test checkpoint save/load

### Documentation

- [ ] README with usage examples
- [ ] Config file documentation
- [ ] Model architecture diagram
- [ ] Training curves visualization

---

## 6. Example Config File

```yaml
# configs/autocompletion.yaml
model:
    d_model: 768
    d_proj: 512
    num_bins: 64

    vit_model_name: 'facebook/vit-mae-base'
    vit_freeze_backbone: true
    vit_use_pretrained_mae: 'models/vit_mae_cad/final' # Domain-adapted MAE

    codet5_model_name: 'Salesforce/codet5p-220m'
    codet5_freeze_backbone: true

    fusion_type: 'cross_attention'
    fusion_num_layers: 2
    fusion_num_heads: 8

    image_decoder_num_layers: 6
    image_decoder_num_heads: 8

    dropout: 0.1

training:
    task: 'autocompletion'

    batch_size: 16
    gradient_accumulation_steps: 2
    learning_rate: 1e-4
    weight_decay: 0.01
    max_grad_norm: 1.0

    num_epochs: 50
    warmup_ratio: 0.1
    lr_scheduler: 'cosine'

    lambda_itc: 1.0
    lambda_lm: 1.0
    lambda_idl: 0.5

    masking_ratio_min: 0.2
    masking_ratio_max: 0.8
    image_masking_ratio: 0.75

    mixed_precision: 'fp16'

    early_stopping_patience: 5

data:
    data_path: 'data/sketchgraphs_train.npy'
    renders_dir: 'renders'

    train_split: 0.8
    val_split: 0.1
    test_split: 0.1

    image_size: 224
    max_seq_length: 512

    augment_rotation: true
    augment_scale: true
    augment_noise: 0.01

    num_workers: 4
    pin_memory: true

output_dir: 'outputs'
experiment_name: 'cadvlm_autocompletion_v1'
seed: 42

use_wandb: true
wandb_project: 'cad-vlm'
log_every_n_steps: 50
```

---

## 7. Key Improvements Over Original

| Aspect             | Original             | Improved                     |
| ------------------ | -------------------- | ---------------------------- |
| **Fusion**         | Simple concatenation | Cross-attention / Q-Former   |
| **IDL Loss**       | Wrong target (zeros) | Proper masked reconstruction |
| **LR Schedule**    | Per-batch stepping   | Per-epoch with warmup        |
| **Validation**     | None                 | Full eval pipeline           |
| **Metrics**        | Loss only            | Token acc, BLEU, type acc    |
| **Logging**        | Console only         | WandB integration            |
| **Augmentation**   | None                 | Rotation, scale, noise       |
| **Config**         | Scattered            | Unified Pydantic config      |
| **Early Stopping** | None                 | Implemented                  |
| **DDP**            | DataParallel only    | Full Accelerate support      |

---

## 8. Running Instructions

```bash
# Install dependencies
uv sync

# Prepare data (split into train/val/test)
python scripts/prepare_data.py data/sketchgraphs.npy --output splits/

# Train autocompletion
python scripts/train.py --config configs/autocompletion.yaml

# Train autoconstraint
python scripts/train.py --config configs/autoconstraint.yaml

# Resume training
python scripts/train.py --config configs/autocompletion.yaml --resume outputs/cadvlm/checkpoint-best/checkpoint.pt

# Evaluate
python scripts/evaluate.py --checkpoint outputs/cadvlm/checkpoint-best/checkpoint.pt --config configs/autocompletion.yaml

# Inference
python scripts/inference.py --checkpoint outputs/cadvlm/checkpoint-best/checkpoint.pt --image test.png --text "<NODE> <ENT_Line>..."
```

---

## Summary

This prompt provides a complete specification for rebuilding the CAD-VLM project with:

1. **Clean architecture** with proper separation of concerns
2. **Improved fusion** using cross-attention instead of simple concatenation
3. **Fixed training loop** with proper validation, metrics, and early stopping
4. **Correct loss functions** especially for image reconstruction
5. **Data augmentation** for better generalization
6. **Proper experiment tracking** with WandB
7. **Type-safe configuration** using Pydantic
8. **Comprehensive metrics** for CAD-specific evaluation

Implement each component according to the specifications above, test thoroughly, and iterate based on validation performance.

Dont write code comments, just write selfexplanatory code.
