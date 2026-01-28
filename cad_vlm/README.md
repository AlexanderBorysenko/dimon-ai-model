# CAD-VLM: Multimodal Transformer for CAD Sketch Understanding

A production-ready multimodal Vision-Language Model (VLM) for CAD sketch understanding that supports autocompletion and autoconstraint tasks.

## Features

- **Autocompletion**: Given a partial sketch image + partial sequence → complete the remaining primitives
- **Autoconstraint**: Given a full sketch image + all primitives → generate geometric constraints

## Architecture

```
┌─────────────────┐     ┌─────────────────┐
│  Vision Encoder │     │   Text Encoder  │
│  (ViT-MAE-Base) │     │  (CodeT5+ Enc)  │
└────────┬────────┘     └────────┬────────┘
         │                       │
         │  ┌─────────────────┐  │
         └──┤  Fusion Module  ├──┘
            │ (Cross-Attention)│
            └────────┬────────┘
                     │
         ┌───────────┴───────────┐
         │                       │
┌────────▼────────┐     ┌────────▼────────┐
│  Text Decoder   │     │  Image Decoder  │
│ (CodeT5+ Dec)   │     │  (MAE-style)    │
└─────────────────┘     └─────────────────┘
```

## Installation

```bash
cd cad_vlm
pip install -e .
```

Or with development dependencies:

```bash
pip install -e ".[dev]"
```

## Data Preparation

Prepare the SketchGraphs dataset and render images:

```bash
python scripts/prepare_data.py data/sketchgraphs.npy --output splits/
```

Make sure you have:
- `data/sketchgraphs_train.npy` - SketchGraphs sequences
- `renders/` - Directory containing rendered PNG images (`sketch_000000.png`, etc.)

## Training

### Autocompletion Task

```bash
python scripts/train.py --config configs/autocompletion.yaml
```

### Autoconstraint Task

```bash
python scripts/train.py --config configs/autoconstraint.yaml
```

### Resume Training

```bash
python scripts/train.py \
    --config configs/autocompletion.yaml \
    --resume outputs/cadvlm_autocompletion_v1/checkpoint-best/checkpoint.pt
```

## Evaluation

```bash
python scripts/evaluate.py \
    --checkpoint outputs/cadvlm_autocompletion_v1/checkpoint-best/checkpoint.pt \
    --config configs/autocompletion.yaml \
    --split test
```

## Inference

```bash
python scripts/inference.py \
    --checkpoint outputs/cadvlm_autocompletion_v1/checkpoint-best/checkpoint.pt \
    --config configs/autocompletion.yaml \
    --image test_sketch.png \
    --text "<NODE> <ENT_Line> <PAR_startX> <VAL_10> ..."
```

## Configuration

All hyperparameters are configurable via YAML files in `configs/`:

- `default.yaml` - Base configuration
- `autocompletion.yaml` - Autocompletion task settings
- `autoconstraint.yaml` - Autoconstraint task settings

Key parameters:

```yaml
model:
  d_model: 768              # Hidden dimension
  fusion_type: 'cross_attention'  # Options: concat, cross_attention, qformer

training:
  batch_size: 16
  learning_rate: 1e-4
  num_epochs: 50
  lambda_itc: 1.0          # Image-text contrastive loss weight
  lambda_lm: 1.0           # Language modeling loss weight
  lambda_idl: 0.5          # Image decoding loss weight
```

## Model Components

### Tokenizer

Custom CAD tokenizer extending CodeT5+ with special tokens:

- Structure: `<NODE>`, `<EDGE>`, `<SEP>`
- Entities: `<ENT_Line>`, `<ENT_Arc>`, `<ENT_Circle>`, etc.
- Constraints: `<CON_Coincident>`, `<CON_Parallel>`, etc.
- Parameters: `<PAR_startX>`, `<PAR_endY>`, etc.
- Values: `<VAL_0>` to `<VAL_63>` (quantized)
- References: `<REF_0>` to `<REF_199>`

### Vision Encoder

- Backbone: ViT-MAE-Base
- Outputs vision tokens and contrastive features
- Optional domain-adapted MAE pretraining

### Text Encoder

- Backbone: CodeT5+ (220M)
- Encodes CAD sequences into text tokens
- Outputs contrastive features for ITC loss

### Fusion Module

Three fusion strategies:

1. **Concat**: Simple concatenation (baseline)
2. **Cross-Attention**: Bidirectional cross-attention (recommended)
3. **Q-Former**: BLIP-2 style learnable queries

### Text Decoder

- CodeT5+ decoder with cross-attention
- Autoregressive generation with beam search

### Image Decoder

- MAE-style transformer decoder
- Reconstructs masked image patches
- Auxiliary task for better visual understanding

## Loss Functions

1. **L_ITC**: Image-Text Contrastive (CLIP-style)
2. **L_LM**: Language Modeling (cross-entropy)
3. **L_IDL**: Image Decoding Loss (MSE on masked patches)

Total Loss: `L = λ_itc * L_ITC + λ_lm * L_LM + λ_idl * L_IDL`

## Metrics

- **Token Accuracy**: Per-token prediction accuracy
- **Exact Match**: Sequence-level exact match
- **Entity Type Accuracy**: Correct entity type prediction
- **Constraint Type Accuracy**: Correct constraint prediction
- **Parameter Accuracy**: Quantized value accuracy (exact, ±1, ±2 bins)
- **BLEU Score**: N-gram overlap with reference

## WandB Integration

Training automatically logs to Weights & Biases:

```yaml
use_wandb: true
wandb_project: 'cad-vlm'
```

Disable with `use_wandb: false` in config.

## Project Structure

```
cad_vlm/
├── src/
│   ├── config.py           # Pydantic configuration
│   ├── tokenizer.py        # CAD tokenizer
│   ├── models/
│   │   ├── vision_encoder.py
│   │   ├── text_encoder.py
│   │   ├── fusion.py
│   │   ├── text_decoder.py
│   │   ├── image_decoder.py
│   │   └── cadvlm.py
│   ├── data/
│   │   ├── dataset.py
│   │   ├── collate.py
│   │   └── augmentation.py
│   ├── training/
│   │   ├── losses.py
│   │   ├── metrics.py
│   │   └── trainer.py
│   └── utils/
├── configs/
│   ├── default.yaml
│   ├── autocompletion.yaml
│   └── autoconstraint.yaml
├── scripts/
│   ├── train.py
│   ├── evaluate.py
│   ├── inference.py
│   └── prepare_data.py
└── tests/
```

## Advanced Features

### Data Augmentation

Enable in config:

```yaml
data:
  augment_rotation: true   # Random 90° rotations
  augment_scale: true      # Random scaling (0.8-1.2)
  augment_noise: 0.01      # Coordinate noise
```

### Mixed Precision Training

```yaml
training:
  mixed_precision: 'fp16'  # Options: no, fp16, bf16
```

### Early Stopping

```yaml
training:
  early_stopping_patience: 5
  early_stopping_metric: 'val_loss'
```

### Gradient Accumulation

```yaml
training:
  gradient_accumulation_steps: 2
```

## Requirements

- Python >= 3.10
- PyTorch >= 2.0.0
- transformers >= 4.35.0
- See `pyproject.toml` for full list

## Citation

If you use this code, please cite:

```bibtex
@misc{cadvlm2024,
  title={CAD-VLM: Multimodal Transformer for CAD Sketch Understanding},
  author={Your Name},
  year={2024}
}
```

## License

MIT License
