# Quick Start Guide

This guide will help you get started with CAD-VLM quickly.

## Installation

```bash
cd cad_vlm
pip install -e .
```

## Minimal Working Example

### 1. Prepare Sample Data

Create a minimal dataset for testing:

```python
import numpy as np
from collections import namedtuple

NodeOp = namedtuple('NodeOp', ['label', 'parameters'])
EdgeOp = namedtuple('EdgeOp', ['label', 'references', 'parameters'])

sample_data = []
for i in range(100):
    sequence = [
        NodeOp(label='Line', parameters={
            'startX': 0.1,
            'startY': 0.1,
            'endX': 0.9,
            'endY': 0.1
        }),
        NodeOp(label='Line', parameters={
            'startX': 0.9,
            'startY': 0.1,
            'endX': 0.9,
            'endY': 0.9
        }),
        EdgeOp(label='Coincident', references=[0, 1], parameters={}),
    ]
    sample_data.append(sequence)

np.save('data/sketchgraphs_train.npy', np.array(sample_data, dtype=object))
```

### 2. Create Sample Renders

```python
from PIL import Image
import os

os.makedirs('renders', exist_ok=True)
for i in range(100):
    img = Image.new('RGB', (224, 224), color='white')
    img.save(f'renders/sketch_{i:06d}.png')
```

### 3. Test the Tokenizer

```python
from src.tokenizer import CADTokenizer

tokenizer = CADTokenizer(num_bins=64)
print(f"Vocabulary size: {tokenizer.vocab_size}")
print(f"Special tokens: {len(tokenizer.special_tokens)}")

sequence = sample_data[0]
encoded = tokenizer.encode_sequence(sequence[:2])
print(f"Encoded length: {len(encoded['input_ids'])}")
```

### 4. Test the Model

```python
import torch
from src.models.cadvlm import CadVLM

model = CadVLM(
    d_model=256,
    d_proj=128,
    fusion_type="concat",
    vocab_size=tokenizer.vocab_size,
)

batch_size = 2
images = torch.randn(batch_size, 3, 224, 224)
partial_ids = torch.randint(0, tokenizer.vocab_size, (batch_size, 20))
partial_mask = torch.ones(batch_size, 20)
target_ids = torch.randint(0, tokenizer.vocab_size, (batch_size, 30))
target_mask = torch.ones(batch_size, 30)

outputs = model.forward_autocompletion(
    images=images,
    partial_ids=partial_ids,
    partial_mask=partial_mask,
    target_ids=target_ids,
    target_mask=target_mask,
)

print(f"Logits shape: {outputs['logits'].shape}")
print(f"Loss: {outputs['lm_loss']}")
```

### 5. Quick Training Test

Use the quick test configuration for rapid iteration:

```bash
python scripts/train.py --config configs/quick_test.yaml
```

This configuration:
- Uses smaller model dimensions (d_model=256)
- Trains for only 2 epochs
- Uses smaller batch size (4)
- Disables WandB logging
- Runs without mixed precision

## Next Steps

Once you've verified everything works:

1. **Get Real Data**: Download the full SketchGraphs dataset
2. **Render Images**: Generate proper sketch renders
3. **Use Full Config**: Switch to `configs/autocompletion.yaml`
4. **Enable WandB**: Set `use_wandb: true` for experiment tracking
5. **Scale Up**: Use larger batch sizes and enable mixed precision

## Troubleshooting

### Out of Memory

Reduce batch size or model dimensions:

```yaml
training:
  batch_size: 8
model:
  d_model: 512
```

### Slow Training

Enable mixed precision and use more workers:

```yaml
training:
  mixed_precision: 'fp16'
data:
  num_workers: 4
```

### CUDA Not Available

Training will automatically fall back to CPU. To force CPU:

```python
device = "cpu"
```

## Debugging Tips

### Check Data Loading

```python
from src.data.dataset import CADDataset
from omegaconf import OmegaConf
from src.config import Config

config_dict = OmegaConf.load("configs/quick_test.yaml")
config = Config(**OmegaConf.to_container(config_dict))

dataset = CADDataset(
    data_path=config.data.data_path,
    renders_dir=config.data.renders_dir,
    tokenizer=tokenizer,
    split="train",
    config=config,
)

sample = dataset[0]
print(f"Sample keys: {sample.keys()}")
print(f"Image shape: {sample['images'].shape}")
print(f"Partial IDs shape: {sample['partial_ids'].shape}")
```

### Verify Loss Computation

```python
from src.training.losses import CadVLMLoss

loss_fn = CadVLMLoss(
    lambda_itc=1.0,
    lambda_lm=1.0,
    lambda_idl=0.5,
)

losses = loss_fn(outputs, task="autocompletion")
print(f"Total loss: {losses['total_loss']}")
print(f"ITC loss: {losses['loss_itc']}")
print(f"LM loss: {losses['loss_lm']}")
print(f"IDL loss: {losses.get('loss_idl', 'N/A')}")
```

### Test Metrics

```python
from src.training.metrics import CADMetrics

metrics = CADMetrics(tokenizer)

pred_ids = torch.randint(0, tokenizer.vocab_size, (4, 50))
target_ids = torch.randint(0, tokenizer.vocab_size, (4, 50))

metrics.update(pred_ids, target_ids)
results = metrics.compute()

print(f"Token accuracy: {results['token_accuracy']:.4f}")
print(f"BLEU score: {results['bleu']:.4f}")
```

## Performance Benchmarks

Expected performance on a single RTX 3090:

- **Batch size 16**: ~1.5 seconds/batch (fp16)
- **Batch size 32**: ~2.8 seconds/batch (fp16)
- **Memory usage**: ~12GB VRAM (batch size 16, fp16)

For CPU-only:
- **Batch size 4**: ~10 seconds/batch
- **Memory usage**: ~8GB RAM

## Common Issues

### 1. Tokenizer Vocabulary Mismatch

If you get a vocabulary size error, ensure the tokenizer is initialized with the same settings as during training.

### 2. Missing Config Fields

Update your config YAML to include all required fields. See `configs/default.yaml` for reference.

### 3. Data Path Issues

Use absolute paths or ensure you're running from the project root:

```yaml
data:
  data_path: '/absolute/path/to/data.npy'
  renders_dir: '/absolute/path/to/renders'
```

## Resources

- [Full README](README.md)
- [Configuration Guide](CLAUDE_CODE_PROMPT.md)
- [GitHub Issues](https://github.com/your-org/cad-vlm/issues)
