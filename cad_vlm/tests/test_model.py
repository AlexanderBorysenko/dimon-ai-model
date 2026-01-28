import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent.parent))

import pytest
import torch
from src.models.cadvlm import CadVLM


def test_model_initialization():
    model = CadVLM(
        d_model=256,
        d_proj=128,
        fusion_type="concat",
        image_decoder_num_layers=2,
    )

    assert model.d_model == 256
    assert model.d_proj == 128


def test_model_forward_autocompletion():
    model = CadVLM(
        d_model=256,
        d_proj=128,
        fusion_type="concat",
        image_decoder_num_layers=2,
    )

    batch_size = 2
    images = torch.randn(batch_size, 3, 224, 224)
    partial_ids = torch.randint(0, 1000, (batch_size, 20))
    partial_mask = torch.ones(batch_size, 20)
    target_ids = torch.randint(0, 1000, (batch_size, 30))
    target_mask = torch.ones(batch_size, 30)

    outputs = model.forward_autocompletion(
        images=images,
        partial_ids=partial_ids,
        partial_mask=partial_mask,
        target_ids=target_ids,
        target_mask=target_mask,
    )

    assert "logits" in outputs
    assert "lm_loss" in outputs
    assert "vision_contrastive" in outputs
    assert "text_contrastive" in outputs

    assert outputs["logits"].shape[0] == batch_size


def test_model_forward_autoconstraint():
    model = CadVLM(
        d_model=256,
        d_proj=128,
        fusion_type="concat",
        image_decoder_num_layers=2,
    )

    batch_size = 2
    images = torch.randn(batch_size, 3, 224, 224)
    primitive_ids = torch.randint(0, 1000, (batch_size, 20))
    primitive_mask = torch.ones(batch_size, 20)
    constraint_ids = torch.randint(0, 1000, (batch_size, 15))
    constraint_mask = torch.ones(batch_size, 15)

    outputs = model.forward_autoconstraint(
        images=images,
        primitive_ids=primitive_ids,
        primitive_mask=primitive_mask,
        constraint_ids=constraint_ids,
        constraint_mask=constraint_mask,
    )

    assert "logits" in outputs
    assert "lm_loss" in outputs
    assert outputs["logits"].shape[0] == batch_size


def test_model_generate():
    model = CadVLM(
        d_model=256,
        d_proj=128,
        fusion_type="concat",
        image_decoder_num_layers=2,
    )
    model.eval()

    batch_size = 2
    images = torch.randn(batch_size, 3, 224, 224)
    input_ids = torch.randint(0, 1000, (batch_size, 20))
    attention_mask = torch.ones(batch_size, 20)

    with torch.no_grad():
        generated = model.generate(
            images=images,
            input_ids=input_ids,
            attention_mask=attention_mask,
            max_length=50,
            num_beams=2,
        )

    assert generated.shape[0] == batch_size
    assert generated.shape[1] <= 50


if __name__ == "__main__":
    pytest.main([__file__])
