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

    config_dict = OmegaConf.load(args.config)
    config = Config(**OmegaConf.to_container(config_dict))

    set_seed(config.seed)

    device = "cuda" if torch.cuda.is_available() else "cpu"
    logger.info(f"Using device: {device}")

    tokenizer = CADTokenizer(
        base_model=config.model.codet5_model_name,
        num_bins=config.model.num_bins,
    )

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

    num_params = sum(p.numel() for p in model.parameters())
    num_trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    logger.info(f"Model params: {num_params:,} total, {num_trainable:,} trainable")

    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=config.training.learning_rate,
        weight_decay=config.training.weight_decay,
    )

    num_training_steps = len(train_loader) * config.training.num_epochs
    num_warmup_steps = int(num_training_steps * config.training.warmup_ratio)

    from transformers import get_scheduler
    scheduler = get_scheduler(
        config.training.lr_scheduler,
        optimizer=optimizer,
        num_warmup_steps=num_warmup_steps,
        num_training_steps=num_training_steps,
    )

    loss_fn = CadVLMLoss(
        lambda_itc=config.training.lambda_itc,
        lambda_lm=config.training.lambda_lm,
        lambda_idl=config.training.lambda_idl,
    )

    metrics_fn = CADMetrics(tokenizer)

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

    if args.resume:
        trainer.load_checkpoint(args.resume)

    trainer.train()


if __name__ == "__main__":
    main()
