import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent.parent))

import argparse
import logging
import torch
from torch.utils.data import DataLoader
from omegaconf import OmegaConf
from tqdm import tqdm

from src.config import Config
from src.tokenizer import CADTokenizer
from src.models.cadvlm import CadVLM
from src.data.dataset import CADDataset
from src.data.collate import get_collate_fn
from src.training.losses import CadVLMLoss
from src.training.metrics import CADMetrics

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(name)s - %(levelname)s - %(message)s"
)
logger = logging.getLogger(__name__)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", type=str, required=True, help="Path to checkpoint")
    parser.add_argument("--config", type=str, required=True, help="Path to config YAML")
    parser.add_argument("--split", type=str, default="test", choices=["train", "val", "test"])
    args = parser.parse_args()

    config_dict = OmegaConf.load(args.config)
    config = Config(**OmegaConf.to_container(config_dict))

    device = "cuda" if torch.cuda.is_available() else "cpu"
    logger.info(f"Using device: {device}")

    tokenizer = CADTokenizer(
        base_model=config.model.codet5_model_name,
        num_bins=config.model.num_bins,
    )

    test_dataset = CADDataset(
        data_path=config.data.data_path,
        renders_dir=config.data.renders_dir,
        tokenizer=tokenizer,
        split=args.split,
        config=config,
    )

    logger.info(f"Test size: {len(test_dataset)}")

    collate_fn = get_collate_fn(config.training.task, tokenizer.pad_token_id)

    test_loader = DataLoader(
        test_dataset,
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

    checkpoint = torch.load(args.checkpoint, map_location=device)
    model.load_state_dict(checkpoint["model_state_dict"])
    model = model.to(device)
    model.eval()

    logger.info("Loaded checkpoint")

    loss_fn = CadVLMLoss(
        lambda_itc=config.training.lambda_itc,
        lambda_lm=config.training.lambda_lm,
        lambda_idl=config.training.lambda_idl,
    )

    metrics_fn = CADMetrics(tokenizer)

    total_losses = {}
    num_batches = 0

    with torch.no_grad():
        for batch in tqdm(test_loader, desc="Evaluating"):
            batch = {k: v.to(device) if isinstance(v, torch.Tensor) else v
                    for k, v in batch.items()}

            outputs = model(task=config.training.task, **batch)
            losses = loss_fn(outputs, task=config.training.task)

            for k, v in losses.items():
                total_losses[k] = total_losses.get(k, 0) + v.item()
            num_batches += 1

            generated = model.generate(
                images=batch["images"],
                input_ids=batch.get("partial_ids", batch.get("primitive_ids")),
                attention_mask=batch.get("partial_mask", batch.get("primitive_mask")),
                max_length=256,
            )

            metrics_fn.update(
                generated,
                batch.get("target_ids", batch.get("constraint_ids")),
            )

    avg_losses = {k: v / max(num_batches, 1) for k, v in total_losses.items()}
    gen_metrics = metrics_fn.compute()

    results = {**avg_losses, **gen_metrics}

    logger.info("Evaluation Results:")
    for key, value in results.items():
        logger.info(f"  {key}: {value:.4f}")


if __name__ == "__main__":
    main()
