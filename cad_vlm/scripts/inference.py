import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent.parent))

import argparse
import logging
import torch
from PIL import Image
import torchvision.transforms as transforms
from omegaconf import OmegaConf

from src.config import Config
from src.tokenizer import CADTokenizer
from src.models.cadvlm import CadVLM

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(name)s - %(levelname)s - %(message)s"
)
logger = logging.getLogger(__name__)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", type=str, required=True, help="Path to checkpoint")
    parser.add_argument("--config", type=str, required=True, help="Path to config YAML")
    parser.add_argument("--image", type=str, required=True, help="Path to input image")
    parser.add_argument("--text", type=str, required=True, help="Input CAD sequence")
    parser.add_argument("--max_length", type=int, default=256, help="Max generation length")
    parser.add_argument("--num_beams", type=int, default=4, help="Number of beams")
    args = parser.parse_args()

    config_dict = OmegaConf.load(args.config)
    config = Config(**OmegaConf.to_container(config_dict))

    device = "cuda" if torch.cuda.is_available() else "cpu"
    logger.info(f"Using device: {device}")

    tokenizer = CADTokenizer(
        base_model=config.model.codet5_model_name,
        num_bins=config.model.num_bins,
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

    image = Image.open(args.image).convert("RGB")
    transform = transforms.Compose([
        transforms.Resize((config.data.image_size, config.data.image_size)),
        transforms.ToTensor(),
        transforms.Normalize(
            mean=config.data.normalize_mean,
            std=config.data.normalize_std
        ),
    ])
    image = transform(image).unsqueeze(0).to(device)

    input_ids = tokenizer.base_tokenizer.encode(args.text, return_tensors="pt").to(device)
    attention_mask = torch.ones_like(input_ids)

    with torch.no_grad():
        generated = model.generate(
            images=image,
            input_ids=input_ids,
            attention_mask=attention_mask,
            max_length=args.max_length,
            num_beams=args.num_beams,
        )

    decoded = tokenizer.decode_sequence(generated[0].cpu().tolist())

    logger.info("Generated sequence:")
    logger.info(" ".join(decoded))


if __name__ == "__main__":
    main()
