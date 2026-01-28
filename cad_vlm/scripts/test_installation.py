import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent.parent))

import torch
import logging

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


def test_imports():
    logger.info("Testing imports...")
    try:
        from src.tokenizer import CADTokenizer
        from src.models.cadvlm import CadVLM
        from src.training.losses import CadVLMLoss
        from src.training.metrics import CADMetrics
        from src.config import Config
        logger.info("✓ All imports successful")
        return True
    except Exception as e:
        logger.error(f"✗ Import failed: {e}")
        return False


def test_tokenizer():
    logger.info("Testing tokenizer...")
    try:
        from src.tokenizer import CADTokenizer

        tokenizer = CADTokenizer(num_bins=64)
        assert tokenizer.vocab_size > 0
        assert tokenizer.pad_token_id is not None

        bin_idx = tokenizer._quantize_value(0.5)
        assert 0 <= bin_idx < 64

        logger.info(f"✓ Tokenizer working (vocab_size={tokenizer.vocab_size})")
        return True
    except Exception as e:
        logger.error(f"✗ Tokenizer test failed: {e}")
        return False


def test_model():
    logger.info("Testing model...")
    try:
        from src.models.cadvlm import CadVLM
        from src.tokenizer import CADTokenizer

        tokenizer = CADTokenizer(num_bins=32)

        model = CadVLM(
            d_model=128,
            d_proj=64,
            vocab_size=tokenizer.vocab_size,
            fusion_type="concat",
            image_decoder_num_layers=2,
        )

        batch_size = 2
        images = torch.randn(batch_size, 3, 224, 224)
        input_ids = torch.randint(0, tokenizer.vocab_size, (batch_size, 10))
        attention_mask = torch.ones(batch_size, 10)

        enc_out = model.encode(images, input_ids, attention_mask)

        assert "fused_tokens" in enc_out
        assert enc_out["fused_tokens"].shape[0] == batch_size

        num_params = sum(p.numel() for p in model.parameters())
        logger.info(f"✓ Model working ({num_params:,} parameters)")
        return True
    except Exception as e:
        logger.error(f"✗ Model test failed: {e}")
        return False


def test_losses():
    logger.info("Testing losses...")
    try:
        from src.training.losses import CadVLMLoss, contrastive_loss
        import torch.nn.functional as F

        batch_size = 4
        d_proj = 128

        text_features = F.normalize(torch.randn(batch_size, d_proj), dim=-1)
        image_features = F.normalize(torch.randn(batch_size, d_proj), dim=-1)
        logit_scale = torch.tensor(2.6592)

        loss = contrastive_loss(text_features, image_features, logit_scale)
        assert loss.item() > 0

        logger.info(f"✓ Losses working (ITC loss={loss.item():.4f})")
        return True
    except Exception as e:
        logger.error(f"✗ Losses test failed: {e}")
        return False


def test_metrics():
    logger.info("Testing metrics...")
    try:
        from src.training.metrics import CADMetrics
        from src.tokenizer import CADTokenizer

        tokenizer = CADTokenizer(num_bins=32)
        metrics = CADMetrics(tokenizer)

        pred_ids = torch.randint(0, tokenizer.vocab_size, (2, 20))
        target_ids = torch.randint(0, tokenizer.vocab_size, (2, 20))

        metrics.update(pred_ids, target_ids)
        results = metrics.compute()

        assert "token_accuracy" in results
        assert "bleu" in results

        logger.info(f"✓ Metrics working (accuracy={results['token_accuracy']:.4f})")
        return True
    except Exception as e:
        logger.error(f"✗ Metrics test failed: {e}")
        return False


def test_config():
    logger.info("Testing config...")
    try:
        from src.config import Config, ModelConfig, TrainingConfig, DataConfig
        from pathlib import Path

        config = Config(
            data=DataConfig(
                data_path=Path("data/test.npy"),
                renders_dir=Path("renders/"),
            )
        )

        assert config.model.d_model == 768
        assert config.training.batch_size == 16
        assert config.seed == 42

        logger.info("✓ Config working")
        return True
    except Exception as e:
        logger.error(f"✗ Config test failed: {e}")
        return False


def main():
    logger.info("="*60)
    logger.info("CAD-VLM Installation Test")
    logger.info("="*60)

    tests = [
        ("Imports", test_imports),
        ("Tokenizer", test_tokenizer),
        ("Model", test_model),
        ("Losses", test_losses),
        ("Metrics", test_metrics),
        ("Config", test_config),
    ]

    results = []
    for name, test_fn in tests:
        logger.info("")
        success = test_fn()
        results.append((name, success))

    logger.info("")
    logger.info("="*60)
    logger.info("Summary")
    logger.info("="*60)

    all_passed = True
    for name, success in results:
        status = "PASS" if success else "FAIL"
        logger.info(f"{name:.<40} {status}")
        if not success:
            all_passed = False

    logger.info("="*60)

    if all_passed:
        logger.info("✓ All tests passed! Installation is working correctly.")
        logger.info("\nNext steps:")
        logger.info("1. Prepare your data: python scripts/prepare_data.py")
        logger.info("2. Run training: python scripts/train.py --config configs/quick_test.yaml")
        return 0
    else:
        logger.error("✗ Some tests failed. Please check the errors above.")
        return 1


if __name__ == "__main__":
    exit(main())
