import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent.parent))

import argparse
import logging
import numpy as np

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(name)s - %(levelname)s - %(message)s"
)
logger = logging.getLogger(__name__)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("input_file", type=str, help="Path to input .npy file")
    parser.add_argument("--output", type=str, default="splits/", help="Output directory")
    parser.add_argument("--train_ratio", type=float, default=0.8, help="Train split ratio")
    parser.add_argument("--val_ratio", type=float, default=0.1, help="Val split ratio")
    parser.add_argument("--seed", type=int, default=42, help="Random seed")
    args = parser.parse_args()

    np.random.seed(args.seed)

    logger.info(f"Loading data from {args.input_file}")
    data = np.load(args.input_file, allow_pickle=True)
    logger.info(f"Loaded {len(data)} sequences")

    indices = np.random.permutation(len(data))
    data = data[indices]

    total_size = len(data)
    train_size = int(total_size * args.train_ratio)
    val_size = int(total_size * args.val_ratio)

    train_data = data[:train_size]
    val_data = data[train_size:train_size + val_size]
    test_data = data[train_size + val_size:]

    logger.info(f"Train: {len(train_data)}, Val: {len(val_data)}, Test: {len(test_data)}")

    output_dir = Path(args.output)
    output_dir.mkdir(parents=True, exist_ok=True)

    np.save(output_dir / "train.npy", train_data)
    np.save(output_dir / "val.npy", val_data)
    np.save(output_dir / "test.npy", test_data)

    logger.info(f"Saved splits to {output_dir}")


if __name__ == "__main__":
    main()
