import logging
import sys
from pathlib import Path

def setup_logging(output_dir: Path = None, log_level: int = logging.INFO):
    handlers = [logging.StreamHandler(sys.stdout)]

    if output_dir is not None:
        output_dir = Path(output_dir)
        output_dir.mkdir(parents=True, exist_ok=True)
        log_file = output_dir / "training.log"
        handlers.append(logging.FileHandler(log_file))

    logging.basicConfig(
        level=log_level,
        format="%(asctime)s - %(name)s - %(levelname)s - %(message)s",
        handlers=handlers,
    )

    return logging.getLogger(__name__)
