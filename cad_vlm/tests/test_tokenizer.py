import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent.parent))

import pytest
from src.tokenizer import CADTokenizer


def test_tokenizer_initialization():
    tokenizer = CADTokenizer(num_bins=64)

    assert tokenizer.num_bins == 64
    assert tokenizer.vocab_size > 0
    assert tokenizer.pad_token_id is not None


def test_special_tokens():
    tokenizer = CADTokenizer(num_bins=64)

    assert "<NODE>" in tokenizer.special_tokens
    assert "<EDGE>" in tokenizer.special_tokens
    assert "<SEP>" in tokenizer.special_tokens
    assert "<ENT_Line>" in tokenizer.special_tokens
    assert "<CON_Coincident>" in tokenizer.special_tokens


def test_quantization():
    tokenizer = CADTokenizer(num_bins=64)

    bin_0 = tokenizer._quantize_value(0.0)
    assert bin_0 == 0

    bin_mid = tokenizer._quantize_value(0.5)
    assert bin_mid == 31 or bin_mid == 32

    bin_max = tokenizer._quantize_value(1.0)
    assert bin_max == 63


def test_dequantization():
    tokenizer = CADTokenizer(num_bins=64)

    val = tokenizer._dequantize_value(0)
    assert abs(val - 0.0) < 0.01

    val = tokenizer._dequantize_value(63)
    assert abs(val - 1.0) < 0.01


if __name__ == "__main__":
    pytest.main([__file__])
