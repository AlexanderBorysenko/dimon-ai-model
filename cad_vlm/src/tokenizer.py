from transformers import AutoTokenizer
from typing import List, Dict, Optional
import numpy as np

class CADTokenizer:
    def __init__(
        self,
        base_model: str = "Salesforce/codet5p-220m",
        num_bins: int = 64,
        max_refs: int = 200,
    ):
        self.base_tokenizer = AutoTokenizer.from_pretrained(base_model)
        self.num_bins = num_bins
        self.max_refs = max_refs

        self.special_tokens = self._create_special_tokens()
        self.base_tokenizer.add_special_tokens(
            {"additional_special_tokens": list(self.special_tokens.keys())}
        )

        self.token_to_id = {token: self.base_tokenizer.convert_tokens_to_ids(token)
                           for token in self.special_tokens.keys()}
        self.id_to_token = {v: k for k, v in self.token_to_id.items()}

    def _create_special_tokens(self) -> Dict[str, str]:
        tokens = {}

        tokens["<NODE>"] = "<NODE>"
        tokens["<EDGE>"] = "<EDGE>"
        tokens["<SEP>"] = "<SEP>"

        entity_types = ["Line", "Arc", "Circle", "Point"]
        for ent in entity_types:
            tokens[f"<ENT_{ent}>"] = f"<ENT_{ent}>"

        constraint_types = [
            "Coincident", "Parallel", "Perpendicular", "Tangent",
            "Horizontal", "Vertical", "Equal", "Midpoint", "Distance",
            "Angle", "Radius", "Diameter"
        ]
        for con in constraint_types:
            tokens[f"<CON_{con}>"] = f"<CON_{con}>"

        param_names = [
            "startX", "startY", "endX", "endY",
            "xCenter", "yCenter", "radius",
            "clockwise", "length", "angle"
        ]
        for param in param_names:
            tokens[f"<PAR_{param}>"] = f"<PAR_{param}>"

        for i in range(self.num_bins):
            tokens[f"<VAL_{i}>"] = f"<VAL_{i}>"

        for i in range(self.max_refs):
            tokens[f"<REF_{i}>"] = f"<REF_{i}>"

        tokens["<TRUE>"] = "<TRUE>"
        tokens["<FALSE>"] = "<FALSE>"

        return tokens

    def encode_sequence(
        self,
        sequence: List,
        max_length: Optional[int] = None,
    ) -> Dict[str, List[int]]:
        tokens = []

        for op in sequence:
            if hasattr(op, 'label'):
                if hasattr(op, 'parameters'):
                    tokens.append("<NODE>")
                    tokens.append(f"<ENT_{op.label}>")

                    for param_name, param_value in op.parameters.items():
                        tokens.append(f"<PAR_{param_name}>")

                        if isinstance(param_value, bool):
                            tokens.append("<TRUE>" if param_value else "<FALSE>")
                        elif isinstance(param_value, (int, float)):
                            bin_idx = self._quantize_value(param_value)
                            tokens.append(f"<VAL_{bin_idx}>")

                    tokens.append("<SEP>")

                elif hasattr(op, 'references'):
                    tokens.append("<EDGE>")
                    tokens.append(f"<CON_{op.label}>")

                    for ref in op.references:
                        if ref < self.max_refs:
                            tokens.append(f"<REF_{ref}>")

                    if hasattr(op, 'parameters'):
                        for param_name, param_value in op.parameters.items():
                            tokens.append(f"<PAR_{param_name}>")

                            if isinstance(param_value, bool):
                                tokens.append("<TRUE>" if param_value else "<FALSE>")
                            elif isinstance(param_value, (int, float)):
                                bin_idx = self._quantize_value(param_value)
                                tokens.append(f"<VAL_{bin_idx}>")

                    tokens.append("<SEP>")

        input_ids = self.base_tokenizer.convert_tokens_to_ids(tokens)

        if max_length is not None:
            input_ids = input_ids[:max_length]
            attention_mask = [1] * len(input_ids)

            if len(input_ids) < max_length:
                padding_length = max_length - len(input_ids)
                input_ids.extend([self.pad_token_id] * padding_length)
                attention_mask.extend([0] * padding_length)
        else:
            attention_mask = [1] * len(input_ids)

        return {
            "input_ids": input_ids,
            "attention_mask": attention_mask,
        }

    def decode_sequence(self, token_ids: List[int]) -> List[str]:
        return self.base_tokenizer.convert_ids_to_tokens(token_ids)

    def _quantize_value(self, value: float, min_val: float = 0.0, max_val: float = 1.0) -> int:
        value = np.clip(value, min_val, max_val)
        bin_idx = int((value - min_val) / (max_val - min_val) * (self.num_bins - 1))
        return np.clip(bin_idx, 0, self.num_bins - 1)

    def _dequantize_value(self, bin_idx: int, min_val: float = 0.0, max_val: float = 1.0) -> float:
        return min_val + (bin_idx / (self.num_bins - 1)) * (max_val - min_val)

    @property
    def vocab_size(self) -> int:
        return len(self.base_tokenizer)

    @property
    def pad_token_id(self) -> int:
        return self.base_tokenizer.pad_token_id

    @property
    def bos_token_id(self) -> int:
        return self.base_tokenizer.bos_token_id

    @property
    def eos_token_id(self) -> int:
        return self.base_tokenizer.eos_token_id

    def get_vocab(self) -> Dict[str, int]:
        return self.base_tokenizer.get_vocab()
