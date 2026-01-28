import torch
from typing import Dict
from collections import Counter
import math

class CADMetrics:
    def __init__(self, tokenizer):
        self.tokenizer = tokenizer
        self.reset()

    def reset(self):
        self.predictions = []
        self.targets = []
        self.partial_inputs = []

    def update(
        self,
        pred_ids: torch.Tensor,
        target_ids: torch.Tensor,
        partial_ids: torch.Tensor = None,
    ):
        for i in range(pred_ids.shape[0]):
            self.predictions.append(pred_ids[i].cpu().tolist())
            self.targets.append(target_ids[i].cpu().tolist())
            if partial_ids is not None:
                self.partial_inputs.append(partial_ids[i].cpu().tolist())

    def compute(self) -> Dict[str, float]:
        metrics = {}

        metrics["token_accuracy"] = self._token_accuracy()

        metrics["exact_match"] = self._exact_match()

        type_acc = self._type_accuracy()
        metrics.update(type_acc)

        param_acc = self._parameter_accuracy()
        metrics.update(param_acc)

        metrics["bleu"] = self._bleu_score()

        return metrics

    def _token_accuracy(self) -> float:
        correct = 0
        total = 0
        pad_id = self.tokenizer.pad_token_id

        for pred, tgt in zip(self.predictions, self.targets):
            min_len = min(len(pred), len(tgt))
            for i in range(min_len):
                if tgt[i] != pad_id:
                    total += 1
                    if pred[i] == tgt[i]:
                        correct += 1

        return correct / max(total, 1)

    def _exact_match(self) -> float:
        matches = 0

        for pred, tgt in zip(self.predictions, self.targets):
            pred_clean = [t for t in pred if t != self.tokenizer.pad_token_id]
            tgt_clean = [t for t in tgt if t != self.tokenizer.pad_token_id]

            if pred_clean == tgt_clean:
                matches += 1

        return matches / max(len(self.predictions), 1)

    def _type_accuracy(self) -> Dict[str, float]:
        entity_tokens = set()
        constraint_tokens = set()
        vocab = self.tokenizer.get_vocab()

        for token, idx in vocab.items():
            if token.startswith("<ENT_"):
                entity_tokens.add(idx)
            elif token.startswith("<CON_"):
                constraint_tokens.add(idx)

        entity_correct = 0
        entity_total = 0
        constraint_correct = 0
        constraint_total = 0

        for pred, tgt in zip(self.predictions, self.targets):
            pred_set = set(pred)
            tgt_set = set(tgt)

            for t in tgt:
                if t in entity_tokens:
                    entity_total += 1
                    if t in pred_set:
                        entity_correct += 1
                elif t in constraint_tokens:
                    constraint_total += 1
                    if t in pred_set:
                        constraint_correct += 1

        return {
            "entity_type_accuracy": entity_correct / max(entity_total, 1),
            "constraint_type_accuracy": constraint_correct / max(constraint_total, 1),
        }

    def _parameter_accuracy(self) -> Dict[str, float]:
        value_tokens = {}
        vocab = self.tokenizer.get_vocab()

        for token, idx in vocab.items():
            if token.startswith("<VAL_"):
                bin_idx = int(token[5:-1])
                value_tokens[idx] = bin_idx

        exact_correct = 0
        within_1_correct = 0
        within_2_correct = 0
        total = 0

        for pred, tgt in zip(self.predictions, self.targets):
            for i, t in enumerate(tgt):
                if t in value_tokens and i < len(pred):
                    total += 1
                    tgt_bin = value_tokens[t]

                    if pred[i] in value_tokens:
                        pred_bin = value_tokens[pred[i]]
                        diff = abs(pred_bin - tgt_bin)

                        if diff == 0:
                            exact_correct += 1
                            within_1_correct += 1
                            within_2_correct += 1
                        elif diff <= 1:
                            within_1_correct += 1
                            within_2_correct += 1
                        elif diff <= 2:
                            within_2_correct += 1

        return {
            "param_exact_accuracy": exact_correct / max(total, 1),
            "param_within_1_accuracy": within_1_correct / max(total, 1),
            "param_within_2_accuracy": within_2_correct / max(total, 1),
        }

    def _bleu_score(self, max_n: int = 4) -> float:
        def get_ngrams(tokens, n):
            return [tuple(tokens[i:i+n]) for i in range(len(tokens)-n+1)]

        precisions = []

        for n in range(1, max_n + 1):
            matches = 0
            total = 0

            for pred, tgt in zip(self.predictions, self.targets):
                pred_clean = [t for t in pred if t != self.tokenizer.pad_token_id]
                tgt_clean = [t for t in tgt if t != self.tokenizer.pad_token_id]

                pred_ngrams = Counter(get_ngrams(pred_clean, n))
                tgt_ngrams = Counter(get_ngrams(tgt_clean, n))

                for ngram, count in pred_ngrams.items():
                    matches += min(count, tgt_ngrams.get(ngram, 0))
                    total += count

            precisions.append(matches / max(total, 1))

        if min(precisions) > 0:
            log_precisions = [math.log(p) for p in precisions]
            bleu = math.exp(sum(log_precisions) / len(log_precisions))
        else:
            bleu = 0.0

        return bleu
