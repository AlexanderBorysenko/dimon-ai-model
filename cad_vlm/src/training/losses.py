import torch
import torch.nn as nn
import torch.nn.functional as F

def contrastive_loss(
    text_features: torch.Tensor,
    image_features: torch.Tensor,
    logit_scale: torch.Tensor,
    label_smoothing: float = 0.0,
) -> torch.Tensor:
    logits = logit_scale.exp() * text_features @ image_features.t()

    batch_size = logits.shape[0]
    labels = torch.arange(batch_size, device=logits.device)

    loss_t2i = F.cross_entropy(logits, labels, label_smoothing=label_smoothing)
    loss_i2t = F.cross_entropy(logits.t(), labels, label_smoothing=label_smoothing)

    return (loss_t2i + loss_i2t) / 2


def image_reconstruction_loss(
    predicted: torch.Tensor,
    target: torch.Tensor,
    mask: torch.Tensor,
    norm_pix_loss: bool = True,
) -> torch.Tensor:
    if norm_pix_loss:
        mean = target.mean(dim=-1, keepdim=True)
        var = target.var(dim=-1, keepdim=True)
        target = (target - mean) / (var + 1e-6).sqrt()

    loss = (predicted - target) ** 2
    loss = loss.mean(dim=-1)

    loss = (loss * mask.float()).sum() / mask.float().sum().clamp(min=1)

    return loss


class CadVLMLoss(nn.Module):
    def __init__(
        self,
        lambda_itc: float = 1.0,
        lambda_lm: float = 1.0,
        lambda_idl: float = 0.5,
        label_smoothing: float = 0.0,
        norm_pix_loss: bool = True,
    ):
        super().__init__()
        self.lambda_itc = lambda_itc
        self.lambda_lm = lambda_lm
        self.lambda_idl = lambda_idl
        self.label_smoothing = label_smoothing
        self.norm_pix_loss = norm_pix_loss

    def forward(
        self,
        outputs: dict,
        task: str = "autocompletion",
    ) -> dict:
        losses = {}

        loss_itc = contrastive_loss(
            outputs["text_contrastive"],
            outputs["vision_contrastive"],
            outputs["logit_scale"],
            self.label_smoothing,
        )
        losses["loss_itc"] = loss_itc

        loss_lm = outputs["lm_loss"]
        losses["loss_lm"] = loss_lm

        total = self.lambda_itc * loss_itc + self.lambda_lm * loss_lm

        if task == "autocompletion" and "reconstructed_patches" in outputs:
            loss_idl = image_reconstruction_loss(
                outputs["reconstructed_patches"],
                outputs["target_patches"],
                outputs["patch_mask"],
                self.norm_pix_loss,
            )
            losses["loss_idl"] = loss_idl
            total = total + self.lambda_idl * loss_idl

        losses["total_loss"] = total
        return losses
