import torch
import torch.nn as nn
from torch.cuda.amp import GradScaler, autocast
from torch.utils.data import DataLoader
from pathlib import Path
from tqdm import tqdm
import logging
from typing import Optional, Dict
import wandb

from .losses import CadVLMLoss
from .metrics import CADMetrics

logger = logging.getLogger(__name__)

class Trainer:
    def __init__(
        self,
        model: nn.Module,
        train_dataloader: DataLoader,
        val_dataloader: Optional[DataLoader],
        optimizer: torch.optim.Optimizer,
        scheduler: torch.optim.lr_scheduler._LRScheduler,
        loss_fn: CadVLMLoss,
        metrics_fn: CADMetrics,
        config,
        device: str = "cuda",
    ):
        self.model = model
        self.train_dataloader = train_dataloader
        self.val_dataloader = val_dataloader
        self.optimizer = optimizer
        self.scheduler = scheduler
        self.loss_fn = loss_fn
        self.metrics_fn = metrics_fn
        self.config = config
        self.device = device

        self.use_amp = config.training.mixed_precision != "no"
        self.amp_dtype = torch.float16 if config.training.mixed_precision == "fp16" else torch.bfloat16
        self.scaler = GradScaler() if self.use_amp and config.training.mixed_precision == "fp16" else None

        self.global_step = 0
        self.epoch = 0
        self.best_val_loss = float("inf")
        self.patience_counter = 0

        self.output_dir = Path(config.output_dir) / config.experiment_name
        self.output_dir.mkdir(parents=True, exist_ok=True)

        if config.use_wandb:
            wandb.init(
                project=config.wandb_project,
                name=config.experiment_name,
                config=config.model_dump(),
            )

    def train(self):
        for epoch in range(self.config.training.num_epochs):
            self.epoch = epoch

            train_metrics = self._train_epoch()
            logger.info(f"Epoch {epoch+1} - Train: {train_metrics}")

            if self.val_dataloader is not None:
                val_metrics = self._validate()
                logger.info(f"Epoch {epoch+1} - Val: {val_metrics}")

                val_loss = val_metrics["total_loss"]
                if val_loss < self.best_val_loss:
                    self.best_val_loss = val_loss
                    self.patience_counter = 0
                    self._save_checkpoint("best")
                else:
                    self.patience_counter += 1
                    if self.patience_counter >= self.config.training.early_stopping_patience:
                        logger.info(f"Early stopping at epoch {epoch+1}")
                        break

            if (epoch + 1) % self.config.training.save_every_n_epochs == 0:
                self._save_checkpoint(f"epoch_{epoch+1}")

            if self.config.use_wandb:
                log_dict = {f"train/{k}": v for k, v in train_metrics.items()}
                if self.val_dataloader is not None:
                    log_dict.update({f"val/{k}": v for k, v in val_metrics.items()})
                log_dict["epoch"] = epoch + 1
                log_dict["lr"] = self.optimizer.param_groups[0]["lr"]
                wandb.log(log_dict, step=self.global_step)

        self._save_checkpoint("final")

        if self.config.use_wandb:
            wandb.finish()

    def _train_epoch(self) -> Dict[str, float]:
        self.model.train()

        total_losses = {}
        num_batches = 0

        progress_bar = tqdm(
            self.train_dataloader,
            desc=f"Epoch {self.epoch+1}",
            disable=not logger.isEnabledFor(logging.INFO),
        )

        self.optimizer.zero_grad()

        for step, batch in enumerate(progress_bar):
            batch = {k: v.to(self.device) if isinstance(v, torch.Tensor) else v
                    for k, v in batch.items()}

            with autocast(enabled=self.use_amp, dtype=self.amp_dtype):
                outputs = self.model(task=self.config.training.task, **batch)
                losses = self.loss_fn(outputs, task=self.config.training.task)
                loss = losses["total_loss"] / self.config.training.gradient_accumulation_steps

            if self.scaler is not None:
                self.scaler.scale(loss).backward()
            else:
                loss.backward()

            for k, v in losses.items():
                total_losses[k] = total_losses.get(k, 0) + v.item()
            num_batches += 1

            if (step + 1) % self.config.training.gradient_accumulation_steps == 0:
                if self.scaler is not None:
                    self.scaler.unscale_(self.optimizer)
                    torch.nn.utils.clip_grad_norm_(
                        self.model.parameters(),
                        self.config.training.max_grad_norm
                    )
                    self.scaler.step(self.optimizer)
                    self.scaler.update()
                else:
                    torch.nn.utils.clip_grad_norm_(
                        self.model.parameters(),
                        self.config.training.max_grad_norm
                    )
                    self.optimizer.step()

                self.optimizer.zero_grad()
                self.global_step += 1

                if self.global_step % self.config.log_every_n_steps == 0:
                    avg_losses = {k: v / num_batches for k, v in total_losses.items()}
                    progress_bar.set_postfix(**{k: f"{v:.4f}" for k, v in avg_losses.items()})

                    if self.config.use_wandb:
                        wandb.log(
                            {f"train_step/{k}": v for k, v in avg_losses.items()},
                            step=self.global_step
                        )

        self.scheduler.step()

        return {k: v / max(num_batches, 1) for k, v in total_losses.items()}

    @torch.no_grad()
    def _validate(self) -> Dict[str, float]:
        self.model.eval()
        self.metrics_fn.reset()

        total_losses = {}
        num_batches = 0

        for batch in tqdm(self.val_dataloader, desc="Validating"):
            batch = {k: v.to(self.device) if isinstance(v, torch.Tensor) else v
                    for k, v in batch.items()}

            with autocast(enabled=self.use_amp, dtype=self.amp_dtype):
                outputs = self.model(task=self.config.training.task, **batch)
                losses = self.loss_fn(outputs, task=self.config.training.task)

            for k, v in losses.items():
                total_losses[k] = total_losses.get(k, 0) + v.item()
            num_batches += 1

            generated = self.model.generate(
                images=batch["images"],
                input_ids=batch.get("partial_ids", batch.get("primitive_ids")),
                attention_mask=batch.get("partial_mask", batch.get("primitive_mask")),
                max_length=256,
            )

            self.metrics_fn.update(
                generated,
                batch.get("target_ids", batch.get("constraint_ids")),
            )

        avg_losses = {k: v / max(num_batches, 1) for k, v in total_losses.items()}
        gen_metrics = self.metrics_fn.compute()

        return {**avg_losses, **gen_metrics}

    def _save_checkpoint(self, name: str):
        checkpoint_dir = self.output_dir / f"checkpoint-{name}"
        checkpoint_dir.mkdir(parents=True, exist_ok=True)

        model_state = self.model.module.state_dict() if hasattr(self.model, "module") else self.model.state_dict()

        torch.save({
            "epoch": self.epoch,
            "global_step": self.global_step,
            "model_state_dict": model_state,
            "optimizer_state_dict": self.optimizer.state_dict(),
            "scheduler_state_dict": self.scheduler.state_dict(),
            "best_val_loss": self.best_val_loss,
            "config": self.config.model_dump(),
        }, checkpoint_dir / "checkpoint.pt")

        logger.info(f"Saved checkpoint to {checkpoint_dir}")

    def load_checkpoint(self, checkpoint_path: str):
        checkpoint = torch.load(checkpoint_path, map_location=self.device)

        model = self.model.module if hasattr(self.model, "module") else self.model
        model.load_state_dict(checkpoint["model_state_dict"])

        self.optimizer.load_state_dict(checkpoint["optimizer_state_dict"])
        self.scheduler.load_state_dict(checkpoint["scheduler_state_dict"])
        self.epoch = checkpoint["epoch"]
        self.global_step = checkpoint["global_step"]
        self.best_val_loss = checkpoint.get("best_val_loss", float("inf"))

        logger.info(f"Loaded checkpoint from {checkpoint_path}")
