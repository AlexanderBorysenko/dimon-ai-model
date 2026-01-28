from pydantic import BaseModel, Field
from pydantic_settings import BaseSettings
from typing import Literal, Optional
from pathlib import Path

class ModelConfig(BaseModel):
    d_model: int = 768
    d_proj: int = 512
    num_bins: int = 64

    vit_model_name: str = "facebook/vit-mae-base"
    vit_freeze_backbone: bool = True
    vit_use_pretrained_mae: Optional[Path] = None

    codet5_model_name: str = "Salesforce/codet5p-220m"
    codet5_freeze_backbone: bool = True

    fusion_type: Literal["concat", "cross_attention", "qformer"] = "cross_attention"
    fusion_num_layers: int = 2
    fusion_num_heads: int = 8
    fusion_num_queries: int = 32

    image_decoder_num_layers: int = 6
    image_decoder_num_heads: int = 8

    dropout: float = 0.1
    attention_dropout: float = 0.1

class TrainingConfig(BaseModel):
    task: Literal["autocompletion", "autoconstraint"] = "autocompletion"

    batch_size: int = 16
    gradient_accumulation_steps: int = 1
    learning_rate: float = 1e-4
    weight_decay: float = 0.01
    max_grad_norm: float = 1.0

    num_epochs: int = 50
    warmup_ratio: float = 0.1
    lr_scheduler: Literal["cosine", "linear", "constant"] = "cosine"

    lambda_itc: float = 1.0
    lambda_lm: float = 1.0
    lambda_idl: float = 0.5

    masking_ratio_min: float = 0.2
    masking_ratio_max: float = 0.8
    image_masking_ratio: float = 0.75

    mixed_precision: Literal["no", "fp16", "bf16"] = "fp16"

    save_strategy: Literal["epoch", "steps"] = "epoch"
    save_total_limit: int = 3
    save_every_n_epochs: int = 5
    eval_strategy: Literal["epoch", "steps"] = "epoch"

    early_stopping_patience: int = 5
    early_stopping_metric: str = "val_loss"

class DataConfig(BaseModel):
    data_path: Path
    renders_dir: Path

    train_split: float = 0.8
    val_split: float = 0.1
    test_split: float = 0.1

    image_size: int = 224
    max_seq_length: int = 512
    normalize_mean: tuple = (0.485, 0.456, 0.406)
    normalize_std: tuple = (0.229, 0.224, 0.225)

    augment_rotation: bool = True
    augment_scale: bool = True
    augment_noise: float = 0.0

    num_workers: int = 4
    pin_memory: bool = True
    prefetch_factor: int = 2

class Config(BaseSettings):
    model: ModelConfig = Field(default_factory=ModelConfig)
    training: TrainingConfig = Field(default_factory=TrainingConfig)
    data: DataConfig

    output_dir: Path = Path("outputs")
    experiment_name: str = "cad_vlm"
    seed: int = 42

    use_wandb: bool = True
    wandb_project: str = "cad-vlm"
    log_every_n_steps: int = 50

    class Config:
        env_prefix = "CADVLM_"
