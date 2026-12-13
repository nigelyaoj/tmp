from __future__ import annotations

import json
import math
from dataclasses import asdict, dataclass, field
from pathlib import Path


@dataclass(frozen=True)
class ModelConfig:
    architecture: str = "generation_causal_axial_v1"
    model_dim: int = 50
    population_size: int = 100
    d_model: int = 384
    n_heads: int = 6
    n_layers: int = 10
    ff_multiplier: int = 4
    dropout: float = 0.05
    layer_scale_init: float = 0.1
    rope_base: float = 10000.0
    fitness_clip: float = 8.0
    relative_scale_floor: float = 0.002
    relative_input_clip: float = 32.0
    log_var_min: float = -18.0
    log_var_max: float = 4.0
    log_var_init: float = 0.0
    zero_init_mean: bool = True
    # Legacy checkpoints retain the independent rank lookup by default.  "none"
    # removes only this branch; normalized rank remains a fitness feature.
    rank_encoding: str = "lookup"
    # Zero preserves the original dense FFNs and their checkpoint keys.
    moe_num_experts: int = 0
    moe_top_k: int = 2
    moe_balance_coefficient: float = 0.01
    moe_z_coefficient: float = 0.001
    # Execution settings persist in checkpoints and apply to inference too.
    temporal_sdpa_fp32: bool = False
    moe_packed_dispatch: bool = False

    def validate(self) -> None:
        if type(self.temporal_sdpa_fp32) is not bool or type(self.moe_packed_dispatch) is not bool:
            raise ValueError("Execution precision/dispatch settings must be boolean")
        if self.architecture != "generation_causal_axial_v1":
            raise ValueError("Unsupported causal architecture")
        if min(self.model_dim, self.n_heads, self.n_layers, self.ff_multiplier) < 1:
            raise ValueError("Invalid model dimensions")
        if self.population_size < 2 or self.d_model < 1:
            raise ValueError("Invalid population size or width")
        if self.rank_encoding not in {"lookup", "none"}:
            raise ValueError("Unsupported rank encoding")
        if self.d_model % self.n_heads or (self.d_model // self.n_heads) % 2:
            raise ValueError("RoPE requires an even head dimension")
        if not 0 <= self.dropout < 1 or self.layer_scale_init <= 0 or self.rope_base <= 1:
            raise ValueError("Invalid attention settings")
        if not 0 < self.relative_scale_floor < 1 or self.relative_input_clip <= 0:
            raise ValueError("Invalid relative geometry settings")
        if not self.log_var_min < self.log_var_init < self.log_var_max:
            raise ValueError("Invalid log-variance settings")
        if (not isinstance(self.moe_num_experts, int) or self.moe_num_experts < 0
                or not isinstance(self.moe_top_k, int) or self.moe_top_k < 1):
            raise ValueError("Invalid MoE expert count or top-k")
        if self.moe_num_experts and self.moe_top_k > self.moe_num_experts:
            raise ValueError("MoE top-k cannot exceed the number of experts")
        if any(not math.isfinite(value) or value < 0 for value in
               (self.moe_balance_coefficient, self.moe_z_coefficient)):
            raise ValueError("Invalid MoE auxiliary-loss coefficient")


@dataclass(frozen=True)
class DataConfig:
    transitions: int = 99
    expected_runs: int = 200000
    dimensions: tuple[int, ...] = (10, 20, 30, 40, 50)
    teacher: str = "arti_teacher1"
    archive_cache: int = 4


@dataclass(frozen=True)
class TrainConfig:
    epochs: int = 5
    trajectories_per_rank: int = 4
    microbatch_size: int = 4
    num_workers: int = 1
    learning_rate: float = 8e-5
    weight_decay: float = 1e-4
    grad_clip: float = 1.0
    warmup_updates: int = 1000
    min_lr_ratio: float = 0.05
    amp_dtype: str = "bf16"
    seed: int = 20260922
    log_every: int = 25
    checkpoint_every: int = 250
    activation_checkpointing: bool = False
    checkpoint_policy: str = "block"
    temporal_fused_qkv: bool = False
    fused_optimizer: bool = False
    ddp_gradient_as_bucket_view: bool = False
    # Includes last.pt; values >1 retain versioned full-resume hard links.
    checkpoint_keep_last: int = 1
    epoch_weights_only: bool = False
    # Zero keeps legacy update-based scheduling. Positive values express the
    # schedule in equivalent updates at this global trajectory batch size.
    lr_reference_global_batch: int = 0


@dataclass(frozen=True)
class ExperimentConfig:
    model: ModelConfig = field(default_factory=ModelConfig)
    data: DataConfig = field(default_factory=DataConfig)
    train: TrainConfig = field(default_factory=TrainConfig)
    supervision: str = "accepted_only"

    def validate(self) -> None:
        self.model.validate()
        if self.supervision != "accepted_only":
            raise ValueError("This experiment requires accepted_only supervision")
        d, t = self.data, self.train
        if d.transitions < 1 or d.expected_runs < 1 or d.archive_cache < 1:
            raise ValueError("Invalid data settings")
        if not d.dimensions or min(d.dimensions) < 1 or max(d.dimensions) > self.model.model_dim:
            raise ValueError("Invalid training dimensions")
        if len(set(d.dimensions)) != len(d.dimensions):
            raise ValueError("Duplicate training dimensions")
        if min(t.epochs, t.trajectories_per_rank, t.microbatch_size, t.log_every,
               t.checkpoint_every) < 1:
            raise ValueError("Invalid training sizes")
        if t.num_workers < 0 or t.warmup_updates < 0 or t.lr_reference_global_batch < 0:
            raise ValueError("Invalid worker or warmup count")
        if type(t.checkpoint_keep_last) is not int or t.checkpoint_keep_last < 1:
            raise ValueError("checkpoint_keep_last must be a positive integer")
        if type(t.ddp_gradient_as_bucket_view) is not bool or type(t.epoch_weights_only) is not bool:
            raise ValueError("DDP bucket-view and epoch-weights settings must be boolean")
        if t.checkpoint_policy not in {'block', 'ffn', 'ffn_last1', 'ffn_last2', 'selective_ffn_last2'} or type(t.temporal_fused_qkv) is not bool:
            raise ValueError('Invalid execution optimization settings')
        if t.learning_rate <= 0 or t.weight_decay < 0 or t.grad_clip <= 0:
            raise ValueError("Invalid optimizer settings")
        if not 0 < t.min_lr_ratio <= 1 or t.amp_dtype not in {"bf16", "float32"}:
            raise ValueError("Invalid precision or learning-rate floor")

    def to_dict(self) -> dict:
        return asdict(self)

    @classmethod
    def from_dict(cls, raw: dict) -> "ExperimentConfig":
        unknown = set(raw) - {"model", "data", "train", "supervision"}
        if unknown:
            raise ValueError(f"Unknown config fields: {sorted(unknown)}")
        data = dict(raw.get("data", {}))
        if "dimensions" in data:
            data["dimensions"] = tuple(data["dimensions"])
        value = cls(ModelConfig(**raw.get("model", {})), DataConfig(**data),
                    TrainConfig(**raw.get("train", {})), raw.get("supervision", "accepted_only"))
        value.validate()
        return value

    @classmethod
    def load(cls, path: str | Path) -> "ExperimentConfig":
        return cls.from_dict(json.loads(Path(path).read_text()))
