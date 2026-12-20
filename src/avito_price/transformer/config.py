from __future__ import annotations

import argparse
from dataclasses import MISSING, dataclass, fields
from pathlib import Path

import yaml


@dataclass
class NNConfig:
    backbone: str = "ai-forever/ruBert-base"  # or cointegrated/rubert-tiny2 for fast iteration / CPU
    name: str = "nn"
    # input construction
    max_len: int = 256
    ctx_before: int = 4  # messages before the candidate's message
    ctx_after: int = 1  # messages after it (seller's reaction is informative)
    ctx_chars: int = 700  # char budget for the context window (~256 wordpieces of Russian)
    # optimisation
    epochs: int = 4
    lr: float = 3e-5
    head_lr: float = 1e-3
    layer_decay: float = 0.9  # layer-wise LR decay: lower layers move less
    weight_decay: float = 0.01
    warmup_ratio: float = 0.1
    dialogs_per_batch: int = 8
    grad_accum: int = 1
    max_cands_train: int = 12  # positives always kept, negatives subsampled to this cap
    max_grad_norm: float = 1.0
    pos_weight: float = 1.0
    list_weight: float = 1.0  # weight of the listwise (softmax-over-candidates) loss
    dropout: float = 0.1
    select_metric: str = "f1"  # f1 | ap  (checkpoint selection on val)
    seed: int = 42
    device: str = "auto"
    amp: bool = True  # bf16 autocast on CUDA
    eval_batch_size: int = 64
    max_train_dialogs: int = 0  # 0 = all; handy for debugging


def add_args(parser: argparse.ArgumentParser, cls=NNConfig) -> None:
    for f in fields(cls):
        t = f.type if not isinstance(f.type, str) else {"int": int, "float": float, "str": str, "bool": bool}[f.type]
        conv = (lambda s: s.lower() in ("1", "true", "yes")) if t is bool else t
        parser.add_argument(f"--{f.name.replace('_', '-')}", dest=f.name, type=conv, default=argparse.SUPPRESS)


def from_args(args: argparse.Namespace, yaml_path: str | None = None, cls=NNConfig):
    """defaults < yaml < explicit CLI flags"""
    vals = {}
    if yaml_path:
        vals.update(yaml.safe_load(Path(yaml_path).read_text()) or {})
    vals.update({k: v for k, v in vars(args).items() if k in {f.name for f in fields(cls)}})
    return cls(**vals)
