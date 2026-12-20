from __future__ import annotations

import argparse
from dataclasses import dataclass, fields
from pathlib import Path

import yaml


@dataclass
class NNConfig:
    backbone: str = "ai-forever/ruBert-base"
    name: str = "nn"
    max_len: int = 256
    ctx_before: int = 4
    ctx_after: int = 1
    ctx_chars: int = 700
    epochs: int = 4
    lr: float = 3e-5
    head_lr: float = 1e-3
    layer_decay: float = 0.9
    weight_decay: float = 0.01
    warmup_ratio: float = 0.1
    dialogs_per_batch: int = 8
    grad_accum: int = 1
    max_cands_train: int = 12
    max_grad_norm: float = 1.0
    pos_weight: float = 1.0
    list_weight: float = 1.0
    dropout: float = 0.1
    select_metric: str = "f1"
    seed: int = 42
    device: str = "auto"
    amp: bool = True
    eval_batch_size: int = 64
    max_train_dialogs: int = 0


def add_args(parser, cls=NNConfig):
    for f in fields(cls):
        t = f.type if not isinstance(f.type, str) else {"int": int, "float": float, "str": str, "bool": bool}[f.type]
        conv = (lambda s: s.lower() in ("1", "true", "yes")) if t is bool else t
        parser.add_argument(f"--{f.name.replace('_', '-')}", dest=f.name, type=conv, default=argparse.SUPPRESS)


def from_args(args, yaml_path=None, cls=NNConfig):
    vals = {}
    if yaml_path:
        vals.update(yaml.safe_load(Path(yaml_path).read_text()) or {})
    vals.update({k: v for k, v in vars(args).items() if k in {f.name for f in fields(cls)}})
    return cls(**vals)
