from __future__ import annotations

import argparse
from dataclasses import dataclass, fields
from pathlib import Path

import yaml


@dataclass
class NNConfig:
    backbone = "ai-forever/ruBert-base"
    name = "nn"

    max_len = 256
    ctx_before, ctx_after = 4, 1
    ctx_chars = 700
    epochs = 4
    lr = 3e-5
    head_lr = 1e-3
    layer_decay = 0.9
    weight_decay = 0.01
    warmup_ratio = 0.1
    dialogs_per_batch = 8
    grad_accum = 1
    max_cands_train = 12
    max_grad_norm = 1.0
    pos_weight = 1.0
    list_weight = 1.0
    dropout = 0.1
    select_metric = "f1"
    seed = 42
    device= "auto"
    amp = True
    eval_batch_size = 64
    max_train_dialogs = 0


def add_args(parser, cls=NNConfig):
    for f in fields(cls):
        t = f.type if not isinstance(f.type, str) else {"int": int, "float": float, "str": str, "bool": bool}[f.type]
        conv = (lambda s: s.lower() in ("1", "true", "yes")) if t is bool else t
        parser.add_argument(f"--{f.name.replace('_', '-')}", dest=f.name, type=conv, default=argparse.SUPPRESS)


def from_args(args, yaml_path = None, cls=NNConfig):
    vals = {}
    if yaml_path:
        vals.update(yaml.safe_load(Path(yaml_path).read_text()) or {})
    vals.update({k: v for k, v in vars(args).items() if k in {f.name for f in fields(cls)}})
    return cls(**vals)
