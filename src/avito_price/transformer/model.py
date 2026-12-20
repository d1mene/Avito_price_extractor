from __future__ import annotations

import re

import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import AutoModel


def group_logsumexp(x: torch.Tensor, idx: torch.Tensor, n: int) -> torch.Tensor:
    """logsumexp of x within each group; idx[i] is the group of element i."""
    m = torch.full((n,), -float("inf"), device=x.device, dtype=x.dtype).scatter_reduce(0, idx, x, "amax", include_self=True)
    s = torch.zeros(n, device=x.device, dtype=x.dtype).scatter_add(0, idx, torch.exp(x - m[idx]))
    return m + torch.log(s)


def joint_loss(logits, labels, group_idx, n_groups, pos_weight: float = 1.0, list_weight: float = 1.0):
    """BCE over all candidates  +  listwise softmax over each dialog's candidates.

    * BCE teaches the absolute scale, which is what the NONE threshold needs: candidates in dialogs with
      no buyer price are all negatives, so "a number appeared" is learned to be insufficient.
    * The listwise term teaches *which* candidate wins inside a dialog (the highest buyer-proposed price),
      -log( sum_{positives} e^z / sum_{all} e^z ), and is only applied to dialogs that have a positive.
    """
    logits, labels = logits.float(), labels.float()
    bce = F.binary_cross_entropy_with_logits(logits, labels, pos_weight=torch.tensor(pos_weight, device=logits.device))
    has_pos = torch.zeros(n_groups, device=logits.device).scatter_add(0, group_idx, labels) > 0
    if list_weight == 0 or not has_pos.any():
        return bce
    log_den = group_logsumexp(logits, group_idx, n_groups)
    log_num = group_logsumexp(logits.masked_fill(labels < 0.5, -1e4), group_idx, n_groups)
    return bce + list_weight * (log_den - log_num)[has_pos].mean()


class CandidateScorer(nn.Module):
    """Cross-encoder -> one logit per (dialog, candidate). Pools [CLS] and the opening candidate marker."""

    def __init__(self, backbone: str, vocab_size: int | None = None, dropout: float = 0.1):
        super().__init__()
        self.encoder = AutoModel.from_pretrained(backbone)
        if vocab_size and vocab_size != self.encoder.get_input_embeddings().num_embeddings:
            self.encoder.resize_token_embeddings(vocab_size)  # new marker tokens get fresh embeddings
        h = self.encoder.config.hidden_size
        self.head = nn.Sequential(nn.Dropout(dropout), nn.Linear(2 * h, h), nn.GELU(), nn.Dropout(dropout), nn.Linear(h, 1))

    def forward(self, input_ids, attention_mask, marker_pos, token_type_ids=None):
        kw = {"token_type_ids": token_type_ids} if token_type_ids is not None else {}
        hid = self.encoder(input_ids=input_ids, attention_mask=attention_mask, **kw).last_hidden_state
        pooled = torch.cat([hid[:, 0], hid[torch.arange(hid.size(0), device=hid.device), marker_pos]], dim=-1)
        return self.head(pooled).squeeze(-1)


def param_groups(model: CandidateScorer, lr: float, head_lr: float, layer_decay: float, weight_decay: float):
    """Layer-wise LR decay (top layers learn fastest) + no weight decay on bias/LayerNorm."""
    n_layers = model.encoder.config.num_hidden_layers
    groups = []
    for name, p in model.named_parameters():
        if not p.requires_grad:
            continue
        if name.startswith("head"):
            p_lr = head_lr
        else:
            m = re.search(r"layer\.(\d+)\.", name)
            depth = int(m.group(1)) + 1 if m else (0 if "embeddings" in name else n_layers)
            p_lr = lr * layer_decay ** (n_layers - depth)
        no_decay = name.endswith("bias") or "LayerNorm" in name or "layer_norm" in name
        groups.append({"params": [p], "lr": p_lr, "weight_decay": 0.0 if no_decay else weight_decay})
    return groups
