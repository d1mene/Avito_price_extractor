"""Train / select / dump candidate probabilities for a transformer run.

Outputs in <out>/: val_probs.csv, test_probs.csv (at the best epoch), best.pt, tokenizer/, metrics.json
"""
from __future__ import annotations

import json
import math
import random
import time
from pathlib import Path

import numpy as np
import torch
from sklearn.metrics import average_precision_score
from transformers import AutoTokenizer

from ..data import load_dialogs
from ..decode import decode, probs_frame, tune_thresholds
from ..metric import macro_f1
from .config import NNConfig
from .data import Group, build_groups, subsample
from .inputs import MARK_L, SPECIAL_TOKENS
from .model import CandidateScorer, joint_loss, param_groups


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def encode(tok, groups: list[Group], picks: list[tuple[int, int]], marker_id: int, max_len: int, device):
    enc = tok([groups[g].text_a[i] for g, i in picks], [groups[g].text_b[i] for g, i in picks],
              truncation="only_second", max_length=max_len, padding=True, return_tensors="pt")
    batch = {"input_ids": enc["input_ids"], "attention_mask": enc["attention_mask"],
             "marker_pos": (enc["input_ids"] == marker_id).int().argmax(1)}  # 0 (=[CLS]) if cropped away
    if "token_type_ids" in enc:
        batch["token_type_ids"] = enc["token_type_ids"]
    return {k: v.to(device) for k, v in batch.items()}


@torch.no_grad()
def predict_groups(model, tok, groups: list[Group], marker_id: int, cfg: NNConfig, device, use_amp: bool):
    model.eval()
    picks = [(g, i) for g, grp in enumerate(groups) for i in range(len(grp.cands))]
    probs: list[float] = []
    for s in range(0, len(picks), cfg.eval_batch_size):
        b = encode(tok, groups, picks[s:s + cfg.eval_batch_size], marker_id, cfg.max_len, device)
        with torch.autocast(device.type, dtype=torch.bfloat16, enabled=use_amp):
            probs += torch.sigmoid(model(**b).float()).cpu().tolist()
    return probs_frame([groups[g].cands[i] for g, i in picks], probs), picks


def run(cfg: NNConfig, train_path: str, val_path: str, test_path: str | None, out_dir: str) -> dict:
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    seed_everything(cfg.seed)
    device = torch.device("cuda" if (cfg.device == "auto" and torch.cuda.is_available()) else ("cpu" if cfg.device == "auto" else cfg.device))
    use_amp = cfg.amp and device.type == "cuda" and torch.cuda.is_bf16_supported()

    tr, va = load_dialogs(train_path), load_dialogs(val_path)
    te = load_dialogs(test_path) if test_path else []
    if cfg.max_train_dialogs:
        tr = tr[: cfg.max_train_dialogs]
    kw = dict(ctx_before=cfg.ctx_before, ctx_after=cfg.ctx_after, ctx_chars=cfg.ctx_chars)
    g_tr, g_va, g_te = build_groups(tr, **kw), build_groups(va, **kw), build_groups(te, **kw)
    n_pos = sum(sum(g.labels) for g in g_tr)
    print(f"[data] train groups={len(g_tr)} (cands={sum(len(g.cands) for g in g_tr)}, positives={n_pos}) "
          f"val groups={len(g_va)} test groups={len(g_te)} device={device} amp={use_amp}")

    tok = AutoTokenizer.from_pretrained(cfg.backbone)
    tok.add_special_tokens({"additional_special_tokens": SPECIAL_TOKENS})
    marker_id = tok.convert_tokens_to_ids(MARK_L)
    model = CandidateScorer(cfg.backbone, len(tok), cfg.dropout).to(device)
    opt = torch.optim.AdamW(param_groups(model, cfg.lr, cfg.head_lr, cfg.layer_decay, cfg.weight_decay))
    steps = max(1, math.ceil(len(g_tr) / (cfg.dialogs_per_batch * cfg.grad_accum))) * cfg.epochs
    warm = max(1, int(steps * cfg.warmup_ratio))
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: (s + 1) / warm if s < warm else max(0.0, (steps - s) / max(steps - warm, 1)))

    rng = random.Random(cfg.seed)
    history, best, step = [], -1.0, 0
    for epoch in range(cfg.epochs):
        model.train()
        order = list(range(len(g_tr)))
        rng.shuffle(order)
        run_loss, n_b, t0, pending = 0.0, 0, time.time(), 0
        for s in range(0, len(order), cfg.dialogs_per_batch):
            batch_groups = [g_tr[i] for i in order[s:s + cfg.dialogs_per_batch]]
            picks, gidx = [], []
            for bi, g in enumerate(batch_groups):
                for ci in subsample(g, cfg.max_cands_train, rng):
                    picks.append((bi, ci))
                    gidx.append(bi)
            b = encode(tok, batch_groups, picks, marker_id, cfg.max_len, device)
            labels = torch.tensor([batch_groups[g].labels[i] for g, i in picks], device=device)
            with torch.autocast(device.type, dtype=torch.bfloat16, enabled=use_amp):
                logits = model(**b)
            loss = joint_loss(logits, labels, torch.tensor(gidx, device=device), len(batch_groups), cfg.pos_weight, cfg.list_weight)
            (loss / cfg.grad_accum).backward()
            run_loss, n_b, pending = run_loss + loss.item(), n_b + 1, pending + 1
            if pending == cfg.grad_accum:
                torch.nn.utils.clip_grad_norm_(model.parameters(), cfg.max_grad_norm)
                opt.step(); sched.step(); opt.zero_grad(set_to_none=True)
                pending, step = 0, step + 1
        if pending:  # flush a partial accumulation at epoch end
            torch.nn.utils.clip_grad_norm_(model.parameters(), cfg.max_grad_norm)
            opt.step(); sched.step(); opt.zero_grad(set_to_none=True)

        pv, _ = predict_groups(model, tok, g_va, marker_id, cfg, device, use_amp)
        th = tune_thresholds(va, pv)
        f1 = macro_f1(va, decode(va, pv, th))
        lab = np.array([l for g in g_va for l in g.labels])
        ap = float(average_precision_score(lab, pv["prob"])) if lab.sum() else float("nan")
        score = f1["macro"] if cfg.select_metric == "f1" else ap
        rec = {"epoch": epoch + 1, "train_loss": run_loss / max(n_b, 1), "val_macro_f1_tuned": f1["macro"], "val_ap": ap,
               "per_vertical": {k: v for k, v in f1.items() if k != "macro"}, "thresholds": th, "sec": round(time.time() - t0, 1)}
        history.append(rec)
        print(f"[epoch {epoch + 1}] loss={rec['train_loss']:.4f} val macroF1(tuned tau)={f1['macro']:.4f} AP={ap:.4f} ({rec['sec']}s)")
        if score > best or best < 0:
            best = score
            pv.to_csv(out / "val_probs.csv", index=False)
            if g_te:
                predict_groups(model, tok, g_te, marker_id, cfg, device, use_amp)[0].to_csv(out / "test_probs.csv", index=False)
            torch.save(model.state_dict(), out / "best.pt")
            tok.save_pretrained(out / "tokenizer")
            rec["best"] = True
    (out / "metrics.json").write_text(json.dumps({"config": cfg.__dict__, "history": history}, ensure_ascii=False, indent=2))
    return {"history": history, "best": best}
