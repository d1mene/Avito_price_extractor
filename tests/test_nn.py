import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("transformers")

from avito_price.transformer.model import group_logsumexp, joint_loss  # noqa: E402


def test_group_logsumexp_matches_manual():
    x = torch.tensor([1.0, 2.0, 3.0, -1.0, 0.5])
    idx = torch.tensor([0, 0, 1, 2, 2])
    got = group_logsumexp(x, idx, 3)
    want = torch.stack([torch.logsumexp(x[:2], 0), torch.logsumexp(x[2:3], 0), torch.logsumexp(x[3:], 0)])
    assert torch.allclose(got, want, atol=1e-6)


def test_listwise_loss_prefers_correct_winner():
    idx = torch.tensor([0, 0, 0])
    labels = torch.tensor([0, 1, 0])
    good = joint_loss(torch.tensor([-2.0, 3.0, -2.0]), labels, idx, 1)
    bad = joint_loss(torch.tensor([3.0, -2.0, -2.0]), labels, idx, 1)
    assert good < bad
    # listwise term alone is ranking-only: shifting all logits of a group leaves it unchanged
    a = joint_loss(torch.tensor([0.0, 1.0, 0.0]), labels, idx, 1, pos_weight=1.0) - joint_loss(torch.tensor([0.0, 1.0, 0.0]), labels, idx, 1, list_weight=0.0)
    b = joint_loss(torch.tensor([5.0, 6.0, 5.0]), labels, idx, 1, pos_weight=1.0) - joint_loss(torch.tensor([5.0, 6.0, 5.0]), labels, idx, 1, list_weight=0.0)
    assert abs(a.item() - b.item()) < 1e-5


def test_all_negative_group_gets_only_bce_and_gradients_flow():
    logits = torch.tensor([0.3, -0.2], requires_grad=True)
    loss = joint_loss(logits, torch.tensor([0, 0]), torch.tensor([0, 0]), 1)
    loss.backward()
    assert torch.isfinite(loss) and torch.isfinite(logits.grad).all()


def test_end_to_end_smoke_with_tiny_backbone(tmp_path):
    """Whole pipeline (tokenise -> train -> eval -> dump probs) on a random tiny BERT, offline."""
    import random

    import pandas as pd

    from avito_price.data import Dialog, Message, load_dialogs
    from avito_price.transformer.config import NNConfig
    from avito_price.transformer.tiny import make_tiny_backbone
    from avito_price.transformer.train import run

    rnd = random.Random(0)
    rows = []
    for i in range(60):
        price = rnd.choice([500, 1200, 3000, 15000])
        if i % 2 == 0:
            msgs = [{"side": False, "text": f"Здравствуйте, за {price} отдадите?"}, {"side": True, "text": "нет"}]
            tgt = str(price)
        else:
            msgs = [{"side": False, "text": f"Когда можно посмотреть, я буду в {rnd.randint(2, 9)} часов"}, {"side": True, "text": "да"}]
            tgt = "NONE"
        import json
        rows.append({"chat_id": f"{i:03d}", "vertical": rnd.choice(["Goods", "Transport", "Realty", "Services"]), "payload": json.dumps(msgs, ensure_ascii=False), "target": tgt})
    df = pd.DataFrame(rows)
    df.iloc[:40].to_csv(tmp_path / "train.csv", index=False)
    df.iloc[40:].to_csv(tmp_path / "val.csv", index=False)
    df.iloc[40:].drop(columns="target").to_csv(tmp_path / "test.csv", index=False)

    back = make_tiny_backbone(load_dialogs(tmp_path / "train.csv"), str(tmp_path / "tiny"))
    cfg = NNConfig(backbone=back, epochs=3, dialogs_per_batch=8, lr=3e-3, head_lr=3e-3, max_len=96, device="cpu", amp=False)
    res = run(cfg, str(tmp_path / "train.csv"), str(tmp_path / "val.csv"), str(tmp_path / "test.csv"), str(tmp_path / "run"))

    losses = [h["train_loss"] for h in res["history"]]
    assert losses[-1] < losses[0]  # it learns
    for f in ["val_probs.csv", "test_probs.csv", "best.pt", "metrics.json"]:
        assert (tmp_path / "run" / f).exists()
    p = pd.read_csv(tmp_path / "run" / "test_probs.csv", dtype={"chat_id": str})
    assert list(p.columns) == ["key", "chat_id", "text", "value", "prob"] and p["prob"].between(0, 1).all()
