"""python -m avito_price.cli {recall,gbdt,nn,blend,analyze,tiny-backbone} ..."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import pandas as pd
import yaml

from . import analysis, blend as blend_mod
from .candidates import recall_report
from .data import load_dialogs, validate_answer, write_answer
from .decode import decode, tune_thresholds
from .metric import macro_f1


def _fmt(d):
    return {k: (None if v != v else round(v, 4)) for k, v in d.items()}


def cmd_recall(a):
    for p in a.data:
        r = recall_report(load_dialogs(p))
        print(f"{p}: recall={r['recall']:.4f} on {r['n_priced']} priced dialogs, "
              f"{r['n_candidates_per_dialog']:.2f} candidates/dialog, per vertical {_fmt(r['per_vertical'])}")
        for m in r["misses"][: a.show]:
            print("  MISS", m)


def cmd_gbdt(a):
    from .gbdt import GBDTScorer, cross_val_probs

    cfg = yaml.safe_load(Path(a.config).read_text()) if a.config else {}
    kw = dict(params=cfg.get("params"), min_count=cfg.get("min_count", 3), seed=a.seed)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    tr, va = load_dialogs(a.train), load_dialogs(a.val)
    te = load_dialogs(a.test) if a.test else []
    m = GBDTScorer(**kw).fit(tr)
    pv = m.predict(va)
    pv.to_csv(out / "val_probs.csv", index=False)
    th = tune_thresholds(va, pv)
    metrics = {"val_tau0.5": _fmt(macro_f1(va, decode(va, pv, 0.5))),
               "val_tuned": _fmt(macro_f1(va, decode(va, pv, th))), "thresholds": th}
    m.importances(40).to_csv(out / "importances.csv", index=False)
    if te:
        final = GBDTScorer(**kw).fit(tr + va) if a.refit_trainval else m
        final.predict(te).to_csv(out / "test_probs.csv", index=False)
        metrics["test_model"] = "train+val" if a.refit_trainval else "train"
    if a.cv:
        allx = tr + va
        oof = cross_val_probs(allx, a.cv, seed=a.seed, params=kw["params"], min_count=kw["min_count"])
        oof.to_csv(out / "oof_probs.csv", index=False)
        th_cv = tune_thresholds(allx, oof)
        metrics["cv"] = {"folds": a.cv, "tau0.5": _fmt(macro_f1(allx, decode(allx, oof, 0.5))),
                         "tuned": _fmt(macro_f1(allx, decode(allx, oof, th_cv))), "thresholds": th_cv}
    m.save(out / "model.pkl")
    (out / "metrics.json").write_text(json.dumps(metrics, ensure_ascii=False, indent=2))
    print(json.dumps(metrics, ensure_ascii=False, indent=2))


def cmd_charlr(a):
    from .charlr import CharLRScorer

    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    tr, va = load_dialogs(a.train), load_dialogs(a.val)
    te = load_dialogs(a.test) if a.test else []
    m = CharLRScorer(C=a.C, seed=a.seed).fit(tr)
    pv = m.predict(va)
    pv.to_csv(out / "val_probs.csv", index=False)
    th = tune_thresholds(va, pv)
    metrics = {"val_tau0.5": _fmt(macro_f1(va, decode(va, pv, 0.5))), "val_tuned": _fmt(macro_f1(va, decode(va, pv, th))), "thresholds": th}
    if te:
        (CharLRScorer(C=a.C, seed=a.seed).fit(tr + va) if a.refit_trainval else m).predict(te).to_csv(out / "test_probs.csv", index=False)
    if a.cv:
        from .gbdt import cross_val_scorer

        allx = tr + va
        oof = cross_val_scorer(lambda: CharLRScorer(C=a.C, seed=a.seed), allx, a.cv, a.seed)
        oof.to_csv(out / "oof_probs.csv", index=False)
        th_cv = tune_thresholds(allx, oof)
        metrics["cv"] = {"folds": a.cv, "tau0.5": _fmt(macro_f1(allx, decode(allx, oof, 0.5))),
                         "tuned": _fmt(macro_f1(allx, decode(allx, oof, th_cv))), "thresholds": th_cv}
    (out / "metrics.json").write_text(json.dumps(metrics, ensure_ascii=False, indent=2))
    print(json.dumps(metrics, ensure_ascii=False, indent=2))


def cmd_scorer(a):
    """Generic runner for scorers with fit()/predict(): val/test probs (+ refit on train+val) and 5-fold OOF."""
    from .gbdt import GBDTRankerScorer, cross_val_scorer
    from .wordlr import WordLRScorer

    cfg = yaml.safe_load(Path(a.config).read_text()) if a.config else {}
    make = {"wordlr": lambda: WordLRScorer(C=a.C, seed=a.seed),
            "ranker": lambda: GBDTRankerScorer(params=cfg.get("params"), min_count=cfg.get("min_count", 3), seed=a.seed)}[a.model]
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    tr, va = load_dialogs(a.train), load_dialogs(a.val)
    te = load_dialogs(a.test) if a.test else []
    pv = make().fit(tr).predict(va)
    pv.to_csv(out / "val_probs.csv", index=False)
    th = tune_thresholds(va, pv)
    metrics = {"val_tau0.5": _fmt(macro_f1(va, decode(va, pv, 0.5))), "val_tuned": _fmt(macro_f1(va, decode(va, pv, th)))}
    if te:
        make().fit(tr + va).predict(te).to_csv(out / "test_probs.csv", index=False)
    if a.cv:
        allx = tr + va
        oof = cross_val_scorer(make, allx, a.cv, a.seed)
        oof.to_csv(out / "oof_probs.csv", index=False)
        th_cv = tune_thresholds(allx, oof)
        metrics["cv"] = {"tuned": _fmt(macro_f1(allx, decode(allx, oof, th_cv)))}
    (out / "metrics.json").write_text(json.dumps(metrics, ensure_ascii=False, indent=2))
    print(json.dumps(metrics, ensure_ascii=False, indent=2))


def cmd_nn(a):
    from .transformer.config import from_args
    from .transformer.train import run

    cfg = from_args(a, a.config)
    cfg.name = a.out.rstrip("/").split("/")[-1]
    run(cfg, a.train, a.val, a.test, a.out)


def cmd_blend(a):
    """Weights + per-vertical thresholds are fitted on out-of-fold predictions over train+val when --oof is
    given (every run needs oof_probs.csv; ~7x more positives than val alone, which matters for small verticals)."""
    if a.oof:
        fit_dialogs = load_dialogs(a.train) + load_dialogs(a.val)
        fv = [blend_mod.load_probs(r, "oof") for r in a.runs]
    else:
        fit_dialogs = load_dialogs(a.val)
        fv = [blend_mod.load_probs(r, "val") for r in a.runs]
    w = a.weights or blend_mod.fit_weights(fit_dialogs, fv)
    pv = blend_mod.blend(fv, w)
    th = tune_thresholds(fit_dialogs, pv)
    report = {"fit_on": "oof(train+val)" if a.oof else "val", "runs": a.runs, "weights": w, "thresholds": th,
              "blend_tuned": _fmt(macro_f1(fit_dialogs, decode(fit_dialogs, pv, th))),
              "blend_tau0.5": _fmt(macro_f1(fit_dialogs, decode(fit_dialogs, pv, 0.5))),
              "single_runs_tuned": {r: _fmt(macro_f1(fit_dialogs, decode(fit_dialogs, f, tune_thresholds(fit_dialogs, f)))) for r, f in zip(a.runs, fv)}}
    out = Path(a.out)
    if a.test:
        te = load_dialogs(a.test)
        pt = blend_mod.blend([blend_mod.load_probs(r, "test") for r in a.runs], w)
        write_answer(decode(te, pt, th), te, out)
        problems = validate_answer(out, te)
        report["answer"] = {"path": str(out), "problems": problems, "n_priced": int((pd.read_csv(out, dtype=str, keep_default_na=False)["target_price"] != "NONE").sum()), "n_rows": len(te)}
        if problems:
            raise SystemExit(f"answer.csv failed validation: {problems}")
    out.parent.mkdir(parents=True, exist_ok=True)
    out.with_suffix(".report.json").write_text(json.dumps(report, ensure_ascii=False, indent=2))
    print(json.dumps(report, ensure_ascii=False, indent=2))


def cmd_stack(a):
    """Stage 2: fit on out-of-fold stage-1 scores (+ dense candidate features), tune per-vertical tau on its own
    out-of-fold predictions (same folds as stage 1), refit on everything, apply to the stage-1 *test* scores."""
    import lightgbm as lgb
    import numpy as np
    from sklearn.model_selection import StratifiedKFold

    from . import stack as st

    allx = load_dialogs(a.train) + load_dialogs(a.val)
    te = load_dialogs(a.test)
    S = st.assemble([blend_mod.load_probs(r, "oof") for r in a.runs], allx, a.dense)
    cols = st.feature_columns(S)
    tgt = {d.chat_id: d.target for d in allx}
    y = (S.text == S.chat_id.map(tgt)).astype(int).values
    strat = [f"{d.vertical}|{d.has_price}" for d in allx]
    cid2fold = {allx[i].chat_id: k for k, (_, ix) in enumerate(StratifiedKFold(5, shuffle=True, random_state=42).split(allx, strat)) for i in ix}
    fold = S.chat_id.map(cid2fold).values
    seeds = range(a.seeds)
    oof = np.zeros(len(S))
    for k in range(5):
        trn, tst = fold != k, fold == k
        for sd in seeds:
            m = lgb.LGBMClassifier(**{**st.STAGE2_PARAMS, "random_state": sd}).fit(S.loc[trn, cols], y[trn])
            oof[tst] += m.predict_proba(S.loc[tst, cols])[:, 1] / a.seeds
    pf = st.to_prob_frame(S, oof)
    th = tune_thresholds(allx, pf)
    report = {"runs": a.runs, "dense": a.dense, "seeds": a.seeds, "thresholds": th,
              "stage2_cv_tau0.5": _fmt(macro_f1(allx, decode(allx, pf, 0.5))), "stage2_cv_tuned": _fmt(macro_f1(allx, decode(allx, pf, th))),
              "stage1_cv_tuned": {r: _fmt(macro_f1(allx, decode(allx, f, tune_thresholds(allx, f)))) for r, f in
                                  ((r, blend_mod.load_probs(r, "oof")) for r in a.runs)}}
    St = st.assemble([blend_mod.load_probs(r, "test") for r in a.runs], te, a.dense).reindex(columns=S.columns)
    pt = np.zeros(len(St))
    for sd in seeds:
        pt += lgb.LGBMClassifier(**{**st.STAGE2_PARAMS, "random_state": sd}).fit(S[cols], y).predict_proba(St[cols])[:, 1] / a.seeds
    ptf = st.to_prob_frame(St, pt)
    out = Path(a.out)
    write_answer(decode(te, ptf, th), te, out)
    problems = validate_answer(out, te)
    report["answer"] = {"path": str(out), "problems": problems, "n_rows": len(te),
                        "n_priced": int((pd.read_csv(out, dtype=str, keep_default_na=False)["target_price"] != "NONE").sum())}
    ptf.to_csv(out.with_suffix(".test_probs.csv"), index=False)
    pf.to_csv(out.with_suffix(".oof_probs.csv"), index=False)
    out.with_suffix(".report.json").write_text(json.dumps(report, ensure_ascii=False, indent=2))
    print(json.dumps(report, ensure_ascii=False, indent=2))
    if problems:
        raise SystemExit(f"answer failed validation: {problems}")


def cmd_analyze(a):
    ds = load_dialogs(a.data)
    pr = blend_mod.load_probs(a.run, a.split)
    th = tune_thresholds(ds, pr)
    preds = decode(ds, pr, th)
    tab = analysis.error_table(ds, preds, pr)
    tab.to_csv(Path(a.run) / f"errors_{a.split}.csv", index=False)
    print(analysis.summarize(tab).to_string())
    print(tab[~tab.category.isin(["tp", "tn"])].head(a.show).to_string(index=False))


def cmd_tiny(a):
    from .transformer.tiny import make_tiny_backbone

    print(make_tiny_backbone(load_dialogs(a.data), a.out))


def main(argv=None):
    ap = argparse.ArgumentParser(prog="avito_price")
    sub = ap.add_subparsers(dest="cmd", required=True)

    p = sub.add_parser("recall", help="candidate-generator recall (upper bound for every model)")
    p.add_argument("data", nargs="+"); p.add_argument("--show", type=int, default=10); p.set_defaults(f=cmd_recall)

    p = sub.add_parser("gbdt")
    p.add_argument("--train", required=True); p.add_argument("--val", required=True); p.add_argument("--test")
    p.add_argument("--out", required=True); p.add_argument("--config"); p.add_argument("--seed", type=int, default=42)
    p.add_argument("--cv", type=int, default=0, help="k-fold OOF over train+val"); p.add_argument("--refit-trainval", action="store_true")
    p.set_defaults(f=cmd_gbdt)

    p = sub.add_parser("charlr", help="char n-gram logistic regression scorer")
    p.add_argument("--train", required=True); p.add_argument("--val", required=True); p.add_argument("--test")
    p.add_argument("--out", required=True); p.add_argument("--C", type=float, default=3.0); p.add_argument("--seed", type=int, default=42)
    p.add_argument("--refit-trainval", action="store_true"); p.add_argument("--cv", type=int, default=0); p.set_defaults(f=cmd_charlr)

    p = sub.add_parser("scorer", help="wordlr | ranker")
    p.add_argument("--model", required=True, choices=["wordlr", "ranker"]); p.add_argument("--train", required=True)
    p.add_argument("--val", required=True); p.add_argument("--test"); p.add_argument("--out", required=True)
    p.add_argument("--config"); p.add_argument("--C", type=float, default=2.0); p.add_argument("--seed", type=int, default=42)
    p.add_argument("--cv", type=int, default=0); p.set_defaults(f=cmd_scorer)

    from .transformer.config import add_args

    p = sub.add_parser("nn", help="transformer reranker; any NNConfig field is a flag")
    p.add_argument("--train", required=True); p.add_argument("--val", required=True); p.add_argument("--test")
    p.add_argument("--out", required=True); p.add_argument("--config")
    add_args(p); p.set_defaults(f=cmd_nn)

    p = sub.add_parser("blend")
    p.add_argument("--runs", nargs="+", required=True); p.add_argument("--train"); p.add_argument("--val", required=True); p.add_argument("--test"); p.add_argument("--oof", action="store_true")
    p.add_argument("--out", default="answer.csv"); p.add_argument("--weights", nargs="+", type=float); p.set_defaults(f=cmd_blend)

    p = sub.add_parser("stack", help="stage-2 model over stage-1 OOF scores -> answer.csv")
    p.add_argument("--runs", nargs="+", required=True); p.add_argument("--train", required=True); p.add_argument("--val", required=True)
    p.add_argument("--test", required=True); p.add_argument("--out", default="answer.csv"); p.add_argument("--seeds", type=int, default=3)
    p.add_argument("--no-dense", dest="dense", action="store_false"); p.set_defaults(f=cmd_stack, dense=True)

    p = sub.add_parser("analyze")
    p.add_argument("--run", required=True); p.add_argument("--data", required=True); p.add_argument("--split", default="val")
    p.add_argument("--show", type=int, default=15); p.set_defaults(f=cmd_analyze)

    p = sub.add_parser("tiny-backbone", help="random tiny BERT for offline smoke tests")
    p.add_argument("--data", required=True); p.add_argument("--out", required=True); p.set_defaults(f=cmd_tiny)

    a = ap.parse_args(argv)
    a.f(a)


if __name__ == "__main__":
    main()
