"""Tune, compare and evaluate purchase-intention models without leakage.

    python -m src.train            # full run (a few minutes on a laptop CPU)
    python -m src.train --quick    # small grids, for a smoke test

Outputs results/metrics.json and figures in results/.
"""
import argparse
import json
import time
from pathlib import Path

import matplotlib
import numpy as np
from imblearn.over_sampling import SMOTE
from sklearn.base import clone
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (average_precision_score, f1_score, precision_recall_curve,
                             roc_auc_score, accuracy_score)
from sklearn.model_selection import GridSearchCV, StratifiedKFold, cross_val_predict, cross_val_score
from sklearn.svm import SVC

from .data import ROOT, load, split
from .pipeline import SEED, build_pipeline, make_preprocessor

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

RESULTS = ROOT / "results"
CV = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)

MODELS = {
    "Logistic Regression": (
        LogisticRegression(max_iter=5000, solver="saga", random_state=SEED),
        {"model__C": [0.01, 0.1, 1, 10], "model__penalty": ["l1", "l2"]},
    ),
    "Random Forest": (
        RandomForestClassifier(n_jobs=-1, random_state=SEED),
        {"model__n_estimators": [300], "model__max_depth": [None, 10, 20],
         "model__min_samples_leaf": [1, 4], "model__max_features": ["sqrt", 0.5]},
    ),
    "SVM (RBF)": (
        SVC(kernel="rbf", probability=True, random_state=SEED),
        {"model__C": [0.1, 1, 10], "model__gamma": ["scale", 0.01]},
    ),
}
QUICK_GRIDS = {
    "Logistic Regression": {"model__C": [0.1, 1]},
    "Random Forest": {"model__n_estimators": [100], "model__max_depth": [10]},
    "SVM (RBF)": {"model__C": [1]},
}


def leaky_cv_auc(model, X, y) -> float:
    """Reproduce the ORIGINAL protocol: SMOTE the whole training set, then CV.

    Kept only to measure how much that protocol inflated the CV score.
    """
    Xp = make_preprocessor().fit_transform(X)
    Xs, ys = SMOTE(random_state=SEED).fit_resample(Xp, y)
    return cross_val_score(clone(model), Xs, ys, cv=CV, scoring="roc_auc", n_jobs=-1).mean()


def best_f1_threshold(y, proba) -> float:
    """Threshold maximising F1, chosen on out-of-fold TRAIN predictions only."""
    p, r, t = precision_recall_curve(y, proba)
    f1 = 2 * p[:-1] * r[:-1] / np.clip(p[:-1] + r[:-1], 1e-12, None)
    return float(t[np.argmax(f1)])


def scores(y, proba, threshold) -> dict:
    pred = (proba >= threshold).astype(int)
    return {
        "accuracy": accuracy_score(y, pred),
        "f1": f1_score(y, pred),
        "roc_auc": roc_auc_score(y, proba),
        "pr_auc": average_precision_score(y, proba),
        "threshold": threshold,
    }


def main(quick: bool = False):
    RESULTS.mkdir(exist_ok=True)
    X_tr, X_te, y_tr, y_te = split(load())
    print(f"train {len(y_tr)}  test {len(y_te)}  positive rate {y_tr.mean():.3f}")

    report, test_probas, oof_probas = {}, {}, {}
    for name, (model, grid) in MODELS.items():
        t0 = time.time()
        search = GridSearchCV(build_pipeline(model), QUICK_GRIDS[name] if quick else grid,
                              cv=CV, scoring="roc_auc", n_jobs=-1)
        search.fit(X_tr, y_tr)
        best = search.best_estimator_
        oof = cross_val_predict(clone(best), X_tr, y_tr, cv=CV, method="predict_proba", n_jobs=-1)[:, 1]
        thr = best_f1_threshold(y_tr, oof)
        proba = best.predict_proba(X_te)[:, 1]
        report[name] = {
            "best_params": {k: (v if isinstance(v, (int, float, str, type(None))) else str(v))
                            for k, v in search.best_params_.items()},
            "cv_roc_auc": search.best_score_,
            "leaky_cv_roc_auc": leaky_cv_auc(model.set_params(**{k[7:]: v for k, v in search.best_params_.items()
                                                                if k.startswith("model__")}), X_tr, y_tr),
            "test": scores(y_te, proba, thr),
            "test_at_0.5": scores(y_te, proba, 0.5),
            "seconds": round(time.time() - t0, 1),
        }
        test_probas[name], oof_probas[name] = proba, oof
        r = report[name]
        print(f"{name:20} CV AUC {r['cv_roc_auc']:.3f} (leaky protocol {r['leaky_cv_roc_auc']:.3f}) | "
              f"test AUC {r['test']['roc_auc']:.3f}  PR-AUC {r['test']['pr_auc']:.3f}  "
              f"F1 {r['test']['f1']:.3f} @ {thr:.2f}")

    # Soft voting: average of the tuned models' probabilities, threshold again from OOF.
    vote_oof = np.mean(list(oof_probas.values()), axis=0)
    vote_test = np.mean(list(test_probas.values()), axis=0)
    thr = best_f1_threshold(y_tr, vote_oof)
    report["Soft voting"] = {"cv_roc_auc": roc_auc_score(y_tr, vote_oof),
                             "test": scores(y_te, vote_test, thr),
                             "test_at_0.5": scores(y_te, vote_test, 0.5)}
    print(f"{'Soft voting':20} OOF AUC {report['Soft voting']['cv_roc_auc']:.3f} | "
          f"test AUC {report['Soft voting']['test']['roc_auc']:.3f}  F1 {report['Soft voting']['test']['f1']:.3f}")
    report["majority_class_accuracy"] = float(1 - y_te.mean())

    (RESULTS / "metrics.json").write_text(json.dumps(report, indent=2))
    plot_pr(y_te, {**test_probas, "Soft voting": vote_test}, report)
    print(f"Wrote {RESULTS / 'metrics.json'}")


def plot_pr(y, probas: dict, report: dict):
    colors = ["#257de0", "#e07a25", "#2a9d5c", "#191919"]
    fig, ax = plt.subplots(figsize=(6.5, 4.6), dpi=150)
    for (name, p), c in zip(probas.items(), colors):
        prec, rec, _ = precision_recall_curve(y, p)
        ax.plot(rec, prec, color=c, lw=2 if name == "Soft voting" else 1.4,
                label=f"{name} (AP {report[name]['test']['pr_auc']:.2f})")
    ax.axhline(y.mean(), color="#999999", lw=1, ls="--")
    ax.text(0.01, y.mean() + 0.02, f"no-skill ({y.mean():.2f})", fontsize=8, color="#666666")
    ax.set_xlabel("Recall (share of buyers found)", fontsize=9, color="#666666")
    ax.set_ylabel("Precision", fontsize=9, color="#666666")
    ax.set_title("Held-out test set: precision vs recall", loc="left", fontsize=11)
    ax.grid(True, color="#e6e6e6", lw=0.8); ax.set_axisbelow(True)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    ax.legend(frameon=False, fontsize=8, loc="lower left")
    fig.tight_layout(); fig.savefig(RESULTS / "pr_curves.png", facecolor="white"); plt.close(fig)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--quick", action="store_true")
    main(**vars(ap.parse_args()))
