"""
Strictly leakage-safe hyperparameter tuning on TRAIN ONLY (never loads the test file).
Inside each CV fold:
  1. Low-expression filter (mean > 25% quantile) is learned on train_fold ONLY.
  2. Undersampling (unless --no-undersample) is applied to train_fold ONLY.
  3. val_fold keeps its natural distribution and only selects the train_fold genes.

Trial 0 for each model is always the original paper baseline, giving an exact
Before vs. After CV comparison on the same folds.

Put this file in:  src/tune_leakage_safe.py
Run from the project root (venv active):
    python src\\tune_leakage_safe.py --versions proteincoding --n-iter 20 --folds 5
    python src\\tune_leakage_safe.py --versions proteincoding --no-undersample
"""
import argparse
import json
import time
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (accuracy_score, balanced_accuracy_score,
                             f1_score, log_loss)
from sklearn.model_selection import ParameterSampler, StratifiedKFold
from sklearn.preprocessing import LabelEncoder
from sklearn.tree import DecisionTreeClassifier
from xgboost import XGBClassifier

warnings.filterwarnings("ignore", message=".*ill-defined.*")

SEED = 42
QNT_CUT = 0.25
DATA_DIR = Path("experiments/leakage_safe/data")
TRAIN_FILE = DATA_DIR / "tcga_5cancers_train.pkl"
GENE_TYPES = Path("data/raw/gene_types.csv")


def baseline_params() -> dict:
    """Original baseline hyperparameters (evaluated as Trial 0 for fair comparison)."""
    return {
        "DT": {"max_depth": 3, "max_leaf_nodes": 5, "criterion": "entropy"},
        "RF": {"n_estimators": 100, "min_samples_split": 2, "max_depth": 3, "criterion": "log_loss"},
        "XGB": {
            "n_estimators": 100, "max_depth": 3, "learning_rate": 0.3,
            "subsample": 1.0, "colsample_bytree": 1.0,
            "min_child_weight": 1, "reg_alpha": 0.0, "reg_lambda": 1.0,
        },
    }


def search_spaces() -> dict:
    """Hyperparameter search spaces designed to improve calibration & generalization."""
    return {
        "DT": {
            "criterion": ["gini", "entropy", "log_loss"],
            "max_depth": [3, 5, 7, 10, None],
            "max_leaf_nodes": [5, 8, 12, 20, None],
            "min_samples_split": [2, 5, 10, 20],
            "min_samples_leaf": [1, 2, 5, 10],
            "ccp_alpha": [0.0, 0.001, 0.005, 0.01],
        },
        "RF": {
            "n_estimators": [100, 200, 300],
            "criterion": ["gini", "log_loss"],
            "max_depth": [3, 5, 8, 12, None],
            "min_samples_split": [2, 5, 10],
            "min_samples_leaf": [1, 2, 4],
            "max_features": ["sqrt", "log2", 0.05, 0.1],
        },
        "XGB": {
            "n_estimators": [100, 200, 300],
            "max_depth": [3, 4, 5, 6],
            "learning_rate": [0.03, 0.05, 0.1, 0.2],
            "subsample": [0.7, 0.85, 1.0],
            "colsample_bytree": [0.05, 0.1, 0.2, 0.5],
            "min_child_weight": [1, 3, 5],
            "reg_alpha": [0.0, 0.1, 1.0],
            "reg_lambda": [1.0, 5.0, 10.0],
        },
    }


def build_model(name: str, params: dict):
    if name == "DT":
        return DecisionTreeClassifier(random_state=SEED, **params)
    if name == "RF":
        return RandomForestClassifier(random_state=SEED, n_jobs=-1, **params)
    if name == "XGB":
        return XGBClassifier(
            objective="multi:softprob",
            tree_method="hist",
            eval_metric="mlogloss",
            random_state=SEED,
            n_jobs=-1,
            **params,
        )
    raise ValueError(f"Unknown model: {name}")


def clean_params(params: dict) -> dict:
    out = {}
    for k, v in params.items():
        if isinstance(v, np.integer):
            out[k] = int(v)
        elif isinstance(v, np.floating):
            out[k] = float(v)
        else:
            out[k] = v
    return out


def prepare_folds(X_mat: np.ndarray, y_arr: np.ndarray, n_folds: int, undersample: bool):
    """Precompute leakage-safe fold indices (filter + undersampling strictly on train_fold)."""
    skf = StratifiedKFold(n_splits=n_folds, shuffle=True, random_state=SEED)
    classes = np.unique(y_arr)
    folds = []

    for fold_i, (tr_idx, va_idx) in enumerate(skf.split(X_mat, y_arr)):
        # 1. Low-expression filter learned on train_fold ONLY
        means = X_mat[tr_idx].mean(axis=0, dtype=np.float64)
        thresh = np.quantile(means, QNT_CUT)
        keep_idx = np.flatnonzero(means > thresh)

        # 2. Undersampling applied on train_fold ONLY (val_fold keeps natural distribution)
        if undersample:
            y_tr_fold = y_arr[tr_idx]
            n_min = int(np.bincount(y_tr_fold).min())
            rng = np.random.default_rng(SEED + fold_i)
            chosen = [
                rng.choice(tr_idx[y_tr_fold == c], size=n_min, replace=False)
                for c in classes
            ]
            fit_idx = np.concatenate(chosen)
        else:
            fit_idx = tr_idx

        folds.append((fit_idx, va_idx, keep_idx))

    return folds, list(classes)


def evaluate_candidate(name: str, params: dict, X_mat: np.ndarray, y_arr: np.ndarray,
                       folds: list, all_classes: list) -> dict:
    losses, accs, bal_accs, f1s = [], [], [], []

    for fit_idx, va_idx, keep_idx in folds:
        X_tr_f = X_mat[fit_idx][:, keep_idx]
        y_tr_f = y_arr[fit_idx]
        X_va_f = X_mat[va_idx][:, keep_idx]
        y_va_f = y_arr[va_idx]

        model = build_model(name, params)
        model.fit(X_tr_f, y_tr_f)

        proba = model.predict_proba(X_va_f)
        pred = model.predict(X_va_f)

        losses.append(log_loss(y_va_f, proba, labels=all_classes))
        accs.append(accuracy_score(y_va_f, pred))
        bal_accs.append(balanced_accuracy_score(y_va_f, pred))
        f1s.append(f1_score(y_va_f, pred, average="macro", zero_division=0))

    return {
        "cv_log_loss_mean": float(np.mean(losses)),
        "cv_log_loss_std": float(np.std(losses)),
        "cv_acc_mean": float(np.mean(accs)),
        "cv_acc_std": float(np.std(accs)),
        "cv_bal_acc_mean": float(np.mean(bal_accs)),
        "cv_f1_mean": float(np.mean(f1s)),
        "cv_f1_std": float(np.std(f1s)),
    }


def run_tuning(versions: list, models_to_run: list, n_iter: int, n_folds: int, undersample: bool):
    folder = "tuning_results" if undersample else "tuning_results_noundersample"
    res = Path("experiments/leakage_safe") / folder
    res.mkdir(parents=True, exist_ok=True)

    # Load TRAIN FILE ONLY (test file is never opened here)
    print(f"Loading TRAIN file only: {TRAIN_FILE} ...")
    train = pd.read_pickle(TRAIN_FILE)
    assert train.index.is_unique
    X_tr_all = train.drop(columns="label")
    enc = LabelEncoder().fit(train["label"])
    y_arr = enc.transform(train["label"])
    print(f"train samples: {X_tr_all.shape[0]} | genes: {X_tr_all.shape[1]} | classes: {list(enc.classes_)}")

    base_map = baseline_params()
    space_map = search_spaces()

    for version in versions:
        print(f"\n================ {version} (undersample={undersample}) ================")
        cols = list(X_tr_all.columns)
        if version == "proteincoding":
            gt = pd.read_csv(GENE_TYPES, index_col=0)["gene_type"]
            cols = [g for g in cols if gt.get(g) == "protein_coding"]

        X_mat = X_tr_all[cols].to_numpy(dtype=np.float32, copy=False)
        folds, all_classes = prepare_folds(X_mat, y_arr, n_folds=n_folds, undersample=undersample)
        print(f"genes before per-fold filter: {len(cols)} | fold-0 kept: {len(folds[0][2])} | "
              f"fold-0 fit samples: {len(folds[0][0])} | val samples: {len(folds[0][1])}")

        summary_rows = []
        best_params_all = {}

        for name in models_to_run:
            t0 = time.time()
            sampled = list(ParameterSampler(space_map[name], n_iter=n_iter, random_state=SEED))
            candidates = [("baseline", base_map[name])] + [
                (f"trial_{i + 1}", clean_params(p)) for i, p in enumerate(sampled)
            ]

            print(f"\n[{name}] Evaluating baseline + {n_iter} random configs ({n_folds}-fold leakage-safe CV)...")
            trial_rows = []
            best_row = None

            for idx, (tag, params) in enumerate(candidates):
                t_c = time.time()
                metrics = evaluate_candidate(name, params, X_mat, y_arr, folds, all_classes)
                row = {"trial": tag, **metrics, "params": json.dumps(params)}
                trial_rows.append(row)

                if best_row is None or metrics["cv_log_loss_mean"] < best_row["cv_log_loss_mean"]:
                    best_row = row
                    best_params_all[name] = params

                if tag == "baseline" or (idx % 5 == 0) or (idx == len(candidates) - 1):
                    print(
                        f"  [{tag:>8}] log_loss={metrics['cv_log_loss_mean']:.4f} "
                        f"acc={metrics['cv_acc_mean']:.4f} f1={metrics['cv_f1_mean']:.4f} "
                        f"({time.time() - t_c:.1f}s)"
                    )

            trials_df = pd.DataFrame(trial_rows).sort_values("cv_log_loss_mean")
            trials_df.to_csv(res / f"tune_{version}_trials_{name}.csv", index=False)

            base_row = trial_rows[0]
            summary_rows.append({
                "model": name,
                "baseline_log_loss": base_row["cv_log_loss_mean"],
                "tuned_log_loss": best_row["cv_log_loss_mean"],
                "baseline_acc": base_row["cv_acc_mean"],
                "tuned_acc": best_row["cv_acc_mean"],
                "baseline_f1": base_row["cv_f1_mean"],
                "tuned_f1": best_row["cv_f1_mean"],
                "best_trial": best_row["trial"],
                "total_sec": round(time.time() - t0, 1),
            })
            print(
                f"[{name}] DONE in {time.time() - t0:.1f}s | "
                f"log_loss: {base_row['cv_log_loss_mean']:.4f} -> {best_row['cv_log_loss_mean']:.4f} | "
                f"f1: {base_row['cv_f1_mean']:.4f} -> {best_row['cv_f1_mean']:.4f}"
            )
            print(f"[{name}] Best params: {best_params_all[name]}")

        with open(res / f"tune_{version}_best_params.json", "w") as f:
            json.dump(best_params_all, f, indent=2)

        summary_df = pd.DataFrame(summary_rows).round(4)
        summary_df.to_csv(res / f"tune_{version}_summary.csv", index=False)
        print(f"\n--- {version} Summary (TRAIN CV ONLY) ---")
        print(summary_df.to_string(index=False))

    print(f"\nDone. All tuning results saved in {res}/ (test set was NEVER touched).")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--versions", nargs="+", default=["proteincoding"],
                    choices=["allgenes", "proteincoding"])
    ap.add_argument("--models", nargs="+", default=["DT", "RF", "XGB"],
                    choices=["DT", "RF", "XGB"])
    ap.add_argument("--n-iter", type=int, default=20,
                    help="random hyperparameter trials per model")
    ap.add_argument("--folds", type=int, default=5,
                    help="CV folds inside tcga_5cancers_train.pkl")
    ap.add_argument("--no-undersample", action="store_true",
                    help="disable fold-internal undersampling")
    args = ap.parse_args()

    run_tuning(
        versions=args.versions,
        models_to_run=args.models,
        n_iter=args.n_iter,
        n_folds=args.folds,
        undersample=not args.no_undersample,
    )