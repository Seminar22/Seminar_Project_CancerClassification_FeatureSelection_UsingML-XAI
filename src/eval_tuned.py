"""
Final one-shot evaluation: Baseline vs. Tuned models on
  (a) Held-out TCGA Test set (tcga_5cancers_test.pkl)
  (b) Independent external cohort (CPTAC: data/external/cptac_logged.pkl)

Reads the winning hyperparameters directly from experiments/leakage_safe/tuning_results*/
(produced by src/tune_leakage_safe.py). Everything learned (gene filter + undersampling
+ model fit) uses tcga_5cancers_train.pkl ONLY.

Put this file in:  src/eval_tuned.py
Run from the project root (venv active):
    python src\\eval_tuned.py
"""
import argparse
import json
import time
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (accuracy_score, balanced_accuracy_score,
                             confusion_matrix, f1_score, log_loss)
from sklearn.preprocessing import LabelEncoder
from sklearn.tree import DecisionTreeClassifier
from xgboost import XGBClassifier

from baseline import SEED, make_models

warnings.filterwarnings("ignore", message=".*ill-defined.*")

DATA_DIR = Path("experiments/leakage_safe/data")
TRAIN_FILE = DATA_DIR / "tcga_5cancers_train.pkl"
TEST_FILE = DATA_DIR / "tcga_5cancers_test.pkl"
EXTERNAL = Path("data/external/cptac_logged.pkl")
GENE_TYPES = Path("data/raw/gene_types.csv")
QNT_CUT = 0.25


def build_tuned_model(name: str, params: dict):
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


def select_best_trial(tuning_dir: Path, version: str, name: str, select_by: str):
    path = tuning_dir / f"tune_{version}_trials_{name}.csv"
    if not path.exists():
        raise SystemExit(f"Missing tuning file: {path}. Run src\\tune_leakage_safe.py first.")
    df = pd.read_csv(path)
    if select_by == "f1":
        df = df.sort_values(["cv_f1_mean", "cv_log_loss_mean"], ascending=[False, True])
    else:
        df = df.sort_values(["cv_log_loss_mean", "cv_f1_mean"], ascending=[True, False])
    top = df.iloc[0]
    return (
        str(top["trial"]),
        json.loads(top["params"]),
        float(top["cv_f1_mean"]),
        float(top["cv_log_loss_mean"]),
    )


def safe_log_loss(model, X: np.ndarray, y_true: np.ndarray, all_classes: list) -> float:
    proba = np.asarray(model.predict_proba(X))
    if proba.ndim == 2 and proba.shape[1] == len(all_classes):
        return float(log_loss(y_true, proba, labels=all_classes))
    return float("nan")


def run_eval(version: str, select_by: str, undersample: bool):
    tuning_dir = Path("experiments/leakage_safe") / (
        "tuning_results" if undersample else "tuning_results_noundersample"
    )
    out_base = Path("experiments/leakage_safe") / (
        "results_tuned" if undersample else "results_tuned_noundersample"
    )
    out_dir = out_base / f"by_{select_by}"
    out_dir.mkdir(parents=True, exist_ok=True)

    required = [TRAIN_FILE, TEST_FILE, EXTERNAL]
    if version == "proteincoding":
        required.append(GENE_TYPES)
    for f in required:
        if not f.exists():
            raise SystemExit(f"Required file not found: {f}")

    # 1. Load train, held-out test, and external cohort
    train = pd.read_pickle(TRAIN_FILE)
    test = pd.read_pickle(TEST_FILE)
    ext_df = pd.read_pickle(EXTERNAL)

    assert train.index.is_unique and test.index.is_unique and ext_df.index.is_unique
    assert not (set(train.index) & set(test.index)), "TCGA train/test overlap!"
    assert not ((set(train.index) | set(test.index)) & set(ext_df.index)), "TCGA/CPTAC overlap!"
    assert not any(str(i).startswith("TCGA-") for i in ext_df.index), "External set contains TCGA IDs!"

    X_tr_all = train.drop(columns="label")
    X_te_all = test.drop(columns="label")
    ext_all = ext_df.drop(columns="label")
    assert set(X_te_all.columns) == set(X_tr_all.columns), "TCGA train/test gene columns differ!"

    enc = LabelEncoder().fit(train["label"])
    y_tr = pd.Series(enc.transform(train["label"]), index=train.index)
    y_te = pd.Series(enc.transform(test["label"]), index=test.index)
    unknown = set(ext_df["label"]) - set(enc.classes_)
    assert not unknown, f"Unknown external labels: {unknown}"
    y_ext = pd.Series(enc.transform(ext_df["label"]), index=ext_df.index)

    print(f"TCGA train: {len(train)} | TCGA test: {len(test)} | "
          f"CPTAC external: {len(ext_df)} {ext_df['label'].value_counts().to_dict()}")

    # 2. Gene subset + train-only low-expression filter
    cols = list(X_tr_all.columns)
    if version == "proteincoding":
        gt = pd.read_csv(GENE_TYPES, index_col=0)["gene_type"]
        cols = [g for g in cols if gt.get(g) == "protein_coding"]

    X_tr = X_tr_all[cols]
    means = X_tr.mean(axis=0)
    keep = means.index[means > means.quantile(QNT_CUT)]  # learned on TRAIN only
    X_tr = X_tr[keep]
    X_te = X_te_all[keep]

    # 3. Undersample TRAIN only (exact same rule as leakage_safe.py & external_validation.py)
    if undersample:
        n = int(y_tr.value_counts().min())
        sel = pd.concat([
            y_tr[y_tr == c].sample(n=n, random_state=SEED)
            for c in sorted(y_tr.unique())
        ]).index
        Xf, yf = X_tr.loc[sel], y_tr.loc[sel]
    else:
        Xf, yf = X_tr, y_tr

    # 4. Align external genes (nothing learned from external)
    X_ext = ext_all.reindex(columns=keep)
    n_missing = int(X_ext.isna().all(axis=0).sum())
    X_ext = X_ext.fillna(0.0)
    print(f"\n=== {version} (select_by={select_by}, undersample={undersample}) ===")
    print(f"training genes: {len(keep)} | train fit samples: {len(Xf)} | missing in CPTAC: {n_missing}")

    Xf_a = Xf.to_numpy(np.float32)
    yf_a = yf.to_numpy()
    Xte_a = X_te.to_numpy(np.float32)
    yte_a = y_te.to_numpy()
    Xex_a = X_ext.to_numpy(np.float32)
    yex_a = y_ext.to_numpy()

    all_classes = list(range(len(enc.classes_)))
    classes_present = sorted(np.unique(yex_a))
    names_present = [enc.classes_[c] for c in classes_present]

    base_models = make_models()
    summary_rows, per_class_rows = [], []
    chosen_params = {}

    for name in ["DT", "RF", "XGB"]:
        best_trial, best_params, cv_f1, cv_ll = select_best_trial(tuning_dir, version, name, select_by)
        chosen_params[name] = {
            "trial": best_trial,
            "cv_f1_mean": round(cv_f1, 4),
            "cv_log_loss_mean": round(cv_ll, 4),
            "params": best_params,
        }
        print(f"\n[{name}] Selected tuned config -> {best_trial} (CV F1={cv_f1:.4f}, CV log_loss={cv_ll:.4f})")
        print(f"      Params: {best_params}")

        base_m = clone(base_models[name])
        if name == "XGB":
            # Identical trees & class predictions to multi:softmax, but exposes 2D probabilities for log_loss
            base_m.set_params(objective="multi:softprob", eval_metric="mlogloss")

        variants = [
            ("baseline", "baseline", base_m),
            ("tuned", best_trial, build_tuned_model(name, best_params)),
        ]

        for variant, trial_tag, model in variants:
            t0 = time.time()
            model.fit(Xf_a, yf_a)
            fit_sec = time.time() - t0

            p_te = model.predict(Xte_a)
            p_ex = model.predict(Xex_a)

            te_ll = safe_log_loss(model, Xte_a, yte_a, all_classes)
            ex_ll = safe_log_loss(model, Xex_a, yex_a, all_classes)

            row = {
                "model": name,
                "variant": variant,
                "trial": trial_tag,
                "tcga_acc": accuracy_score(yte_a, p_te),
                "tcga_bal_acc": balanced_accuracy_score(yte_a, p_te),
                "tcga_f1": f1_score(yte_a, p_te, average="macro", zero_division=0),
                "tcga_log_loss": te_ll,
                "cptac_acc": accuracy_score(yex_a, p_ex),
                "cptac_bal_acc": balanced_accuracy_score(yex_a, p_ex),
                "cptac_f1": f1_score(yex_a, p_ex, labels=classes_present, average="macro", zero_division=0),
                "cptac_log_loss": ex_ll,
                "fit_sec": round(fit_sec, 1),
            }
            summary_rows.append(row)

            pc_row = {"model": name, "variant": variant}
            for c, cname in zip(classes_present, names_present):
                pc_row[f"recall_{cname}"] = float(np.mean(p_ex[yex_a == c] == c))
            per_class_rows.append(pc_row)

            pd.DataFrame(
                confusion_matrix(yte_a, p_te, labels=all_classes),
                index=enc.classes_, columns=enc.classes_,
            ).to_csv(out_dir / f"tcga_{version}_{variant}_cm_{name}.csv")

            pd.DataFrame(
                confusion_matrix(yex_a, p_ex, labels=all_classes)[classes_present],
                index=names_present, columns=enc.classes_,
            ).to_csv(out_dir / f"cptac_{version}_{variant}_cm_{name}.csv")

    summary_df = pd.DataFrame(summary_rows).round(4)
    per_class_df = pd.DataFrame(per_class_rows).round(4)

    summary_df.to_csv(out_dir / f"comparison_{version}_summary.csv", index=False)
    per_class_df.to_csv(out_dir / f"comparison_{version}_cptac_per_class.csv", index=False)
    with open(out_dir / f"selected_params_{version}.json", "w") as f:
        json.dump(chosen_params, f, indent=2)

    print("\n================ BASELINE vs TUNED: TCGA TEST (601) ================")
    print(summary_df[["model", "variant", "trial", "tcga_acc", "tcga_bal_acc", "tcga_f1", "tcga_log_loss", "fit_sec"]].to_string(index=False))

    print("\n================ BASELINE vs TUNED: CPTAC EXTERNAL (537) ================")
    print(summary_df[["model", "variant", "trial", "cptac_acc", "cptac_bal_acc", "cptac_f1", "cptac_log_loss"]].to_string(index=False))

    print("\n================ CPTAC PER-CLASS RECALL ================")
    print(per_class_df.to_string(index=False))

    print(f"\nDone. All comparison files saved in {out_dir}/")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--version", default="proteincoding", choices=["allgenes", "proteincoding"])
    ap.add_argument("--select-by", default="f1", choices=["f1", "log_loss"],
                    help="criterion to pick best trial from tuning CSVs (default: f1)")
    ap.add_argument("--no-undersample", action="store_true",
                    help="disable train undersampling")
    args = ap.parse_args()
    run_eval(version=args.version, select_by=args.select_by, undersample=not args.no_undersample)


if __name__ == "__main__":
    main()