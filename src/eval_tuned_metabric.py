"""
External test on METABRIC (RNA-seq -> Microarray): Baseline vs. Tuned models.
Strictly leakage-safe: uses tcga_5cancers_train.pkl ONLY (train-only gene filter +
train-only undersampling) and loads the tuned configs selected on train CV.

Put this file in:  src/eval_tuned_metabric.py
Run from the project root (venv active):
    python src\\eval_tuned_metabric.py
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
from sklearn.preprocessing import LabelEncoder
from sklearn.tree import DecisionTreeClassifier
from xgboost import XGBClassifier

from baseline import SEED, make_models

warnings.filterwarnings("ignore", message=".*ill-defined.*")

DATA_DIR = Path("experiments/leakage_safe/data")
TRAIN_FILE = DATA_DIR / "tcga_5cancers_train.pkl"
GENE_TYPES = Path("data/raw/gene_types.csv")
METABRIC_PATH = Path("experiments/paper_baseline/data/metabric_pam50.csv")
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
    return str(top["trial"]), json.loads(top["params"])


def row_zscore(arr: np.ndarray) -> np.ndarray:
    """Per-sample Z-score normalization (computed independently per patient, zero leakage)."""
    mean = arr.mean(axis=1, keepdims=True)
    std = arr.std(axis=1, keepdims=True) + 1e-8
    return (arr - mean) / std


def evaluate_mode(mode_name: str, X_tr: np.ndarray, y_tr: np.ndarray,
                  X_te: np.ndarray, test_index, subtypes: pd.Series,
                  enc: LabelEncoder, brca_label: str, brca_id: int,
                  tuned_configs: dict, out_dir: Path):
    print(f"\n{'=' * 72}\nMODE: {mode_name}\n{'=' * 72}")
    base_models = make_models()
    summary_rows = []
    subtype_rows = []

    for name in ["DT", "RF", "XGB"]:
        best_trial, best_params = tuned_configs[name]

        base_m = clone(base_models[name])
        if name == "XGB":
            base_m.set_params(objective="multi:softprob", eval_metric="mlogloss")

        variants = [
            ("baseline", "baseline", base_m),
            ("tuned", best_trial, build_tuned_model(name, best_params)),
        ]

        for variant, trial_tag, model in variants:
            t0 = time.time()
            model.fit(X_tr, y_tr)
            fit_sec = time.time() - t0

            pred_ids = model.predict(X_te)
            proba = np.asarray(model.predict_proba(X_te))
            p_brca = proba[:, brca_id]

            brca_acc = float(np.mean(pred_ids == brca_id))
            correct = int(np.sum(pred_ids == brca_id))
            brca_ll = float(-np.mean(np.log(np.clip(p_brca, 1e-15, 1.0))))
            mean_p_brca = float(np.mean(p_brca))

            pred_labels = pd.Series(enc.inverse_transform(pred_ids), index=test_index, name="predicted")

            summary_rows.append({
                "mode": mode_name,
                "model": name,
                "variant": variant,
                "trial": trial_tag,
                "brca_acc": brca_acc,
                "correct": correct,
                "total": len(pred_ids),
                "mean_p_brca": mean_p_brca,
                "brca_log_loss": brca_ll,
                "fit_sec": round(fit_sec, 1),
            })

            breakdown = pd.crosstab(subtypes, pred_labels)
            breakdown["BRCA_Acc"] = (breakdown.get(brca_label, 0) / breakdown.sum(axis=1)).round(4)
            breakdown.to_csv(out_dir / f"metabric_{mode_name}_{variant}_breakdown_{name}.csv")

            st_row = {"mode": mode_name, "model": name, "variant": variant}
            for st_name, st_acc in breakdown["BRCA_Acc"].items():
                st_row[str(st_name)] = float(st_acc)
            subtype_rows.append(st_row)

            print(
                f"[{name} | {variant:<8}] acc={brca_acc:.4f} ({correct}/{len(pred_ids)}) | "
                f"mean_P(BRCA)={mean_p_brca:.4f} | log_loss={brca_ll:.4f} | "
                f"dist={pred_labels.value_counts().to_dict()} ({fit_sec:.1f}s)"
            )

    return summary_rows, subtype_rows


def run_eval(version: str, select_by: str, undersample: bool):
    tuning_dir = Path("experiments/leakage_safe") / (
        "tuning_results" if undersample else "tuning_results_noundersample"
    )
    out_dir = Path("experiments/leakage_safe") / (
        "results_tuned_metabric" if undersample else "results_tuned_metabric_noundersample"
    ) / f"by_{select_by}"
    out_dir.mkdir(parents=True, exist_ok=True)

    for f in (TRAIN_FILE, METABRIC_PATH):
        if not f.exists():
            raise SystemExit(f"Required file not found: {f}")

    # 1. Load TCGA TRAIN ONLY + METABRIC external test
    print(f"Loading TCGA TRAIN only: {TRAIN_FILE}")
    train = pd.read_pickle(TRAIN_FILE)
    assert train.index.is_unique

    print(f"Loading METABRIC (External Test ONLY): {METABRIC_PATH}")
    metabric = pd.read_csv(METABRIC_PATH, index_col=0)

    X_tr_all = train.drop(columns="label")
    enc = LabelEncoder().fit(train["label"])
    y_tr = pd.Series(enc.transform(train["label"]), index=train.index)

    brca_candidates = [c for c in enc.classes_ if "BRCA" in str(c).upper()]
    if not brca_candidates:
        raise ValueError(f"BRCA class not found in TCGA classes: {list(enc.classes_)}")
    brca_label = brca_candidates[0]
    brca_id = int(enc.transform([brca_label])[0])

    # 2. Gene subset + train-only low-expression filter
    cols = list(X_tr_all.columns)
    if version == "proteincoding":
        gt = pd.read_csv(GENE_TYPES, index_col=0)["gene_type"]
        cols = [g for g in cols if gt.get(g) == "protein_coding"]

    X_tr = X_tr_all[cols]
    means = X_tr.mean(axis=0)
    keep = means.index[means > means.quantile(QNT_CUT)]  # learned on TRAIN only

    # 3. Intersect train-filtered genes with genes measured on METABRIC microarray
    meta_genes = set(metabric.columns) - {"label"}
    common_genes = sorted(set(keep) & meta_genes)
    print(f"TCGA train-kept genes: {len(keep)} | METABRIC genes: {len(meta_genes)} | Common: {len(common_genes)}")
    if len(common_genes) == 0:
        print("Sample TCGA genes:", list(keep)[:5])
        print("Sample METABRIC genes:", list(meta_genes)[:5])
        raise SystemExit("No overlapping gene names between TCGA train and METABRIC!")

    # 4. Undersample TRAIN only
    if undersample:
        n = int(y_tr.value_counts().min())
        sel = pd.concat([
            y_tr[y_tr == c].sample(n=n, random_state=SEED)
            for c in sorted(y_tr.unique())
        ]).index
        Xf, yf = X_tr.loc[sel, common_genes], y_tr.loc[sel]
    else:
        Xf, yf = X_tr[common_genes], y_tr

    X_meta = metabric[common_genes]
    subtypes = metabric["label"].fillna("Unknown").rename("PAM50_Subtype")

    if X_meta.isna().any().any():
        n_na = int(X_meta.isna().sum().sum())
        print(f"WARNING: {n_na} NaN values found in METABRIC; filling with 0.0.")
        X_meta = X_meta.fillna(0.0)

    Xf_raw = Xf.to_numpy(dtype=np.float32)
    yf_arr = yf.to_numpy()
    X_meta_raw = X_meta.to_numpy(dtype=np.float32)

    print(f"Train fit samples: {Xf_raw.shape} | METABRIC samples: {X_meta_raw.shape}")
    print(f"METABRIC PAM50 counts: {subtypes.value_counts().to_dict()}")

    tuned_configs = {
        name: select_best_trial(tuning_dir, version, name, select_by)
        for name in ["DT", "RF", "XGB"]
    }

    all_summary, all_subtypes = [], []

    # Mode 1: Raw expression scales
    s_raw, st_raw = evaluate_mode(
        "raw", Xf_raw, yf_arr, X_meta_raw, X_meta.index, subtypes,
        enc, brca_label, brca_id, tuned_configs, out_dir
    )
    all_summary += s_raw
    all_subtypes += st_raw

    # Mode 2: Per-sample Z-score normalization (RNA-seq <-> Microarray alignment)
    s_zs, st_zs = evaluate_mode(
        "zscore_per_sample", row_zscore(Xf_raw), yf_arr, row_zscore(X_meta_raw),
        X_meta.index, subtypes, enc, brca_label, brca_id, tuned_configs, out_dir
    )
    all_summary += s_zs
    all_subtypes += st_zs

    summary_df = pd.DataFrame(all_summary).round(4)
    subtypes_df = pd.DataFrame(all_subtypes).round(4)

    summary_df.to_csv(out_dir / f"metabric_{version}_summary.csv", index=False)
    subtypes_df.to_csv(out_dir / f"metabric_{version}_subtypes.csv", index=False)

    print("\n================ METABRIC SUMMARY (BASELINE vs TUNED) ================")
    print(summary_df[["mode", "model", "variant", "brca_acc", "correct", "total", "mean_p_brca", "brca_log_loss"]].to_string(index=False))

    print("\n================ PAM50 SUBTYPE ACCURACY (zscore_per_sample) ================")
    print(subtypes_df[subtypes_df["mode"] == "zscore_per_sample"].drop(columns="mode").to_string(index=False))

    print(f"\nDone. Results saved in {out_dir}/")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--version", default="proteincoding", choices=["allgenes", "proteincoding"])
    ap.add_argument("--select-by", default="f1", choices=["f1", "log_loss"])
    ap.add_argument("--no-undersample", action="store_true")
    args = ap.parse_args()
    run_eval(version=args.version, select_by=args.select_by, undersample=not args.no_undersample)


if __name__ == "__main__":
    main()