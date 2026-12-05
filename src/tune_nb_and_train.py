"""
Naive Bayes tuning (leakage-safe) + final training/evaluation of all models, in ONE script.

What it does
    1. Loads TCGA train / TCGA test / CPTAC (same files and same rules as eval_tuned.py).
    2. Uses all genes of the chosen --version (proteincoding / allgenes) that survive the
       train-only low-expression filter.
    3. TUNES Gaussian NB (var_smoothing) and Bernoulli NB (alpha + binarization threshold) with
       stratified K-fold CV on TCGA TRAIN ONLY. Inside every fold the gene filter, the undersampling
       and the Bernoulli thresholds are learned on the fold's training part only.
       The scikit-learn defaults are always trial 0, so you can see "default vs tuned".
       Best config = highest CV macro-F1, ties broken by lowest CV log-loss (same rule as eval_tuned.py).
    4. Trains on the full (filtered + undersampled) TCGA train:
           DT (tuned), RF (tuned)  <- params read from selected_params_<version>.json
           XGB (baseline)          <- make_models() of baseline.py
           GaussianNB / BernoulliNB, default and tuned
    5. Scores TCGA test and CPTAC ONCE and saves tables.   CPTAC never influences any choice.

Put this file in:  src/tune_nb_and_train.py   (next to baseline.py, it imports make_models from it)
Run from the project root:
    python src\\tune_nb_and_train.py                       # protein-coding genes (default)
    python src\\tune_nb_and_train.py --version allgenes
    python src\\tune_nb_and_train.py --folds 5             # faster CV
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
                             confusion_matrix, f1_score, log_loss,
                             precision_score, recall_score)
from sklearn.model_selection import StratifiedKFold
from sklearn.naive_bayes import BernoulliNB, GaussianNB
from sklearn.preprocessing import LabelEncoder
from sklearn.tree import DecisionTreeClassifier
from xgboost import XGBClassifier

from baseline import SEED, make_models

warnings.filterwarnings("ignore", message=".*ill-defined.*")

QNT_CUT = 0.25
DATA_DIR = Path("experiments/leakage_safe/data")
GENE_TYPES = Path("data/raw/gene_types.csv")

# ---------------------------------------------------------------- search spaces
GAUSS_VAR_SMOOTHING = [1e-12, 1e-11, 1e-10, 1e-9, 1e-8, 1e-7, 1e-6, 1e-5, 1e-4, 1e-3, 1e-2, 1e-1]
BERN_ALPHA = [1e-3, 1e-2, 0.1, 0.5, 1.0, 2.0, 5.0, 10.0]
BERN_THRESHOLDS = ["zero", "median", "mean", "q75"]   # "zero" = scikit-learn default (x > 0)


# ---------------------------------------------------------------- helpers
def undersample(X: pd.DataFrame, y: np.ndarray):
    """Same rule as the other scripts: every class cut to the smallest class, seed 42."""
    ys = pd.Series(y, index=X.index)
    n = int(ys.value_counts().min())
    idx = pd.concat([ys[ys == c].sample(n=n, random_state=SEED) for c in sorted(ys.unique())]).index
    return X.loc[idx], ys.loc[idx].to_numpy()


def fit_gene_filter(X: pd.DataFrame):
    """Low-expression filter learned on X (train part only)."""
    means = X.mean(axis=0)
    return list(means.index[means > means.quantile(QNT_CUT)])


def thresholds(X: np.ndarray, kind: str):
    """Per-gene binarization threshold, learned from the (training) matrix only."""
    if kind == "zero":
        return np.zeros(X.shape[1], dtype=np.float32)
    if kind == "median":
        return np.median(X, axis=0)
    if kind == "mean":
        return X.mean(axis=0)
    if kind == "q75":
        return np.quantile(X, 0.75, axis=0)
    raise ValueError(kind)


def binarize(X: np.ndarray, thr: np.ndarray) -> np.ndarray:
    return (X > thr).astype(np.uint8)


def safe_log_loss(model, X, y, classes):
    proba = np.asarray(model.predict_proba(X))
    if proba.ndim == 2 and proba.shape[1] == len(classes):
        return float(log_loss(y, proba, labels=classes))
    return float("nan")


def fp_stats(cm: np.ndarray, labels: list):
    """Per-class false positives and false-positive rate from a confusion matrix
    (rows = true class, columns = predicted class), for the classes in `labels` only."""
    total = cm.sum()
    out = {}
    for c in labels:
        tp = cm[c, c]
        fp = cm[:, c].sum() - tp          # predicted c, but really another class
        fn = cm[c, :].sum() - tp
        tn = total - tp - fp - fn
        out[c] = (int(fp), float(fp / (fp + tn)) if (fp + tn) else 0.0)
    return out


def build_tuned_model(name: str, params: dict):
    if name == "DT":
        return DecisionTreeClassifier(random_state=SEED, **params)
    if name == "RF":
        return RandomForestClassifier(random_state=SEED, n_jobs=-1, **params)
    raise ValueError(name)


# ---------------------------------------------------------------- tuning
def tune_nb(X: pd.DataFrame, y: np.ndarray, folds: int, classes: list):
    """CV tuning on TRAIN only. Returns (gauss_trials_df, bern_trials_df)."""
    skf = StratifiedKFold(n_splits=folds, shuffle=True, random_state=SEED)
    fold_data = []
    for tr, va in skf.split(X, y):
        Xtr, ytr = X.iloc[tr], y[tr]
        keep = fit_gene_filter(Xtr)              # learned on the training fold only
        Xtr_u, ytr_u = undersample(Xtr[keep], ytr)         # training fold only
        Xtr_a = Xtr_u.to_numpy(np.float32)
        Xva_a = X.iloc[va][keep].to_numpy(np.float32)
        fold_data.append((Xtr_a, ytr_u, Xva_a, y[va]))
    print(f"  CV folds: {folds} | genes per fold ~ {fold_data[0][0].shape[1]}")

    def score(make_model, prep):
        f1s, accs, lls = [], [], []
        for Xtr_a, ytr_u, Xva_a, yva in fold_data:
            Atr, Ava = prep(Xtr_a, Xva_a)
            m = make_model().fit(Atr, ytr_u)
            p = m.predict(Ava)
            f1s.append(f1_score(yva, p, average="macro", zero_division=0))
            accs.append(accuracy_score(yva, p))
            lls.append(safe_log_loss(m, Ava, yva, classes))
        return (float(np.mean(f1s)), float(np.std(f1s)),
                float(np.mean(accs)), float(np.nanmean(lls)))

    # Gaussian NB
    g_rows = []
    for vs in GAUSS_VAR_SMOOTHING:
        f1m, f1s, acc, ll = score(lambda vs=vs: GaussianNB(var_smoothing=vs), lambda a, b: (a, b))
        g_rows.append({"var_smoothing": vs, "is_default": vs == 1e-9,
                       "cv_f1_mean": f1m, "cv_f1_std": f1s, "cv_acc_mean": acc, "cv_log_loss_mean": ll})
        print(f"  GaussianNB var_smoothing={vs:<8g} F1={f1m:.4f}  logloss={ll:.4f}")
    g_df = pd.DataFrame(g_rows)

    # Bernoulli NB (binarization is done by us, thresholds learned on the training fold)
    b_rows = []
    for kind in BERN_THRESHOLDS:
        def prep(a, b, kind=kind):
            thr = thresholds(a, kind)
            return binarize(a, thr), binarize(b, thr)
        for alpha in BERN_ALPHA:
            f1m, f1s, acc, ll = score(lambda alpha=alpha: BernoulliNB(alpha=alpha, binarize=None), prep)
            b_rows.append({"threshold": kind, "alpha": alpha,
                           "is_default": kind == "zero" and alpha == 1.0,
                           "cv_f1_mean": f1m, "cv_f1_std": f1s, "cv_acc_mean": acc,
                           "cv_log_loss_mean": ll})
            print(f"  BernoulliNB threshold={kind:<6} alpha={alpha:<6g} F1={f1m:.4f}  logloss={ll:.4f}")
    b_df = pd.DataFrame(b_rows)
    return g_df, b_df


def pick_best(df: pd.DataFrame):
    d = df.assign(_f1=df["cv_f1_mean"].round(4)).sort_values(
        ["_f1", "cv_log_loss_mean"], ascending=[False, True])
    return d.iloc[0].drop("_f1")


# ---------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--version", default="proteincoding", choices=["allgenes", "proteincoding"])
    ap.add_argument("--folds", type=int, default=10)
    ap.add_argument("--train", default=str(DATA_DIR / "tcga_5cancers_train.pkl"))
    ap.add_argument("--test", default=str(DATA_DIR / "tcga_5cancers_test.pkl"))
    ap.add_argument("--external", default="data/external/cptac_logged.pkl")
    ap.add_argument("--params-json",
                    default="experiments/leakage_safe/results_tuned/by_f1/selected_params_proteincoding.json",
                    help="tuned DT/RF params (written by eval_tuned.py)")
    ap.add_argument("--out", default="experiments/leakage_safe/results_nb")
    ap.add_argument("--tag", default=None, help="name used in the output files")
    args = ap.parse_args()

    tag = args.tag or f"{args.version}_allfiltered"
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    # 1. load
    train = pd.read_pickle(args.train)
    test = pd.read_pickle(args.test)
    ext_df = pd.read_pickle(args.external)
    assert not (set(train.index) & set(test.index)), "TCGA train/test overlap!"
    assert not ((set(train.index) | set(test.index)) & set(ext_df.index)), "TCGA/CPTAC overlap!"

    X_tr_all = train.drop(columns="label")
    X_te_all = test.drop(columns="label")
    ext_all = ext_df.drop(columns="label")
    cols = list(X_tr_all.columns)
    if args.version == "proteincoding":
        gt = pd.read_csv(GENE_TYPES, index_col=0)["gene_type"]
        cols = [g for g in cols if gt.get(g) == "protein_coding"]
    X_tr_all = X_tr_all[cols]

    enc = LabelEncoder().fit(train["label"])
    y_tr = enc.transform(train["label"])
    y_te = enc.transform(test["label"])
    assert not (set(ext_df["label"]) - set(enc.classes_)), "unknown external labels"
    y_ex = enc.transform(ext_df["label"])
    classes = list(range(len(enc.classes_)))

    print(f"TCGA train {len(train)} | TCGA test {len(test)} | CPTAC {len(ext_df)}")

    # 2. tune NB on TRAIN only
    print("\n=== Tuning Naive Bayes (CV on TCGA train only) ===")
    t0 = time.time()
    g_df, b_df = tune_nb(X_tr_all, y_tr, args.folds, classes)
    g_df.to_csv(out / f"nb_tuning_gaussian_{tag}.csv", index=False)
    b_df.to_csv(out / f"nb_tuning_bernoulli_{tag}.csv", index=False)
    g_best, b_best = pick_best(g_df), pick_best(b_df)
    print(f"\nTuning time: {time.time() - t0:.0f}s")
    print(f"Best GaussianNB : var_smoothing={g_best['var_smoothing']:g} "
          f"(CV F1={g_best['cv_f1_mean']:.4f}, logloss={g_best['cv_log_loss_mean']:.4f})")
    print(f"Best BernoulliNB: threshold={b_best['threshold']} alpha={b_best['alpha']:g} "
          f"(CV F1={b_best['cv_f1_mean']:.4f}, logloss={b_best['cv_log_loss_mean']:.4f})")
    best = {
        "GaussianNB": {"var_smoothing": float(g_best["var_smoothing"]),
                       "cv_f1_mean": round(float(g_best["cv_f1_mean"]), 4),
                       "cv_log_loss_mean": round(float(g_best["cv_log_loss_mean"]), 4)},
        "BernoulliNB": {"alpha": float(b_best["alpha"]), "threshold": str(b_best["threshold"]),
                        "cv_f1_mean": round(float(b_best["cv_f1_mean"]), 4),
                        "cv_log_loss_mean": round(float(b_best["cv_log_loss_mean"]), 4)},
    }
    with open(out / f"nb_best_params_{tag}.json", "w") as f:
        json.dump(best, f, indent=2)

    # 3. final data: gene filter + undersampling learned on the FULL train, nothing from test/CPTAC
    keep = fit_gene_filter(X_tr_all)
    Xf, yf = undersample(X_tr_all[keep], y_tr)
    Xf_a = Xf.to_numpy(np.float32)
    Xte_a = X_te_all.reindex(columns=keep).to_numpy(np.float32)
    ext_r = ext_all.reindex(columns=keep)
    n_missing = int(ext_r.isna().all(axis=0).sum())
    Xex_a = ext_r.fillna(0.0).to_numpy(np.float32)
    print(f"\nFinal training: {len(keep)} genes | {len(Xf_a)} samples | genes missing in CPTAC: {n_missing}")

    def bin_view(kind):
        thr = thresholds(Xf_a, kind)
        return binarize(Xf_a, thr), binarize(Xte_a, thr), binarize(Xex_a, thr)

    cont = (Xf_a, Xte_a, Xex_a)
    bern_default = bin_view("zero")
    bern_tuned = bin_view(best["BernoulliNB"]["threshold"])

    # 4. models: DT/RF tuned, XGB baseline, NB default + tuned
    with open(args.params_json) as f:
        sel_params = json.load(f)
    xgb = make_models()["XGB"]
    xgb.set_params(objective="multi:softprob", eval_metric="mlogloss")
    models = [
        ("DT (tuned)", build_tuned_model("DT", sel_params["DT"]["params"]), cont),
        ("RF (tuned)", build_tuned_model("RF", sel_params["RF"]["params"]), cont),
        ("XGB (baseline)", xgb, cont),
        ("GaussianNB (default)", GaussianNB(), cont),
        ("GaussianNB (tuned)", GaussianNB(var_smoothing=best["GaussianNB"]["var_smoothing"]), cont),
        ("BernoulliNB (default)", BernoulliNB(binarize=None), bern_default),
        ("BernoulliNB (tuned)", BernoulliNB(alpha=best["BernoulliNB"]["alpha"], binarize=None), bern_tuned),
    ]

    classes_present = sorted(np.unique(y_ex))
    rows, fp_rows = [], []
    for name, model, (A_tr, A_te, A_ex) in models:
        t0 = time.time()
        model.fit(A_tr, yf)
        fit_sec = time.time() - t0
        row = {"model": name, "genes": len(keep), "fit_sec": round(fit_sec, 1)}
        for split, A, y in (("tcga", A_te, y_te), ("cptac", A_ex, y_ex)):
            p = model.predict(A)
            lab = classes_present if split == "cptac" else classes
            cm = confusion_matrix(y, p, labels=classes)
            fps = fp_stats(cm, lab)
            row[f"{split}_acc"] = accuracy_score(y, p)
            row[f"{split}_precision"] = precision_score(y, p, labels=lab, average="macro", zero_division=0)
            row[f"{split}_recall"] = recall_score(y, p, labels=lab, average="macro", zero_division=0)
            row[f"{split}_f1"] = f1_score(y, p, labels=lab, average="macro", zero_division=0)
            row[f"{split}_fpr"] = float(np.mean([v[1] for v in fps.values()]))   # macro false-positive rate
            row[f"{split}_log_loss"] = safe_log_loss(model, A, y, classes)
            for c, (fp, fpr) in fps.items():
                fp_rows.append({"model": name, "split": split, "class": enc.classes_[c],
                                "false_positives": fp, "fpr": round(fpr, 4)})
            safe = name.replace(" ", "_").replace("(", "").replace(")", "")
            pd.DataFrame(cm, index=enc.classes_, columns=enc.classes_).to_csv(
                out / f"cm_{split}_{tag}_{safe}.csv")
        rows.append(row)

    fp_df = pd.DataFrame(fp_rows)
    fp_df.to_csv(out / f"false_positives_per_class_{tag}.csv", index=False)
    summary = pd.DataFrame(rows).round(4)
    summary.to_csv(out / f"final_summary_{tag}.csv", index=False)
    pd.Series(keep, name="gene").to_csv(out / f"genes_used_{tag}.csv", index=False)
    print("\n================ FINAL (TCGA test + CPTAC, scored once) ================")
    print("(precision / recall / F1 / FPR are macro averages over the classes; FPR = false-positive rate)")
    for split in ("tcga", "cptac"):
        cols_ = ["model"] + [f"{split}_{m}" for m in ("acc", "precision", "recall", "f1", "fpr")]
        print(f"\n--- {split.upper()} ---")
        print(summary[cols_].to_string(index=False))
        piv = fp_df[fp_df.split == split].pivot(index="model", columns="class", values="false_positives")
        print(f"\nFalse positives per class ({split.upper()}):")
        print(piv.to_string())
    print(f"\nSaved to {out}/  (tag = {tag})")


if __name__ == "__main__":
    main()