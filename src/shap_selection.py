"""
SHAP feature selection (leakage-safe) for the 5 cancer types (BRCA, COAD, LUAD, OV, THCA).

Question: if we keep only the top-k genes ranked by SHAP, how much accuracy do we keep,
and are the selected genes stable?

Everything that LEARNS (filter, undersampling, SHAP ranking, choice of genes) uses the TRAIN file only.
The TEST file is only column-selected with the gene list learned from train, and scored once.
Steps 1-3 are the same as leakage_safe.py (same seed -> same genes kept, same undersampled samples).

    1. gene subset (allgenes / proteincoding) + low-expression filter learned on train
    2. undersample train to its smallest class (skip with --no-undersample)
    3. SHAP ranking on the whole train set:
           fit the selector model (XGB by default) -> TreeExplainer -> mean(|SHAP|) per gene and class
           global importance = sum over the classes of the mean |SHAP|  (same as shap.summary_plot bar)
    4. NESTED 10-fold CV: inside every fold the ranking is recomputed on the fold's training part only,
       then the top-k genes are evaluated on the fold's held-out part.
       (Ranking the genes on the whole train set and then cross-validating on that same train set
        would give an optimistic CV, because the held-out samples helped choose the genes.)
    5. final: top-k genes from step 3 -> fit on train -> score the test file, ONCE per (selector, k, model)
       Choose k from the CV columns, not from the test columns.

The selected genes are scored with all 3 models of baseline.py (DT, RF, XGB), so you can see whether a
gene list found with one model works for the others.

Notes
    * Trees of depth 3 only use a limited number of genes, all the other genes get a SHAP value of exactly 0.
      If k is larger than the number of genes with SHAP > 0, only those genes are kept
      (the column n_selected says how many were really used). DT as selector uses <= 4 genes.
    * Highly correlated genes split their importance in an unstable way (see gene_correlation.py).
      stability.csv (mean Jaccard overlap of the top-k lists between CV folds) measures this.

Put this file in:  src/shap_selection.py   (next to src/baseline.py, it imports from it)
Needs:  pip install shap
Run from the project root (after split_data.py; leakage_safe.py is only needed for the all-genes reference):
    python src\\shap_selection.py
    python src\\shap_selection.py --versions allgenes --selectors XGB RF --k 10 25 50 100
    python src\\shap_selection.py --skip-cv                  # ranking + test only (fast)
    python src\\shap_selection.py --no-undersample           # natural (imbalanced) train set
    python src\\shap_selection.py --shap-samples 500         # explain a random subset (faster, e.g. for RF)

Output (experiments/leakage_safe/shap_selection/  or  .../shap_selection_noundersample/):
    <version>_<selector>_shap_ranking.csv    genes with SHAP > 0: rank, global SHAP, SHAP per class, main class
    <version>_<selector>_test.csv            test metrics for every k and model
    <version>_<selector>_cv.csv              nested-CV mean/std for every k and model
    <version>_<selector>_cv_folds.csv        the same, one row per fold
    <version>_<selector>_stability.csv       mean Jaccard overlap of the top-k lists across folds
    <version>_<selector>_top_genes.png       top-20 genes, bar split by cancer type
    <version>_<selector>_accuracy_vs_k.png   CV and test accuracy vs number of genes
"""
import argparse
import itertools
import time
from pathlib import Path

import matplotlib

matplotlib.use("Agg")  # save to files, no window needed
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.ticker import NullFormatter
from sklearn.base import clone
from sklearn.metrics import (accuracy_score, balanced_accuracy_score, f1_score,
                             precision_score, recall_score)
from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import LabelEncoder

try:
    import shap
except ImportError:
    raise SystemExit("The 'shap' package is missing. Install it with:  pip install shap")

from baseline import N_FOLDS, SEED, make_models

BASE = Path("experiments/leakage_safe")
DATA_DIR = BASE / "data"
TRAIN_FILE = DATA_DIR / "tcga_5cancers_train.pkl"
TEST_FILE = DATA_DIR / "tcga_5cancers_test.pkl"
UNLABELED_TEST_FILE = DATA_DIR / "tcga_5cancers_test_unlabeled.pkl"
ANSWER_KEY_FILE = DATA_DIR / "tcga_5cancers_test_answer_key.csv"
GENE_TYPES = Path("data/raw/gene_types.csv")
QNT_CUT = 0.25
DEFAULT_K = [10, 20, 50, 100, 200]
METRICS = ["accuracy", "balanced_accuracy", "precision_macro", "recall_macro", "f1_macro"]


# ------------------------------------------------------------------ data (same as leakage_safe.py)
def load_data(unlabeled: bool = False):
    if not TRAIN_FILE.exists():
        raise SystemExit(f"{TRAIN_FILE} not found. Run prepare_logged.py and split_data.py first.")
    print(f"Loading train: {TRAIN_FILE} ...")
    train = pd.read_pickle(TRAIN_FILE)
    assert train.index.is_unique
    X_tr = train.drop(columns="label")
    enc = LabelEncoder().fit(train["label"])
    y_tr = pd.Series(enc.transform(train["label"]), index=train.index)

    if unlabeled:
        for f in (UNLABELED_TEST_FILE, ANSWER_KEY_FILE):
            if not f.exists():
                raise SystemExit(f"{f} not found. Run src\\make_unlabeled_test.py first.")
        print(f"Loading UNLABELED test: {UNLABELED_TEST_FILE} ...")
        X_te = pd.read_pickle(UNLABELED_TEST_FILE)
        assert X_te.index.is_unique
        assert "label" not in X_te.columns, "unlabeled test file must not contain a 'label' column!"
        assert set(X_te.columns) == set(X_tr.columns), "train/test gene columns differ"
        key = pd.read_csv(ANSWER_KEY_FILE).set_index("sample_id").loc[X_te.index]
        assert not set(train.index) & set(key["original_sample_id"]), "train/test overlap!"
        y_te = pd.Series(enc.transform(key["label"]), index=X_te.index)
        print(f"train: {X_tr.shape[0]} samples {y_tr.value_counts().sort_index().to_dict()} | "
              f"test (unlabeled, key loaded for scoring): {X_te.shape[0]} samples | "
              f"classes: {list(enc.classes_)}")
    else:
        if not TEST_FILE.exists():
            raise SystemExit(f"{TEST_FILE} not found. Run prepare_logged.py and split_data.py first.")
        print(f"Loading test : {TEST_FILE} ...")
        test = pd.read_pickle(TEST_FILE)
        assert test.index.is_unique
        assert not set(train.index) & set(test.index), "train/test overlap!"
        X_te = test.drop(columns="label")
        assert set(X_te.columns) == set(X_tr.columns), "train/test gene columns differ"
        y_te = pd.Series(enc.transform(test["label"]), index=test.index)
        print(f"train: {X_tr.shape[0]} samples {y_tr.value_counts().sort_index().to_dict()} | "
              f"test: {X_te.shape[0]} samples {y_te.value_counts().sort_index().to_dict()} | "
              f"classes: {list(enc.classes_)}")
    return X_tr, y_tr, X_te, y_te, enc


def prepare_version(version, X_tr_all, y_tr, X_te_all, undersample):
    """Gene subset + train-only filter + (optional) undersampling. Returns numpy arrays."""
    cols = list(X_tr_all.columns)
    if version == "proteincoding":
        gt = pd.read_csv(GENE_TYPES, index_col=0)["gene_type"]
        cols = [g for g in cols if gt.get(g) == "protein_coding"]
    print("genes before filter:", len(cols))

    X_tr = X_tr_all[cols]
    means = X_tr.mean(axis=0)
    keep = means.index[means > means.quantile(QNT_CUT)]  # learned on the TRAIN file only
    X_tr = X_tr[keep]
    X_te = X_te_all[keep]  # test: only the columns, nothing is learned from it
    print("genes after train-only filter:", len(keep))

    if undersample:
        n = int(y_tr.value_counts().min())
        sel = pd.concat([y_tr[y_tr == c].sample(n=n, random_state=SEED)
                         for c in sorted(y_tr.unique())]).index
        X_tr, y_fit = X_tr.loc[sel], y_tr.loc[sel]
        print(f"undersampled train: {n} per class -> {len(sel)} samples")
    else:
        y_fit = y_tr

    return (X_tr.to_numpy(dtype=np.float32), y_fit.to_numpy(),
            X_te.to_numpy(dtype=np.float32), np.array(keep))


# ------------------------------------------------------------------ SHAP
def _to_3d(sv, n_classes):
    """shap_values -> array (samples, genes, classes), whatever format this shap version returns."""
    if isinstance(sv, list):                       # older shap: one (samples, genes) array per class
        sv = np.stack(sv, axis=-1)
    sv = np.asarray(sv)
    if sv.ndim == 2:
        sv = sv[:, :, None]
    elif sv.shape[-1] != n_classes and sv.shape[0] == n_classes:   # (classes, samples, genes)
        sv = np.moveaxis(sv, 0, -1)
    return sv


def mean_abs_shap(model, X, n_classes, batch):
    """mean(|SHAP|) per gene and class -> (genes, classes).
    Done in batches: the full SHAP array (samples x ~50k genes x 5 classes) would need several GB."""
    explainer = shap.TreeExplainer(model)
    total = np.zeros((X.shape[1], n_classes))
    for s in range(0, len(X), batch):
        sv = explainer.shap_values(X[s:s + batch], check_additivity=False)
        total += np.abs(_to_3d(sv, n_classes)).sum(axis=0)
    return total / len(X)


def explain(selector, X, y, n_classes, batch, n_samples):
    """Fit the selector on (X, y) and return its mean |SHAP| (genes, classes), computed on X."""
    model = make_models()[selector]
    model.fit(X, y)
    if n_samples and n_samples < len(X):
        X = X[np.random.RandomState(SEED).choice(len(X), n_samples, replace=False)]
    return mean_abs_shap(model, X, n_classes, batch)


def pick(importance, k):
    """Indices of the top-k genes. Genes with SHAP = 0 are never picked (they carry no information)."""
    order = np.argsort(-importance, kind="stable")
    return order[:min(k, int((importance > 0).sum()))]


# ------------------------------------------------------------------ evaluation
def score(y, pred):
    return {"accuracy": accuracy_score(y, pred),
            "balanced_accuracy": balanced_accuracy_score(y, pred),
            "precision_macro": precision_score(y, pred, average="macro", zero_division=0),
            "recall_macro": recall_score(y, pred, average="macro", zero_division=0),
            "f1_macro": f1_score(y, pred, average="macro", zero_division=0)}


def jaccard(sets):
    pairs = [(a, b) for a, b in itertools.combinations(sets, 2) if a | b]
    return float(np.mean([len(a & b) / len(a | b) for a, b in pairs])) if pairs else float("nan")


def nested_cv(selector, X, y, ks, n_classes, args):
    """Inside every fold: rank genes on the fold's train part, evaluate on its held-out part."""
    cv = StratifiedKFold(n_splits=N_FOLDS, shuffle=True, random_state=SEED)
    rows, sets = [], {k: [] for k in ks}
    for fold, (tr, va) in enumerate(cv.split(X, y), start=1):
        t0 = time.time()
        imp = explain(selector, X[tr], y[tr], n_classes, args.shap_batch, args.shap_samples).sum(axis=1)
        for k in ks:
            idx = pick(imp, k)
            sets[k].append(set(idx.tolist()))
            if len(idx) == 0:
                continue
            Xa, Xb = X[np.ix_(tr, idx)], X[np.ix_(va, idx)]
            for name, model in make_models().items():
                pred = clone(model).fit(Xa, y[tr]).predict(Xb)
                rows.append({"fold": fold, "k": k, "n_selected": len(idx), "model": name,
                             **score(y[va], pred)})
        print(f"  fold {fold}/{N_FOLDS}  ({time.time() - t0:.0f}s)")

    folds = pd.DataFrame(rows)
    g = folds.groupby(["k", "model"], sort=False)
    cv_df = g[METRICS].mean().add_suffix("_mean").join(g[METRICS].std(ddof=0).add_suffix("_std"))
    cv_df.insert(0, "n_selected", g["n_selected"].mean())
    stab = pd.DataFrame({"k": ks, "mean_jaccard": [jaccard(sets[k]) for k in ks]})
    return folds, cv_df.reset_index(), stab


def reference_accuracy(version, undersample):
    """All-genes test accuracy written by leakage_safe.py with the same settings (if it was run)."""
    f = BASE / ("results" if undersample else "results_noundersample") / f"{version}_test.csv"
    return pd.read_csv(f).set_index("model")["accuracy"].to_dict() if f.exists() else {}


# ------------------------------------------------------------------ figures
def plot_top_genes(ranking, classes, path, title, top=20):
    d = ranking.head(top).iloc[::-1]               # reversed: rank 1 ends up at the top
    cmap = plt.get_cmap("tab10")                   # same class colours as analyze_similarity.py
    y = np.arange(len(d))
    left = np.zeros(len(d))
    fig, ax = plt.subplots(figsize=(8, 0.33 * len(d) + 1.6))
    for i, c in enumerate(classes):
        v = d[f"shap_{c}"].to_numpy()
        ax.barh(y, v, left=left, color=cmap(i), label=c)
        left += v
    ax.set_yticks(y)
    ax.set_yticklabels(d.index)
    ax.set_xlabel("mean |SHAP|  (stacked by cancer type)")
    ax.set_title(title, fontsize=10)
    ax.legend(loc="lower right")
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def plot_accuracy_vs_k(test_df, cv_df, ref, ks, path, title):
    cmap = plt.get_cmap("tab10")
    fig, ax = plt.subplots(figsize=(7.5, 4.8))
    for i, m in enumerate(test_df["model"].unique()):
        t = test_df[test_df["model"] == m].sort_values("k")
        ax.plot(t["k"], t["accuracy"], "o-", color=cmap(i), label=f"{m} test")
        if cv_df is not None:
            c = cv_df[cv_df["model"] == m].sort_values("k")
            ax.plot(c["k"], c["accuracy_mean"], "s--", color=cmap(i), alpha=0.6, label=f"{m} CV")
        if m in ref:
            ax.axhline(ref[m], color=cmap(i), ls=":", lw=1)
    ax.set_xscale("log")
    ax.set_xticks(ks)
    ax.set_xticklabels(ks)
    ax.xaxis.set_minor_formatter(NullFormatter())
    ax.set_xlabel("number of genes kept (top-k by SHAP)")
    ax.set_ylabel("accuracy")
    ax.set_title(title + ("\n(dotted = all genes, from leakage_safe.py)" if ref else ""), fontsize=10)
    ax.legend(fontsize=8, ncol=2)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


# ------------------------------------------------------------------ one (version, selector)
def run_selector(version, selector, Xf, yf, Xt, yt, genes, enc, args, out, ref):
    tag = f"{version}_{selector}"
    ks = sorted(set(args.k))
    classes, n_classes = list(enc.classes_), len(enc.classes_)
    print(f"\n--- selector: {selector} | k = {ks} ---")

    # 1) final ranking on the whole train set
    t0 = time.time()
    imp_cls = explain(selector, Xf, yf, n_classes, args.shap_batch, args.shap_samples)
    imp = imp_cls.sum(axis=1)
    order = np.argsort(-imp, kind="stable")
    order = order[imp[order] > 0]
    n_nz = len(order)
    print(f"SHAP ranking done ({time.time() - t0:.0f}s): {n_nz} of {len(genes)} genes have SHAP > 0")
    if n_nz < max(ks):
        print(f"  WARNING: the {selector} model only uses {n_nz} genes, so k > {n_nz} keeps {n_nz} genes")

    ranking = pd.DataFrame(imp_cls[order], index=genes[order], columns=[f"shap_{c}" for c in classes])
    ranking.insert(0, "shap_global", imp[order])
    ranking.insert(0, "rank", np.arange(1, n_nz + 1))
    ranking["main_class"] = np.array(classes)[imp_cls[order].argmax(axis=1)]
    ranking.index.name = "gene"
    ranking.round(6).to_csv(out / f"{tag}_shap_ranking.csv")
    print("top 10 genes:", ", ".join(f"{g} ({c})" for g, c in
                                     zip(ranking.index[:10], ranking["main_class"][:10])))
    plot_top_genes(ranking, classes, out / f"{tag}_top_genes.png",
                   f"Top genes by SHAP - {version}, selector {selector} (train only)")

    # 2) nested CV (ranking recomputed inside every fold)
    cv_df = None
    if not args.skip_cv:
        print(f"nested {N_FOLDS}-fold CV (SHAP recomputed in every fold) ...")
        folds, cv_df, stab = nested_cv(selector, Xf, yf, ks, n_classes, args)
        folds.round(4).to_csv(out / f"{tag}_cv_folds.csv", index=False)
        cv_df.round(4).to_csv(out / f"{tag}_cv.csv", index=False)
        stab.round(4).to_csv(out / f"{tag}_stability.csv", index=False)
        print("stability of the top-k list across CV folds (mean Jaccard, 1 = identical):")
        print("  " + " | ".join(f"k={k}: {j:.2f}" for k, j in zip(stab["k"], stab["mean_jaccard"])))

    # 3) test: top-k from the final ranking, fit on train, score the test file once
    test_rows = []
    for k in ks:
        idx = pick(imp, k)
        for name, model in make_models().items():
            pred = clone(model).fit(Xf[:, idx], yf).predict(Xt[:, idx])
            test_rows.append({"model": name, "k": k, "n_selected": len(idx), **score(yt, pred)})
    test_df = pd.DataFrame(test_rows)
    test_df.round(4).to_csv(out / f"{tag}_test.csv", index=False)

    # 4) summary
    models = list(test_df["model"].unique())
    print(f"\n{version} / selector {selector}: accuracy" + ("  (CV = nested CV, test = once)" if cv_df is not None else ""))
    print(f"{'k':>5} {'genes':>6}  " + "  ".join(f"{m + ' CV':>8} {m + ' test':>9}" if cv_df is not None
                                                  else f"{m + ' test':>9}" for m in models))
    for k in ks:
        n_sel = int(test_df.loc[test_df["k"] == k, "n_selected"].iloc[0])
        cells = []
        for m in models:
            if cv_df is not None:
                cells.append(f"{cv_df[(cv_df['k'] == k) & (cv_df['model'] == m)]['accuracy_mean'].iloc[0]:>8.4f}")
            cells.append(f"{test_df[(test_df['k'] == k) & (test_df['model'] == m)]['accuracy'].iloc[0]:>9.4f}")
        print(f"{k:>5} {n_sel:>6}  " + "  ".join(cells))
    if ref:
        print("  all genes (leakage_safe.py), test: " + ", ".join(f"{m} {ref[m]:.4f}" for m in models if m in ref))
    if cv_df is not None:
        best = cv_df.loc[cv_df.groupby("model")["accuracy_mean"].idxmax()]
        print("  best k by CV accuracy: " + ", ".join(f"{r.model} k={int(r.k)}" for r in best.itertuples()))

    plot_accuracy_vs_k(test_df, cv_df, ref, ks, out / f"{tag}_accuracy_vs_k.png",
                       f"Accuracy vs number of SHAP-selected genes - {version}, selector {selector}")


# ------------------------------------------------------------------ main
def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--versions", nargs="+", default=["allgenes", "proteincoding"],
                    choices=["allgenes", "proteincoding"])
    ap.add_argument("--selectors", nargs="+", default=["XGB"], choices=["DT", "RF", "XGB"],
                    help="model(s) whose SHAP values rank the genes (default: XGB)")
    ap.add_argument("--k", nargs="+", type=int, default=DEFAULT_K, help="numbers of genes to keep")
    ap.add_argument("--no-undersample", action="store_true", help="train on the natural (imbalanced) train set")
    ap.add_argument("--unlabeled", action="store_true",
                    help="predict on tcga_5cancers_test_unlabeled.pkl and score against answer key")
    ap.add_argument("--skip-cv", action="store_true", help="skip the nested CV (ranking + test only)")
    ap.add_argument("--shap-batch", type=int, default=100, help="samples explained per batch (memory)")
    ap.add_argument("--shap-samples", type=int, default=None,
                    help="explain only a random subset of the training samples (default: all)")
    args = ap.parse_args()

    undersample = not args.no_undersample
    folder = "shap_selection" if undersample else "shap_selection_noundersample"
    if args.unlabeled:
        folder += "_unlabeled"
    out = BASE / folder
    out.mkdir(parents=True, exist_ok=True)

    X_tr_all, y_tr, X_te_all, y_te, enc = load_data(unlabeled=args.unlabeled)
    yt = y_te.to_numpy()
    for version in args.versions:
        print(f"\n=== {version} ===")
        Xf, yf, Xt, genes = prepare_version(version, X_tr_all, y_tr, X_te_all, undersample)
        ref = reference_accuracy(version, undersample)
        for selector in args.selectors:
            run_selector(version, selector, Xf, yf, Xt, yt, genes, enc, args, out, ref)

    print("\nDone. Results in", out)


if __name__ == "__main__":
    main()
