"""
SHAP feature selection - threshold + union over DT / RF / XGB, re-trained with DT / RF / XGB / Naive Bayes.

The plan
    * SHAP is computed on the TRAIN part only, never on the held-out part
    * both gene versions: allgenes and proteincoding
    * selection = threshold + union
          - each of the 3 models (DT, RF, XGB) ranks the genes by mean |SHAP| (summed over the 5 classes)
          - per model, keep the smallest set of top genes whose cumulative share of that model's total
            importance reaches the threshold (e.g. 90%)
          - the selected genes = the UNION of the 3 sets (a gene picked by any model is kept)
    * the union is re-trained with DT, RF, XGB and Naive Bayes
      (Naive Bayes has no TreeExplainer: it is only a re-training model, it never ranks genes)
    * Experiment A = the paper protocol of baseline.py: same 80/20 split (seed 42, stratified),
      SHAP on the 80% only, the 20% validation set is scored once per setting.
      --experiment B runs the same thing on the leakage-safe train/test files of leakage_safe.py.

Honest CV: inside every one of the 10 folds the 3 SHAP rankings and the union are recomputed on the
fold's training part only, and scored on the fold's held-out part. Choose the threshold from the CV
columns, not from the test/validation columns.

Caveat for Experiment A: the *_balanced.csv files were low-expression-filtered and undersampled on ALL samples
before the split (that is the paper's protocol, and the reason experiment B exists). Only the SHAP selection
is train-only here, not the whole pipeline.

Put this file in:  src/shap_union.py   (next to src/baseline.py and src/shap_selection.py, it imports from both)
Needs:  pip install shap
Run from the project root:
    python src\\shap_union.py                                  # experiment A, both gene versions
    python src\\shap_union.py --experiment B                   # leakage-safe pipeline
    python src\\shap_union.py --versions allgenes --thresholds 0.8 0.9 0.95
    python src\\shap_union.py --skip-cv                        # ranking + union + test only (fast)
    python src\\shap_union.py --shap-samples 500               # explain a random subset (faster, e.g. RF)

Output (experiments/paper_baseline/shap_union/  for A,  experiments/leakage_safe/shap_union/  for B):
    <version>_<model>_shap_ranking.csv       genes with SHAP > 0: rank, global SHAP, SHAP per class, main class
    <version>_union_t<thr>_genes.csv         the selected genes for each threshold: picked_by, n_models,
                                             share of each model's importance, % per cancer type
    <version>_test.csv                       held-out metrics, every threshold x model (DT, RF, XGB, NB)
    <version>_cv.csv, <version>_cv_folds.csv nested-CV mean/std, and per fold
    <version>_stability.csv                  mean Jaccard overlap of the union across CV folds
    <version>_accuracy_vs_genes.png          CV and held-out accuracy vs number of selected genes
    <version>_union_class_percent.png        top genes of the main threshold, 100% bars per cancer type
"""
import argparse
import time
from pathlib import Path

import matplotlib

matplotlib.use("Agg")  # save to files, no window needed
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.ticker import NullFormatter
from sklearn.base import clone
from sklearn.model_selection import StratifiedKFold, train_test_split
from sklearn.naive_bayes import GaussianNB
from sklearn.preprocessing import LabelEncoder

from baseline import DATA as DATA_A
from baseline import N_FOLDS, RES as RES_A, SEED, TEST_SIZE, make_models
from shap_selection import BASE as BASE_B
from shap_selection import METRICS, explain, jaccard, load_data, prepare_version, score

BASE_A = Path("experiments/paper_baseline")
DEFAULT_THRESHOLDS = [0.80, 0.90, 0.95, 0.99]


# ------------------------------------------------------------------ data
def load_experiment_a(version):
    """The paper protocol: *_balanced.csv, 80/20 split exactly as baseline.py (same seed, same stratification)."""
    path = DATA_A / f"tcga_5cancers_{version}_balanced.csv"
    if not path.exists():
        raise SystemExit(f"{path} not found (put the *_balanced.csv files there, as for baseline.py).")
    print(f"Loading {path} ...")
    df = pd.read_csv(path, index_col=0)
    X = df.drop(columns="label").astype("float32")
    enc = LabelEncoder().fit(df["label"])
    y = pd.Series(enc.transform(df["label"]), index=df.index, name="label")
    X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=TEST_SIZE, random_state=SEED, stratify=y)
    print(f"samples: {X.shape[0]} | genes: {X.shape[1]} | classes: {list(enc.classes_)}")
    print(f"train (80%, SHAP + CV): {X_tr.shape[0]} | validation (20%, scored once): {X_te.shape[0]}")
    return (X_tr.to_numpy(dtype=np.float32), y_tr.to_numpy(),
            X_te.to_numpy(dtype=np.float32), y_te.to_numpy(), np.array(X.columns), enc)


def reference_accuracy(exp, version, undersample):
    """All-genes accuracy written by baseline.py (A) or leakage_safe.py (B), if it was run."""
    if exp == "A":
        f = RES_A / f"baseline_{version}_validation.csv"
    else:
        f = BASE_B / ("results" if undersample else "results_noundersample") / f"{version}_test.csv"
    return pd.read_csv(f).set_index("model")["accuracy"].to_dict() if f.exists() else {}


# ------------------------------------------------------------------ models
def make_eval_models():
    """The 3 models of baseline.py + Naive Bayes (re-training only: no TreeExplainer exists for it)."""
    models = make_models()
    models["NB"] = GaussianNB()
    return models


# ------------------------------------------------------------------ threshold + union
def threshold_pick(imp, t):
    """Smallest set of top genes whose cumulative share of the total importance reaches t."""
    order = np.argsort(-imp, kind="stable")
    n_nz = int((imp > 0).sum())
    if n_nz == 0:
        return order[:0]
    top = imp[order[:n_nz]]
    cum = np.cumsum(top) / top.sum()
    n = min(int(np.searchsorted(cum, t - 1e-12)) + 1, n_nz)
    return order[:n]


def union_pick(imps, t):
    """imps = {model: importance per gene}. Returns the union (sorted indices) and each model's own picks."""
    per = {s: threshold_pick(i, t) for s, i in imps.items()}
    return np.unique(np.concatenate(list(per.values()))), per


def rank_all(selectors, X, y, n_classes, args):
    cls = {s: explain(s, X, y, n_classes, args.shap_batch, args.shap_samples) for s in selectors}
    return cls, {s: c.sum(axis=1) for s, c in cls.items()}


def union_table(idx, per, imps, cls, genes, classes):
    """One row per selected gene: who picked it, its share in each model, and its % per cancer type."""
    sel = list(imps)
    in_sel = {s: np.isin(idx, per[s]) for s in sel}
    d = pd.DataFrame(index=genes[idx])
    d.index.name = "gene"
    d["n_models"] = sum(in_sel[s].astype(int) for s in sel)
    d["picked_by"] = ["+".join(s for s in sel if in_sel[s][j]) for j in range(len(idx))]
    for s in sel:
        d[f"shap_pct_{s}"] = imps[s][idx] / imps[s].sum() * 100
    d["mean_shap_pct"] = d[[f"shap_pct_{s}" for s in sel]].mean(axis=1)
    norm = sum(cls[s][idx] / cls[s].sum() for s in sel)       # every model counts the same
    pct = norm / norm.sum(axis=1, keepdims=True) * 100
    for i, c in enumerate(classes):
        d[f"pct_{c}"] = pct[:, i]
    d["main_class"] = np.array(classes)[pct.argmax(axis=1)]
    d = d.sort_values(["n_models", "mean_shap_pct"], ascending=False)
    d.insert(0, "rank", np.arange(1, len(d) + 1))
    return d


def save_ranking(path, imp_cls, genes, classes):
    imp = imp_cls.sum(axis=1)
    order = np.argsort(-imp, kind="stable")
    order = order[imp[order] > 0]
    r = pd.DataFrame(imp_cls[order], index=genes[order], columns=[f"shap_{c}" for c in classes])
    r.insert(0, "shap_global", imp[order])
    r.insert(0, "rank", np.arange(1, len(order) + 1))
    r["main_class"] = np.array(classes)[imp_cls[order].argmax(axis=1)]
    r.index.name = "gene"
    r.round(6).to_csv(path)
    return r


# ------------------------------------------------------------------ nested CV
def nested_cv(selectors, X, y, ths, n_classes, args):
    cv = StratifiedKFold(n_splits=N_FOLDS, shuffle=True, random_state=SEED)
    rows, sets = [], {t: [] for t in ths}
    for fold, (tr, va) in enumerate(cv.split(X, y), start=1):
        t0 = time.time()
        _, imps = rank_all(selectors, X[tr], y[tr], n_classes, args)   # SHAP on the fold's train part only
        for t in ths:
            idx, _ = union_pick(imps, t)
            sets[t].append(set(idx.tolist()))
            if len(idx) == 0:
                continue
            Xa, Xb = X[np.ix_(tr, idx)], X[np.ix_(va, idx)]
            for name, model in make_eval_models().items():
                pred = clone(model).fit(Xa, y[tr]).predict(Xb)
                rows.append({"fold": fold, "threshold": t, "n_union": len(idx), "model": name,
                             **score(y[va], pred)})
        print(f"  fold {fold}/{N_FOLDS}  ({time.time() - t0:.0f}s)")
    folds = pd.DataFrame(rows)
    g = folds.groupby(["threshold", "model"], sort=False)
    cv_df = g[METRICS].mean().add_suffix("_mean").join(g[METRICS].std(ddof=0).add_suffix("_std"))
    cv_df.insert(0, "n_union", g["n_union"].mean())
    stab = pd.DataFrame({"threshold": ths,
                         "mean_union_size": [np.mean([len(s) for s in sets[t]]) for t in ths],
                         "mean_jaccard": [jaccard(sets[t]) for t in ths]})
    return folds, cv_df.reset_index(), stab


# ------------------------------------------------------------------ figures
def plot_accuracy(test_df, cv_df, ref, path, title):
    cmap = plt.get_cmap("tab10")
    fig, ax = plt.subplots(figsize=(8, 5))
    for i, m in enumerate(test_df["model"].unique()):
        t = test_df[test_df["model"] == m].sort_values("n_union")
        ax.plot(t["n_union"], t["accuracy"], "o-", color=cmap(i), label=f"{m} held-out")
        if i == 0:
            for r in t.itertuples():
                ax.annotate(f"{r.threshold * 100:g}%", (r.n_union, r.accuracy), textcoords="offset points",
                            xytext=(0, 7), ha="center", fontsize=7, color="gray")
        if cv_df is not None:
            c = cv_df[cv_df["model"] == m].sort_values("n_union")
            ax.plot(c["n_union"], c["accuracy_mean"], "s--", color=cmap(i), alpha=0.6, label=f"{m} CV")
        if m in ref:
            ax.axhline(ref[m], color=cmap(i), ls=":", lw=1)
    ax.set_xscale("log")
    xs = sorted(test_df["n_union"].unique())
    ax.set_xticks(xs)
    ax.set_xticklabels([str(x) for x in xs])
    ax.xaxis.set_minor_formatter(NullFormatter())
    ax.set_xlabel("genes in the union  (labels = cumulative-SHAP threshold)")
    ax.set_ylabel("accuracy")
    ax.set_title(title + ("\n(dotted = all genes)" if ref else ""), fontsize=10)
    ax.legend(fontsize=8, ncol=2)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def plot_class_percent(table, classes, path, title, top=30):
    d = table.head(top).iloc[::-1]
    cmap = plt.get_cmap("tab10")
    y = np.arange(len(d))
    left = np.zeros(len(d))
    fig, ax = plt.subplots(figsize=(8.5, 0.33 * len(d) + 1.8))
    for i, c in enumerate(classes):
        v = d[f"pct_{c}"].to_numpy()
        ax.barh(y, v, left=left, color=cmap(i), label=c)
        left += v
    ax.set_yticks(y)
    ax.set_yticklabels([f"{g}  ({p})" for g, p in zip(d.index, d["picked_by"])])
    ax.set_xlim(0, 100)
    ax.set_xlabel("% of the gene's SHAP importance per cancer type  (in brackets: models that picked it)")
    ax.set_title(title, fontsize=10)
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.1), ncol=len(classes), fontsize=8)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


# ------------------------------------------------------------------ one version
def run_version(exp, version, Xf, yf, Xt, yt, genes, enc, args, out, ref):
    classes, n_classes = list(enc.classes_), len(enc.classes_)
    selectors = args.selectors
    ths = sorted(set(args.thresholds) | {args.main_threshold})
    heldout = "validation" if exp == "A" else "test"
    short = "val" if exp == "A" else "test"
    print(f"\n--- SHAP models: {', '.join(selectors)} | thresholds (cumulative SHAP): "
          f"{', '.join(f'{t * 100:g}%' for t in ths)} ---")

    # 1) one SHAP ranking per model, on the whole train part
    cls = {}
    for s in selectors:
        t0 = time.time()
        cls[s] = explain(s, Xf, yf, n_classes, args.shap_batch, args.shap_samples)
        r = save_ranking(out / f"{version}_{s}_shap_ranking.csv", cls[s], genes, classes)
        print(f"  {s}: SHAP done ({time.time() - t0:.0f}s) | {len(r)} of {len(genes)} genes have SHAP > 0 | "
              f"top 5: {', '.join(r.index[:5])}")
    imps = {s: c.sum(axis=1) for s, c in cls.items()}

    # 2) threshold + union
    picks, pers, tables = {}, {}, {}
    for t in ths:
        idx, per = union_pick(imps, t)
        picks[t], pers[t] = idx, per
        tables[t] = union_table(idx, per, imps, cls, genes, classes)
        tables[t].round(3).to_csv(out / f"{version}_union_t{t * 100:g}_genes.csv")
        counts = tables[t]["n_models"].value_counts().sort_index(ascending=False)
        print(f"  threshold {t * 100:g}%: " + ", ".join(f"{s} {len(per[s])}" for s in selectors)
              + f"  ->  union {len(idx)} genes  (" + ", ".join(f"in {n} model(s): {c}" for n, c in counts.items()) + ")")

    # 3) nested CV
    cv_df = None
    if not args.skip_cv:
        print(f"nested {N_FOLDS}-fold CV (3 SHAP rankings + union recomputed in every fold) ...")
        folds, cv_df, stab = nested_cv(selectors, Xf, yf, ths, n_classes, args)
        folds.round(4).to_csv(out / f"{version}_cv_folds.csv", index=False)
        cv_df.round(4).to_csv(out / f"{version}_cv.csv", index=False)
        stab.round(4).to_csv(out / f"{version}_stability.csv", index=False)
        print("stability of the union across CV folds (mean Jaccard, 1 = identical):")
        print("  " + " | ".join(f"{r.threshold * 100:g}%: {r.mean_jaccard:.2f} (~{r.mean_union_size:.0f} genes)"
                                for r in stab.itertuples()))

    # 4) held-out: fit on the whole train part with the union genes, score once
    rows = []
    for t in ths:
        idx = picks[t]
        if len(idx) == 0:
            continue
        for name, model in make_eval_models().items():
            pred = clone(model).fit(Xf[:, idx], yf).predict(Xt[:, idx])
            rows.append({"threshold": t, "n_union": len(idx),
                         **{f"n_{s}": len(pers[t][s]) for s in selectors},
                         "model": name, **score(yt, pred)})
    test_df = pd.DataFrame(rows)
    test_df.round(4).to_csv(out / f"{version}_test.csv", index=False)

    # 5) summary
    models = list(test_df["model"].unique())
    with_cv = cv_df is not None
    print(f"\n{exp} / {version}: accuracy  (CV = nested CV, {heldout} = scored once)")
    print(f"{'thr':>6} {'genes':>6}  " + "  ".join(
        (f"{m + ' CV':>8} {m + ' ' + short:>8}" if with_cv else f"{m + ' ' + short:>8}") for m in models))
    for t in ths:
        sub = test_df[test_df["threshold"] == t]
        if sub.empty:
            continue
        cells = []
        for m in models:
            if with_cv:
                cells.append(f"{cv_df[(cv_df['threshold'] == t) & (cv_df['model'] == m)]['accuracy_mean'].iloc[0]:>8.4f}")
            cells.append(f"{sub[sub['model'] == m]['accuracy'].iloc[0]:>8.4f}")
        print(f"{t * 100:>5g}% {int(sub['n_union'].iloc[0]):>6}  " + "  ".join(cells))
    if ref:
        print("  all genes, " + heldout + ": " + ", ".join(f"{m} {ref[m]:.4f}" for m in models if m in ref))
    if with_cv:
        best = cv_df.loc[cv_df.groupby("model")["accuracy_mean"].idxmax()]
        print("  best threshold by CV accuracy: " + ", ".join(f"{r.model} {r.threshold * 100:g}%" for r in best.itertuples()))

    plot_accuracy(test_df, cv_df, ref, out / f"{version}_accuracy_vs_genes.png",
                  f"Experiment {exp}, {version}: accuracy vs genes in the SHAP union")
    plot_class_percent(tables[args.main_threshold], classes, out / f"{version}_union_class_percent.png",
                       f"Experiment {exp}, {version}: union at {args.main_threshold * 100:g}% (top genes)")


# ------------------------------------------------------------------ main
def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--experiment", default="A", choices=["A", "B"],
                    help="A = paper protocol (baseline.py), B = leakage-safe pipeline (leakage_safe.py)")
    ap.add_argument("--versions", nargs="+", default=["allgenes", "proteincoding"],
                    choices=["allgenes", "proteincoding"])
    ap.add_argument("--selectors", nargs="+", default=["DT", "RF", "XGB"], choices=["DT", "RF", "XGB"],
                    help="models whose SHAP values are combined (default: all three)")
    ap.add_argument("--thresholds", nargs="+", type=float, default=DEFAULT_THRESHOLDS,
                    help="cumulative share of each model's SHAP importance to keep (0-1)")
    ap.add_argument("--main-threshold", type=float, default=0.90,
                    help="threshold used for the class-percent figure (added to --thresholds if missing)")
    ap.add_argument("--no-undersample", action="store_true", help="experiment B only: natural (imbalanced) train set")
    ap.add_argument("--unlabeled", action="store_true",
                    help="experiment B only: predict on tcga_5cancers_test_unlabeled.pkl and score against answer key")
    ap.add_argument("--skip-cv", action="store_true", help="skip the nested CV (ranking + union + held-out only)")
    ap.add_argument("--shap-batch", type=int, default=100, help="samples explained per batch (memory)")
    ap.add_argument("--shap-samples", type=int, default=None,
                    help="explain only a random subset of the training samples (default: all)")
    args = ap.parse_args()
    if not all(0 < t <= 1 for t in args.thresholds + [args.main_threshold]):
        raise SystemExit("thresholds must be between 0 and 1 (e.g. 0.9 = 90% of the SHAP importance)")

    exp, undersample = args.experiment, not args.no_undersample
    if exp == "A":
        if args.unlabeled:
            raise SystemExit("--unlabeled is only supported with --experiment B.")
        out = BASE_A / "shap_union"
    else:
        folder = "shap_union" if undersample else "shap_union_noundersample"
        if args.unlabeled:
            folder += "_unlabeled"
        out = BASE_B / folder
        X_tr_all, y_tr, X_te_all, y_te, enc_b = load_data(unlabeled=args.unlabeled)
    out.mkdir(parents=True, exist_ok=True)

    for version in args.versions:
        print(f"\n=== experiment {exp} | {version} ===")
        if exp == "A":
            Xf, yf, Xt, yt, genes, enc = load_experiment_a(version)
        else:
            Xf, yf, Xt, genes = prepare_version(version, X_tr_all, y_tr, X_te_all, undersample)
            yt, enc = y_te.to_numpy(), enc_b
        run_version(exp, version, Xf, yf, Xt, yt, genes, enc, args, out,
                    reference_accuracy(exp, version, undersample))

    print("\nDone. Results in", out)


if __name__ == "__main__":
    main()
