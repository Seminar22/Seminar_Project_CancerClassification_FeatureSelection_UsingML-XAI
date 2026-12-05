"""
SHAP step (standalone, leakage-safe) - follows Figure 1 of the paper.

    TCGA train -> DT / RF / XGB -> SHAP values -> list of combined genes (union)
              -> retrain DT, RF, XGB, Gaussian NB, Bernoulli NB on that list -> compare

Nothing from the GitHub project is imported. It only needs the three data files:
    TCGA train (.pkl), TCGA test (.pkl), CPTAC external (.pkl)      each: genes as columns + a "label" column
and (only for --version proteincoding) the gene-types csv (index = gene, column "gene_type").

Rules that keep it leakage-safe
    * low-expression filter, undersampling, SHAP, gene selection and every fit use TCGA TRAIN only
    * TCGA test and CPTAC are scored ONCE, at the very end, with the already-selected genes
    * the threshold is NOT chosen from CPTAC; compare thresholds with the CV columns, not the test columns

Install:   pip install shap xgboost scikit-learn pandas numpy
Run:
    python shap_step.py --train tcga_5cancers_train.pkl --test tcga_5cancers_test.pkl --external cptac_logged.pkl --gene-types gene_types.csv
    python shap_step.py ... --version allgenes
    python shap_step.py ... --thresholds 0.8 0.9 0.95 --shap-samples 500      # faster: explain a subset
    python shap_step.py ... --params-json selected_params_proteincoding.json  # tuned DT/RF for the final retraining
    python shap_step.py ... --min-shap 0.01                                   # ALSO run the paper's per-gene rule
    python shap_step.py ... --min-share-pct 0.01                              # ... or read the 0.01% as a share of the total

The default rule is cumulative (keep the top genes that cover X% of a model's total importance).
The paper's rule is per gene (keep every gene whose own importance is >= 0.01). The unit of that 0.01 is not
completely clear in the paper, so both readings are available: --min-shap (raw mean|SHAP|, summed over the
classes) and --min-share-pct (percent of the model's total importance). Check the Methods of the paper.

Outputs (in --out, default shap_results/):
    <version>_<model>_shap_ranking.csv      genes with SHAP > 0: global mean|SHAP| and per cancer type
    <version>_union_t<thr>_genes.csv        the combined gene list for each threshold (picked_by, n_models, ...)
    <version>_final_summary.csv             ACC / precision / recall / F1 / FPR for every threshold x model x (TCGA test, CPTAC)
    <version>_false_positives_per_class.csv
    <version>_nb_tuning_t<thr>.csv          the small Naive Bayes CV search done on the selected genes
"""
import argparse
import json
import time
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import shap
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (accuracy_score, confusion_matrix, f1_score,
                             precision_score, recall_score)
from sklearn.model_selection import StratifiedKFold
from sklearn.naive_bayes import BernoulliNB, GaussianNB
from sklearn.preprocessing import LabelEncoder
from sklearn.tree import DecisionTreeClassifier
from xgboost import XGBClassifier

warnings.filterwarnings("ignore")

SEED = 42
QNT_CUT = 0.25                      # drop genes whose mean expression is in the lowest 25% (learned on train)
GAUSS_VAR_SMOOTHING = [1e-12, 1e-10, 1e-9, 1e-8, 1e-6, 1e-5, 1e-4, 1e-3, 1e-2, 1e-1]
BERN_ALPHA = [1e-3, 1e-2, 0.1, 0.5, 1.0, 2.0, 5.0, 10.0]
BERN_THRESHOLDS = ["zero", "median", "mean", "q75"]


# ---------------------------------------------------------------- models
def selector_models() -> dict:
    """The 3 tree models whose SHAP values are combined (paper-style settings)."""
    return {
        "DT": DecisionTreeClassifier(max_depth=3, max_leaf_nodes=5, criterion="entropy", random_state=SEED),
        "RF": RandomForestClassifier(n_estimators=100, min_samples_split=2, max_depth=3,
                                     criterion="log_loss", random_state=SEED, n_jobs=-1),
        "XGB": XGBClassifier(objective="multi:softprob", max_depth=3, tree_method="hist",
                             random_state=SEED, n_jobs=-1),
    }


def final_tree_models(params_json: str | None) -> dict:
    """Models used for the final retraining. DT/RF use tuned params when --params-json is given."""
    models = selector_models()
    if params_json:
        with open(params_json) as f:
            p = json.load(f)
        models["DT"] = DecisionTreeClassifier(random_state=SEED, **p["DT"]["params"])
        models["RF"] = RandomForestClassifier(random_state=SEED, n_jobs=-1, **p["RF"]["params"])
    return models


# ---------------------------------------------------------------- data
def undersample(X: pd.DataFrame, y: np.ndarray):
    ys = pd.Series(y, index=X.index)
    n = int(ys.value_counts().min())
    idx = pd.concat([ys[ys == c].sample(n=n, random_state=SEED) for c in sorted(ys.unique())]).index
    return X.loc[idx], ys.loc[idx].to_numpy()


def low_expression_filter(X: pd.DataFrame) -> list:
    means = X.mean(axis=0)
    return list(means.index[means > means.quantile(QNT_CUT)])


# ---------------------------------------------------------------- SHAP
def shap_importance(model, X: np.ndarray, n_classes: int, batch: int = 100):
    """Mean |SHAP| per gene and per class (genes x classes), accumulated over batches."""
    explainer = shap.TreeExplainer(model)
    total = np.zeros((X.shape[1], n_classes))
    for i in range(0, len(X), batch):
        sv = explainer.shap_values(X[i:i + batch], check_additivity=False)
        if isinstance(sv, list):                       # old shap: list of (n, genes) per class
            arr = np.stack([np.abs(a) for a in sv], axis=-1)
        else:                                           # new shap: (n, genes, classes)
            arr = np.abs(sv) if sv.ndim == 3 else np.abs(sv)[..., None]
        total += arr.sum(axis=0)
    return total / len(X)


def threshold_set(global_imp: pd.Series, thr: float) -> list:
    """Smallest set of top genes whose cumulative share of the model's total importance reaches thr."""
    s = global_imp[global_imp > 0].sort_values(ascending=False)
    share = (s / s.sum()).cumsum().to_numpy()
    k = int(np.searchsorted(share, thr - 1e-12)) + 1
    return list(s.index[:k])


# ---------------------------------------------------------------- Naive Bayes
def bern_thr(X: np.ndarray, kind: str) -> np.ndarray:
    if kind == "zero":
        return np.zeros(X.shape[1], dtype=np.float32)
    return {"median": np.median(X, axis=0), "mean": X.mean(axis=0), "q75": np.quantile(X, 0.75, axis=0)}[kind]


def tune_naive_bayes(X: pd.DataFrame, y: np.ndarray, genes: list, folds: int):
    """Small CV search on TRAIN only (undersampling and Bernoulli thresholds learned inside each fold)."""
    skf = StratifiedKFold(n_splits=folds, shuffle=True, random_state=SEED)
    data = []
    for tr, va in skf.split(X, y):
        Xtr_u, ytr_u = undersample(X.iloc[tr][genes], y[tr])
        data.append((Xtr_u.to_numpy(np.float32), ytr_u, X.iloc[va][genes].to_numpy(np.float32), y[va]))

    def cv_f1(make, prep):
        scores = []
        for a, ya, b, yb in data:
            A, B = prep(a, b)
            scores.append(f1_score(yb, make().fit(A, ya).predict(B), average="macro", zero_division=0))
        return float(np.mean(scores))

    rows = []
    for vs in GAUSS_VAR_SMOOTHING:
        rows.append({"model": "GaussianNB", "threshold": "", "param": vs,
                     "cv_f1": cv_f1(lambda vs=vs: GaussianNB(var_smoothing=vs), lambda a, b: (a, b))})
    for kind in BERN_THRESHOLDS:
        def prep(a, b, kind=kind):
            t = bern_thr(a, kind)
            return (a > t).astype(np.uint8), (b > t).astype(np.uint8)
        for al in BERN_ALPHA:
            rows.append({"model": "BernoulliNB", "threshold": kind, "param": al,
                         "cv_f1": cv_f1(lambda al=al: BernoulliNB(alpha=al, binarize=None), prep)})
    df = pd.DataFrame(rows)
    best_g = df[df.model == "GaussianNB"].sort_values("cv_f1", ascending=False).iloc[0]
    best_b = df[df.model == "BernoulliNB"].sort_values("cv_f1", ascending=False).iloc[0]
    return df, float(best_g["param"]), str(best_b["threshold"]), float(best_b["param"])


# ---------------------------------------------------------------- metrics
def evaluate(y, pred, labels, all_classes):
    cm = confusion_matrix(y, pred, labels=all_classes)
    total = cm.sum()
    fp, fpr = {}, []
    for c in labels:
        tp = cm[c, c]
        f = cm[:, c].sum() - tp
        tn = total - tp - f - (cm[c, :].sum() - tp)
        fp[c] = int(f)
        fpr.append(f / (f + tn) if (f + tn) else 0.0)
    return {
        "acc": accuracy_score(y, pred),
        "precision": precision_score(y, pred, labels=labels, average="macro", zero_division=0),
        "recall": recall_score(y, pred, labels=labels, average="macro", zero_division=0),
        "f1": f1_score(y, pred, labels=labels, average="macro", zero_division=0),
        "fpr": float(np.mean(fpr)),
    }, fp


# ---------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--train", required=True)
    ap.add_argument("--test", required=True)
    ap.add_argument("--external", required=True)
    ap.add_argument("--gene-types", help="csv: index = gene, column gene_type (needed for --version proteincoding)")
    ap.add_argument("--version", default="proteincoding", choices=["allgenes", "proteincoding"])
    ap.add_argument("--thresholds", nargs="+", type=float, default=[0.8, 0.9, 0.95],
                    help="cumulative share of each model's SHAP importance to keep (0-1)")
    ap.add_argument("--min-shap", type=float, default=None,
                    help="paper-style per-gene rule: keep genes with mean|SHAP| >= this value (e.g. 0.01)")
    ap.add_argument("--min-share-pct", type=float, default=None,
                    help="paper-style per-gene rule read as a share: keep genes with >= this %% of the model's total importance")
    ap.add_argument("--shap-samples", type=int, default=None,
                    help="explain only a random subset of the training samples (faster)")
    ap.add_argument("--folds", type=int, default=10, help="CV folds for the Naive Bayes search")
    ap.add_argument("--params-json", help="tuned DT/RF params (json with DT.params and RF.params)")
    ap.add_argument("--out", default="shap_results")
    args = ap.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    v = args.version

    # 1. load + checks
    train, test, ext = (pd.read_pickle(p) for p in (args.train, args.test, args.external))
    assert not (set(train.index) & set(test.index)), "TCGA train/test overlap!"
    assert not ((set(train.index) | set(test.index)) & set(ext.index)), "TCGA/CPTAC overlap!"
    cols = [c for c in train.columns if c != "label"]
    if v == "proteincoding":
        if not args.gene_types:
            raise SystemExit("--gene-types is required for --version proteincoding")
        gt = pd.read_csv(args.gene_types, index_col=0)["gene_type"]
        cols = [g for g in cols if gt.get(g) == "protein_coding"]

    enc = LabelEncoder().fit(train["label"])
    classes = list(range(len(enc.classes_)))
    y_tr, y_te, y_ex = enc.transform(train["label"]), enc.transform(test["label"]), enc.transform(ext["label"])
    X_tr = train[cols]
    print(f"TCGA train {len(train)} | TCGA test {len(test)} | CPTAC {len(ext)} | genes {len(cols)} ({v})")

    # 2. train-only filter + undersampling
    keep = low_expression_filter(X_tr)
    Xf, yf = undersample(X_tr[keep], y_tr)
    Xf_a = Xf.to_numpy(np.float32)
    print(f"after filter: {len(keep)} genes | undersampled train: {len(Xf)} samples")

    # 3. SHAP for DT, RF, XGB (train only)
    rng = np.random.default_rng(SEED)
    idx = (np.arange(len(Xf_a)) if args.shap_samples is None or args.shap_samples >= len(Xf_a)
           else np.sort(rng.choice(len(Xf_a), args.shap_samples, replace=False)))
    glob = {}
    for name, model in selector_models().items():
        t0 = time.time()
        model.fit(Xf_a, yf)
        imp = shap_importance(model, Xf_a[idx], len(classes))
        table = pd.DataFrame(imp, index=keep, columns=[f"shap_{c}" for c in enc.classes_])
        table.insert(0, "shap_global", imp.sum(axis=1))
        glob[name] = table["shap_global"]
        table = table[table["shap_global"] > 0].sort_values("shap_global", ascending=False)
        table.insert(0, "rank", range(1, len(table) + 1))
        table.index.name = "gene"
        table.to_csv(out / f"{v}_{name}_shap_ranking.csv")
        print(f"[{name}] SHAP done in {time.time() - t0:.0f}s | genes with SHAP > 0: {len(table)}")

    # 4. union per rule (cumulative thresholds, plus the optional paper-style per-gene rules)
    rules = [(f"{t:g}", (lambda imp, t=t: threshold_set(imp, t))) for t in args.thresholds]
    if args.min_shap is not None:
        rules.append((f"paper_shap{args.min_shap:g}",
                      lambda imp: list(imp[imp >= args.min_shap].sort_values(ascending=False).index)))
    if args.min_share_pct is not None:
        rules.append((f"paper_share{args.min_share_pct:g}pct",
                      lambda imp: list(imp[(imp / imp.sum() * 100) >= args.min_share_pct]
                                       .sort_values(ascending=False).index)))
    unions = {}
    for label, rule in rules:
        sets = {m: rule(glob[m]) for m in glob}
        genes = sorted(set().union(*sets.values()))
        if not genes:
            print(f"rule {label}: no gene passes the cutoff, skipped")
            continue
        rows = []
        for g in genes:
            picked = [m for m in sets if g in sets[m]]
            share = np.mean([glob[m][g] / glob[m][glob[m] > 0].sum() for m in glob])
            rows.append({"gene": g, "picked_by": "+".join(picked), "n_models": len(picked),
                         "mean_shap_share_pct": round(100 * share, 4)})
        tbl = pd.DataFrame(rows).sort_values(["n_models", "mean_shap_share_pct"], ascending=False)
        tbl.insert(1, "rank", range(1, len(tbl) + 1))
        tbl.to_csv(out / f"{v}_union_t{label}_genes.csv", index=False)
        unions[label] = list(tbl["gene"])
        print(f"rule {label}: DT {len(sets['DT'])} | RF {len(sets['RF'])} | XGB {len(sets['XGB'])} "
              f"-> union {len(genes)} genes")

    # 5. retrain the 5 models on each union and score TCGA test + CPTAC once
    ext_r = ext.drop(columns="label").reindex(columns=keep)
    summary, fp_rows = [], []
    classes_ex = sorted(np.unique(y_ex))
    for thr, genes in unions.items():
        print(f"\n=== rule {thr}: {len(genes)} genes ===")
        Xtr_g = Xf[genes].to_numpy(np.float32)
        Xte_g = test.drop(columns="label").reindex(columns=genes).to_numpy(np.float32)
        Xex_g = ext_r[genes].fillna(0.0).to_numpy(np.float32)

        # Naive Bayes search on the TRAIN set (full, un-undersampled; undersampling happens inside each fold)
        tune_df, vs, b_thr, b_alpha = tune_naive_bayes(X_tr[keep], y_tr, genes, args.folds)
        tune_df.to_csv(out / f"{v}_nb_tuning_t{thr}.csv", index=False)
        print(f"best Gaussian var_smoothing = {vs:g} | best Bernoulli threshold = {b_thr}, alpha = {b_alpha:g}")

        t = bern_thr(Xtr_g, b_thr)
        views = {"cont": (Xtr_g, Xte_g, Xex_g),
                 "bin_default": tuple((a > 0).astype(np.uint8) for a in (Xtr_g, Xte_g, Xex_g)),
                 "bin_tuned": tuple((a > t).astype(np.uint8) for a in (Xtr_g, Xte_g, Xex_g))}
        trees = final_tree_models(args.params_json)
        models = [("DT", trees["DT"], "cont"), ("RF", trees["RF"], "cont"), ("XGB", trees["XGB"], "cont"),
                  ("GaussianNB (default)", GaussianNB(), "cont"),
                  ("GaussianNB (tuned)", GaussianNB(var_smoothing=vs), "cont"),
                  ("BernoulliNB (default)", BernoulliNB(binarize=None), "bin_default"),
                  ("BernoulliNB (tuned)", BernoulliNB(alpha=b_alpha, binarize=None), "bin_tuned")]
        for name, model, view in models:
            A_tr, A_te, A_ex = views[view]
            model.fit(A_tr, yf)
            row = {"threshold": thr, "n_genes": len(genes), "model": name}
            for split, A, y, lab in (("tcga", A_te, y_te, classes), ("cptac", A_ex, y_ex, classes_ex)):
                m, fp = evaluate(y, model.predict(A), lab, classes)
                row.update({f"{split}_{k}": round(val, 4) for k, val in m.items()})
                fp_rows += [{"threshold": thr, "model": name, "split": split, "class": enc.classes_[c],
                             "false_positives": n} for c, n in fp.items()]
            summary.append(row)

    sdf = pd.DataFrame(summary)
    sdf.to_csv(out / f"{v}_final_summary.csv", index=False)
    fpdf = pd.DataFrame(fp_rows)
    fpdf.to_csv(out / f"{v}_false_positives_per_class.csv", index=False)

    print("\n================ FINAL (TCGA test + CPTAC, scored once) ================")
    print("precision / recall / F1 / FPR are macro averages over the classes (FPR = false-positive rate)")
    for thr in unions:
        for split in ("tcga", "cptac"):
            cols_ = ["model"] + [f"{split}_{m}" for m in ("acc", "precision", "recall", "f1", "fpr")]
            print(f"\n--- rule {thr} | {len(unions[thr])} genes | {split.upper()} ---")
            print(sdf[sdf.threshold == thr][cols_].to_string(index=False))
            pv = fpdf[(fpdf.threshold == thr) & (fpdf.split == split)].pivot(
                index="model", columns="class", values="false_positives")
            print("false positives per class:")
            print(pv.to_string())
    print(f"\nSaved to {out}/")


if __name__ == "__main__":
    main()