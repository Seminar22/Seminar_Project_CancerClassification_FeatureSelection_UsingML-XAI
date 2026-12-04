"""
Label-shuffle (permutation) sanity check for the leakage-safe pipeline (experiment B).

Idea: if the models really learn from the genes, then destroying the link between genes and
labels must destroy the accuracy.  We shuffle the TRAIN labels randomly (the test labels stay
true) and refit.  Expected result: test accuracy ~ chance (20% for 5 balanced classes).

    * If accuracy stays high after shuffling  -> there is leakage somewhere in the pipeline.
    * If it falls to ~chance                  -> the high accuracy comes from real signal.

Same steps as leakage_safe.py (split first; filter and undersampling learned on TRAIN only).
The labels are shuffled AFTER undersampling, so the classes stay balanced.

Put this file in:  src/label_shuffle.py   (next to src/baseline.py, it imports from it)
Run from the project root (needs data/prepared logged file from prepare_logged.py):
    python src\\label_shuffle.py                         # proteincoding only (default)
    python src\\label_shuffle.py --repeats 5
    python src\\label_shuffle.py --versions allgenes proteincoding   # both
    python src\\label_shuffle.py --cv        # also 10-fold CV on the shuffled labels (slow)

Output (experiments/leakage_safe/results_label_shuffle/):
    label_shuffle_<version>.csv     one row per model and run (real labels + each shuffle)

Notes
    * train_accuracy shows whether a model CAN memorize.  Even with depth 3, RF (100 trees) and
      XGB (many boosting rounds) can fit random labels on the train set (train accuracy far above
      chance, up to ~100% for XGB), while a single DT cannot.  That is why a high TRAIN accuracy
      proves nothing.  What matters is the TEST column: memorized noise does not transfer, so
      test accuracy on shuffled labels must be ~chance.  Real labels: high on train AND on test.
    * balanced_accuracy is the right number to look at: the test set is imbalanced
      (BRCA ~36%), so plain accuracy can reach ~36% just by always predicting BRCA.
"""
import argparse
import time
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.metrics import accuracy_score, balanced_accuracy_score, f1_score
from sklearn.model_selection import StratifiedKFold, cross_val_score, train_test_split
from sklearn.preprocessing import LabelEncoder

from baseline import N_FOLDS, SEED, TEST_SIZE, make_models

LOGGED = Path("experiments/leakage_safe/data/tcga_5cancers_logged.pkl")
GENE_TYPES = Path("data/raw/gene_types.csv")
OUT = Path("experiments/leakage_safe/results_label_shuffle")
QNT_CUT = 0.25


def evaluate(model, Xa, ya, Xt, yt):
    model.fit(Xa, ya)
    return {"train_accuracy": accuracy_score(ya, model.predict(Xa)),
            "test_accuracy": accuracy_score(yt, (p := model.predict(Xt))),
            "test_balanced_accuracy": balanced_accuracy_score(yt, p),
            "test_f1_macro": f1_score(yt, p, average="macro", zero_division=0)}


def run_version(version, X_all, y, train_idx, test_idx, args):
    print(f"\n=== {version} ===")
    cols = list(X_all.columns)
    if version == "proteincoding":
        gt = pd.read_csv(GENE_TYPES, index_col=0)["gene_type"]
        cols = [g for g in cols if gt.get(g) == "protein_coding"]

    # filter learned from TRAIN only (no labels involved)
    X_tr = X_all.loc[train_idx, cols]
    means = X_tr.mean(axis=0)
    keep = means.index[means > means.quantile(QNT_CUT)]
    X_tr, X_te = X_tr[keep], X_all.loc[test_idx, keep]
    y_tr, y_te = y.loc[train_idx], y.loc[test_idx]
    print("genes after train-only filter:", len(keep))

    # undersample TRAIN with the REAL labels, then shuffle the labels of what is left
    n = int(y_tr.value_counts().min())
    sel = pd.concat([y_tr[y_tr == c].sample(n=n, random_state=SEED)
                     for c in sorted(y_tr.unique())]).index
    Xf = X_tr.loc[sel].to_numpy(dtype=np.float32)
    yf = y_tr.loc[sel].to_numpy()
    Xt, yt = X_te.to_numpy(dtype=np.float32), y_te.to_numpy()
    chance = 1 / len(np.unique(yf))
    print(f"train {len(yf)} samples ({n} per class) | test {len(yt)} samples | chance = {chance:.0%}")

    rows = []
    for name, model in make_models().items():
        t0 = time.time()
        r = evaluate(clone(model), Xf, yf, Xt, yt)
        rows.append({"model": name, "run": "real_labels", **r})
        print(f"[{name}] real labels      train={r['train_accuracy']:.4f} "
              f"test={r['test_accuracy']:.4f} balanced={r['test_balanced_accuracy']:.4f}")

        for i in range(args.repeats):
            y_perm = np.random.RandomState(SEED + i).permutation(yf)
            r = evaluate(clone(model), Xf, y_perm, Xt, yt)
            if args.cv:
                cv = StratifiedKFold(n_splits=N_FOLDS, shuffle=True, random_state=SEED)
                r["cv_accuracy_shuffled"] = cross_val_score(
                    clone(model), Xf, y_perm, cv=cv, scoring="accuracy").mean()
            rows.append({"model": name, "run": f"shuffled_{i + 1}", **r})
            print(f"[{name}] shuffled run {i + 1}   train={r['train_accuracy']:.4f} "
                  f"test={r['test_accuracy']:.4f} balanced={r['test_balanced_accuracy']:.4f}"
                  + (f" cv={r['cv_accuracy_shuffled']:.4f}" if args.cv else ""))
        print(f"    ({time.time() - t0:.0f}s)")

    df = pd.DataFrame(rows)
    df.round(4).to_csv(OUT / f"label_shuffle_{version}.csv", index=False)

    # summary
    print(f"\n{version}: summary  (chance = {chance:.0%})")
    print(f"{'model':>5} {'real test':>10} {'real bal.':>10} | {'shuf test':>10} {'shuf bal.':>10} "
          f"{'shuf train':>11}")
    for name in df["model"].unique():
        d = df[df["model"] == name]
        real = d[d["run"] == "real_labels"].iloc[0]
        sh = d[d["run"] != "real_labels"]
        print(f"{name:>5} {real['test_accuracy']:>10.4f} {real['test_balanced_accuracy']:>10.4f} | "
              f"{sh['test_accuracy'].mean():>10.4f} {sh['test_balanced_accuracy'].mean():>10.4f} "
              f"{sh['train_accuracy'].mean():>11.4f}")
    worst = df[df["run"] != "real_labels"]["test_balanced_accuracy"].max()
    if worst > chance + 0.15:
        print(f"  WARNING: balanced accuracy on shuffled labels reached {worst:.2f} "
              f"(chance {chance:.2f}) -> check the pipeline for leakage")
    else:
        print("  OK: with shuffled labels the models fall to chance level.")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--versions", nargs="+", default=["proteincoding"],
                    choices=["allgenes", "proteincoding"])
    ap.add_argument("--repeats", type=int, default=3, help="number of independent label shuffles")
    ap.add_argument("--cv", action="store_true", help="also run 10-fold CV on the shuffled labels (slow)")
    args = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)

    if not LOGGED.exists():
        raise SystemExit(f"{LOGGED} not found. Run prepare_logged.py first.")
    print(f"Loading {LOGGED} ...")
    data = pd.read_pickle(LOGGED)
    assert data.index.is_unique
    X_all = data.drop(columns="label")
    enc = LabelEncoder().fit(data["label"])
    y = pd.Series(enc.transform(data["label"]), index=data.index)

    # same split as leakage_safe.py
    train_idx, test_idx = train_test_split(
        data.index, test_size=TEST_SIZE, random_state=SEED, stratify=y)
    print(f"samples: {len(data)} | train {len(train_idx)} | test {len(test_idx)} | "
          f"classes: {list(enc.classes_)}")

    for v in args.versions:
        run_version(v, X_all, y, train_idx, test_idx, args)
    print("\nDone. Results in", OUT)


if __name__ == "__main__":
    main()
