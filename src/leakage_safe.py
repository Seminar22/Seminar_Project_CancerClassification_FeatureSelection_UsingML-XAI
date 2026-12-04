"""
Experiment B - leakage-safe pipeline (train / test in two separate files).

Order of operations (everything that LEARNS from the data uses the TRAIN FILE only):
    0. split_data.py has already written two files from the logged data:
           tcga_5cancers_train.pkl   (pre-processed below)
           tcga_5cancers_test.pkl    (never pre-processed, never modified)
    1. gene subset: allgenes, or proteincoding (external annotation, no leakage)
    2. low-expression filter (mean > 25% quantile), computed on the TRAIN file only
    3. undersample the TRAIN set to its smallest class (test keeps its natural distribution)
    4. 10-fold CV inside the train set  -> mean +/- std
    5. final fit on train -> test metrics, ONCE
       (the test file is only column-selected with the gene list learned from train,
        so it matches the model's input; nothing is learned from it)

Put this file in:  src/leakage_safe.py   (next to src/baseline.py, it imports from it)
Run from the project root:
    python src\\prepare_logged.py       # once
    python src\\split_data.py           # once -> writes the train and test files
    python src\\leakage_safe.py
    python src\\leakage_safe.py --no-undersample   # ablation: only the filter is leakage-safe

Output (experiments/leakage_safe/results/  or  .../results_noundersample/):
    <version>_genes_kept.csv, <version>_cv.csv, <version>_test.csv
    <version>_cm_<model>.csv, <version>_report_<model>.csv (per-class precision/recall/F1)
"""
import argparse
import time
from pathlib import Path

import pandas as pd
from sklearn.metrics import (accuracy_score, balanced_accuracy_score, classification_report,
                             confusion_matrix, f1_score, precision_score, recall_score)
from sklearn.model_selection import StratifiedKFold, cross_validate
from sklearn.preprocessing import LabelEncoder

from baseline import N_FOLDS, SCORING, SEED, make_models

DATA_DIR = Path("experiments/leakage_safe/data")
TRAIN_FILE = DATA_DIR / "tcga_5cancers_train.pkl"
TEST_FILE = DATA_DIR / "tcga_5cancers_test.pkl"
UNLABELED_TEST_FILE = DATA_DIR / "tcga_5cancers_test_unlabeled.pkl"
ANSWER_KEY_FILE = DATA_DIR / "tcga_5cancers_test_answer_key.csv"
GENE_TYPES = Path("data/raw/gene_types.csv")
QNT_CUT = 0.25


def run(undersample: bool, unlabeled: bool = False):
    folder = "results" if undersample else "results_noundersample"
    if unlabeled:
        folder += "_unlabeled"
    res = Path("experiments/leakage_safe") / folder
    res.mkdir(parents=True, exist_ok=True)

    # ---------------- TRAIN file: the only data we learn from ----------------
    print(f"Loading train: {TRAIN_FILE} ...")
    train = pd.read_pickle(TRAIN_FILE)
    assert train.index.is_unique
    X_tr_all = train.drop(columns="label")
    enc = LabelEncoder().fit(train["label"])
    y_tr = pd.Series(enc.transform(train["label"]), index=train.index)
    print(f"train samples: {X_tr_all.shape[0]} | genes: {X_tr_all.shape[1]} | classes: {list(enc.classes_)}")
    print(f"train: {y_tr.value_counts().sort_index().to_dict()}")

    # ---------------- TEST file: loaded as-is, untouched ----------------
    if unlabeled:
        if not UNLABELED_TEST_FILE.exists():
            raise SystemExit(f"{UNLABELED_TEST_FILE} not found. Run src\\make_unlabeled_test.py first.")
        print(f"Loading UNLABELED test: {UNLABELED_TEST_FILE} ...")
        X_te_all = pd.read_pickle(UNLABELED_TEST_FILE)
        assert X_te_all.index.is_unique
        assert "label" not in X_te_all.columns, "unlabeled test file must not contain a 'label' column!"
        assert set(X_te_all.columns) == set(X_tr_all.columns), "train/test gene columns differ"
        y_te = None  # loaded strictly AFTER prediction from ANSWER_KEY_FILE
        print(f"test (unlabeled): {X_te_all.shape[0]} samples | genes: {X_te_all.shape[1]}")
    else:
        print(f"Loading test : {TEST_FILE} ...")
        test = pd.read_pickle(TEST_FILE)
        assert test.index.is_unique
        assert not set(train.index) & set(test.index), "train/test overlap!"
        X_te_all = test.drop(columns="label")
        assert set(X_te_all.columns) == set(X_tr_all.columns), "train/test gene columns differ"
        y_te = pd.Series(enc.transform(test["label"]), index=test.index)
        print(f"test : {X_te_all.shape[0]} samples {y_te.value_counts().sort_index().to_dict()}")

    for version in ["allgenes", "proteincoding"]:
        print(f"\n=== {version} ===")
        cols = list(X_tr_all.columns)
        if version == "proteincoding":
            gt = pd.read_csv(GENE_TYPES, index_col=0)["gene_type"]
            cols = [g for g in cols if gt.get(g) == "protein_coding"]
        print("genes before filter:", len(cols))

        # low-expression filter learned from the TRAIN file only
        X_tr = X_tr_all[cols]
        means = X_tr.mean(axis=0)
        keep = means.index[means > means.quantile(QNT_CUT)]
        X_tr = X_tr[keep]
        print("genes after train-only filter:", len(keep))
        pd.Series(list(keep), name="gene").to_csv(res / f"{version}_genes_kept.csv", index=False)

        # the test file is NOT pre-processed: we only pick the same columns the model was trained on
        X_te = X_te_all[keep]

        # undersample TRAIN only
        if undersample:
            n = int(y_tr.value_counts().min())
            sel = pd.concat([y_tr[y_tr == c].sample(n=n, random_state=SEED)
                             for c in sorted(y_tr.unique())]).index
            X_fit, y_fit = X_tr.loc[sel], y_tr.loc[sel]
            print(f"undersampled train: {n} per class -> {len(sel)} samples")
        else:
            X_fit, y_fit = X_tr, y_tr

        cv = StratifiedKFold(n_splits=N_FOLDS, shuffle=True, random_state=SEED)
        cv_rows, test_rows = [], []
        for name, model in make_models().items():
            t0 = time.time()
            scores = cross_validate(model, X_fit, y_fit, cv=cv, scoring=SCORING, n_jobs=1)
            row = {"model": name, "n_genes": len(keep)}
            for key in SCORING:
                row[f"{key}_mean"] = scores[f"test_{key}"].mean()
                row[f"{key}_std"] = scores[f"test_{key}"].std()
            cv_rows.append(row)
            print(f"[{name}] CV   acc={row['accuracy_mean']:.4f} f1={row['f1_mean']:.4f} "
                  f"({time.time() - t0:.0f}s)")

            model.fit(X_fit, y_fit)                      # final fit, then test ONCE
            pred = model.predict(X_te)
            if unlabeled:
                pd.DataFrame({
                    "sample_id": X_te.index,
                    "predicted_label": enc.inverse_transform(pred),
                }).to_csv(res / f"{version}_predictions_{name}.csv", index=False)
                if y_te is None:
                    if not ANSWER_KEY_FILE.exists():
                        raise SystemExit(f"{ANSWER_KEY_FILE} not found for accuracy verification.")
                    key = pd.read_csv(ANSWER_KEY_FILE).set_index("sample_id").loc[X_te.index]
                    assert not set(train.index) & set(key["original_sample_id"]), "train/test overlap!"
                    y_te = pd.Series(enc.transform(key["label"]), index=X_te.index)
            test_rows.append({
                "model": name, "n_genes": len(keep),
                "accuracy": accuracy_score(y_te, pred),
                "balanced_accuracy": balanced_accuracy_score(y_te, pred),
                "precision_macro": precision_score(y_te, pred, average="macro", zero_division=0),
                "recall_macro": recall_score(y_te, pred, average="macro", zero_division=0),
                "f1_macro": f1_score(y_te, pred, average="macro", zero_division=0),
            })
            print(f"[{name}] TEST acc={test_rows[-1]['accuracy']:.4f} "
                  f"macroF1={test_rows[-1]['f1_macro']:.4f}")
            pd.DataFrame(confusion_matrix(y_te, pred), index=enc.classes_, columns=enc.classes_
                         ).to_csv(res / f"{version}_cm_{name}.csv")
            pd.DataFrame(classification_report(y_te, pred, target_names=enc.classes_,
                                               output_dict=True, zero_division=0)
                         ).T.round(4).to_csv(res / f"{version}_report_{name}.csv")

        pd.DataFrame(cv_rows).round(4).to_csv(res / f"{version}_cv.csv", index=False)
        pd.DataFrame(test_rows).round(4).to_csv(res / f"{version}_test.csv", index=False)

    print("\nDone. Results in", res)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--no-undersample", action="store_true",
                    help="train on the natural (imbalanced) train set")
    ap.add_argument("--unlabeled", action="store_true",
                    help="predict on tcga_5cancers_test_unlabeled.pkl and score against answer key")
    args = ap.parse_args()
    run(undersample=not args.no_undersample, unlabeled=args.unlabeled)
