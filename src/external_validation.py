"""
External validation: train on TCGA (leakage-safe pipeline, experiment B), test on an
INDEPENDENT cohort (CPTAC from download_cptac.py).

    1. split / filter / undersample TCGA exactly like leakage_safe.py (all learned on TRAIN only)
    2. fit DT, RF, XGB on the TCGA train set
    3. score (a) the TCGA test set (reference) and (b) the external cohort
       The external genes are aligned to the training gene list; genes missing there are set to 0
       (= TPM 0) and counted.  NOTHING is learned from the external data.

Only the classes that exist in the external cohort can be scored (THCA is probably missing).
Accuracy / balanced accuracy / macro-F1 are computed over the classes that are present.

Put this file in:  src/external_validation.py   (next to src/baseline.py, it imports from it)
Run from the project root (after prepare_logged.py and download_cptac.py):
    python src\\external_validation.py                         # proteincoding (default)
    python src\\external_validation.py --versions allgenes proteincoding

How to read it: a small drop vs the TCGA test is normal (different centres, kits, sequencers).
A huge drop means the models learned cohort-specific signal (batch effects), not only biology.
Look at the per-class recall: it shows WHICH cancer type breaks.

Output (experiments/leakage_safe/results_external/):
    external_<version>_summary.csv        TCGA test vs external, per model
    external_<version>_per_class.csv      recall per cancer type, per model
    external_<version>_cm_<model>.csv     confusion matrix (rows = true, columns = predicted)
"""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.metrics import (accuracy_score, balanced_accuracy_score, confusion_matrix,
                             f1_score)
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder

from baseline import SEED, TEST_SIZE, make_models

LOGGED = Path("experiments/leakage_safe/data/tcga_5cancers_logged.pkl")
EXTERNAL = Path("data/external/cptac_logged.pkl")
GENE_TYPES = Path("data/raw/gene_types.csv")
OUT = Path("experiments/leakage_safe/results_external")
QNT_CUT = 0.25


def run_version(version, X_all, y, train_idx, test_idx, ext, y_ext, enc):
    print(f"\n=== {version} ===")
    cols = list(X_all.columns)
    if version == "proteincoding":
        gt = pd.read_csv(GENE_TYPES, index_col=0)["gene_type"]
        cols = [g for g in cols if gt.get(g) == "protein_coding"]

    X_tr = X_all.loc[train_idx, cols]
    means = X_tr.mean(axis=0)
    keep = means.index[means > means.quantile(QNT_CUT)]      # TRAIN only
    X_tr, X_te = X_tr[keep], X_all.loc[test_idx, keep]
    y_tr, y_te = y.loc[train_idx], y.loc[test_idx]

    n = int(y_tr.value_counts().min())
    sel = pd.concat([y_tr[y_tr == c].sample(n=n, random_state=SEED)
                     for c in sorted(y_tr.unique())]).index
    Xf, yf = X_tr.loc[sel], y_tr.loc[sel]

    X_ext = ext.reindex(columns=keep)
    n_missing = int(X_ext.isna().all(axis=0).sum())
    X_ext = X_ext.fillna(0.0)
    print(f"training genes: {len(keep)} | missing in the external data: {n_missing} (set to 0)")

    # how similar are the two cohorts? (mean expression per gene, train vs external)
    present = X_ext.columns[~ext.reindex(columns=keep).isna().all(axis=0).to_numpy()]
    corr = Xf[present].mean().corr(X_ext[present].mean(), method="spearman")
    shift = float(X_ext[present].mean().mean() - Xf[present].mean().mean())
    print(f"per-gene mean expression, TCGA train vs external: Spearman = {corr:.3f}, "
          f"average shift = {shift:+.2f} log2 units")

    Xf_a, Xte_a = Xf.to_numpy(np.float32), X_te.to_numpy(np.float32)
    Xex_a, yex = X_ext.to_numpy(np.float32), y_ext.to_numpy()
    classes_present = sorted(np.unique(yex))
    names_present = [enc.classes_[c] for c in classes_present]
    print(f"external samples: {len(yex)} | classes present: {names_present}")

    summary, per_class = [], []
    for name, model in make_models().items():
        m = clone(model).fit(Xf_a, yf.to_numpy())
        p_te, p_ex = m.predict(Xte_a), m.predict(Xex_a)
        summary.append({
            "model": name,
            "tcga_test_accuracy": accuracy_score(y_te, p_te),
            "tcga_test_balanced_acc": balanced_accuracy_score(y_te, p_te),
            "external_accuracy": accuracy_score(yex, p_ex),
            "external_balanced_acc": balanced_accuracy_score(yex, p_ex),
            "external_f1_macro": f1_score(yex, p_ex, labels=classes_present, average="macro",
                                          zero_division=0),
            "n_external": len(yex), "genes_missing": n_missing})
        row = {"model": name}
        for c, cname in zip(classes_present, names_present):
            row[f"recall_{cname}"] = float(np.mean(p_ex[yex == c] == c))
            row[f"n_{cname}"] = int((yex == c).sum())
        per_class.append(row)
        pd.DataFrame(confusion_matrix(yex, p_ex, labels=range(len(enc.classes_)))[classes_present],
                     index=names_present, columns=enc.classes_
                     ).to_csv(OUT / f"external_{version}_cm_{name}.csv")
        print(f"[{name}] TCGA test acc={summary[-1]['tcga_test_accuracy']:.4f} | "
              f"EXTERNAL acc={summary[-1]['external_accuracy']:.4f} "
              f"balanced={summary[-1]['external_balanced_acc']:.4f}")

    s, pc = pd.DataFrame(summary).round(4), pd.DataFrame(per_class).round(4)
    s.to_csv(OUT / f"external_{version}_summary.csv", index=False)
    pc.to_csv(OUT / f"external_{version}_per_class.csv", index=False)
    print("\nrecall per cancer type on the external cohort:")
    print(pc.to_string(index=False))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--versions", nargs="+", default=["proteincoding"],
                    choices=["allgenes", "proteincoding"])
    args = ap.parse_args()
    for f, hint in ((LOGGED, "prepare_logged.py"), (EXTERNAL, "download_cptac.py")):
        if not f.exists():
            raise SystemExit(f"{f} not found. Run {hint} first.")
    OUT.mkdir(parents=True, exist_ok=True)

    tcga = pd.read_pickle(LOGGED)
    ext_df = pd.read_pickle(EXTERNAL)
    assert tcga.index.is_unique and ext_df.index.is_unique
    overlap = set(tcga.index) & set(ext_df.index)
    assert not overlap, f"{len(overlap)} samples are in both TCGA and the external set!"
    assert not any(str(i).startswith("TCGA-") for i in ext_df.index), "external set contains TCGA samples"

    X_all = tcga.drop(columns="label")
    enc = LabelEncoder().fit(tcga["label"])
    y = pd.Series(enc.transform(tcga["label"]), index=tcga.index)
    unknown = set(ext_df["label"]) - set(enc.classes_)
    assert not unknown, f"unknown external labels: {unknown}"
    y_ext = pd.Series(enc.transform(ext_df["label"]), index=ext_df.index)
    ext = ext_df.drop(columns="label")

    train_idx, test_idx = train_test_split(
        tcga.index, test_size=TEST_SIZE, random_state=SEED, stratify=y)   # same split as leakage_safe.py
    print(f"TCGA: {len(tcga)} samples (train {len(train_idx)}, test {len(test_idx)}) | "
          f"external: {len(ext)} samples {ext_df['label'].value_counts().to_dict()}")
    for v in args.versions:
        run_version(v, X_all, y, train_idx, test_idx, ext, y_ext, enc)
    print("\nDone. Results in", OUT)


if __name__ == "__main__":
    main()
