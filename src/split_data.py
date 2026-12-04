"""
Step 0 - physical split into TWO separate files.

Reads the logged data (log2(TPM+1), per-value so no leakage) and writes:
    experiments/leakage_safe/data/tcga_5cancers_train.pkl   -> will be pre-processed (filter, undersample)
    experiments/leakage_safe/data/tcga_5cancers_test.pkl    -> stays untouched (all genes, natural distribution)

Same ratio / seed / stratification as before (TEST_SIZE, SEED from baseline.py).

Put this file in:  src/split_data.py
Run from the project root (after prepare_logged.py, before leakage_safe.py):
    python src\\split_data.py
"""
from pathlib import Path

import pandas as pd
from sklearn.model_selection import train_test_split

from baseline import SEED, TEST_SIZE

DATA_DIR = Path("experiments/leakage_safe/data")
LOGGED = DATA_DIR / "tcga_5cancers_logged.pkl"
TRAIN_FILE = DATA_DIR / "tcga_5cancers_train.pkl"
TEST_FILE = DATA_DIR / "tcga_5cancers_test.pkl"


def main():
    print(f"Loading {LOGGED} ...")
    data = pd.read_pickle(LOGGED)
    assert data.index.is_unique, "sample ids must be unique"
    print(f"samples: {data.shape[0]} | columns: {data.shape[1]}")

    train_idx, test_idx = train_test_split(
        data.index, test_size=TEST_SIZE, random_state=SEED, stratify=data["label"])
    assert not set(train_idx) & set(test_idx), "train/test overlap!"

    train, test = data.loc[train_idx], data.loc[test_idx]
    train.to_pickle(TRAIN_FILE)
    test.to_pickle(TEST_FILE)

    print(f"\ntrain -> {TRAIN_FILE} | {train.shape[0]} samples")
    print(train["label"].value_counts().sort_index().to_string())
    print(f"\ntest  -> {TEST_FILE} | {test.shape[0]} samples")
    print(test["label"].value_counts().sort_index().to_string())


if __name__ == "__main__":
    main()
