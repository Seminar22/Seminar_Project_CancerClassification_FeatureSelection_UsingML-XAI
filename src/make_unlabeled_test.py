"""
Create an unlabeled, shuffled, anonymized version of the leakage-safe held-out test set
along with a separate ground-truth answer key CSV for post-prediction accuracy verification.

Reads (never modifies):
    experiments/leakage_safe/data/tcga_5cancers_test.pkl

Writes:
    experiments/leakage_safe/data/tcga_5cancers_test_unlabeled.pkl   (features only, NO 'label' column)
    experiments/leakage_safe/data/tcga_5cancers_test_answer_key.csv  (sample_id, original_sample_id, label)

Run from the project root:
    python src\\make_unlabeled_test.py
    python src\\make_unlabeled_test.py --csv          # also export unlabeled features as CSV
"""
import argparse
from pathlib import Path

import pandas as pd

from baseline import SEED

DATA_DIR = Path("experiments/leakage_safe/data")
TEST_FILE = DATA_DIR / "tcga_5cancers_test.pkl"
UNLABELED_FILE = DATA_DIR / "tcga_5cancers_test_unlabeled.pkl"
UNLABELED_CSV = DATA_DIR / "tcga_5cancers_test_unlabeled.csv"
ANSWER_KEY_FILE = DATA_DIR / "tcga_5cancers_test_answer_key.csv"


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--seed", type=int, default=SEED, help=f"shuffle seed (default: {SEED})")
    ap.add_argument("--csv", action="store_true", help="also write an unlabeled CSV file (slower & larger)")
    args = ap.parse_args()

    if not TEST_FILE.exists():
        raise SystemExit(f"{TEST_FILE} not found. Run prepare_logged.py and split_data.py first.")

    print(f"Loading held-out test set: {TEST_FILE} ...")
    test = pd.read_pickle(TEST_FILE)
    assert test.index.is_unique, "sample ids must be unique"
    assert "label" in test.columns, "expected 'label' column in test set"

    # Shuffle rows deterministically so row order reveals nothing about class
    shuffled = test.sample(frac=1.0, random_state=args.seed)

    # Anonymize sample IDs so TCGA barcodes cannot leak information
    anon_ids = [f"SAMPLE_{i:04d}" for i in range(1, len(shuffled) + 1)]

    # Separate answer key (for post-prediction accuracy verification only)
    answer_key = pd.DataFrame({
        "sample_id": anon_ids,
        "original_sample_id": shuffled.index.astype(str),
        "label": shuffled["label"].values,
    })

    # Unlabeled feature matrix (strictly no label column)
    unlabeled = shuffled.drop(columns="label").copy()
    unlabeled.index = pd.Index(anon_ids, name="sample_id")
    assert "label" not in unlabeled.columns, "label column must not exist in unlabeled file!"

    unlabeled.to_pickle(UNLABELED_FILE)
    answer_key.to_csv(ANSWER_KEY_FILE, index=False)

    print(f"\nUnlabeled test set -> {UNLABELED_FILE}")
    print(f"  shape: {unlabeled.shape[0]} samples x {unlabeled.shape[1]} genes (NO 'label' column)")
    print(f"  sample IDs: {unlabeled.index[0]} .. {unlabeled.index[-1]}")
    print(f"\nGround-truth key   -> {ANSWER_KEY_FILE}")
    print(f"  rows: {len(answer_key)} | class counts: {answer_key['label'].value_counts().sort_index().to_dict()}")

    if args.csv:
        print(f"\nExporting CSV copy -> {UNLABELED_CSV} ...")
        unlabeled.to_csv(UNLABELED_CSV)
        print("  CSV export complete.")


if __name__ == "__main__":
    main()
