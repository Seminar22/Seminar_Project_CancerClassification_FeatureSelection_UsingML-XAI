"""
External Test ONLY on METABRIC using models trained on TCGA (DT, RF, XGBoost).
All METABRIC samples are Breast Cancer (BRCA), so this tests cross-dataset
generalization (RNA-seq -> Microarray) and breaks down accuracy by PAM50 subtype.

Run from the project root (venv active):
    python src\\external_test_metabric.py
"""
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.tree import DecisionTreeClassifier
from xgboost import XGBClassifier

warnings.filterwarnings("ignore", message=".*ill-defined.*")

SEED = 42
TEST_SIZE = 0.2
DATA_DIR = Path("experiments/paper_baseline/data")
METABRIC_PATH = DATA_DIR / "metabric_pam50.csv"
RES_DIR = Path("experiments/paper_baseline/results_external_metabric")


def make_models() -> dict:
    return {
        "DT": DecisionTreeClassifier(max_depth=3, max_leaf_nodes=5,
                                     criterion="entropy", random_state=SEED),
        "RF": RandomForestClassifier(n_estimators=100, min_samples_split=2, max_depth=3,
                                     criterion="log_loss", random_state=SEED, n_jobs=-1),
        "XGB": XGBClassifier(objective="multi:softmax", max_depth=3, tree_method="hist",
                             random_state=SEED, n_jobs=-1),
    }


def find_tcga_file() -> Path:
    for fname in ["tcga_5cancers_proteincoding_balanced.csv", "tcga_5cancers_allgenes_balanced.csv"]:
        p = DATA_DIR / fname
        if p.exists():
            return p
    raise FileNotFoundError(f"ملف TCGA مش موجود في {DATA_DIR}")


def row_zscore(df: pd.DataFrame) -> pd.DataFrame:
    """Per-sample Z-score normalization to align RNA-seq and Microarray scales."""
    vals = df.to_numpy(dtype=np.float32)
    mean = vals.mean(axis=1, keepdims=True)
    std = vals.std(axis=1, keepdims=True) + 1e-8
    return pd.DataFrame((vals - mean) / std, index=df.index, columns=df.columns)


def evaluate(mode_name: str, X_train, y_train, X_test, subtypes, enc, brca_label: str):
    print(f"\n{'='*65}\nMODE: {mode_name}\n{'='*65}")
    summary_rows = []

    for name, model in make_models().items():
        model.fit(X_train, y_train)
        pred_ids = model.predict(X_test)
        pred_labels = pd.Series(enc.inverse_transform(pred_ids), index=X_test.index, name="predicted")

        brca_acc = (pred_labels == brca_label).mean()
        summary_rows.append({
            "mode": mode_name,
            "model": name,
            "brca_accuracy": round(brca_acc, 4),
            "correct_samples": int((pred_labels == brca_label).sum()),
            "total_samples": len(pred_labels),
        })

        print(f"\n[{name}] METABRIC Test Accuracy (predicted as {brca_label}): "
              f"{brca_acc:.4f} ({int((pred_labels == brca_label).sum())}/{len(pred_labels)})")

        # توزيع التوقعات على الـ 5 سرطانات
        dist = pred_labels.value_counts()
        print("Prediction distribution:", dist.to_dict())

        # تفصيل التوقعات حسب كل PAM50 Subtype
        breakdown = pd.crosstab(subtypes, pred_labels)
        breakdown["BRCA_Acc"] = (breakdown.get(brca_label, 0) / breakdown.sum(axis=1)).round(4)
        print("\nBreakdown by METABRIC Subtype:")
        print(breakdown)
        breakdown.to_csv(RES_DIR / f"{mode_name}_breakdown_{name}.csv")

    return summary_rows


def main():
    RES_DIR.mkdir(parents=True, exist_ok=True)

    tcga_path = find_tcga_file()
    print(f"Loading TCGA (Train): {tcga_path}")
    tcga = pd.read_csv(tcga_path, index_col=0)

    print(f"Loading METABRIC (External Test ONLY): {METABRIC_PATH}")
    metabric = pd.read_csv(METABRIC_PATH, index_col=0)

    # إيجاد الجينات المشتركة وتوحيد الترتيب
    tcga_genes = set(tcga.columns) - {"label"}
    meta_genes = set(metabric.columns) - {"label"}
    common_genes = sorted(tcga_genes & meta_genes)

    print(f"\nTCGA genes: {len(tcga_genes)} | METABRIC genes: {len(meta_genes)} | Common: {len(common_genes)}")
    if len(common_genes) == 0:
        print("Sample TCGA columns:", list(tcga_genes)[:5])
        print("Sample METABRIC columns:", list(meta_genes)[:5])
        raise ValueError("مفيش جينات مشتركة بالاسم! ابعتلي أسماء الأعمدة اللي اتطبعت فوق.")

    # اكتشاف اسم كلاس سرطان الثدي في TCGA أوتوماتيك (BRCA أو TCGA-BRCA)
    tcga_classes = list(tcga["label"].unique())
    brca_candidates = [c for c in tcga_classes if "BRCA" in str(c).upper()]
    if not brca_candidates:
        raise ValueError(f"ملقتش كلاس BRCA في ملف TCGA! الكلاسات الموجودة: {tcga_classes}")
    brca_label = brca_candidates[0]

    # نفس الـ 80% Train split بتاع baseline.py بالظبط
    X_tcga = tcga[common_genes].astype("float32")
    enc = LabelEncoder().fit(tcga["label"])
    y_tcga = enc.transform(tcga["label"])

    X_train, _, y_train, _ = train_test_split(
        X_tcga, y_tcga, test_size=TEST_SIZE, random_state=SEED, stratify=y_tcga
    )

    X_test = metabric[common_genes].astype("float32")
    subtypes = metabric["label"].rename("PAM50_Subtype")

    print(f"Train (TCGA 80%): {X_train.shape} | External Test (METABRIC): {X_test.shape}")
    print(f"TCGA range     -> min: {X_train.values.min():.2f}, median: {np.median(X_train.values):.2f}, max: {X_train.values.max():.2f}")
    print(f"METABRIC range -> min: {X_test.values.min():.2f}, median: {np.median(X_test.values):.2f}, max: {X_test.values.max():.2f}")

    all_rows = []
    # 1. اختبار مباشر بدون توحيد مقياس
    all_rows += evaluate("raw", X_train, y_train, X_test, subtypes, enc, brca_label)

    # 2. اختبار بعد توحيد المقياس لكل عينة (Per-Sample Z-score)
    all_rows += evaluate(
        "zscore_per_sample",
        row_zscore(X_train), y_train,
        row_zscore(X_test), subtypes, enc, brca_label,
    )

    summary_df = pd.DataFrame(all_rows)
    summary_df.to_csv(RES_DIR / "external_metabric_summary.csv", index=False)
    print(f"\nDone. Results saved in {RES_DIR}/")


if __name__ == "__main__":
    main()