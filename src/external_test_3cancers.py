import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (accuracy_score, classification_report,
                             confusion_matrix, f1_score, precision_score,
                             recall_score)
from sklearn.preprocessing import LabelEncoder
from sklearn.tree import DecisionTreeClassifier
from xgboost import XGBClassifier

warnings.filterwarnings("ignore", message=".*ill-defined.*")

SEED = 42
DATA_DIR = Path("experiments/paper_baseline/data")
DEPMAP_PATH = DATA_DIR / "depmap_5cancers_balanced.csv"
RES_DIR = Path("experiments/paper_baseline/results_external_3cancers")

DEPMAP_TO_TCGA = {
    "Breast": "BRCA",
    "Lung": "LUAD",
    "Bowel": "COAD",
}
SHARED_CLASSES = ["BRCA", "COAD", "LUAD"]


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
    raise FileNotFoundError(f"مفيش ملف TCGA في {DATA_DIR}")


def evaluate_mode(mode_name: str, X_train, y_train_text, X_test, y_test_text):
    print(f"\n{'='*60}\nMODE: {mode_name}\n{'='*60}")
    enc = LabelEncoder().fit(y_train_text)
    y_train = enc.transform(y_train_text)
    y_test = enc.transform(y_test_text)

    shared_ids = enc.transform(SHARED_CLASSES)
    rows = []

    for name, model in make_models().items():
        model.fit(X_train, y_train)
        pred = model.predict(X_test)

        acc = accuracy_score(y_test, pred)
        prec = precision_score(y_test, pred, labels=shared_ids, average="macro", zero_division=0)
        rec = recall_score(y_test, pred, labels=shared_ids, average="macro", zero_division=0)
        f1 = f1_score(y_test, pred, labels=shared_ids, average="macro", zero_division=0)

        rows.append({"model": name, "accuracy": acc, "precision": prec, "recall": rec, "f1": f1})
        print(f"\n[{name}] Accuracy={acc:.4f} | Macro F1={f1:.4f} | Prec={prec:.4f} | Rec={rec:.4f}")

        cm_full = pd.DataFrame(
            confusion_matrix(y_test, pred, labels=range(len(enc.classes_))),
            index=enc.classes_,
            columns=enc.classes_,
        ).loc[SHARED_CLASSES]
        print("Confusion Matrix (Rows=True DepMap, Cols=Predicted):")
        print(cm_full)
        cm_full.to_csv(RES_DIR / f"{mode_name}_cm_{name}.csv")

    pd.DataFrame(rows).round(4).to_csv(RES_DIR / f"{mode_name}_metrics.csv", index=False)


def main():
    RES_DIR.mkdir(parents=True, exist_ok=True)

    tcga_path = find_tcga_file()
    print(f"Loading TCGA (Train): {tcga_path}")
    tcga = pd.read_csv(tcga_path, index_col=0)

    print(f"Loading DepMap (Test): {DEPMAP_PATH}")
    depmap = pd.read_csv(DEPMAP_PATH)

    # فلترة الـ 3 أنواع المشتركة في DepMap وتوحيد أسمائهم
    depmap["label"] = depmap["label"].map(DEPMAP_TO_TCGA)
    depmap = depmap.dropna(subset=["label"]).copy()

    # التأكد من أسماء الكلاسات في TCGA
    tcga_3 = tcga[tcga["label"].isin(SHARED_CLASSES)].copy()
    if len(tcga_3) == 0:
        raise ValueError(f"أسماء الـ labels في TCGA مختلفة! الموجودة: {tcga['label'].unique()}")

    # إيجاد الجينات المشتركة
    tcga_genes = set(tcga.columns) - {"label"}
    depmap_genes = set(depmap.columns) - {"label"}
    common_genes = sorted(tcga_genes & depmap_genes)

    print(f"\nTCGA genes: {len(tcga_genes)} | DepMap genes: {len(depmap_genes)} | Common: {len(common_genes)}")
    if len(common_genes) == 0:
        print("Sample TCGA columns:", list(tcga_genes)[:5])
        print("Sample DepMap columns:", list(depmap_genes)[:5])
        raise ValueError("مفيش جينات مشتركة بالاسم! ابعتلي أسماء الأعمدة اللي اتطبعت فوق.")

    X_train_3 = tcga_3[common_genes].astype("float32")
    X_train_5 = tcga[common_genes].astype("float32")
    X_test = depmap[common_genes].astype("float32")

    # فحص الـ scale بتاع الداتاسيتين (عشان نتأكد إن الاتنين log2(TPM+1))
    print(f"TCGA range   -> min: {X_train_5.values.min():.2f}, median: {np.median(X_train_5.values):.2f}, max: {X_train_5.values.max():.2f}")
    print(f"DepMap range -> min: {X_test.values.min():.2f}, median: {np.median(X_test.values):.2f}, max: {X_test.values.max():.2f}")
    print(f"\nDepMap External Test counts:\n{depmap['label'].value_counts()}")

    # 1. تدريب على الـ 3 المشتركين فقط -> اختبار على الـ 3
    evaluate_mode("3class_train_to_3class_test", X_train_3, tcga_3["label"], X_test, depmap["label"])

    # 2. تدريب على الـ 5 بتوع الورقة -> اختبار على الـ 3
    evaluate_mode("5class_train_to_3class_test", X_train_5, tcga["label"], X_test, depmap["label"])

    print(f"\nDone. Results saved in {RES_DIR}/")


if __name__ == "__main__":
    main()