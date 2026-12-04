from pathlib import Path
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (accuracy_score, classification_report,
                             confusion_matrix, f1_score, precision_score,
                             recall_score)
from sklearn.preprocessing import LabelEncoder
from sklearn.tree import DecisionTreeClassifier
from xgboost import XGBClassifier

SEED = 42
TCGA_PATH = Path("experiments/paper_baseline/data/tcga_5cancers_proteincoding_balanced.csv")
# لو ملفك اسمه allgenes بدل proteincoding غيّر السطر اللي فوق لـ tcga_5cancers_allgenes_balanced.csv
DEPMAP_PATH = Path("experiments/paper_baseline/data/depmap_external_test.csv")
RES = Path("experiments/paper_baseline/results_external_depmap")


def make_models() -> dict:
    return {
        "DT": DecisionTreeClassifier(max_depth=3, max_leaf_nodes=5,
                                     criterion="entropy", random_state=SEED),
        "RF": RandomForestClassifier(n_estimators=100, min_samples_split=2, max_depth=3,
                                     criterion="log_loss", random_state=SEED, n_jobs=-1),
        "XGB": XGBClassifier(objective="multi:softmax", max_depth=3, tree_method="hist",
                             random_state=SEED, n_jobs=-1),
    }


def main():
    RES.mkdir(parents=True, exist_ok=True)

    print("Loading TCGA (Train) and DepMap (External Test)...")
    train_df = pd.read_csv(TCGA_PATH, index_col=0)
    test_df = pd.read_csv(DEPMAP_PATH, index_col=0)

    # إيجاد الجينات المشتركة وتوحيد الترتيب
    train_genes = set(train_df.columns) - {"label"}
    test_genes = set(test_df.columns) - {"label"}
    common_genes = sorted(train_genes & test_genes)

    print(f"TCGA genes: {len(train_genes)} | DepMap genes: {len(test_genes)} | Common: {len(common_genes)}")
    if len(common_genes) == 0:
        raise ValueError(
            "مفيش جينات مشتركة! راجع أسماء أعمدة الجينات في ملف TCGA (ممكن تكون Ensembl IDs زي ENSG... مش Gene Symbols)."
        )

    X_train = train_df[common_genes].astype("float32")
    X_test = test_df[common_genes].astype("float32")

    enc = LabelEncoder().fit(train_df["label"])
    y_train = enc.transform(train_df["label"])
    y_test = enc.transform(test_df["label"])

    print(f"Train (TCGA): {X_train.shape} | External Test (DepMap): {X_test.shape}")
    print(f"Classes: {list(enc.classes_)}\n")

    rows = []
    for name, model in make_models().items():
        model.fit(X_train, y_train)
        pred = model.predict(X_test)

        acc = accuracy_score(y_test, pred)
        f1 = f1_score(y_test, pred, average="macro")
        prec = precision_score(y_test, pred, average="macro", zero_division=0)
        rec = recall_score(y_test, pred, average="macro", zero_division=0)

        rows.append({"model": name, "accuracy": acc, "precision": prec, "recall": rec, "f1": f1})
        print(f"=== [{name}] External Test on DepMap ===")
        print(f"Accuracy={acc:.4f} | Macro F1={f1:.4f}")
        print(classification_report(y_test, pred, target_names=enc.classes_, zero_division=0))

        cm = pd.DataFrame(confusion_matrix(y_test, pred), index=enc.classes_, columns=enc.classes_)
        cm.to_csv(RES / f"external_cm_{name}.csv")

    pd.DataFrame(rows).round(4).to_csv(RES / "external_test_metrics.csv", index=False)
    print(f"Done. Results saved to {RES}/")


if __name__ == "__main__":
    main()