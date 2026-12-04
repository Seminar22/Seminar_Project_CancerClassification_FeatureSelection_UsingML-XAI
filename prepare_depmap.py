from pathlib import Path
import pandas as pd

RAW_DIR = Path("data/raw/depmap")
EXPR_FILE = RAW_DIR / "OmicsExpressionTPMLogp1HumanProteinCodingGenes.csv"
META_FILE = RAW_DIR / "Model.csv"
OUT_CSV = Path("experiments/paper_baseline/data/depmap_external_test.csv")

# 1. قراءة الملفين وفلترة التكرارات
expr = pd.read_csv(EXPR_FILE)
meta = pd.read_csv(META_FILE)

if "ModelID" in expr.columns:
    if "IsDefaultEntryForModel" in expr.columns:
        mask = expr["IsDefaultEntryForModel"].astype(str).str.lower().isin(["yes", "true"])
        expr = expr[mask]
    expr = expr.set_index("ModelID")
else:
    expr = expr.rename(columns={expr.columns[0]: "ModelID"}).set_index("ModelID")

expr = expr[~expr.index.duplicated(keep="first")]
gene_cols = [c for c in expr.columns if "(" in c and c.endswith(")")]
if gene_cols:
    expr = expr[gene_cols]

# تنظيف أسماء الجينات لرموز HGNC (مثل TP53)
raw_symbols = [c.split(" (")[0] for c in expr.columns]
counts = pd.Series(raw_symbols).value_counts()
expr.columns = [sym if counts[sym] == 1 else col for sym, col in zip(raw_symbols, expr.columns)]

# 2. ربط أنواع DepMap بنفس الـ 5 سرطانات بتاعة TCGA
LINEAGE_TO_TCGA = {
    "Breast": "BRCA",
    "Lung": "LUAD",
    "Thyroid": "THCA",
    "Ovary/Fallopian Tube": "OV",
    "Bowel": "COAD",
}

labels = meta.set_index("ModelID")[["OncotreeLineage"]].dropna()
labels["label"] = labels["OncotreeLineage"].map(LINEAGE_TO_TCGA)
labels = labels.dropna(subset=["label"])[["label"]]

# 3. الدمج وحفظ ملف الـ External Test (بدون undersampling)
df = expr.join(labels, how="inner").dropna(axis=1)

OUT_CSV.parent.mkdir(parents=True, exist_ok=True)
df.to_csv(OUT_CSV)  # هيحفظ الـ ModelID كـ index زي ملف TCGA

print(f"Saved external test set to: {OUT_CSV}")
print(f"Shape: {df.shape[0]} samples x {df.shape[1] - 1} genes")
print(df["label"].value_counts())