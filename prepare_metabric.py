from pathlib import Path
import pandas as pd

RAW_DIR = Path("data/raw/metabric")
EXPR_FILE = RAW_DIR / "data_mrna_illumina_microarray.txt"
CLIN_FILE = RAW_DIR / "data_clinical_patient.txt"
OUT_CSV = Path("experiments/paper_baseline/data/metabric_pam50.csv")

# 1. قراءة الـ Expression وقلبه (Transpose) عشان الصفوف تبقى عينات والأعمدة جينات
expr = pd.read_csv(EXPR_FILE, sep="\t")
expr = expr.dropna(subset=["Hugo_Symbol"]).drop_duplicates(subset=["Hugo_Symbol"])
expr = expr.drop(columns=["Entrez_Gene_Id"], errors="ignore").set_index("Hugo_Symbol")
expr = expr.T  # دلوقتي الـ index هو PATIENT_ID والأعمدة هي الجينات

# 2. قراءة الـ Clinical file (بنستخدم comment='#' عشان نتخطى أول 4 سطور وصف)
clin = pd.read_csv(CLIN_FILE, sep="\t", comment="#")
clin = clin.set_index("PATIENT_ID")[["CLAUDIN_SUBTYPE"]].rename(columns={"CLAUDIN_SUBTYPE": "label"})

# 3. الاحتفاظ بالـ 5 Molecular Subtypes الأساسيين (PAM50) فقط
valid_subtypes = ["LumA", "LumB", "Her2", "Basal", "Normal"]
clin = clin[clin["label"].isin(valid_subtypes)]

# 4. الدمج وإزالة أي جينات فيها قيم ناقصة
df = expr.join(clin, how="inner")
X = df.drop(columns=["label"]).dropna(axis=1)
final_df = pd.concat([X, df["label"]], axis=1)

OUT_CSV.parent.mkdir(parents=True, exist_ok=True)
final_df.to_csv(OUT_CSV)

print(f"Saved: {OUT_CSV}")
print(f"Shape: {final_df.shape[0]} samples x {final_df.shape[1] - 1} genes")
print(final_df["label"].value_counts())