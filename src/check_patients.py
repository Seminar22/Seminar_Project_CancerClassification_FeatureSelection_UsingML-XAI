import pandas as pd

d = pd.read_pickle("experiments/leakage_safe/data/tcga_5cancers_logged.pkl")
print(d.index[:3].tolist())
print("samples:", len(d), "| unique patients:", d.index.str[:12].nunique())
print(d.index.str[13:15].value_counts())   # 01 = primary tumor, 11 = normal tissuepython src\check_patients.py