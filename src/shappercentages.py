import pandas as pd

r = pd.read_csv("experiments/leakage_safe/shap_selection/allgenes_XGB_shap_ranking.csv")
r["shap_pct"] = r["shap_global"] / r["shap_global"].sum() * 100
r["cum_pct"] = r["shap_pct"].cumsum()
print(r[["rank", "gene", "shap_pct", "cum_pct", "main_class"]].head(50))

# نسبة كل gene جوه كل class لوحده
for c in ["BRCA", "COAD", "LUAD", "OV", "THCA"]:
    r[f"pct_{c}"] = r[f"shap_{c}"] / r[f"shap_{c}"].sum() * 100