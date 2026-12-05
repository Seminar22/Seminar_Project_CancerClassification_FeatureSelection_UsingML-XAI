r"""
gene_to_cancer.py - for every selected gene, which cancer type is it linked to?

Two independent answers per gene:
  1) shap_main_class : the cancer type where the gene's mean|SHAP| is largest
                       (= the class the model uses this gene for the most; strength only, NOT direction)
  2) high_in         : the cancer type with the HIGHEST mean expression of the gene in TCGA train
                       (= the class where the gene is switched on; this gives the direction)
If the two agree, the story is simple: "gene is high in X and the model uses it to recognise X".

Inputs
  --genes     union genes csv           (e.g. shap_results_paper/proteincoding_union_tpaper_shap0.01_genes.csv)
  --rankings  one or more *_shap_ranking.csv (DT / RF / XGB) -> per-class SHAP is averaged over the models that have the gene
  --train     TCGA train pkl (genes as columns + "label")     [optional but recommended]
Output
  gene_to_cancer.csv  (+ a short summary printed)

Run (Windows PowerShell, one line):
python .\src\gene_to_cancer.py --genes shap_results_paper\proteincoding_union_tpaper_shap0.01_genes.csv --rankings shap_results_paper\proteincoding_XGB_shap_ranking.csv shap_results_paper\proteincoding_RF_shap_ranking.csv shap_results_paper\proteincoding_DT_shap_ranking.csv --train experiments\leakage_safe\data\tcga_5cancers_train.pkl
"""
import argparse
import pandas as pd

ap = argparse.ArgumentParser()
ap.add_argument("--genes", required=True)
ap.add_argument("--rankings", nargs="+", required=True)
ap.add_argument("--train")
ap.add_argument("--out", default="gene_to_cancer.csv")
a = ap.parse_args()

genes = pd.read_csv(a.genes)
genes = genes.set_index("gene") if "gene" in genes.columns else genes.set_index(genes.columns[0])

# per-class SHAP, averaged over the models, each model first turned into shares (rows sum to 1)
parts = []
for p in a.rankings:
    r = pd.read_csv(p, index_col="gene")
    cls = [c for c in r.columns if c.startswith("shap_") and c != "shap_global"]
    r = r[cls]
    r = r.div(r.sum(axis=1), axis=0)
    r.columns = [c[5:] for c in cls]
    parts.append(r)
shap_cls = pd.concat(parts).groupby(level=0).mean()
shap_cls = shap_cls.reindex(genes.index)

res = pd.DataFrame(index=genes.index)
if "rank" in genes.columns:
    res["rank"] = genes["rank"]
if "picked_by" in genes.columns:
    res["picked_by"] = genes["picked_by"]
if "mean_shap_share_pct" in genes.columns:
    res["importance_pct"] = genes["mean_shap_share_pct"]
res["shap_main_class"] = shap_cls.idxmax(axis=1)
res["shap_main_class_share"] = (shap_cls.max(axis=1) * 100).round(1)

if a.train:
    tr = pd.read_pickle(a.train)
    present = [g for g in genes.index if g in tr.columns]
    means = tr[present].groupby(tr["label"]).mean().T          # genes x classes
    res["high_in"] = means.idxmax(axis=1)
    top2 = means.apply(lambda r: r.nlargest(2).values, axis=1, result_type="expand")
    res["high_in_mean"] = top2[0].round(2)
    res["second_mean"] = top2[1].round(2)
    res["gap"] = (top2[0] - top2[1]).round(2)        # large gap = clean marker of one cancer
    res["agree"] = res["shap_main_class"] == res["high_in"]
    for c in means.columns:
        res[f"mean_{c}"] = means[c].round(2)

res.index.name = "gene"
res.sort_values("rank" if "rank" in res.columns else "shap_main_class").to_csv(a.out)
print(res.drop(columns=[c for c in res.columns if c.startswith("mean_")]).head(40).to_string())
print("\ngenes per cancer type (SHAP main class):")
print(res["shap_main_class"].value_counts().to_string())
if "agree" in res:
    print(f"\nSHAP class == highest-expression class for {res['agree'].mean()*100:.0f}% of genes")
print(f"\nsaved -> {a.out}")
