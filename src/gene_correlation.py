"""
Gene-gene correlation check (correlation between the FEATURES, not between cancer types).

Why it matters for feature selection / XAI: when many genes are highly correlated, importance
(SHAP, feature importance, ...) is split between them in an unstable way, so "the top 10 genes"
can be redundant copies of the same signal, or change from one model to another.
It does not hurt accuracy.

Two versions of the correlation are computed on the top-N most variable genes of the TRAIN file:
    overall       : on all samples. Inflated by tissue differences (a gene that is high in BRCA and
                    another that is high in BRCA are "correlated" just because both separate BRCA).
    within-class  : after subtracting each cancer type's own mean for every gene. This keeps only
                    real co-expression inside one cancer type.

Put this file in:  src/gene_correlation.py
Run from the project root (after split_data.py):
    python src\\gene_correlation.py
    python src\\gene_correlation.py --n-genes 3000 --threshold 0.9

Output (experiments/leakage_safe/analysis/):
    5_gene_correlation.png      histogram of |r| + clustered heatmaps (overall / within-class)
    gene_correlation_stats.csv  summary numbers
    gene_redundancy.csv         per gene: number of highly-correlated partners and its group
    gene_top_pairs.csv          the 50 most correlated gene pairs
"""
import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")  # save to files, no window needed
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.cluster.hierarchy import fcluster, leaves_list, linkage
from scipy.spatial.distance import squareform

BASE = Path("experiments/leakage_safe")
TRAIN_FILE = BASE / "data" / "tcga_5cancers_train.pkl"
THRESHOLDS = (0.5, 0.7, 0.8, 0.9)


def load_train(n_genes):
    if not TRAIN_FILE.exists():
        raise SystemExit(f"{TRAIN_FILE} not found. Run split_data.py first.")
    print(f"Loading {TRAIN_FILE} ...")
    df = pd.read_pickle(TRAIN_FILE)
    y = df["label"].astype(str).to_numpy()
    X = df.drop(columns="label")
    top = X.var(axis=0).nlargest(n_genes).index  # unsupervised: labels not used
    M = X[top].to_numpy(dtype=np.float64)
    print(f"train samples: {M.shape[0]} | genes used (top variable): {M.shape[1]}")
    return M, np.array(top), y


def corr(M):
    C = np.nan_to_num(np.corrcoef(M, rowvar=False), nan=0.0)
    np.fill_diagonal(C, 1.0)
    return C


def groups(C, thr):
    """Average-linkage clustering on 1-|r|; groups = genes whose average |r| is about >= thr."""
    D = 1 - np.abs(C)
    D = np.clip((D + D.T) / 2, 0, None)
    np.fill_diagonal(D, 0)
    L = linkage(squareform(D, checks=False), method="average")
    return L, fcluster(L, t=1 - thr, criterion="distance")


def summarize(C, thr, iu):
    a = np.abs(C[iu])
    partners = (np.abs(C) > thr).sum(axis=1) - 1  # minus the gene itself
    s = {"median |r|": np.median(a), "mean |r|": a.mean()}
    for t in THRESHOLDS:
        s[f"% of gene pairs with |r| > {t}"] = (a > t).mean() * 100
    s[f"% of genes with >=1 partner at |r| > {thr}"] = (partners > 0).mean() * 100
    s[f"median partners per gene at |r| > {thr}"] = float(np.median(partners))
    return s, partners


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--n-genes", type=int, default=2000, help="top-variable genes to analyse")
    ap.add_argument("--threshold", type=float, default=0.8, help="|r| above this = 'highly correlated'")
    ap.add_argument("--out", default=str(BASE / "analysis"), help="output folder")
    args = ap.parse_args()
    thr = args.threshold
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    M, genes, y = load_train(args.n_genes)
    G = len(genes)

    Mw = M.copy()  # within-class: remove each cancer type's own mean per gene
    for c in np.unique(y):
        m = y == c
        Mw[m] -= Mw[m].mean(axis=0)

    C_all, C_in = corr(M), corr(Mw)
    iu = np.triu_indices(G, k=1)

    s_all, p_all = summarize(C_all, thr, iu)
    s_in, p_in = summarize(C_in, thr, iu)
    stats = pd.DataFrame({"overall": s_all, "within_class": s_in})
    stats.round(3).to_csv(out / "gene_correlation_stats.csv")

    L_all, g_all = groups(C_all, thr)
    _, g_in = groups(C_in, thr)
    size_all = pd.Series(g_all).map(pd.Series(g_all).value_counts()).to_numpy()
    size_in = pd.Series(g_in).map(pd.Series(g_in).value_counts()).to_numpy()
    pd.DataFrame({
        "gene": genes,
        "partners_overall": p_all, "group_overall": g_all, "group_size_overall": size_all,
        "partners_within_class": p_in, "group_within_class": g_in, "group_size_within_class": size_in,
    }).sort_values("partners_overall", ascending=False).to_csv(out / "gene_redundancy.csv", index=False)

    r_all, r_in = C_all[iu], C_in[iu]
    k = min(50, r_all.size)
    idx = np.argpartition(np.abs(r_all), -k)[-k:]
    idx = idx[np.argsort(-np.abs(r_all[idx]))]
    pd.DataFrame({"gene_1": genes[iu[0][idx]], "gene_2": genes[iu[1][idx]],
                  "r_overall": r_all[idx].round(4), "r_within_class": r_in[idx].round(4)}
                 ).to_csv(out / "gene_top_pairs.csv", index=False)

    # ---- figure: histogram + heatmaps (same gene order = clustering of the overall matrix)
    order = leaves_list(L_all)
    fig, axes = plt.subplots(1, 3, figsize=(19, 5.8))
    w = np.ones(r_all.size) / r_all.size * 100
    axes[0].hist(np.abs(r_all), bins=50, range=(0, 1), weights=w, histtype="step", lw=2, label="overall")
    axes[0].hist(np.abs(r_in), bins=50, range=(0, 1), weights=w, histtype="step", lw=2, label="within-class")
    axes[0].axvline(thr, color="gray", ls="--", lw=1)
    axes[0].set_yscale("log")
    axes[0].set_xlabel("|r| between two genes")
    axes[0].set_ylabel("% of gene pairs (log scale)")
    axes[0].set_title(f"Distribution of gene-gene correlation ({G} genes)")
    axes[0].legend()
    for ax, C, title in ((axes[1], C_all, "Overall (includes tissue differences)"),
                         (axes[2], C_in, "Within-class (real co-expression)")):
        im = ax.imshow(C[np.ix_(order, order)], cmap="RdBu_r", vmin=-1, vmax=1, interpolation="nearest")
        ax.set_title(title)
        ax.set_xlabel("genes (clustered order)")
        ax.set_ylabel("genes (clustered order)")
        ax.set_xticks([])
        ax.set_yticks([])
        plt.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    fig.tight_layout()
    fig.savefig(out / "5_gene_correlation.png", dpi=130)
    plt.close(fig)

    # ---- printed summary
    print(f"\nGene-gene correlation on the top {G} variable genes (train only), threshold |r| > {thr}")
    print(stats.round(2).to_string())
    for name, g in (("overall", g_all), ("within-class", g_in)):
        sizes = pd.Series(g).value_counts()
        multi = sizes[sizes > 1]
        print(f"\n[{name}] {G} genes -> {len(sizes)} groups at |r| ~ {thr} "
              f"({int((sizes == 1).sum())} genes alone, {len(multi)} groups with 2+ genes)")
        if len(multi):
            print("  largest groups (sizes):", ", ".join(map(str, multi.head(8).tolist())))
    print("\nDone. Figures and tables in", out)


if __name__ == "__main__":
    main()
