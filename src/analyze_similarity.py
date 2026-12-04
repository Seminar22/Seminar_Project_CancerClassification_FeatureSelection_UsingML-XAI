"""
Similarity analysis of the 5 cancer types (BRCA, COAD, LUAD, OV, THCA).

Question: are some cancers biologically close, and is that what the models confuse?

    1. Correlation matrix       -> how similar are the expression patterns
    2. PCA                      -> are the 5 types separated or overlapping clusters
    3. Hierarchical clustering  -> which type is closest to which
    4. Confusion matrix         -> which pairs the model confuses the most

Parts 1-3 are unsupervised and use the TRAIN file only (the test file is never opened).
The genes used are the top-N most variable genes of the train set (default 2000), z-scored.
Part 4 does not train anything: it reads the *_cm_*.csv files written by leakage_safe.py.

Put this file in:  src/analyze_similarity.py
Run from the project root (after split_data.py and leakage_safe.py):
    python src\\analyze_similarity.py
    python src\\analyze_similarity.py --n-genes 5000
    python src\\analyze_similarity.py --only-cm          # just redo the confusion matrices (fast)

Output (experiments/leakage_safe/analysis/):
    1_correlation.png, correlation_centroids.csv, correlation_samples_mean.csv
    2_pca.png, silhouette_per_class.csv
    3_dendrogram.png, dendrogram_merges.csv, ward_clusters_vs_classes.csv
    4_cm_<results-dir>_<file>.png (one per *_cm_*.csv), confusions_summary.csv
"""
import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")  # save to files, no window needed
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.cluster.hierarchy import dendrogram, linkage
from scipy.spatial.distance import squareform
from sklearn.cluster import AgglomerativeClustering
from sklearn.decomposition import PCA
from sklearn.metrics import adjusted_rand_score, silhouette_samples
from sklearn.preprocessing import StandardScaler

try:
    from baseline import SEED
except ImportError:  # keeps this script usable on its own
    SEED = 42

BASE = Path("experiments/leakage_safe")
TRAIN_FILE = BASE / "data" / "tcga_5cancers_train.pkl"
N_PCS = 10


# ------------------------------------------------------------------ helpers
def draw_heatmap(ax, M, labels, title, cmap="RdBu_r", fmt="{:.2f}", vmin=None, vmax=None):
    im = ax.imshow(M, cmap=cmap, vmin=vmin, vmax=vmax)
    ax.set_xticks(range(len(labels)))
    ax.set_xticklabels(labels, rotation=45, ha="right")
    ax.set_yticks(range(len(labels)))
    ax.set_yticklabels(labels)
    ax.set_title(title, fontsize=10)
    for i in range(M.shape[0]):
        for j in range(M.shape[1]):
            r, g, b, _ = im.cmap(im.norm(M[i, j]))
            dark_bg = (0.299 * r + 0.587 * g + 0.114 * b) < 0.5
            ax.text(j, i, fmt.format(M[i, j]), ha="center", va="center",
                    color="white" if dark_bg else "black", fontsize=9)
    plt.colorbar(im, ax=ax, fraction=0.046, pad=0.04)


def load_train(n_genes):
    if not TRAIN_FILE.exists():
        raise SystemExit(f"{TRAIN_FILE} not found. Run split_data.py first.")
    print(f"Loading {TRAIN_FILE} ...")
    df = pd.read_pickle(TRAIN_FILE)
    y = df["label"].astype(str).to_numpy()
    X = df.drop(columns="label")
    top = X.var(axis=0).nlargest(n_genes).index  # unsupervised: labels not used
    Z = StandardScaler().fit_transform(X[top].to_numpy(dtype=np.float64))
    print(f"train samples: {Z.shape[0]} | genes used (top variable): {Z.shape[1]}")
    return Z, y


# ------------------------------------------------------------------ 1. correlation
def correlation_section(Z, y, classes, out):
    print("\n[1/4] Correlation matrix")
    # (A) correlation between the class-average profiles (centroids)
    cent = np.vstack([Z[y == c].mean(axis=0) for c in classes])
    cent_corr = pd.DataFrame(np.corrcoef(cent), index=classes, columns=classes)

    # (B) mean Pearson correlation between individual samples, within and between types
    Zc = Z - Z.mean(axis=1, keepdims=True)
    Zc /= np.linalg.norm(Zc, axis=1, keepdims=True)
    S = Zc @ Zc.T
    k = len(classes)
    blk = np.zeros((k, k))
    for i, a in enumerate(classes):
        ia = np.where(y == a)[0]
        for j, b in enumerate(classes):
            ib = np.where(y == b)[0]
            sub = S[np.ix_(ia, ib)]
            if i == j:  # drop the self-correlation (=1) from the diagonal blocks
                m = len(ia)
                blk[i, j] = (sub.sum() - m) / (m * (m - 1))
            else:
                blk[i, j] = sub.mean()
    samp_corr = pd.DataFrame(blk, index=classes, columns=classes)

    cent_corr.round(4).to_csv(out / "correlation_centroids.csv")
    samp_corr.round(4).to_csv(out / "correlation_samples_mean.csv")

    fig, axes = plt.subplots(1, 2, figsize=(13, 5.5))
    draw_heatmap(axes[0], cent_corr.to_numpy(), classes,
                 "Correlation between cancer-type average profiles", vmin=-1, vmax=1)
    lim = float(np.abs(blk).max())
    draw_heatmap(axes[1], blk, classes,
                 "Mean sample-to-sample correlation\n(diagonal = within the same type)",
                 fmt="{:.3f}", vmin=-lim, vmax=lim)
    fig.tight_layout()
    fig.savefig(out / "1_correlation.png", dpi=150)
    plt.close(fig)

    off = cent_corr.where(~np.eye(k, dtype=bool)).stack()
    (a, b), r = off.idxmax(), off.max()
    print(f"  most similar pair (average profiles): {a} & {b}  (r = {r:.3f})")
    (a, b), r = off.idxmin(), off.min()
    print(f"  least similar pair                  : {a} & {b}  (r = {r:.3f})")
    return cent_corr


# ------------------------------------------------------------------ 2. PCA
def pca_section(Z, y, classes, colors, out):
    print("\n[2/4] PCA")
    pca = PCA(n_components=min(N_PCS, Z.shape[1], Z.shape[0] - 1), random_state=SEED)
    P = pca.fit_transform(Z)
    ev = pca.explained_variance_ratio_

    fig, axes = plt.subplots(1, 3, figsize=(18, 5.2))
    for ax, (a, b) in zip(axes[:2], [(0, 1), (0, 2)]):
        for c in classes:
            m = y == c
            ax.scatter(P[m, a], P[m, b], s=10, alpha=0.6, color=colors[c], label=c)
        ax.set_xlabel(f"PC{a + 1} ({ev[a] * 100:.1f}% var)")
        ax.set_ylabel(f"PC{b + 1} ({ev[b] * 100:.1f}% var)")
        ax.set_title(f"PC{a + 1} vs PC{b + 1}")
    axes[0].legend(markerscale=2.5)
    axes[2].bar(range(1, len(ev) + 1), ev * 100, color="#7f8fa6")
    axes[2].plot(range(1, len(ev) + 1), np.cumsum(ev) * 100, "o-", color="#c0392b")
    axes[2].set_xlabel("principal component")
    axes[2].set_ylabel("% variance (bars) / cumulative (line)")
    axes[2].set_title("Explained variance")
    fig.tight_layout()
    fig.savefig(out / "2_pca.png", dpi=150)
    plt.close(fig)

    sil = silhouette_samples(P, y)  # computed in the first PCs space
    per_class = pd.Series(sil).groupby(y).mean().rename("silhouette")
    per_class.round(4).to_csv(out / "silhouette_per_class.csv")
    print(f"  variance explained by PC1-PC3: {ev[:3].sum() * 100:.1f}%")
    print(f"  silhouette (1 = well separated, 0 = overlapping, <0 = mixed), first {P.shape[1]} PCs:")
    for c, v in per_class.items():
        print(f"    {c:<6} {v:.3f}")
    print(f"    overall {sil.mean():.3f}")
    return P


# ------------------------------------------------------------------ 3. hierarchical clustering
def clustering_section(P, y, classes, cent_corr, out):
    print("\n[3/4] Hierarchical clustering")
    # (a) dendrogram of the 5 cancer-type average profiles
    D = 1 - cent_corr.to_numpy()
    D = np.clip((D + D.T) / 2, 0, None)
    np.fill_diagonal(D, 0)
    L = linkage(squareform(D, checks=False), method="average")

    fig, ax = plt.subplots(figsize=(7, 4.5))
    dendrogram(L, labels=classes, ax=ax, color_threshold=0, leaf_rotation=0)
    ax.set_ylabel("distance (1 - correlation)")
    ax.set_title("Which cancer types are closest (average linkage)")
    fig.tight_layout()
    fig.savefig(out / "3_dendrogram.png", dpi=150)
    plt.close(fig)

    members = {i: [c] for i, c in enumerate(classes)}
    merges = []
    for step, (a, b, h, _) in enumerate(L, start=1):
        ga, gb = members[int(a)], members[int(b)]
        members[len(classes) + step - 1] = ga + gb
        merges.append({"step": step, "group_1": "+".join(ga), "group_2": "+".join(gb),
                       "distance": round(float(h), 4)})
        print(f"  step {step}: {{{', '.join(ga)}}} + {{{', '.join(gb)}}}  at distance {h:.3f}")
    pd.DataFrame(merges).to_csv(out / "dendrogram_merges.csv", index=False)

    # (b) can unsupervised clustering of the SAMPLES rediscover the cancer types?
    k = len(classes)
    cl = AgglomerativeClustering(n_clusters=k, linkage="ward").fit_predict(P)
    ct = pd.crosstab(pd.Series(cl, name="cluster"), pd.Series(y, name="true_class"))
    ct.to_csv(out / "ward_clusters_vs_classes.csv")
    purity = ct.max(axis=1).sum() / ct.to_numpy().sum()
    ari = adjusted_rand_score(y, cl)
    print(f"  Ward clustering of samples into {k} clusters (no labels used):")
    print(f"    adjusted Rand index = {ari:.3f}  (1 = perfect match with cancer types)")
    print(f"    purity              = {purity:.3f}")
    print(ct.to_string())


# ------------------------------------------------------------------ 4. confusion matrices
def confusion_section(result_dirs, out, top_k=5):
    print("\n[4/4] Confusion matrices")
    files = []
    for d in result_dirs:
        files += sorted(Path(d).glob("*_cm_*.csv"))
    if not files:
        print("  no *_cm_*.csv files found in:", ", ".join(map(str, result_dirs)))
        print("  run leakage_safe.py first (or pass --results <dir>)")
        return

    rows = []
    for f in files:
        cm = pd.read_csv(f, index_col=0)
        labels = list(cm.columns)
        M = cm.to_numpy()
        row_pct = np.divide(M, M.sum(axis=1, keepdims=True),
                            out=np.zeros(M.shape, dtype=float), where=M.sum(axis=1, keepdims=True) > 0) * 100
        errors = M.copy()
        np.fill_diagonal(errors, 0)
        tag = f"{f.parent.name}_{f.stem}"

        fig, axes = plt.subplots(1, 3, figsize=(18, 5.2))
        draw_heatmap(axes[0], M, labels, "Counts", cmap="Blues", fmt="{:.0f}")
        draw_heatmap(axes[1], row_pct, labels, "% of each true class (recall)", cmap="Blues", fmt="{:.1f}")
        draw_heatmap(axes[2], errors, labels, "Errors only (diagonal removed)", cmap="Reds", fmt="{:.0f}")
        for ax in axes:
            ax.set_xlabel("predicted")
            ax.set_ylabel("true")
        fig.suptitle(f"{tag}   accuracy = {np.trace(M) / M.sum():.4f}")
        fig.tight_layout()
        fig.savefig(out / f"4_cm_{tag}.png", dpi=150)
        plt.close(fig)

        # directed errors and symmetric pairs (A->B plus B->A)
        pairs = []
        for i, a in enumerate(cm.index):
            for j, b in enumerate(labels):
                if i != j and M[i, j] > 0:
                    rows.append({"file": tag, "true": a, "predicted": b, "count": int(M[i, j]),
                                 "pct_of_true_class": round(float(row_pct[i, j]), 2)})
                if i < j and (M[i, j] + M[j, i]) > 0:
                    pairs.append((int(M[i, j] + M[j, i]), a, b, int(M[i, j]), int(M[j, i])))
        pairs.sort(reverse=True)
        print(f"\n  {tag}: accuracy = {np.trace(M) / M.sum():.4f}, errors = {int(errors.sum())}")
        if not pairs:
            print("    no errors")
        for tot, a, b, ab, ba in pairs[:top_k]:
            print(f"    {a} <-> {b}: {tot} errors  ({a}->{b}: {ab}, {b}->{a}: {ba})")

    pd.DataFrame(rows, columns=["file", "true", "predicted", "count", "pct_of_true_class"]
                 ).to_csv(out / "confusions_summary.csv", index=False)


# ------------------------------------------------------------------ main
def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--n-genes", type=int, default=2000, help="top-variable genes for parts 1-3")
    ap.add_argument("--results", nargs="*", default=None,
                    help="results dir(s) with *_cm_*.csv (default: results and results_noundersample)")
    ap.add_argument("--out", default=str(BASE / "analysis"), help="output folder")
    ap.add_argument("--only-cm", action="store_true", help="skip parts 1-3, only confusion matrices")
    args = ap.parse_args()

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    result_dirs = args.results or [d for d in (BASE / "results", BASE / "results_noundersample") if d.exists()]

    if not args.only_cm:
        Z, y = load_train(args.n_genes)
        classes = sorted(set(y))
        cmap = plt.get_cmap("tab10")
        colors = {c: cmap(i) for i, c in enumerate(classes)}

        cent_corr = correlation_section(Z, y, classes, out)
        P = pca_section(Z, y, classes, colors, out)
        clustering_section(P, y, classes, cent_corr, out)

    confusion_section(result_dirs, out)
    print("\nDone. Figures and tables in", out)


if __name__ == "__main__":
    main()
