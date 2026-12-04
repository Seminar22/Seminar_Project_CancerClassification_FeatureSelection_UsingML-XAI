"""
Per-class percentages of the SHAP ranking (reads the CSV written by shap_selection.py, trains nothing).

For every gene: how its SHAP importance is split between the cancer types (each row adds up to 100%).
Also adds the gene's share of the total importance (shap_pct) and the running total (cum_pct).

Put this file in:  src/shap_class_percent.py
Run from the project root (after shap_selection.py):
    python src\\shap_class_percent.py
    python src\\shap_class_percent.py --version proteincoding --top 30   # other sizes: change --top
    python src\\shap_class_percent.py --selector RF --dir shap_selection_noundersample

Output (same folder as the ranking):
    <version>_<selector>_class_percent.csv     all genes: rank, gene, main_class, shap_pct, cum_pct, pct_<class>...
    <version>_<selector>_class_percent.png     top-N genes, 100% stacked bars (one colour per cancer type)
"""
import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")  # save to files, no window needed
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

BASE = Path("experiments/leakage_safe")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--version", default="allgenes", choices=["allgenes", "proteincoding"])
    ap.add_argument("--selector", default="XGB", choices=["DT", "RF", "XGB"])
    ap.add_argument("--dir", default="shap_selection", help="sub-folder of experiments/leakage_safe")
    ap.add_argument("--top", type=int, default=50, help="genes shown in the table and the figure")
    args = ap.parse_args()

    folder = BASE / args.dir
    tag = f"{args.version}_{args.selector}"
    f = folder / f"{tag}_shap_ranking.csv"
    if not f.exists():
        raise SystemExit(f"{f} not found. Run shap_selection.py first.")
    r = pd.read_csv(f, index_col="gene")

    classes = [c[5:] for c in r.columns if c.startswith("shap_") and c != "shap_global"]
    S = r[[f"shap_{c}" for c in classes]]
    pct = S.div(S.sum(axis=1), axis=0) * 100          # row-wise: each gene adds up to 100%
    pct.columns = [f"pct_{c}" for c in classes]

    out = pd.DataFrame({"rank": r["rank"], "main_class": r["main_class"]}, index=r.index)
    out["shap_pct"] = r["shap_global"] / r["shap_global"].sum() * 100
    out["cum_pct"] = out["shap_pct"].cumsum()
    out = out.join(pct)
    out.round(2).to_csv(folder / f"{tag}_class_percent.csv")

    top = out.head(args.top)
    print(f"{tag}: top {len(top)} genes - % of each gene's SHAP importance per cancer type\n")
    show = top.round(1).reset_index()
    show.columns = [c.replace("pct_", "") if c.startswith("pct_") else c for c in show.columns]
    print(show.to_string(index=False))
    print(f"\ntop {len(top)} genes carry {top['cum_pct'].iloc[-1]:.1f}% of the total SHAP importance")
    print("main class of the top genes:", top["main_class"].value_counts().to_dict())

    # figure: 100% stacked bars
    d = top.iloc[::-1]                                  # rank 1 at the top
    cmap = plt.get_cmap("tab10")                        # same class colours as the other scripts
    y = np.arange(len(d))
    left = np.zeros(len(d))
    fig, ax = plt.subplots(figsize=(8.5, 0.33 * len(d) + 1.8))
    for i, c in enumerate(classes):
        v = d[f"pct_{c}"].to_numpy()
        ax.barh(y, v, left=left, color=cmap(i), label=c)
        left += v
    ax.set_yticks(y)
    ax.set_yticklabels([f"{g}  ({m})" for g, m in zip(d.index, d["main_class"])])
    ax.set_xlim(0, 100)
    ax.set_xlabel("% of the gene's SHAP importance per cancer type")
    ax.set_title(f"Class split of the top genes - {args.version}, selector {args.selector}", fontsize=10)
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.1), ncol=len(classes), fontsize=8)
    fig.tight_layout()
    fig.savefig(folder / f"{tag}_class_percent.png", dpi=150)
    plt.close(fig)
    print("\nSaved:", folder / f"{tag}_class_percent.csv", "and", folder / f"{tag}_class_percent.png")


if __name__ == "__main__":
    main()
