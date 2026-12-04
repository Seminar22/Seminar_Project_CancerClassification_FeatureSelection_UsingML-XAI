"""
Download an INDEPENDENT validation set from GDC: the CPTAC program (open-access RNA-seq,
STAR-Counts, Primary Tumor), mapped to the same 5 labels as the TCGA data.

CPTAC is processed with the same GDC pipeline, so gene names / TPM columns are identical
to what download_gdc.py already downloads.  It reuses parse_tar / fetch_batch from there.

Put this file in:  src/download_cptac.py   (next to src/download_gdc.py, it imports from it)
Run from the project root (venv active, internet needed):
    python src\\download_cptac.py --discover      # 1) ONLY list what exists, download nothing
    python src\\download_cptac.py                 # 2) download + build the validation table

Label mapping (see map_label):  Breast -> BRCA | Colon -> COAD | Ovary -> OV |
    Bronchus and lung + adenocarcinoma -> LUAD | Thyroid gland -> THCA (probably not in CPTAC)
    Everything else (kidney, pancreas, endometrium, ...) is ignored.

IMPORTANT - overlap with TCGA:  some older CPTAC samples are TCGA tumours (case id starts with
"TCGA-").  They are REMOVED, otherwise the validation set would not be independent.
Run --discover first and check how many cases are dropped and which classes are left.

Output:
    data/external/cptac_file_list.csv   every file found (with site / diagnosis / label / overlap flag)
    data/external/cptac_logged.pkl      label + genes, log2(TPM+1), one sample per patient
    data/external/cache/                per-batch cache (re-run to resume a broken download)
"""
import argparse
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
import requests

from download_gdc import API, BATCH, RETRIES, fetch_batch

EXT = Path("data/external")
FIELDS = ",".join([
    "file_id", "cases.submitter_id", "cases.project.project_id", "cases.primary_site",
    "cases.disease_type", "cases.diagnoses.primary_diagnosis",
    "cases.samples.submitter_id", "cases.samples.sample_type"])


def query_files() -> list:
    filters = {"op": "and", "content": [
        {"op": "in", "content": {"field": "cases.project.program.name", "value": ["CPTAC"]}},
        {"op": "in", "content": {"field": "data_category", "value": ["Transcriptome Profiling"]}},
        {"op": "in", "content": {"field": "data_type", "value": ["Gene Expression Quantification"]}},
        {"op": "in", "content": {"field": "analysis.workflow_type", "value": ["STAR - Counts"]}},
        {"op": "in", "content": {"field": "cases.samples.sample_type", "value": ["Primary Tumor"]}},
        {"op": "in", "content": {"field": "access", "value": ["open"]}},
    ]}
    params = {"filters": json.dumps(filters), "fields": FIELDS, "format": "JSON", "size": "5000"}
    last = None
    for _ in range(RETRIES):
        try:
            r = requests.get(f"{API}/files", params=params, timeout=120)
            r.raise_for_status()
            return r.json()["data"]["hits"]
        except requests.RequestException as e:
            last = e
            print("  retry (file list):", e)
            time.sleep(5)
    raise SystemExit(f"Could not list CPTAC files from GDC: {last}")


def map_label(site: str, diagnosis: str):
    """CPTAC case -> one of our 5 labels, or None."""
    site, diagnosis = (site or "").lower(), (diagnosis or "").lower()
    if site == "breast":
        return "BRCA"
    if site == "colon":
        return "COAD"
    if site == "ovary":
        return "OV"
    if site == "thyroid gland":
        return "THCA"
    if site == "bronchus and lung" and "adenocarcinoma" in diagnosis:
        return "LUAD"
    return None


def hits_to_table(hits: list) -> pd.DataFrame:
    rows = []
    for h in hits:
        cases = h.get("cases") or []
        if not cases:
            continue
        c = cases[0]
        tumor = [s for s in c.get("samples", []) if s.get("sample_type") == "Primary Tumor"]
        if not tumor:
            continue
        diag = (c.get("diagnoses") or [{}])[0].get("primary_diagnosis", "")
        site = c.get("primary_site", "")
        rows.append({"file_id": h["file_id"], "case": c["submitter_id"],
                     "sample": tumor[0]["submitter_id"],
                     "project": (c.get("project") or {}).get("project_id", ""),
                     "site": site, "disease_type": c.get("disease_type", ""),
                     "diagnosis": diag, "label": map_label(site, diag),
                     "tcga_overlap": c["submitter_id"].startswith("TCGA-")})
    return pd.DataFrame(rows)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--discover", action="store_true", help="list what exists, download nothing")
    args = ap.parse_args()
    EXT.mkdir(parents=True, exist_ok=True)

    print("Querying GDC for CPTAC RNA-seq files ...")
    table = hits_to_table(query_files())
    if table.empty:
        raise SystemExit("No CPTAC files found. Send me this message so I can fix the query.")
    table.to_csv(EXT / "cptac_file_list.csv", index=False)

    print(f"\n{len(table)} primary-tumour files, {table['case'].nunique()} cases")
    print("\nby project / primary site / label (files):")
    print(table.groupby(["project", "site", "label"], dropna=False).size().to_string())
    print(f"\nTCGA-overlap cases (will be removed): {int(table.loc[table.tcga_overlap, 'case'].nunique())}")

    keep = table[table["label"].notna() & ~table["tcga_overlap"]].drop_duplicates("case")
    print("\nusable independent samples per label (one per patient, no TCGA overlap):")
    print(keep["label"].value_counts().to_string())
    missing = [c for c in ["BRCA", "LUAD", "THCA", "OV", "COAD"] if c not in set(keep["label"])]
    if missing:
        print("classes with NO independent samples:", missing)
    if args.discover:
        print("\n--discover: nothing downloaded. Full list saved to", EXT / "cptac_file_list.csv")
        return
    if keep.empty:
        raise SystemExit("No usable samples after mapping / overlap removal.")

    id_to_sample = dict(zip(keep.file_id, keep["sample"]))
    ids = list(keep.file_id)
    cache = EXT / "cache"
    cache.mkdir(exist_ok=True)
    parts = []
    for i in range(0, len(ids), BATCH):
        chunk = ids[i:i + BATCH]
        cf = cache / f"batch_{i // BATCH:04d}.pkl"
        print(f"  {'cached' if cf.exists() else 'downloading'} {i + 1}-{i + len(chunk)} / {len(ids)}")
        parts.append(fetch_batch(chunk, id_to_sample, cf))
    mat = pd.concat(parts)
    labels = keep.set_index("sample")["label"].reindex(mat.index)
    assert labels.notna().all()
    out = np.log2(mat + 1)                      # same transform as the TCGA data
    out.insert(0, "label", labels.to_numpy())
    out.to_pickle(EXT / "cptac_logged.pkl")
    print("\nsaved", EXT / "cptac_logged.pkl", "|", out.shape[0], "samples,", out.shape[1] - 1, "genes")
    print(out["label"].value_counts().to_dict())


if __name__ == "__main__":
    main()
