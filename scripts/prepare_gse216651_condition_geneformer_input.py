from __future__ import annotations

import argparse
import json
import pickle
from pathlib import Path

import anndata as ad
import numpy as np
import pandas as pd
from scipy import sparse

DEFAULT_INPUT = Path(r"D:\Python\geneformer_oa\data\GSE216651_myeloid_raw_annotated.h5ad")
DEFAULT_REPO_ROOT = Path(r"D:\Python\geneformer_oa\Geneformer_repo")
DEFAULT_OUT = Path(r"D:\Python\geneformer_oa\data\gse216651_condition_geneformer_input.h5ad")
DEFAULT_SUMMARY_DIR = Path(r"D:\Python\geneformer_oa\output\gse216651_condition_prep")

COND_MAP = {
    "OA": "OA",
    "Normal": "Normal",
    "Healthy": "Normal",
    "healthy": "Normal",
    "control": "Normal",
    "Ctrl": "Normal",
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Prepare GSE216651-only Geneformer input for OA/Normal training.")
    parser.add_argument("--input-h5ad", default=str(DEFAULT_INPUT))
    parser.add_argument("--repo-root", default=str(DEFAULT_REPO_ROOT))
    parser.add_argument("--out-h5ad", default=str(DEFAULT_OUT))
    parser.add_argument("--summary-dir", default=str(DEFAULT_SUMMARY_DIR))
    return parser.parse_args()


def normalize_condition(series: pd.Series) -> pd.Series:
    values = series.astype(str)
    return values.map(lambda x: COND_MAP.get(x, x))


def load_gene_symbol_map(repo_root: Path) -> dict[str, str]:
    mapping = pickle.load(open(repo_root / "geneformer" / "gene_name_id_dict_gc104M.pkl", "rb"))
    out = {}
    for symbol, ensembl in mapping.items():
        if symbol is None or ensembl is None:
            continue
        out[str(symbol).upper()] = str(ensembl).split(".")[0]
    return out


def collapse_duplicates(adata: ad.AnnData) -> ad.AnnData:
    ids = adata.var["ensembl_id"].astype(str).to_numpy()
    uniq, inverse = np.unique(ids, return_inverse=True)
    if len(uniq) == adata.n_vars:
        return adata
    mapper = sparse.csr_matrix(
        (np.ones(adata.n_vars, dtype=np.int8), (np.arange(adata.n_vars), inverse)),
        shape=(adata.n_vars, len(uniq)),
    )
    new_x = adata.X @ mapper
    symbols = adata.var["gene_symbol"].astype(str).to_numpy()
    symbol_df = (
        pd.DataFrame({"ensembl_id": ids, "gene_symbol": symbols})
        .drop_duplicates("ensembl_id")
        .set_index("ensembl_id")
    )
    new_var = pd.DataFrame(index=pd.Index(uniq, name="ensembl_id"))
    new_var["ensembl_id"] = new_var.index.astype(str)
    fallback = pd.Series(new_var.index.astype(str), index=new_var.index)
    new_var["gene_symbol"] = symbol_df.reindex(new_var.index)["gene_symbol"].combine_first(fallback).to_numpy()
    return ad.AnnData(X=new_x.tocsr(), obs=adata.obs.copy(), var=new_var)


def main() -> None:
    args = parse_args()
    input_h5ad = Path(args.input_h5ad)
    repo_root = Path(args.repo_root)
    out_h5ad = Path(args.out_h5ad)
    summary_dir = Path(args.summary_dir)
    summary_dir.mkdir(parents=True, exist_ok=True)

    symbol_to_ens = load_gene_symbol_map(repo_root)
    adata = ad.read_h5ad(input_h5ad)
    obs = adata.obs.copy()
    obs["dataset"] = "GSE216651"
    obs["condition_std"] = normalize_condition(obs["condition"])
    obs["geneformer_label"] = obs["condition_std"]
    obs["sample_id"] = "GSE216651__" + obs["batch"].astype(str)
    obs["source_batch"] = obs["batch"].astype(str)
    obs["source_celltype"] = obs["major_celltype"].astype(str)
    obs["source_barcode"] = obs.index.astype(str)
    obs.index = "GSE216651__" + obs.index.astype(str)

    var = adata.var.copy()
    if len(var.index) == 0:
        var = pd.DataFrame(index=pd.Index(adata.var_names.astype(str)))
    var.index = var.index.astype(str)
    var["gene_symbol"] = var.get("gene_symbol", pd.Series(var.index, index=var.index)).astype(str)
    var["ensembl_id"] = pd.Index(var["gene_symbol"].str.upper()).map(symbol_to_ens)
    valid = var["ensembl_id"].notna() & var["ensembl_id"].astype(str).str.startswith("ENS")

    x = sparse.csr_matrix(adata.layers["counts"] if "counts" in adata.layers else adata.X)
    sub = ad.AnnData(X=x[:, valid.to_numpy()], obs=obs, var=var.loc[valid].copy())
    sub.var["ensembl_id"] = sub.var["ensembl_id"].astype(str).str.replace(r"\.\d+$", "", regex=True)
    sub = collapse_duplicates(sub)
    sub.var_names = sub.var["ensembl_id"].astype(str)
    sub.var_names_make_unique()
    sub.X = sub.X.tocsr().astype(np.int32)
    sub.layers["counts"] = sub.X.copy()
    sub.var = sub.var[["ensembl_id", "gene_symbol"]].copy()

    out_h5ad.parent.mkdir(parents=True, exist_ok=True)
    sub.write_h5ad(out_h5ad)

    obs_summary = (
        sub.obs.groupby(["condition_std", "sample_id"], observed=True)
        .size()
        .reset_index(name="n_cells")
        .sort_values(["condition_std", "sample_id"])
    )
    obs_summary.to_csv(summary_dir / "gse216651_condition_sample_summary.csv", index=False)

    summary = {
        "output_h5ad": str(out_h5ad),
        "input_h5ad": str(input_h5ad),
        "n_obs": int(sub.n_obs),
        "n_vars": int(sub.n_vars),
        "condition_counts": sub.obs["condition_std"].value_counts().to_dict(),
        "sample_counts": sub.obs["sample_id"].value_counts().sort_index().to_dict(),
    }
    with open(summary_dir / "gse216651_condition_prep_summary.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)

    print(json.dumps(summary, ensure_ascii=False))


if __name__ == "__main__":
    main()
