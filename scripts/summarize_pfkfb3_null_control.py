from __future__ import annotations

import argparse
import json
import math
import pickle
import sys
from collections import defaultdict
from pathlib import Path

import anndata as ad
import numpy as np
import pandas as pd
from scipy import sparse
from scipy.stats import ranksums

PROJECT_ROOT = Path(r"D:\Python\geneformer_oa")
REPO_ROOT = PROJECT_ROOT / "Geneformer_repo"
for path_str in [str(PROJECT_ROOT), str(REPO_ROOT)]:
    if path_str not in sys.path:
        sys.path.insert(0, path_str)

from geneformer_oa_pipeline import bh_fdr, load_token_maps, norm_key, resolve_genes


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Summarize PFKFB3 perturbation against matched null-gene controls.")
    p.add_argument("--input-h5ad", required=True)
    p.add_argument("--target-workdir", required=True)
    p.add_argument("--null-workdir", required=True)
    p.add_argument("--output-dir", required=True)
    p.add_argument("--mode", choices=["delete", "overexpress"], required=True)
    p.add_argument("--state-key", default="geneformer_label")
    p.add_argument("--start-state", required=True)
    p.add_argument("--goal-state", required=True)
    p.add_argument("--alt-states", default="")
    p.add_argument("--target-gene", default="PFKFB3")
    p.add_argument("--null-gene-count", type=int, default=40)
    p.add_argument("--raw-count-layer", default="counts")
    p.add_argument("--batch-key", default="dataset")
    p.add_argument("--label", default="")
    p.add_argument("--seed", type=int, default=42)
    return p.parse_args()


def get_counts_adata(adata: ad.AnnData, raw_count_layer: str | None) -> ad.AnnData:
    if raw_count_layer is not None:
        X = adata.layers[raw_count_layer]
        var = adata.var.copy()
    else:
        X = adata.X
        var = adata.var.copy()
    return ad.AnnData(X=X.copy() if hasattr(X, "copy") else X, obs=adata.obs.copy(), var=var)


def to_csr_int(X):
    if sparse.issparse(X):
        X = X.tocsr(copy=True)
        X.data = np.rint(X.data).astype(np.int32)
        X.eliminate_zeros()
        return X
    return sparse.csr_matrix(np.rint(np.asarray(X)).astype(np.int32))


def collapse_duplicates(adata: ad.AnnData, ensembl_col: str = "ensembl_id") -> ad.AnnData:
    ids = adata.var[ensembl_col].astype(str).to_numpy()
    uniq, inverse = np.unique(ids, return_inverse=True)
    if len(uniq) == adata.n_vars:
        return adata
    mapper = sparse.csr_matrix(
        (np.ones(adata.n_vars, dtype=np.int8), (np.arange(adata.n_vars), inverse)),
        shape=(adata.n_vars, len(uniq)),
    )
    new_x = adata.X @ mapper
    symbols = adata.var.get("gene_symbol", pd.Index(adata.var_names.astype(str))).astype(str)
    sym_df = pd.DataFrame({"ensembl_id": ids, "gene_symbol": symbols}).drop_duplicates("ensembl_id").set_index("ensembl_id")
    new_var = pd.DataFrame(index=pd.Index(uniq, name="ensembl_id"))
    new_var["ensembl_id"] = new_var.index.astype(str)
    new_var["gene_symbol"] = sym_df.reindex(new_var.index)["gene_symbol"].fillna(new_var.index).to_numpy()
    return ad.AnnData(X=new_x.tocsr(), obs=adata.obs.copy(), var=new_var)


def prepare_adata(input_h5ad: Path, raw_count_layer: str | None, state_key: str, batch_key: str | None) -> ad.AnnData:
    adata = ad.read_h5ad(input_h5ad)
    adata = get_counts_adata(adata, raw_count_layer)
    adata.var_names_make_unique()
    if "ensembl_id" in adata.var.columns:
        ensembl = adata.var["ensembl_id"].astype(str).str.replace(r"\.\d+$", "", regex=True)
    else:
        ensembl = pd.Series(adata.var_names.astype(str), index=adata.var_names).str.replace(r"\.\d+$", "", regex=True)
    if "gene_symbol" not in adata.var.columns:
        adata.var["gene_symbol"] = adata.var_names.astype(str)
    adata.var["gene_symbol"] = adata.var["gene_symbol"].astype(str)
    adata.var["ensembl_id"] = ensembl.to_numpy()
    valid = adata.var["ensembl_id"].notna() & adata.var["ensembl_id"].astype(str).str.startswith("ENS")
    adata = adata[:, valid.to_numpy()].copy()
    adata.X = to_csr_int(adata.X)
    gene_sum = np.asarray(adata.X.sum(axis=0)).ravel()
    cell_sum = np.asarray(adata.X.sum(axis=1)).ravel()
    adata = adata[cell_sum > 0, gene_sum > 0].copy()
    adata = collapse_duplicates(adata)
    adata.obs[state_key] = adata.obs[state_key].astype(str)
    if batch_key and batch_key in adata.obs.columns:
        adata.obs[batch_key] = adata.obs[batch_key].astype(str)
    return adata


def list_raw_pickles(raw_dir: Path, suffix: str) -> list[Path]:
    files = sorted(raw_dir.glob(f"*{suffix}*_raw.pickle"))
    if not files:
        raise FileNotFoundError(f"No raw pickle matching {suffix!r} in {raw_dir}")
    return files


def load_pickles(raw_dir: Path, suffix: str):
    return [pickle.load(open(f, "rb")) for f in list_raw_pickles(raw_dir, suffix)]


def collect_state_target(raw_dir: Path, state_value: str, target_key):
    vals = []
    for obj in load_pickles(raw_dir, "cell_embs"):
        if state_value in obj:
            vals.extend(obj[state_value].get((target_key, "cell_emb"), []))
    return vals


def collect_state_null_by_gene(raw_dir: Path, state_value: str):
    out = defaultdict(list)
    for obj in load_pickles(raw_dir, "cell_embs"):
        if state_value not in obj:
            continue
        for (perturbed, affected), vals in obj[state_value].items():
            if affected == "cell_emb":
                out[perturbed].extend(vals)
    return out


def collect_gene_target(raw_dir: Path, target_key):
    out = defaultdict(list)
    for obj in load_pickles(raw_dir, "gene_embs"):
        for (perturbed, affected), vals in obj.items():
            if norm_key(perturbed) == norm_key(target_key):
                out[affected].extend(vals)
    return out


def collect_gene_null_by_affected(raw_dir: Path):
    out = defaultdict(lambda: defaultdict(list))
    for obj in load_pickles(raw_dir, "gene_embs"):
        for (perturbed, affected), vals in obj.items():
            out[affected][perturbed].extend(vals)
    return out


def two_sided_empirical_p(target_mean: float, null_means: list[float]) -> float:
    arr = np.asarray([x for x in null_means if np.isfinite(x)], dtype=float)
    if arr.size == 0 or not np.isfinite(target_mean):
        return np.nan
    center = arr.mean()
    obs = abs(target_mean - center)
    extreme = np.sum(np.abs(arr - center) >= obs)
    return (extreme + 1.0) / (arr.size + 1.0)


def summarize_null_gene_candidates(adata: ad.AnnData, state_key: str, start_state: str, target_ens: str, token_dict: dict[str, int], available_tokens: set[int], n_keep: int, seed: int) -> pd.DataFrame:
    subset = adata[adata.obs[state_key].astype(str) == str(start_state)].copy()
    X = subset.X.tocsr()
    det_frac = np.asarray((X > 0).mean(axis=0)).ravel().astype(float)
    mean_expr = np.asarray(X.mean(axis=0)).ravel().astype(float)
    log_mean = np.log1p(mean_expr)

    stats = pd.DataFrame({
        "ensembl_id": subset.var["ensembl_id"].astype(str).to_numpy(),
        "gene_symbol": subset.var["gene_symbol"].astype(str).to_numpy(),
        "det_frac": det_frac,
        "mean_expr": mean_expr,
        "log_mean_expr": log_mean,
    }).drop_duplicates("ensembl_id")
    stats["token"] = stats["ensembl_id"].map(token_dict)
    stats = stats[stats["token"].notna()].copy()
    stats["token"] = stats["token"].astype(int)
    stats = stats[stats["token"].isin(available_tokens)].copy()

    target_row = stats.loc[stats["ensembl_id"] == target_ens]
    if target_row.empty:
        raise ValueError(f"Target gene {target_ens} not found among available null-screen genes.")
    target = target_row.iloc[0]

    exclude_prefixes = ("MT-", "RPL", "RPS", "MTRNR", "HBA", "HBB")
    sym_upper = stats["gene_symbol"].str.upper()
    keep = (~stats["ensembl_id"].eq(target_ens)) & (~sym_upper.str.startswith(exclude_prefixes)) & (~sym_upper.eq("MALAT1"))
    candidates = stats.loc[keep].copy()

    log_sd = max(candidates["log_mean_expr"].std(ddof=0), 1e-8)
    det_sd = max(candidates["det_frac"].std(ddof=0), 1e-8)
    candidates["match_distance"] = np.sqrt(
        ((candidates["log_mean_expr"] - float(target["log_mean_expr"])) / log_sd) ** 2
        + ((candidates["det_frac"] - float(target["det_frac"])) / det_sd) ** 2
    )
    candidates["target_gene"] = target["gene_symbol"]
    candidates["target_ensembl_id"] = target_ens
    candidates["target_det_frac"] = float(target["det_frac"])
    candidates["target_log_mean_expr"] = float(target["log_mean_expr"])
    candidates = candidates.sort_values(["match_distance", "det_frac", "log_mean_expr"], ascending=[True, False, False]).reset_index(drop=True)
    selected = candidates.head(n_keep).copy()
    selected["null_rank"] = range(1, len(selected) + 1)
    return selected


def main() -> None:
    args = parse_args()
    alt_states = [x.strip() for x in args.alt_states.split(",") if x.strip()]
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    adata = prepare_adata(Path(args.input_h5ad), args.raw_count_layer, args.state_key, args.batch_key)
    token_dict, token_to_ensembl, ensembl_to_gene = load_token_maps(REPO_ROOT)
    target_ens = resolve_genes([args.target_gene], adata)[0]
    target_token = token_dict[target_ens]

    target_raw_dir = Path(args.target_workdir) / "isp_focused" / args.mode
    null_raw_dir = Path(args.null_workdir) / "isp_focused" / args.mode
    if not null_raw_dir.exists():
        alt_null_raw_dir = Path(args.null_workdir) / "isp_screen" / args.mode
        if alt_null_raw_dir.exists():
            null_raw_dir = alt_null_raw_dir

    matched_csv = Path(args.null_workdir) / "matched_null_genes.csv"
    if matched_csv.exists():
        null_genes = pd.read_csv(matched_csv)
        selected_tokens = set(null_genes["token"].astype(int).tolist())
        null_genes.to_csv(output_dir / f"{args.mode}_matched_null_genes.csv", index=False)
    else:
        null_state_map = collect_state_null_by_gene(null_raw_dir, args.goal_state)
        available_tokens = set(int(k) for k in null_state_map.keys())
        null_genes = summarize_null_gene_candidates(adata, args.state_key, args.start_state, target_ens, token_dict, available_tokens, args.null_gene_count, args.seed)
        selected_tokens = set(null_genes["token"].astype(int).tolist())
        null_genes.to_csv(output_dir / f"{args.mode}_matched_null_genes.csv", index=False)

    states_to_report = [args.goal_state] + [x for x in alt_states if x != args.goal_state]
    state_rows = []
    for state_value in states_to_report:
        target_vals = collect_state_target(target_raw_dir, state_value, target_token)
        null_by_gene = collect_state_null_by_gene(null_raw_dir, state_value)
        selected_null_lists = [null_by_gene[tok] for tok in selected_tokens if tok in null_by_gene and len(null_by_gene[tok]) > 0]
        selected_null_means = [float(np.mean(v)) for v in selected_null_lists]
        pooled_null = [x for vals in selected_null_lists for x in vals]
        target_mean = float(np.mean(target_vals)) if len(target_vals) else np.nan
        null_mean = float(np.mean(selected_null_means)) if len(selected_null_means) else np.nan
        state_rows.append({
            "label": args.label or Path(args.target_workdir).name,
            "mode": args.mode,
            "state": state_value,
            "target_gene": args.target_gene,
            "N_target_detections": len(target_vals),
            "N_null_genes": len(selected_null_means),
            "Mean_shift": target_mean,
            "SD_shift": float(np.std(target_vals)) if len(target_vals) else np.nan,
            "Null_mean_shift": null_mean,
            "Null_sd_gene_mean": float(np.std(selected_null_means)) if len(selected_null_means) else np.nan,
            "Delta_vs_null": target_mean - null_mean if np.isfinite(target_mean) and np.isfinite(null_mean) else np.nan,
            "Empirical_P": two_sided_empirical_p(target_mean, selected_null_means),
            "Wilcoxon_P": float(ranksums(pooled_null, target_vals).pvalue) if len(pooled_null) and len(target_vals) else np.nan,
        })
    state_df = pd.DataFrame(state_rows)
    state_df["FDR"] = bh_fdr(state_df["Empirical_P"].tolist())
    state_df.to_csv(output_dir / f"{args.mode}_state_shift_with_null.csv", index=False)

    gene_target = collect_gene_target(target_raw_dir, target_token)
    gene_null = collect_gene_null_by_affected(null_raw_dir)
    gene_rows = []
    for affected_token, target_vals in gene_target.items():
        affected_null_map = gene_null.get(affected_token, {})
        selected_null_lists = [affected_null_map[tok] for tok in selected_tokens if tok in affected_null_map and len(affected_null_map[tok]) > 0]
        selected_null_means = [float(np.mean(v)) for v in selected_null_lists]
        pooled_null = [x for vals in selected_null_lists for x in vals]
        target_mean = float(np.mean(target_vals)) if len(target_vals) else np.nan
        null_mean = float(np.mean(selected_null_means)) if len(selected_null_means) else np.nan
        ensembl_id = token_to_ensembl.get(affected_token, np.nan)
        gene_rows.append({
            "label": args.label or Path(args.target_workdir).name,
            "mode": args.mode,
            "target_gene": args.target_gene,
            "Affected_token": affected_token,
            "Affected_Ensembl_ID": ensembl_id,
            "Affected_gene": ensembl_to_gene.get(ensembl_id, ensembl_id),
            "N_target_detections": len(target_vals),
            "N_null_genes": len(selected_null_means),
            "Cosine_sim_mean": target_mean,
            "Cosine_sim_stdev": float(np.std(target_vals)) if len(target_vals) else np.nan,
            "Null_mean_cosine": null_mean,
            "Null_sd_gene_mean": float(np.std(selected_null_means)) if len(selected_null_means) else np.nan,
            "Effect_size": null_mean - target_mean if np.isfinite(target_mean) and np.isfinite(null_mean) else np.nan,
            "Empirical_P": two_sided_empirical_p(target_mean, selected_null_means),
            "Wilcoxon_P": float(ranksums(pooled_null, target_vals).pvalue) if len(pooled_null) and len(target_vals) else np.nan,
        })
    gene_df = pd.DataFrame(gene_rows)
    if not gene_df.empty:
        gene_df["FDR"] = bh_fdr(gene_df["Empirical_P"].tolist())
        gene_df = gene_df.sort_values(["FDR", "Effect_size", "Cosine_sim_mean"], ascending=[True, False, True], na_position="last").reset_index(drop=True)
    gene_df.to_csv(output_dir / f"{args.mode}_affected_genes_with_null.csv", index=False)
    gene_df.head(30).to_csv(output_dir / f"{args.mode}_affected_genes_with_null_top30.csv", index=False)

    summary = {
        "label": args.label or Path(args.target_workdir).name,
        "mode": args.mode,
        "target_gene": args.target_gene,
        "target_ensembl_id": target_ens,
        "target_token": int(target_token),
        "matched_null_gene_count": int(len(null_genes)),
        "states_reported": states_to_report,
        "target_workdir": str(args.target_workdir),
        "null_workdir": str(args.null_workdir),
    }
    with open(output_dir / f"{args.mode}_null_summary.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)


if __name__ == "__main__":
    main()

