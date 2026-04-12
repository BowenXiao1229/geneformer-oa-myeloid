from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import sparse

PROJECT_ROOT = Path(r"D:\Python\geneformer_oa")
REPO_ROOT = PROJECT_ROOT / "Geneformer_repo"
for path_str in [str(PROJECT_ROOT), str(REPO_ROOT)]:
    if path_str not in sys.path:
        sys.path.insert(0, path_str)

from geneformer.emb_extractor import EmbExtractor
from geneformer.in_silico_perturber import InSilicoPerturber
from geneformer.tokenizer import TranscriptomeTokenizer
from geneformer_oa_pipeline import Config, build_paths, find_model, load_token_maps, prepare_input, resolve_genes


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Run matched null-gene perturbation on an existing fine-tuned Geneformer classifier.")
    p.add_argument("--input-h5ad", required=True)
    p.add_argument("--train-workdir", required=True)
    p.add_argument("--workdir", required=True)
    p.add_argument("--state-key", default="geneformer_label")
    p.add_argument("--patient-key", default="sample_id")
    p.add_argument("--batch-key", default="dataset")
    p.add_argument("--start-state", required=True)
    p.add_argument("--goal-state", required=True)
    p.add_argument("--alt-states", default="")
    p.add_argument("--target-gene", default="PFKFB3")
    p.add_argument("--null-gene-count", type=int, default=30)
    p.add_argument("--focused-cells", type=int, default=80)
    p.add_argument("--emb-max-cells", type=int, default=600)
    p.add_argument("--freeze-layers", type=int, default=4)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--run-delete", action="store_true")
    p.add_argument("--run-overexpress", action="store_true")
    return p.parse_args()


def choose_matched_nulls(adata, state_key: str, start_state: str, target_ens: str, token_dict: dict[str, int], n_keep: int) -> pd.DataFrame:
    subset = adata[adata.obs[state_key].astype(str) == str(start_state)].copy()
    X = subset.X.tocsr() if sparse.issparse(subset.X) else sparse.csr_matrix(subset.X)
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
    stats = stats[stats["det_frac"] > 0].copy()

    target_row = stats.loc[stats["ensembl_id"] == target_ens]
    if target_row.empty:
        raise ValueError(f"Target gene {target_ens} not found in start-state matrix.")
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
    out = candidates.head(n_keep).copy()
    out["null_rank"] = range(1, len(out) + 1)
    return out


def main() -> None:
    args = parse_args()
    alt_states = [x.strip() for x in args.alt_states.split(",") if x.strip()]
    run_delete = args.run_delete or (not args.run_delete and not args.run_overexpress)
    run_overexpress = args.run_overexpress or (not args.run_delete and not args.run_overexpress)

    cfg = Config(
        input_h5ad=Path(args.input_h5ad),
        workdir=Path(args.workdir),
        raw_count_layer="counts",
        use_raw=False,
        subtype_key=args.state_key,
        patient_key=args.patient_key,
        batch_key=args.batch_key,
        filter_pass_key=None,
        gene_id_col="ensembl_id",
        species="human",
        model_version="V2",
        model_name="Geneformer-V2-104M",
        freeze_layers=args.freeze_layers,
        num_train_epochs=1.0,
        max_train_cells=None,
        screen_cells=args.focused_cells,
        focused_cells=args.focused_cells,
        test_size=0.2,
        seed=args.seed,
        start_state=args.start_state,
        goal_state=args.goal_state,
        alt_states=alt_states,
        perturb_genes=[args.target_gene],
        run_delete=run_delete,
        run_overexpress=run_overexpress,
        run_all_gene_screen=False,
    )

    paths = build_paths(cfg, REPO_ROOT)
    prepared_adata = prepare_input(cfg, paths)
    worker_nproc = 1

    token_dict, _, _ = load_token_maps(REPO_ROOT)
    target_ens = resolve_genes([args.target_gene], prepared_adata)[0]
    null_df = choose_matched_nulls(prepared_adata, cfg.subtype_key, cfg.start_state, target_ens, token_dict, args.null_gene_count)
    null_df.to_csv(Path(args.workdir) / "matched_null_genes.csv", index=False)
    matched_null_ensembls = null_df["ensembl_id"].astype(str).tolist()

    custom_attr = {cfg.subtype_key: cfg.subtype_key}
    if cfg.patient_key is not None and cfg.patient_key in prepared_adata.obs.columns:
        custom_attr[cfg.patient_key] = cfg.patient_key
    if cfg.batch_key is not None and cfg.batch_key in prepared_adata.obs.columns:
        custom_attr[cfg.batch_key] = cfg.batch_key

    tokenized_dataset_file = Path(paths["tokenized_dir"]) / f"{paths['token_prefix']}.dataset"
    if not tokenized_dataset_file.exists():
        tokenizer = TranscriptomeTokenizer(custom_attr_name_dict=custom_attr, nproc=worker_nproc, model_version=cfg.model_version)
        tokenizer.tokenize_data(
            data_directory=str(paths["prepared_input_dir"]),
            output_directory=str(paths["tokenized_dir"]),
            output_prefix=paths["token_prefix"],
            file_format="h5ad",
        )

    finetuned_model_dir = find_model(Path(args.train_workdir) / "finetune")
    num_classes = prepared_adata.obs[cfg.subtype_key].nunique()
    all_states = sorted(pd.unique(prepared_adata.obs[cfg.subtype_key].astype(str)))
    alt_states = cfg.alt_states if len(cfg.alt_states) > 0 else [x for x in all_states if x not in {cfg.start_state, cfg.goal_state}]
    cell_states_to_model = {
        "state_key": cfg.subtype_key,
        "start_state": cfg.start_state,
        "goal_state": cfg.goal_state,
        "alt_states": alt_states,
    }

    embex = EmbExtractor(
        model_type="CellClassifier",
        num_classes=num_classes,
        emb_mode="cls",
        max_ncells=min(args.emb_max_cells, prepared_adata.n_obs),
        emb_layer=0,
        summary_stat="exact_mean",
        forward_batch_size=128,
        model_version=cfg.model_version,
        nproc=worker_nproc,
    )
    state_embs_dict = embex.get_state_embs(
        cell_states_to_model=cell_states_to_model,
        model_directory=str(finetuned_model_dir),
        input_data_file=str(tokenized_dataset_file),
        output_directory=str(paths["embedding_dir"]),
        output_prefix="oa_myeloid_state_embs",
    )

    def run_isp(perturb_type: str, outdir: Path, prefix: str):
        outdir.mkdir(parents=True, exist_ok=True)
        isp = InSilicoPerturber(
            perturb_type=perturb_type,
            perturb_rank_shift=None,
            genes_to_perturb=matched_null_ensembls,
            combos=0,
            anchor_gene=None,
            model_type="CellClassifier",
            num_classes=num_classes,
            emb_mode="cls_and_gene",
            filter_data={cfg.subtype_key: [cfg.start_state]},
            cell_states_to_model=cell_states_to_model,
            state_embs_dict=state_embs_dict,
            max_ncells=args.focused_cells,
            emb_layer=0,
            forward_batch_size=64,
            model_version=cfg.model_version,
            nproc=worker_nproc,
        )
        isp.perturb_group = False
        isp.perturb_data(
            str(finetuned_model_dir),
            str(tokenized_dataset_file),
            str(outdir),
            prefix,
        )

    outputs = {}
    if cfg.run_delete:
        focused_dir = Path(paths["focused_root"]) / "delete"
        run_isp("delete", focused_dir, "delete_matched_null")
        outputs["delete"] = str(focused_dir)
    if cfg.run_overexpress:
        focused_dir = Path(paths["focused_root"]) / "overexpress"
        run_isp("overexpress", focused_dir, "overexpress_matched_null")
        outputs["overexpress"] = str(focused_dir)

    summary = {
        "model_dir": str(finetuned_model_dir),
        "input_h5ad": str(cfg.input_h5ad),
        "target_gene": args.target_gene,
        "target_ensembl_id": target_ens,
        "matched_null_genes": matched_null_ensembls,
        "matched_null_gene_symbols": null_df["gene_symbol"].astype(str).tolist(),
        "cell_states_to_model": cell_states_to_model,
        "focused_cells": args.focused_cells,
        "emb_max_cells": min(args.emb_max_cells, prepared_adata.n_obs),
        "outputs": outputs,
    }
    with open(Path(args.workdir) / "matched_null_summary.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
