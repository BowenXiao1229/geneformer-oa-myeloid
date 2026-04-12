from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import torch

PROJECT_ROOT = Path(r"D:\Python\geneformer_oa")
REPO_ROOT = PROJECT_ROOT / "Geneformer_repo"
for path_str in [str(PROJECT_ROOT), str(REPO_ROOT)]:
    if path_str not in sys.path:
        sys.path.insert(0, path_str)

from geneformer.classifier import Classifier
from geneformer.tokenizer import TranscriptomeTokenizer
from geneformer_oa_pipeline import Config, build_paths, find_model, prepare_input

DEFAULT_TEST_SAMPLES = [
    "GSE152805__GSM4626764",
    "GSE216651__GSM6685303",
]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train synovium-like myeloid state Geneformer classifier.")
    parser.add_argument("--input-h5ad", default=r"D:\Python\geneformer_oa\data\synovium_state_geneformer_input.h5ad")
    parser.add_argument("--workdir", default=r"D:\Python\geneformer_oa\output\synovium_state_train_only")
    parser.add_argument("--epochs", type=float, default=2.0)
    parser.add_argument("--freeze-layers", type=int, default=4)
    parser.add_argument("--max-train-cells", type=int, default=8000)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--test-samples", default=",".join(DEFAULT_TEST_SAMPLES))
    return parser.parse_args()


def make_fixed_split(prepared_adata, patient_key: str, test_samples: list[str]) -> dict:
    sample_values = prepared_adata.obs[patient_key].astype(str)
    all_samples = sorted(sample_values.unique().tolist())
    test = [x for x in test_samples if x in all_samples]
    train = [x for x in all_samples if x not in set(test)]
    if len(test) == 0:
        raise ValueError("固定测试集为空，无法训练状态模型。")
    test_sub = prepared_adata[prepared_adata.obs[patient_key].isin(test)].copy()
    missing_states = sorted(set(prepared_adata.obs['geneformer_label'].astype(str)) - set(test_sub.obs['geneformer_label'].astype(str)))
    if missing_states:
        raise ValueError(f"固定测试集缺少这些状态: {missing_states}")
    return {"attr_key": patient_key, "train": train, "test": test}


def main() -> None:
    args = parse_args()
    test_samples = [x.strip() for x in args.test_samples.split(",") if x.strip()]
    cfg = Config(
        input_h5ad=Path(args.input_h5ad),
        workdir=Path(args.workdir),
        raw_count_layer="counts",
        use_raw=False,
        subtype_key="geneformer_label",
        patient_key="sample_id",
        batch_key="dataset",
        filter_pass_key=None,
        gene_id_col="ensembl_id",
        species="human",
        model_version="V2",
        model_name="Geneformer-V2-104M",
        freeze_layers=args.freeze_layers,
        num_train_epochs=args.epochs,
        max_train_cells=args.max_train_cells,
        test_size=0.2,
        seed=args.seed,
    )

    paths = build_paths(cfg, REPO_ROOT)
    prepared_adata = prepare_input(cfg, paths)
    worker_nproc = 1

    custom_attr = {cfg.subtype_key: cfg.subtype_key}
    if cfg.patient_key is not None and cfg.patient_key in prepared_adata.obs.columns:
        custom_attr[cfg.patient_key] = cfg.patient_key
    if cfg.batch_key is not None and cfg.batch_key in prepared_adata.obs.columns:
        custom_attr[cfg.batch_key] = cfg.batch_key

    tokenizer = TranscriptomeTokenizer(custom_attr_name_dict=custom_attr, nproc=worker_nproc, model_version=cfg.model_version)
    tokenizer.tokenize_data(
        data_directory=str(paths["prepared_input_dir"]),
        output_directory=str(paths["tokenized_dir"]),
        output_prefix=paths["token_prefix"],
        file_format="h5ad",
    )
    tokenized_dataset_file = Path(paths["tokenized_dir"]) / f"{paths['token_prefix']}.dataset"

    training_args = {
        "num_train_epochs": cfg.num_train_epochs,
        "learning_rate": 5e-5,
        "lr_scheduler_type": "linear",
        "warmup_steps": 500,
        "weight_decay": 0.01,
        "per_device_train_batch_size": 4,
        "per_device_eval_batch_size": 4,
        "logging_steps": 25,
        "evaluation_strategy": "epoch",
        "save_strategy": "epoch",
        "load_best_model_at_end": True,
        "metric_for_best_model": "eval_loss",
        "greater_is_better": False,
        "fp16": bool(torch.cuda.is_available()),
        "seed": cfg.seed,
        "report_to": "none",
    }

    cc = Classifier(
        classifier="cell",
        cell_state_dict={"state_key": cfg.subtype_key, "states": "all"},
        training_args=training_args,
        freeze_layers=cfg.freeze_layers,
        num_crossval_splits=1,
        forward_batch_size=128,
        model_version=cfg.model_version,
        nproc=worker_nproc,
        ngpu=torch.cuda.device_count(),
    )
    split_id_dict = make_fixed_split(prepared_adata, cfg.patient_key, test_samples)
    cc.prepare_data(
        input_data_file=str(tokenized_dataset_file),
        output_directory=str(paths["finetune_dir"]),
        output_prefix=paths["token_prefix"],
        split_id_dict=split_id_dict,
        test_size=None,
    )
    labeled_train_file = Path(paths["finetune_dir"]) / f"{paths['token_prefix']}_labeled_train.dataset"
    labeled_full_file = Path(paths["finetune_dir"]) / f"{paths['token_prefix']}_labeled.dataset"
    prepared_labeled_file = labeled_train_file if labeled_train_file.exists() else labeled_full_file
    metrics = cc.validate(
        model_directory=str(paths["base_model_dir"]),
        prepared_input_data_file=str(prepared_labeled_file),
        id_class_dict_file=str(Path(paths["finetune_dir"]) / f"{paths['token_prefix']}_id_class_dict.pkl"),
        output_directory=str(paths["finetune_dir"]),
        output_prefix=paths["finetune_prefix"],
        predict_eval=True,
    )
    model_dir = find_model(Path(paths["finetune_dir"]))
    test_sub = prepared_adata[prepared_adata.obs[cfg.patient_key].isin(split_id_dict['test'])].copy()
    summary = {
        "workdir": str(Path(args.workdir)),
        "model_dir": str(model_dir),
        "metrics": metrics,
        "n_obs": int(prepared_adata.n_obs),
        "n_vars": int(prepared_adata.n_vars),
        "label_counts": prepared_adata.obs[cfg.subtype_key].value_counts().to_dict(),
        "fixed_split": split_id_dict,
        "test_label_counts": test_sub.obs[cfg.subtype_key].value_counts().to_dict(),
    }
    with open(Path(args.workdir) / "train_only_summary.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2, default=str)
    print(json.dumps(summary, ensure_ascii=False, default=str))


if __name__ == "__main__":
    main()
