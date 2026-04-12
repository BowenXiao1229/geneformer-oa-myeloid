from __future__ import annotations

import argparse
import json
import pickle
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from datasets import load_from_disk
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, f1_score, roc_auc_score
from torch.utils.data import DataLoader
from transformers import AutoModelForSequenceClassification

PROJECT_ROOT = Path(r"D:\Python\geneformer_oa")
REPO_ROOT = PROJECT_ROOT / "Geneformer_repo"
for path_str in [str(PROJECT_ROOT), str(REPO_ROOT)]:
    if path_str not in sys.path:
        sys.path.insert(0, path_str)

from geneformer.classifier import Classifier
from geneformer.collator_for_classification import DataCollatorForCellClassification
from geneformer.tokenizer import TranscriptomeTokenizer
from geneformer_oa_pipeline import Config, build_paths, find_model, prepare_input


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Pure inference external validation on GSE253198 using the GSE216651-trained model.")
    parser.add_argument("--input-h5ad", default=r"D:\Python\geneformer_oa\data\gse253198_external_validation_input.h5ad")
    parser.add_argument("--train-workdir", default=r"D:\Python\geneformer_oa\output\gse216651_condition_train_only")
    parser.add_argument("--workdir", default=r"D:\Python\geneformer_oa\output\gse253198_external_validation")
    parser.add_argument("--freeze-layers", type=int, default=4)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--seed", type=int, default=42)
    return parser.parse_args()


def ensure_labeled_dataset(args: argparse.Namespace) -> tuple[Path, dict[int, str], dict]:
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
        num_train_epochs=1.0,
        max_train_cells=None,
        test_size=0.2,
        seed=args.seed,
    )
    paths = build_paths(cfg, REPO_ROOT)
    labeled_full_file = Path(paths["finetune_dir"]) / f"{paths['token_prefix']}_labeled.dataset"
    tokenized_dataset_file = Path(paths["tokenized_dir"]) / f"{paths['token_prefix']}.dataset"
    prepared_h5ad = Path(paths["prepared_h5ad"])
    id_class_dict_file = Path(args.train_workdir) / "finetune" / "oa_myeloid_id_class_dict.pkl"

    if not prepared_h5ad.exists():
        prepared_adata = prepare_input(cfg, paths)
    else:
        import anndata as ad
        prepared_adata = ad.read_h5ad(prepared_h5ad)

    if not tokenized_dataset_file.exists():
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

    if not labeled_full_file.exists():
        cc = Classifier(
            classifier="cell",
            cell_state_dict={"state_key": cfg.subtype_key, "states": "all"},
            training_args={
                "num_train_epochs": 1.0,
                "learning_rate": 5e-5,
                "lr_scheduler_type": "linear",
                "warmup_steps": 500,
                "weight_decay": 0.01,
                "per_device_train_batch_size": 4,
                "per_device_eval_batch_size": 4,
                "logging_steps": 25,
                "evaluation_strategy": "no",
                "save_strategy": "no",
                "fp16": bool(torch.cuda.is_available()),
                "seed": cfg.seed,
                "report_to": "none",
            },
            freeze_layers=cfg.freeze_layers,
            num_crossval_splits=1,
            forward_batch_size=128,
            model_version=cfg.model_version,
            nproc=1,
            ngpu=torch.cuda.device_count(),
        )
        cc.prepare_data(
            input_data_file=str(tokenized_dataset_file),
            output_directory=str(paths["finetune_dir"]),
            output_prefix=paths["token_prefix"],
            split_id_dict=None,
            test_size=1.0,
            id_class_dict_path=str(id_class_dict_file),
        )

    with open(id_class_dict_file, "rb") as f:
        id_class_dict = pickle.load(f)
    prep_summary = {
        "n_obs": int(prepared_adata.n_obs),
        "n_vars": int(prepared_adata.n_vars),
        "condition_counts": prepared_adata.obs[cfg.subtype_key].value_counts().to_dict(),
    }
    return labeled_full_file, id_class_dict, prep_summary


def main() -> None:
    args = parse_args()
    workdir = Path(args.workdir)
    workdir.mkdir(parents=True, exist_ok=True)

    labeled_full_file, id_class_dict, prep_summary = ensure_labeled_dataset(args)
    model_dir = find_model(Path(args.train_workdir) / "finetune")

    full_dataset = load_from_disk(str(labeled_full_file))
    meta_sample_id = full_dataset["sample_id"]
    meta_dataset = full_dataset["dataset"]
    model_dataset = full_dataset.remove_columns([c for c in full_dataset.column_names if c not in ["input_ids", "label"]])

    token_dict_path = REPO_ROOT / "geneformer" / "token_dictionary_gc104M.pkl"
    with open(token_dict_path, "rb") as f:
        token_dictionary = pickle.load(f)
    collator = DataCollatorForCellClassification(token_dictionary=token_dictionary)
    loader = DataLoader(model_dataset, batch_size=args.batch_size, shuffle=False, collate_fn=collator)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = AutoModelForSequenceClassification.from_pretrained(str(model_dir))
    model.to(device)
    model.eval()

    oa_class_id = next(int(k) for k, v in id_class_dict.items() if v == "OA")
    all_preds: list[int] = []
    all_labels: list[int] = []
    all_oa_probs: list[float] = []

    with torch.no_grad():
        for batch in loader:
            input_ids = batch["input_ids"].to(device)
            labels = batch["labels"].to(device)
            attention_mask = (input_ids != token_dictionary["<pad>"]).long()
            logits = model(input_ids=input_ids, attention_mask=attention_mask).logits
            probs = torch.softmax(logits, dim=-1)
            preds = torch.argmax(logits, dim=-1)

            all_labels.extend(labels.cpu().numpy().tolist())
            all_preds.extend(preds.cpu().numpy().tolist())
            all_oa_probs.extend(probs[:, oa_class_id].cpu().numpy().tolist())

    labels_arr = np.asarray(all_labels)
    preds_arr = np.asarray(all_preds)
    oa_probs_arr = np.asarray(all_oa_probs)
    label_names = [id_class_dict[i] for i in sorted(id_class_dict)]
    true_names = [id_class_dict[int(x)] for x in labels_arr]
    pred_names = [id_class_dict[int(x)] for x in preds_arr]

    conf = confusion_matrix(labels_arr, preds_arr, labels=sorted(id_class_dict))
    conf_df = pd.DataFrame(conf, index=[f"true_{x}" for x in label_names], columns=[f"pred_{x}" for x in label_names])
    conf_df.to_csv(workdir / "external_validation_confusion_matrix.csv")

    pred_df = pd.DataFrame({
        "sample_id": meta_sample_id,
        "dataset": meta_dataset,
        "true_label": true_names,
        "pred_label": pred_names,
        "oa_probability": oa_probs_arr,
    })
    pred_df.to_csv(workdir / "external_validation_predictions.csv", index=False)

    sample_df = (
        pred_df.groupby(["sample_id", "dataset", "true_label"], as_index=False)
        .agg(
            n_cells=("sample_id", "size"),
            mean_oa_probability=("oa_probability", "mean"),
            pred_oa_fraction=("pred_label", lambda x: float((x == "OA").mean())),
            majority_pred=("pred_label", lambda x: x.value_counts().idxmax()),
        )
        .sort_values(["dataset", "sample_id"])
    )
    sample_df.to_csv(workdir / "external_validation_sample_summary.csv", index=False)

    metrics = {
        "accuracy": float(accuracy_score(labels_arr, preds_arr)),
        "macro_f1": float(f1_score(labels_arr, preds_arr, average="macro")),
        "roc_auc_oa": float(roc_auc_score((labels_arr == oa_class_id).astype(int), oa_probs_arr)),
        "n_obs": int(len(labels_arr)),
        "condition_counts": prep_summary["condition_counts"],
        "classification_report": classification_report(labels_arr, preds_arr, target_names=label_names, digits=4, output_dict=True),
        "confusion_matrix_csv": str(workdir / "external_validation_confusion_matrix.csv"),
        "predictions_csv": str(workdir / "external_validation_predictions.csv"),
        "sample_summary_csv": str(workdir / "external_validation_sample_summary.csv"),
        "model_dir": str(model_dir),
        "labeled_dataset": str(labeled_full_file),
        "id_class_dict": {str(k): v for k, v in id_class_dict.items()},
    }
    with open(workdir / "external_validation_summary.json", "w", encoding="utf-8") as f:
        json.dump(metrics, f, ensure_ascii=False, indent=2)
    print(json.dumps({k: v for k, v in metrics.items() if k not in {"classification_report"}}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
