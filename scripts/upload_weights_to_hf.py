from __future__ import annotations

import argparse
from pathlib import Path

from huggingface_hub import HfApi


def upload_if_exists(api: HfApi, repo_id: str, local_path: Path, remote_path: str) -> None:
    if not local_path.exists():
        print(f"[skip] missing: {local_path}")
        return
    print(f"[upload] {local_path} -> {repo_id}/{remote_path}")
    api.upload_file(
        path_or_fileobj=str(local_path),
        path_in_repo=remote_path,
        repo_id=repo_id,
        repo_type="model",
    )


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Upload Geneformer OA myeloid weights to a Hugging Face model repository."
    )
    parser.add_argument(
        "--repo-id",
        required=True,
        help="Target Hugging Face model repo, e.g. username/geneformer-oa-myeloid",
    )
    parser.add_argument(
        "--private",
        action="store_true",
        help="Create the Hugging Face model repo as private if it does not exist.",
    )
    parser.add_argument(
        "--source-root",
        default=str(Path(__file__).resolve().parents[1]),
        help="Root directory of the release repository.",
    )
    args = parser.parse_args()

    source_root = Path(args.source_root).resolve()
    api = HfApi()
    api.create_repo(repo_id=args.repo_id, repo_type="model", private=args.private, exist_ok=True)

    upload_pairs = [
        (
            source_root / "models" / "disease_classifier" / "config.json",
            "models/disease_classifier/config.json",
        ),
        (
            source_root / "models" / "disease_classifier" / "id_class_dict.pkl",
            "models/disease_classifier/id_class_dict.pkl",
        ),
        (
            source_root / "models" / "disease_classifier" / "eval_metrics_dict.pkl",
            "models/disease_classifier/eval_metrics_dict.pkl",
        ),
        (
            source_root / "models" / "disease_classifier" / "metrics_summary.json",
            "models/disease_classifier/metrics_summary.json",
        ),
        (
            source_root / "models" / "disease_classifier" / "training_args.bin",
            "models/disease_classifier/training_args.bin",
        ),
        (
            source_root / "models" / "disease_classifier" / "model.safetensors",
            "models/disease_classifier/model.safetensors",
        ),
        (
            source_root / "models" / "state_classifier" / "config.json",
            "models/state_classifier/config.json",
        ),
        (
            source_root / "models" / "state_classifier" / "id_class_dict.pkl",
            "models/state_classifier/id_class_dict.pkl",
        ),
        (
            source_root / "models" / "state_classifier" / "eval_metrics_dict.pkl",
            "models/state_classifier/eval_metrics_dict.pkl",
        ),
        (
            source_root / "models" / "state_classifier" / "metrics_summary.json",
            "models/state_classifier/metrics_summary.json",
        ),
        (
            source_root / "models" / "state_classifier" / "training_args.bin",
            "models/state_classifier/training_args.bin",
        ),
        (
            source_root / "models" / "state_classifier" / "model.safetensors",
            "models/state_classifier/model.safetensors",
        ),
        (
            source_root / "README.md",
            "README.md",
        ),
        (
            source_root / "MODEL_CARD.md",
            "MODEL_CARD.md",
        ),
        (
            source_root / "LICENSE",
            "LICENSE",
        ),
        (
            source_root / "NOTICE",
            "NOTICE",
        ),
    ]

    for local_path, remote_path in upload_pairs:
        upload_if_exists(api, args.repo_id, local_path, remote_path)

    print(f"[done] uploaded available files to https://huggingface.co/{args.repo_id}")


if __name__ == "__main__":
    main()
