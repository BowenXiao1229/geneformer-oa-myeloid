# Geneformer-OA-Myeloid

A Geneformer-based OA myeloid fine-tuned model collection for synovial single-cell analysis.

This repository packages two downstream classifiers derived from `ctheodoris/Geneformer` together with the minimal metadata and evaluation outputs needed to document the released models:

- `disease_classifier`: OA vs Normal classifier trained on GSE216651 synovial myeloid cells.
- `state_classifier`: synovial myeloid state classifier trained on GSE216651 + GSE152805 with three labels: `Monocyte_like`, `Inflammatory_macrophage`, and `Resident_macrophage`.
- `results/external_validation`: held-out transfer evaluation on GSE253198.

Large binary weight files are better distributed through Git LFS or Hugging Face. The GitHub source repository is therefore structured around reproducibility materials, model metadata, scripts, and evaluation summaries.

## Key Results

### 1. OA vs Normal disease classifier

- Base model: `Geneformer-V2-104M`
- Fine-tuning cohort: `GSE216651` synovial myeloid cells only
- Labels: `Normal`, `OA`
- Internal held-out metrics:
  - Accuracy: `0.9961`
  - Macro-F1: `0.9956`
  - ROC-AUC: `0.99997`

### 2. Synovial myeloid state classifier

- Base model: `Geneformer-V2-104M`
- Fine-tuning cohorts: `GSE216651 + GSE152805`
- Labels:
  - `Monocyte_like`
  - `Inflammatory_macrophage`
  - `Resident_macrophage`
- Internal held-out metrics:
  - Accuracy: `0.9507`
  - Macro-F1: `0.8985`

### 3. External validation

- External cohort: `GSE253198`
- Disease model transfer performance:
  - Accuracy: `0.8146`
  - Macro-F1: `0.4704`
  - OA ROC-AUC: `0.5184`

Interpretation: the disease classifier is strong inside the training cohort but shows limited cross-cohort generalization, so it should be treated as a synovium-focused research model rather than a robust cohort-invariant OA classifier.

## Repository Layout

```text
models/
  disease_classifier/
  state_classifier/
results/
  external_validation/
scripts/
```

## Usage

This release package includes model metadata, helper scripts, and result summaries. Large weight files are kept local and should be distributed separately through Git LFS or Hugging Face. It assumes you already have a working Geneformer environment.

1. Install upstream Geneformer from the official source.
2. Place this repository alongside your Geneformer installation or add the upstream package to your Python environment.
3. Load the fine-tuned model from `models/disease_classifier` or `models/state_classifier`.
4. Use the scripts in `scripts/` to reproduce input preparation, fine-tuning, and validation steps.

## Weights Distribution

The recommended release pattern is:

- `GitHub`: source repository, model metadata, scripts, evaluation summaries
- `Hugging Face`: large binary weights

This repository includes a helper script:

```bash
python scripts/upload_weights_to_hf.py --repo-id <your-hf-username>/geneformer-oa-myeloid
```

The script uploads both released models:

- `models/disease_classifier/*`
- `models/state_classifier/*`

By default, it skips the large files if they are missing locally and uploads only the files that exist.

Minimal loading pattern:

```python
from pathlib import Path
from transformers import BertForSequenceClassification

model_dir = Path("models/disease_classifier")
model = BertForSequenceClassification.from_pretrained(model_dir)
```

## Data Provenance

This repository does not redistribute raw single-cell count matrices from GEO. The fine-tuned models and derived result tables were generated from public OA datasets including:

- `GSE216651`
- `GSE152805`
- `GSE253198`

Users are responsible for citing the original datasets and checking whether downstream use in their own setting requires additional ethics, governance, or institutional review.

## License

This repository is released under the Apache License 2.0. It is a derivative downstream work built from the upstream Geneformer project, which is also distributed under Apache 2.0.

See [LICENSE](LICENSE) and [NOTICE](NOTICE).

## Attribution

- Upstream foundation model: `ctheodoris/Geneformer`
- This repository should be described as:
  - `A Geneformer-based OA myeloid fine-tuned model`

It should not be described as an independent foundation model unrelated to Geneformer.
