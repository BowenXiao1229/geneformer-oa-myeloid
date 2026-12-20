---
license: other
license_name: mitnc-1.0
license_link: LICENSE
library_name: transformers
base_model: ctheodoris/Geneformer
datasets:
  - GSE216651
  - GSE152805
  - GSE253198
tags:
  - geneformer
  - single-cell
  - transcriptomics
  - osteoarthritis
  - myeloid
---

# Geneformer-OA-Myeloid

Geneformer-OA-Myeloid is a released collection of two Geneformer-based downstream classifiers for osteoarthritis synovial myeloid single-cell analysis.

## Released Models

| Model | Task | Training data | Labels |
|---|---|---|---|
| `disease_classifier` | OA vs Normal classification | `GSE216651` | `Normal`, `OA` |
| `state_classifier` | Synovial myeloid state classification | `GSE216651 + GSE152805` | `Monocyte_like`, `Inflammatory_macrophage`, `Resident_macrophage` |

## Performance

### Disease classifier

- Base model: `Geneformer-V2-104M`
- Internal held-out accuracy: `0.9961`
- Internal held-out macro-F1: `0.9956`
- Internal held-out ROC-AUC: `0.99997`

### State classifier

- Base model: `Geneformer-V2-104M`
- Internal held-out accuracy: `0.9507`
- Internal held-out macro-F1: `0.8985`

### External validation

- Cohort: `GSE253198`
- OA/Normal transfer accuracy: `0.8146`
- OA/Normal transfer macro-F1: `0.4704`
- OA ROC-AUC: `0.5184`

The disease classifier performs strongly inside the source synovial cohort but shows limited cross-cohort transfer, so this release should be used as a research model rather than a cohort-invariant clinical classifier.

## Repository Contents

```text
models/
  disease_classifier/
  state_classifier/
results/
  external_validation/
scripts/
```

## Usage

This release distributes model metadata, evaluation summaries, and helper scripts through GitHub, while large binary weights are intended for Hugging Face or Git LFS distribution.

Minimal loading pattern:

```python
from pathlib import Path
from transformers import BertForSequenceClassification

model_dir = Path("models/disease_classifier")
model = BertForSequenceClassification.from_pretrained(model_dir)
```

## Scope

- Species: human
- Tissue focus: synovium-derived OA myeloid cells
- Intended use: representation learning, disease-state scoring, and method development in related OA synovial datasets
- Not intended for: diagnosis, prognosis, treatment selection, or unsupported cross-tissue deployment

## Data Provenance

This release does not redistribute raw single-cell count matrices. The released models and summaries were generated from public datasets including:

- `GSE216651`
- `GSE152805`
- `GSE253198`

## License and Attribution

[![License: MITNC-1.0](https://img.shields.io/badge/License-MITNC--1.0-red.svg)](./LICENSE)

This repository and its downstream modifications and release artifacts are licensed under the [MIT + NO CLAUDE License (`MITNC-1.0`)](./LICENSE) (source-available). The upstream foundation model `ctheodoris/Geneformer` remains subject to its original [Apache License 2.0](./LICENSE-UPSTREAM-APACHE-2.0) and [NOTICE](./NOTICE).

- Upstream foundation model: `ctheodoris/Geneformer`
- Proper description: `A Geneformer-based OA myeloid fine-tuned model collection`
