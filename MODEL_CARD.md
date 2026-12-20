# Model Card

## Overview

Geneformer-OA-Myeloid is a released collection of two downstream classifiers derived from `ctheodoris/Geneformer` (`Geneformer-V2-104M`) for human osteoarthritis synovial myeloid single-cell analysis.

## Included Models

| Model | Task | Training data | Labels |
|---|---|---|---|
| `disease_classifier` | OA vs Normal classification | `GSE216651` | `Normal`, `OA` |
| `state_classifier` | Synovial myeloid state classification | `GSE216651 + GSE152805` | `Monocyte_like`, `Inflammatory_macrophage`, `Resident_macrophage` |

## Performance

### Disease classifier

- Internal held-out accuracy: `0.9961`
- Internal held-out macro-F1: `0.9956`
- Internal held-out ROC-AUC: `0.99997`

### State classifier

- Internal held-out accuracy: `0.9507`
- Internal held-out macro-F1: `0.8985`

### External validation

- Cohort: `GSE253198`
- OA/Normal transfer accuracy: `0.8146`
- OA/Normal transfer macro-F1: `0.4704`
- OA ROC-AUC: `0.5184`

## Intended Use

- Research use in OA synovial myeloid single-cell datasets
- Disease-state scoring in related cohorts
- Cell-state stratification and method development

## Limitations

- Not intended for diagnosis, prognosis, or treatment selection
- Disease classifier transfer outside the source cohort is limited
- State classifier labels are a curated research taxonomy rather than a universal ontology
- Raw count matrices are not redistributed in this release

## Data Sources

- `GSE216651`
- `GSE152805`
- `GSE253198`

## License and Attribution

This repository and its downstream modifications and release artifacts are licensed under the [MIT + NO CLAUDE License (`MITNC-1.0`)](./LICENSE) (source-available). The upstream foundation model `ctheodoris/Geneformer` remains subject to its original [Apache License 2.0](./LICENSE-UPSTREAM-APACHE-2.0) and [NOTICE](./NOTICE).
