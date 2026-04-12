# Model Card

## Model Identity

- Model family: `Geneformer-based downstream classifiers`
- Base model: `ctheodoris/Geneformer` (`Geneformer-V2-104M`)
- Domain: human osteoarthritis synovial myeloid single-cell transcriptomes

## Included Models

### Disease classifier

- Path: `models/disease_classifier`
- Task: classify `OA` vs `Normal`
- Training source: `GSE216651`
- Intended use: score synovial myeloid cells from a Geneformer-compatible tokenized input

### State classifier

- Path: `models/state_classifier`
- Task: classify synovial myeloid state
- Labels:
  - `Monocyte_like`
  - `Inflammatory_macrophage`
  - `Resident_macrophage`
- Training source: `GSE216651 + GSE152805`

## Training Data

The downstream fine-tuning workflow used public human OA single-cell datasets curated into synovial myeloid subsets.

- `GSE216651`: main disease training cohort
- `GSE152805`: auxiliary synovial state annotation cohort
- `GSE253198`: external validation cohort only

Raw count matrices are not redistributed in this repository.

## Performance Summary

### Disease classifier

- Internal held-out accuracy: `0.9961`
- Internal held-out macro-F1: `0.9956`
- Internal held-out ROC-AUC: `0.99997`

### State classifier

- Internal held-out accuracy: `0.9507`
- Internal held-out macro-F1: `0.8985`

### External validation of disease classifier on GSE253198

- Accuracy: `0.8146`
- Macro-F1: `0.4704`
- OA ROC-AUC: `0.5184`

## Interpretation

The disease classifier appears highly separable within the GSE216651 training distribution, but transfer to GSE253198 is weak. This suggests that the model captures cohort-specific synovial disease structure and should be used as a hypothesis-generation model, not as a clinically deployable classifier.

The state classifier is intended for research stratification of synovial myeloid cells and for perturbation analyses that contrast inflammatory and resident-like macrophage programs.

## Perturbation Context

PFKFB3 perturbation retesting with matched null genes preserved some directional trends but did not pass null-controlled significance thresholds after correction. Any biological interpretation of PFKFB3 from this repository should therefore be framed as directional and exploratory.

## Limitations

- Not validated for diagnosis, prognosis, or treatment selection.
- Not benchmarked across broad tissue, platform, ancestry, or center diversity.
- Disease generalization outside the source cohort is limited.
- The state model is a curated label-transfer and fine-tuning construct, not a universally accepted ontology.

## Intended Use

Appropriate uses:

- OA synovial myeloid representation learning
- disease-state scoring within related cohorts
- exploratory in silico perturbation analysis
- method development and benchmarking

Inappropriate uses:

- direct clinical decision support
- unsupported cross-tissue deployment
- regulatory or diagnostic claims

## License and Upstream Attribution

This repository is distributed under Apache License 2.0 and remains a derivative downstream work of `ctheodoris/Geneformer`.
