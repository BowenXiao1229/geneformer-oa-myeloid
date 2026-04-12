from __future__ import annotations

from pathlib import Path
import pandas as pd
import anndata as ad

annotated_h5ad = Path(r"D:\Python\geneformer_oa\output\synovium_state_annotation_light\synovium_state_annotated.h5ad")
annotation_csv = Path(r"D:\Python\geneformer_oa\output\synovium_state_annotation_light\synovium_state_annotation_recommended.csv")
out_h5ad = Path(r"D:\Python\geneformer_oa\output\synovium_state_annotation_light\synovium_state_annotated_recommended.h5ad")

adata = ad.read_h5ad(annotated_h5ad)
ann = pd.read_csv(annotation_csv)
ann["leiden_state"] = ann["leiden_state"].astype(str)
lookup = ann.set_index("leiden_state")
adata.obs["leiden_state"] = adata.obs["leiden_state"].astype(str)
adata.obs["final_consensus_state"] = adata.obs["leiden_state"].map(lookup["final_consensus_state"]).astype("category")
adata.obs["keep_for_geneformer"] = adata.obs["leiden_state"].map(lookup["keep_for_geneformer"]).astype("category")
adata.obs["annotation_notes"] = adata.obs["leiden_state"].map(lookup["notes"]).astype(str)
adata.write_h5ad(out_h5ad)
print(out_h5ad)
print(adata.obs[["leiden_state","final_consensus_state","keep_for_geneformer"]].value_counts().to_string())
