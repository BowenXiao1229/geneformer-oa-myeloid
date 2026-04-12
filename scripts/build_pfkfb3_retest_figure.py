from __future__ import annotations

import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(r"D:\Python\geneformer_oa\output\pfkfb3_retest_summary")


def load_state(path: Path, model: str, task: str, perturbation: str, start: str, goal: str) -> pd.DataFrame:
    df = pd.read_csv(path).copy()
    df["model_name"] = model
    df["task"] = task
    df["perturbation"] = perturbation
    df["start_state"] = start
    df["goal_state"] = goal
    return df


def load_genes(path: Path, model: str, task: str, perturbation: str, affected_state: str) -> pd.DataFrame:
    df = pd.read_csv(path).copy()
    df["model_name"] = model
    df["task"] = task
    df["perturbation"] = perturbation
    df["affected_state"] = affected_state
    return df


def stable_genes(df: pd.DataFrame, top_n: int = 6) -> pd.DataFrame:
    out = df.copy()
    out = out[out["N_target_detections"] >= 4].copy()
    out = out[out["N_null_genes"] >= 20].copy()
    out = out[~out["Affected_gene"].astype(str).str.upper().str.startswith(("MT-", "RPL", "RPS"))].copy()
    if out.empty:
        out = df.copy()
    out = out.sort_values(["Effect_size", "Empirical_P", "N_target_detections"], ascending=[False, True, False]).head(top_n)
    out = out.sort_values("Effect_size", ascending=True)
    return out


def build_outputs() -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, dict]:
    state_df = pd.concat(
        [
            load_state(
                ROOT / "gse216651" / "delete_state_shift_with_null.csv",
                "GSE216651_OA_Normal_fc400_ng80",
                "disease",
                "delete",
                "OA",
                "Normal",
            ),
            load_state(
                ROOT / "gse216651" / "overexpress_state_shift_with_null.csv",
                "GSE216651_OA_Normal_fc400_ng80",
                "disease",
                "overexpress",
                "OA",
                "Normal",
            ),
            load_state(
                ROOT / "synovium_state" / "delete_state_shift_with_null.csv",
                "GSE216651_GSE152805_state_fc300_ng60",
                "state",
                "delete",
                "Inflammatory_macrophage",
                "Resident_macrophage",
            ),
            load_state(
                ROOT / "synovium_state" / "overexpress_state_shift_with_null.csv",
                "GSE216651_GSE152805_state_fc300_ng60",
                "state",
                "overexpress",
                "Inflammatory_macrophage",
                "Resident_macrophage",
            ),
        ],
        ignore_index=True,
    )
    state_df.to_csv(ROOT / "pfkfb3_retest_state_shift_combined.csv", index=False)

    gene_df = pd.concat(
        [
            load_genes(
                ROOT / "gse216651" / "delete_affected_genes_with_null.csv",
                "GSE216651_OA_Normal_fc400_ng80",
                "disease",
                "delete",
                "Normal",
            ),
            load_genes(
                ROOT / "gse216651" / "overexpress_affected_genes_with_null.csv",
                "GSE216651_OA_Normal_fc400_ng80",
                "disease",
                "overexpress",
                "Normal",
            ),
            load_genes(
                ROOT / "synovium_state" / "delete_affected_genes_with_null.csv",
                "GSE216651_GSE152805_state_fc300_ng60",
                "state",
                "delete",
                "Resident_macrophage",
            ),
            load_genes(
                ROOT / "synovium_state" / "overexpress_affected_genes_with_null.csv",
                "GSE216651_GSE152805_state_fc300_ng60",
                "state",
                "overexpress",
                "Resident_macrophage",
            ),
        ],
        ignore_index=True,
    )
    gene_df.to_csv(ROOT / "pfkfb3_retest_top_genes_combined.csv", index=False)

    manuscript_rows = []
    for _, row in state_df.iterrows():
        manuscript_rows.append(
            {
                "task": row["task"],
                "perturbation": row["perturbation"],
                "state": row["state"],
                "Mean_shift": row["Mean_shift"],
                "Null_mean_shift": row["Null_mean_shift"],
                "Delta_vs_null": row["Delta_vs_null"],
                "Empirical_P": row["Empirical_P"],
                "FDR": row["FDR"],
            }
        )
    manuscript_df = pd.DataFrame(manuscript_rows)
    manuscript_df.to_csv(ROOT / "pfkfb3_retest_manuscript_stats.csv", index=False)

    disease_over = state_df[(state_df["task"] == "disease") & (state_df["perturbation"] == "overexpress")].iloc[0]
    disease_del = state_df[(state_df["task"] == "disease") & (state_df["perturbation"] == "delete")].iloc[0]
    state_del = state_df[(state_df["task"] == "state") & (state_df["perturbation"] == "delete")].set_index("state")
    state_over = state_df[(state_df["task"] == "state") & (state_df["perturbation"] == "overexpress")].set_index("state")
    interpretation = {
        "disease": {
            "delete_delta_vs_null": float(disease_del["Delta_vs_null"]),
            "delete_fdr": float(disease_del["FDR"]),
            "overexpress_delta_vs_null": float(disease_over["Delta_vs_null"]),
            "overexpress_fdr": float(disease_over["FDR"]),
            "summary": "Increasing focused cells to 400 and null genes to 80 preserved the OA->Normal direction for PFKFB3 overexpression, but did not yield matched-null significance.",
        },
        "state": {
            "delete_resident_delta_vs_null": float(state_del.loc["Resident_macrophage", "Delta_vs_null"]),
            "delete_monocyte_delta_vs_null": float(state_del.loc["Monocyte_like", "Delta_vs_null"]),
            "overexpress_resident_delta_vs_null": float(state_over.loc["Resident_macrophage", "Delta_vs_null"]),
            "overexpress_monocyte_delta_vs_null": float(state_over.loc["Monocyte_like", "Delta_vs_null"]),
            "summary": "State-level retest remains directionally resident-leaning for delete, but matched-null control still does not support a robust PFKFB3-specific effect.",
        },
        "gene_level": {
            "disease_fdr_lt_0_1": int((gene_df[gene_df["task"] == "disease"]["FDR"] < 0.1).sum()),
            "state_fdr_lt_0_1": int((gene_df[gene_df["task"] == "state"]["FDR"] < 0.1).sum()),
            "summary": "No downstream genes survive FDR correction in the retest either.",
        },
    }
    with open(ROOT / "pfkfb3_retest_interpretation.json", "w", encoding="utf-8") as f:
        json.dump(interpretation, f, ensure_ascii=False, indent=2)

    return state_df, gene_df, manuscript_df, interpretation


def style_matplotlib() -> None:
    plt.rcParams.update(
        {
            "font.family": "serif",
            "font.serif": ["Times New Roman", "DejaVu Serif"],
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.titleweight": "bold",
            "axes.labelsize": 11,
            "axes.titlesize": 13,
            "xtick.labelsize": 10,
            "ytick.labelsize": 10,
            "legend.fontsize": 10,
            "figure.facecolor": "white",
            "axes.facecolor": "white",
            "savefig.facecolor": "white",
        }
    )


def plot_figure(state_df: pd.DataFrame, gene_df: pd.DataFrame) -> None:
    style_matplotlib()
    fig = plt.figure(figsize=(14, 10), constrained_layout=True)
    gs = fig.add_gridspec(2, 2, height_ratios=[1, 1.15])

    pf_color = "#B23A48"
    null_color = "#D9D4C7"
    disease_gene_color = "#C97A1E"
    state_gene_color = "#2F8F62"
    text_color = "#222222"

    ax1 = fig.add_subplot(gs[0, 0])
    disease = state_df[state_df["task"] == "disease"].copy().sort_values("perturbation")
    x = np.arange(disease.shape[0])
    width = 0.34
    ax1.bar(x - width / 2, disease["Mean_shift"], width=width, color=pf_color, label="PFKFB3")
    ax1.bar(x + width / 2, disease["Null_mean_shift"], width=width, color=null_color, label="Matched null")
    ax1.errorbar(x - width / 2, disease["Mean_shift"], yerr=disease["SD_shift"], fmt="none", ecolor="#444444", elinewidth=1, capsize=2)
    ax1.errorbar(x + width / 2, disease["Null_mean_shift"], yerr=disease["Null_sd_gene_mean"], fmt="none", ecolor="#666666", elinewidth=1, capsize=2)
    ax1.axhline(0, color="#444444", lw=1)
    ax1.set_xticks(x)
    ax1.set_xticklabels(["Delete", "Overexpress"])
    ax1.set_ylabel("Shift toward Normal")
    ax1.set_title("A. Disease Axis")
    ymax = float(max(np.abs(disease["Mean_shift"]).max(), np.abs(disease["Null_mean_shift"]).max()))
    for idx, row in enumerate(disease.itertuples()):
        ax1.text(idx, ymax * 1.15, f"Δnull={row.Delta_vs_null:.4f}\nFDR={row.FDR:.3f}", ha="center", va="bottom", fontsize=9, color=text_color)
    ax1.legend(frameon=False, loc="upper left")
    ax1.set_ylim(min(-0.00045, float(disease["Mean_shift"].min()) * 1.6), ymax * 1.45)

    ax2 = fig.add_subplot(gs[0, 1])
    state = state_df[state_df["task"] == "state"].copy()
    state["group"] = pd.Categorical(
        state["perturbation"] + "\n" + state["state"],
        categories=[
            "delete\nResident_macrophage",
            "delete\nMonocyte_like",
            "overexpress\nResident_macrophage",
            "overexpress\nMonocyte_like",
        ],
        ordered=True,
    )
    state = state.sort_values("group")
    x2 = np.arange(state.shape[0])
    ax2.bar(x2 - width / 2, state["Mean_shift"], width=width, color=pf_color)
    ax2.bar(x2 + width / 2, state["Null_mean_shift"], width=width, color=null_color)
    ax2.errorbar(x2 - width / 2, state["Mean_shift"], yerr=state["SD_shift"], fmt="none", ecolor="#444444", elinewidth=1, capsize=2)
    ax2.errorbar(x2 + width / 2, state["Null_mean_shift"], yerr=state["Null_sd_gene_mean"], fmt="none", ecolor="#666666", elinewidth=1, capsize=2)
    ax2.axhline(0, color="#444444", lw=1)
    ax2.set_xticks(x2)
    ax2.set_xticklabels(["Del\nResident", "Del\nMono", "OE\nResident", "OE\nMono"])
    ax2.set_ylabel("State shift")
    ax2.set_title("B. State Axis")
    ymax2 = float(max(np.abs(state["Mean_shift"]).max(), np.abs(state["Null_mean_shift"]).max()))
    for idx, row in enumerate(state.itertuples()):
        ax2.text(idx, ymax2 * 1.12, f"Δnull={row.Delta_vs_null:.4f}\nFDR={row.FDR:.3f}", ha="center", va="bottom", fontsize=8.5, color=text_color)
    ax2.set_ylim(0, ymax2 * 1.42)

    ax3 = fig.add_subplot(gs[1, 0])
    disease_genes = stable_genes(gene_df[(gene_df["task"] == "disease") & (gene_df["perturbation"] == "overexpress")].copy(), top_n=6)
    y = np.arange(disease_genes.shape[0])
    ax3.barh(y, disease_genes["Effect_size"], color=disease_gene_color)
    ax3.set_yticks(y)
    ax3.set_yticklabels(disease_genes["Affected_gene"])
    ax3.set_xlabel("Effect size vs matched null")
    ax3.set_title("C. Disease Model Gene Leads")
    for idx, row in enumerate(disease_genes.itertuples()):
        ax3.text(float(row.Effect_size) + 0.00018, idx, f"n={row.N_target_detections}, FDR={row.FDR:.3f}", va="center", fontsize=8.5)

    ax4 = fig.add_subplot(gs[1, 1])
    state_genes = stable_genes(gene_df[(gene_df["task"] == "state") & (gene_df["perturbation"] == "delete")].copy(), top_n=6)
    y2 = np.arange(state_genes.shape[0])
    ax4.barh(y2, state_genes["Effect_size"], color=state_gene_color)
    ax4.set_yticks(y2)
    ax4.set_yticklabels(state_genes["Affected_gene"])
    ax4.set_xlabel("Effect size vs matched null")
    ax4.set_title("D. State Model Gene Leads")
    for idx, row in enumerate(state_genes.itertuples()):
        ax4.text(float(row.Effect_size) + 0.0009, idx, f"n={row.N_target_detections}, FDR={row.FDR:.3f}", va="center", fontsize=8.5)

    fig.suptitle("PFKFB3 perturbation in OA myeloid cells after matched-null retest", fontsize=16, fontweight="bold")
    fig.text(
        0.5,
        0.005,
        "Retest settings: disease focused cells = 400, null genes = 80; state focused cells = 300, null genes = 60. No matched-null FDR-significant effect was recovered.",
        ha="center",
        fontsize=10,
        color="#333333",
    )
    fig.savefig(ROOT / "pfkfb3_retest_main_figure.png", dpi=400, bbox_inches="tight")
    fig.savefig(ROOT / "pfkfb3_retest_main_figure.pdf", bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    state_df, gene_df, manuscript_df, interpretation = build_outputs()
    plot_figure(state_df, gene_df)
    print(ROOT / "pfkfb3_retest_main_figure.png")
    print(ROOT / "pfkfb3_retest_interpretation.json")


if __name__ == "__main__":
    main()
