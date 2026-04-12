from __future__ import annotations

import json
import math
import zipfile
from pathlib import Path
from xml.sax.saxutils import escape

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


PROJECT_ROOT = Path(r"D:\Python\geneformer_oa")
OUTPUT_ROOT = PROJECT_ROOT / "output"
ROOT = OUTPUT_ROOT / "pfkfb3_null_summary"


def load_state_table(
    path: Path,
    model_name: str,
    task: str,
    perturbation: str,
    start_state: str,
    goal_state: str,
) -> pd.DataFrame:
    df = pd.read_csv(path).copy()
    df["model_name"] = model_name
    df["task"] = task
    df["perturbation"] = perturbation
    df["start_state"] = start_state
    df["goal_state"] = goal_state
    cols = [
        "model_name",
        "task",
        "perturbation",
        "start_state",
        "goal_state",
        "state",
        "target_gene",
        "N_target_detections",
        "N_null_genes",
        "Mean_shift",
        "SD_shift",
        "Null_mean_shift",
        "Null_sd_gene_mean",
        "Delta_vs_null",
        "Empirical_P",
        "Wilcoxon_P",
        "FDR",
    ]
    return df[cols]


def load_gene_table(
    path: Path,
    model_name: str,
    task: str,
    perturbation: str,
    affected_state: str,
) -> pd.DataFrame:
    df = pd.read_csv(path).copy()
    df["model_name"] = model_name
    df["task"] = task
    df["perturbation"] = perturbation
    df["affected_state"] = affected_state
    cols = [
        "model_name",
        "task",
        "perturbation",
        "affected_state",
        "target_gene",
        "Affected_gene",
        "Affected_Ensembl_ID",
        "N_target_detections",
        "N_null_genes",
        "Cosine_sim_mean",
        "Cosine_sim_stdev",
        "Null_mean_cosine",
        "Null_sd_gene_mean",
        "Effect_size",
        "Empirical_P",
        "Wilcoxon_P",
        "FDR",
    ]
    return df[cols]


def build_state_summary(state_df: pd.DataFrame) -> pd.DataFrame:
    rows: list[dict[str, object]] = []

    disease = state_df[state_df["task"] == "disease"].copy()
    disease = disease.sort_values("perturbation")
    for _, row in disease.iterrows():
        rows.append(
            {
                "section": "disease",
                "comparison": f"{row['perturbation']} : {row['start_state']} -> {row['state']}",
                "Mean_shift": row["Mean_shift"],
                "Null_mean_shift": row["Null_mean_shift"],
                "Delta_vs_null": row["Delta_vs_null"],
                "Empirical_P": row["Empirical_P"],
                "FDR": row["FDR"],
                "note": (
                    "moves toward target state"
                    if float(row["Mean_shift"]) > 0
                    else "moves away from target state"
                ),
            }
        )

    state = state_df[state_df["task"] == "state"].copy()
    for perturbation, sub in state.groupby("perturbation"):
        sub = sub.set_index("state")
        if {"Resident_macrophage", "Monocyte_like"}.issubset(sub.index):
            resident_pref = float(sub.loc["Resident_macrophage", "Mean_shift"]) - float(
                sub.loc["Monocyte_like", "Mean_shift"]
            )
            resident_pref_delta = float(sub.loc["Resident_macrophage", "Delta_vs_null"]) - float(
                sub.loc["Monocyte_like", "Delta_vs_null"]
            )
            rows.append(
                {
                    "section": "state",
                    "comparison": f"{perturbation} : Resident preference",
                    "Mean_shift": resident_pref,
                    "Null_mean_shift": np.nan,
                    "Delta_vs_null": resident_pref_delta,
                    "Empirical_P": np.nan,
                    "FDR": np.nan,
                    "note": (
                        "resident-biased"
                        if resident_pref > 0
                        else "not resident-biased"
                    ),
                }
            )
        for state_name, row in sub.iterrows():
            rows.append(
                {
                    "section": "state",
                    "comparison": f"{perturbation} : Inflammatory_macrophage -> {state_name}",
                    "Mean_shift": row["Mean_shift"],
                    "Null_mean_shift": row["Null_mean_shift"],
                    "Delta_vs_null": row["Delta_vs_null"],
                    "Empirical_P": row["Empirical_P"],
                    "FDR": row["FDR"],
                    "note": (
                        "moves toward target state"
                        if float(row["Mean_shift"]) > 0
                        else "moves away from target state"
                    ),
                }
            )

    return pd.DataFrame(rows)


def build_interpretation(state_df: pd.DataFrame, gene_df: pd.DataFrame) -> dict[str, object]:
    disease_over = state_df[
        (state_df["task"] == "disease") & (state_df["perturbation"] == "overexpress")
    ].iloc[0]
    disease_del = state_df[
        (state_df["task"] == "disease") & (state_df["perturbation"] == "delete")
    ].iloc[0]

    state_del = state_df[
        (state_df["task"] == "state") & (state_df["perturbation"] == "delete")
    ].set_index("state")
    state_over = state_df[
        (state_df["task"] == "state") & (state_df["perturbation"] == "overexpress")
    ].set_index("state")

    disease_gene_hits = int((gene_df[gene_df["task"] == "disease"]["FDR"] < 0.1).sum())
    state_gene_hits = int((gene_df[gene_df["task"] == "state"]["FDR"] < 0.1).sum())

    return {
        "disease_model": {
            "delete_mean_shift_to_Normal": float(disease_del["Mean_shift"]),
            "delete_delta_vs_null": float(disease_del["Delta_vs_null"]),
            "delete_empirical_p": float(disease_del["Empirical_P"]),
            "delete_fdr": float(disease_del["FDR"]),
            "overexpress_mean_shift_to_Normal": float(disease_over["Mean_shift"]),
            "overexpress_delta_vs_null": float(disease_over["Delta_vs_null"]),
            "overexpress_empirical_p": float(disease_over["Empirical_P"]),
            "overexpress_fdr": float(disease_over["FDR"]),
            "interpretation": (
                "PFKFB3 overexpression points in the OA->Normal direction, while deletion points away from Normal; "
                "however, neither direction is significant against matched null genes."
            ),
        },
        "state_model": {
            "delete_resident_shift": float(state_del.loc["Resident_macrophage", "Mean_shift"]),
            "delete_monocyte_shift": float(state_del.loc["Monocyte_like", "Mean_shift"]),
            "delete_resident_delta_vs_null": float(
                state_del.loc["Resident_macrophage", "Delta_vs_null"]
            ),
            "delete_monocyte_delta_vs_null": float(state_del.loc["Monocyte_like", "Delta_vs_null"]),
            "overexpress_resident_shift": float(state_over.loc["Resident_macrophage", "Mean_shift"]),
            "overexpress_monocyte_shift": float(state_over.loc["Monocyte_like", "Mean_shift"]),
            "overexpress_resident_delta_vs_null": float(
                state_over.loc["Resident_macrophage", "Delta_vs_null"]
            ),
            "overexpress_monocyte_delta_vs_null": float(
                state_over.loc["Monocyte_like", "Delta_vs_null"]
            ),
            "interpretation": (
                "Both perturbation modes remain resident-leaning at the raw shift level, but the matched-null comparison "
                "does not support a strong state-level effect."
            ),
        },
        "gene_level": {
            "disease_gene_hits_fdr_lt_0_1": disease_gene_hits,
            "state_gene_hits_fdr_lt_0_1": state_gene_hits,
            "interpretation": (
                "No gene-level effect survives FDR correction under the current matched-null design; top genes should be "
                "treated as descriptive leads rather than confirmed downstream targets."
            ),
        },
    }


def stable_gene_subset(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    out = out[out["N_target_detections"] >= 5].copy()
    out = out[out["N_null_genes"] >= 8].copy()
    bad_prefixes = ("MT-", "RPL", "RPS")
    out = out[~out["Affected_gene"].astype(str).str.upper().str.startswith(bad_prefixes)].copy()
    return out


def choose_top_genes(df: pd.DataFrame, top_n: int = 8) -> pd.DataFrame:
    filtered = stable_gene_subset(df)
    if filtered.empty:
        filtered = df.copy()
    filtered = filtered.sort_values(
        ["Effect_size", "Empirical_P", "N_target_detections"],
        ascending=[False, True, False],
    ).head(top_n)
    filtered = filtered.sort_values("Effect_size", ascending=True)
    return filtered


def add_bar_labels(ax: plt.Axes, x_positions: list[float], values: list[float], labels: list[str], y_pad: float) -> None:
    for x_pos, value, label in zip(x_positions, values, labels):
        if not np.isfinite(value):
            continue
        y = value + y_pad if value >= 0 else value - y_pad
        va = "bottom" if value >= 0 else "top"
        ax.text(x_pos, y, label, fontsize=8, ha="center", va=va)


def plot_main_figure(state_df: pd.DataFrame, gene_df: pd.DataFrame, out_png: Path, out_pdf: Path) -> None:
    plt.style.use("default")
    fig = plt.figure(figsize=(15, 11))
    gs = fig.add_gridspec(2, 2, height_ratios=[1, 1.25], hspace=0.36, wspace=0.24)

    target_color = "#C03A2B"
    null_color = "#CFC9BA"
    disease_colors = {"delete": "#6A8CAF", "overexpress": "#D17A22"}
    state_colors = {
        "Resident_macrophage": "#2E8B57",
        "Monocyte_like": "#8E6BBE",
    }

    ax1 = fig.add_subplot(gs[0, 0])
    disease = state_df[state_df["task"] == "disease"].copy().sort_values("perturbation")
    disease_labels = [str(x) for x in disease["perturbation"]]
    x = np.arange(len(disease_labels))
    width = 0.36
    ax1.bar(x - width / 2, disease["Mean_shift"], width=width, color=target_color, label="PFKFB3")
    ax1.bar(x + width / 2, disease["Null_mean_shift"], width=width, color=null_color, label="Matched null")
    ax1.axhline(0, color="#444444", linewidth=1)
    ax1.set_xticks(x)
    ax1.set_xticklabels(disease_labels)
    ax1.set_ylabel("Shift toward Normal")
    ax1.set_title("A. OA -> Normal Disease Shift")
    disease_ann = [
        f"Delta={row.Delta_vs_null:.4f}\nFDR={row.FDR:.3f}" for row in disease.itertuples()
    ]
    add_bar_labels(
        ax1,
        list(x - width / 2),
        disease["Mean_shift"].tolist(),
        disease_ann,
        y_pad=max(0.00012, float(np.nanmax(np.abs(disease["Mean_shift"]))) * 0.08),
    )
    ax1.legend(frameon=False, fontsize=9, loc="upper left")

    ax2 = fig.add_subplot(gs[0, 1])
    state = state_df[state_df["task"] == "state"].copy()
    state = state.assign(group=state["perturbation"] + "\n" + state["state"])
    order = [
        "delete\nResident_macrophage",
        "delete\nMonocyte_like",
        "overexpress\nResident_macrophage",
        "overexpress\nMonocyte_like",
    ]
    state["group"] = pd.Categorical(state["group"], categories=order, ordered=True)
    state = state.sort_values("group")
    x2 = np.arange(state.shape[0])
    ax2.bar(x2 - width / 2, state["Mean_shift"], width=width, color=target_color, label="PFKFB3")
    ax2.bar(x2 + width / 2, state["Null_mean_shift"], width=width, color=null_color, label="Matched null")
    ax2.axhline(0, color="#444444", linewidth=1)
    ax2.set_xticks(x2)
    ax2.set_xticklabels(
        ["Del\nResident", "Del\nMono", "OE\nResident", "OE\nMono"]
    )
    ax2.set_ylabel("State shift")
    ax2.set_title("B. Inflammatory -> Resident / Monocyte Shift")
    state_ann = [
        f"Delta={row.Delta_vs_null:.4f}\nFDR={row.FDR:.3f}" for row in state.itertuples()
    ]
    add_bar_labels(
        ax2,
        list(x2 - width / 2),
        state["Mean_shift"].tolist(),
        state_ann,
        y_pad=max(0.0002, float(np.nanmax(np.abs(state["Mean_shift"]))) * 0.08),
    )

    subgs = gs[1, :].subgridspec(1, 2, wspace=0.32)
    ax3 = fig.add_subplot(subgs[0, 0])
    ax4 = fig.add_subplot(subgs[0, 1])

    disease_genes = choose_top_genes(
        gene_df[(gene_df["task"] == "disease") & (gene_df["perturbation"] == "overexpress")].copy()
    )
    y3 = np.arange(disease_genes.shape[0])
    ax3.barh(y3, disease_genes["Effect_size"], color=disease_colors["overexpress"])
    ax3.set_yticks(y3)
    ax3.set_yticklabels(disease_genes["Affected_gene"])
    ax3.set_xlabel("Effect size vs matched null")
    ax3.set_title("C1. Top Genes in Disease Model (OE)")
    for idx, row in enumerate(disease_genes.itertuples()):
        ax3.text(
            float(row.Effect_size) + max(0.00012, float(disease_genes["Effect_size"].max()) * 0.02),
            idx,
            f"n={row.N_target_detections}, FDR={row.FDR:.3f}",
            va="center",
            fontsize=8,
        )

    state_genes = choose_top_genes(
        gene_df[(gene_df["task"] == "state") & (gene_df["perturbation"] == "delete")].copy()
    )
    y4 = np.arange(state_genes.shape[0])
    ax4.barh(y4, state_genes["Effect_size"], color=state_colors["Resident_macrophage"])
    ax4.set_yticks(y4)
    ax4.set_yticklabels(state_genes["Affected_gene"])
    ax4.set_xlabel("Effect size vs matched null")
    ax4.set_title("C2. Top Genes in State Model (Delete)")
    for idx, row in enumerate(state_genes.itertuples()):
        ax4.text(
            float(row.Effect_size) + max(0.00012, float(state_genes["Effect_size"].max()) * 0.02),
            idx,
            f"n={row.N_target_detections}, FDR={row.FDR:.3f}",
            va="center",
            fontsize=8,
        )

    fig.suptitle(
        "PFKFB3 perturbation in OA myeloid cells: matched-null controlled summary",
        fontsize=15,
        y=0.98,
    )
    fig.text(
        0.01,
        0.01,
        "Bars show target perturbation versus matched null-gene mean. "
        "Current matched-null empirical tests are conservative; directional effects are descriptive.",
        fontsize=9,
    )
    fig.savefig(out_png, dpi=300, bbox_inches="tight")
    fig.savefig(out_pdf, bbox_inches="tight")
    plt.close(fig)


def col_letter(idx: int) -> str:
    idx += 1
    out = ""
    while idx:
        idx, rem = divmod(idx - 1, 26)
        out = chr(65 + rem) + out
    return out


def xml_cell(value, row_idx: int, col_idx: int) -> str:
    ref = f"{col_letter(col_idx)}{row_idx}"
    if pd.isna(value):
        return f'<c r="{ref}"/>'
    if isinstance(value, (int, float)) and not isinstance(value, bool):
        if math.isfinite(float(value)):
            return f'<c r="{ref}"><v>{value}</v></c>'
        return f'<c r="{ref}"/>'
    text = escape(str(value))
    return f'<c r="{ref}" t="inlineStr"><is><t>{text}</t></is></c>'


def sheet_xml(df: pd.DataFrame) -> str:
    rows = []
    header_cells = "".join(xml_cell(col, 1, i) for i, col in enumerate(df.columns))
    rows.append(f'<row r="1">{header_cells}</row>')
    for r, (_, row) in enumerate(df.iterrows(), start=2):
        cells = "".join(xml_cell(row.iloc[i], r, i) for i in range(len(df.columns)))
        rows.append(f'<row r="{r}">{cells}</row>')
    dim = f"A1:{col_letter(max(len(df.columns) - 1, 0))}{max(len(df) + 1, 1)}"
    return (
        '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
        '<worksheet xmlns="http://schemas.openxmlformats.org/spreadsheetml/2006/main">'
        f'<dimension ref="{dim}"/>'
        '<sheetViews><sheetView workbookViewId="0"/></sheetViews>'
        '<sheetFormatPr defaultRowHeight="15"/>'
        f'<sheetData>{"".join(rows)}</sheetData>'
        '</worksheet>'
    )


def write_xlsx(sheets: list[tuple[str, pd.DataFrame]], out_path: Path) -> None:
    workbook_xml = (
        '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
        '<workbook xmlns="http://schemas.openxmlformats.org/spreadsheetml/2006/main" '
        'xmlns:r="http://schemas.openxmlformats.org/officeDocument/2006/relationships">'
        '<sheets>'
        + ''.join(
            f'<sheet name="{escape(name)}" sheetId="{i}" r:id="rId{i}"/>'
            for i, (name, _) in enumerate(sheets, start=1)
        )
        + '</sheets></workbook>'
    )

    workbook_rels = (
        '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
        '<Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships">'
        + ''.join(
            f'<Relationship Id="rId{i}" Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/worksheet" '
            f'Target="worksheets/sheet{i}.xml"/>'
            for i in range(1, len(sheets) + 1)
        )
        + '<Relationship Id="rId99" Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/styles" Target="styles.xml"/>'
        + '</Relationships>'
    )

    content_types = (
        '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
        '<Types xmlns="http://schemas.openxmlformats.org/package/2006/content-types">'
        '<Default Extension="rels" ContentType="application/vnd.openxmlformats-package.relationships+xml"/>'
        '<Default Extension="xml" ContentType="application/xml"/>'
        '<Override PartName="/xl/workbook.xml" ContentType="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet.main+xml"/>'
        + ''.join(
            f'<Override PartName="/xl/worksheets/sheet{i}.xml" ContentType="application/vnd.openxmlformats-officedocument.spreadsheetml.worksheet+xml"/>'
            for i in range(1, len(sheets) + 1)
        )
        + '<Override PartName="/xl/styles.xml" ContentType="application/vnd.openxmlformats-officedocument.spreadsheetml.styles+xml"/>'
        + '<Override PartName="/docProps/core.xml" ContentType="application/vnd.openxmlformats-package.core-properties+xml"/>'
        + '<Override PartName="/docProps/app.xml" ContentType="application/vnd.openxmlformats-officedocument.extended-properties+xml"/>'
        + '</Types>'
    )

    root_rels = (
        '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
        '<Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships">'
        '<Relationship Id="rId1" Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/officeDocument" Target="xl/workbook.xml"/>'
        '<Relationship Id="rId2" Type="http://schemas.openxmlformats.org/package/2006/relationships/metadata/core-properties" Target="docProps/core.xml"/>'
        '<Relationship Id="rId3" Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/extended-properties" Target="docProps/app.xml"/>'
        '</Relationships>'
    )

    styles = (
        '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
        '<styleSheet xmlns="http://schemas.openxmlformats.org/spreadsheetml/2006/main">'
        '<fonts count="1"><font><sz val="11"/><name val="Calibri"/></font></fonts>'
        '<fills count="2"><fill><patternFill patternType="none"/></fill><fill><patternFill patternType="gray125"/></fill></fills>'
        '<borders count="1"><border><left/><right/><top/><bottom/><diagonal/></border></borders>'
        '<cellStyleXfs count="1"><xf numFmtId="0" fontId="0" fillId="0" borderId="0"/></cellStyleXfs>'
        '<cellXfs count="1"><xf numFmtId="0" fontId="0" fillId="0" borderId="0" xfId="0"/></cellXfs>'
        '<cellStyles count="1"><cellStyle name="Normal" xfId="0" builtinId="0"/></cellStyles>'
        '</styleSheet>'
    )

    core = (
        '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
        '<cp:coreProperties xmlns:cp="http://schemas.openxmlformats.org/package/2006/metadata/core-properties" '
        'xmlns:dc="http://purl.org/dc/elements/1.1/" xmlns:dcterms="http://purl.org/dc/terms/" '
        'xmlns:dcmitype="http://purl.org/dc/dcmitype/" xmlns:xsi="http://www.w3.org/2001/XMLSchema-instance">'
        '<dc:title>PFKFB3 matched-null summary</dc:title><dc:creator>Codex</dc:creator>'
        '</cp:coreProperties>'
    )

    app = (
        '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
        '<Properties xmlns="http://schemas.openxmlformats.org/officeDocument/2006/extended-properties" '
        'xmlns:vt="http://schemas.openxmlformats.org/officeDocument/2006/docPropsVTypes">'
        '<Application>Codex</Application></Properties>'
    )

    out_path.parent.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(out_path, 'w', compression=zipfile.ZIP_DEFLATED) as zf:
        zf.writestr('[Content_Types].xml', content_types)
        zf.writestr('_rels/.rels', root_rels)
        zf.writestr('xl/workbook.xml', workbook_xml)
        zf.writestr('xl/_rels/workbook.xml.rels', workbook_rels)
        zf.writestr('xl/styles.xml', styles)
        zf.writestr('docProps/core.xml', core)
        zf.writestr('docProps/app.xml', app)
        for i, (_, df) in enumerate(sheets, start=1):
            zf.writestr(f'xl/worksheets/sheet{i}.xml', sheet_xml(df))


def main() -> None:
    state_tables = [
        load_state_table(
            ROOT / 'gse216651_delete' / 'delete_state_shift_with_null.csv',
            model_name='GSE216651_OA_Normal',
            task='disease',
            perturbation='delete',
            start_state='OA',
            goal_state='Normal',
        ),
        load_state_table(
            ROOT / 'gse216651_overexpress' / 'overexpress_state_shift_with_null.csv',
            model_name='GSE216651_OA_Normal',
            task='disease',
            perturbation='overexpress',
            start_state='OA',
            goal_state='Normal',
        ),
        load_state_table(
            ROOT / 'synovium_state_delete' / 'delete_state_shift_with_null.csv',
            model_name='GSE216651_GSE152805_state',
            task='state',
            perturbation='delete',
            start_state='Inflammatory_macrophage',
            goal_state='Resident_macrophage',
        ),
        load_state_table(
            ROOT / 'synovium_state_overexpress' / 'overexpress_state_shift_with_null.csv',
            model_name='GSE216651_GSE152805_state',
            task='state',
            perturbation='overexpress',
            start_state='Inflammatory_macrophage',
            goal_state='Resident_macrophage',
        ),
    ]
    state_df = pd.concat(state_tables, ignore_index=True)
    state_df.to_csv(ROOT / 'pfkfb3_state_shift_combined_with_null.csv', index=False)

    gene_tables = [
        load_gene_table(
            ROOT / 'gse216651_delete' / 'delete_affected_genes_with_null.csv',
            model_name='GSE216651_OA_Normal',
            task='disease',
            perturbation='delete',
            affected_state='Normal',
        ),
        load_gene_table(
            ROOT / 'gse216651_overexpress' / 'overexpress_affected_genes_with_null.csv',
            model_name='GSE216651_OA_Normal',
            task='disease',
            perturbation='overexpress',
            affected_state='Normal',
        ),
        load_gene_table(
            ROOT / 'synovium_state_delete' / 'delete_affected_genes_with_null.csv',
            model_name='GSE216651_GSE152805_state',
            task='state',
            perturbation='delete',
            affected_state='Resident_macrophage',
        ),
        load_gene_table(
            ROOT / 'synovium_state_overexpress' / 'overexpress_affected_genes_with_null.csv',
            model_name='GSE216651_GSE152805_state',
            task='state',
            perturbation='overexpress',
            affected_state='Resident_macrophage',
        ),
    ]
    gene_df = pd.concat(gene_tables, ignore_index=True)
    gene_df.to_csv(ROOT / 'pfkfb3_top_genes_combined_with_null.csv', index=False)

    manuscript_df = build_state_summary(state_df)
    manuscript_df.to_csv(ROOT / 'pfkfb3_manuscript_stats.csv', index=False)

    interpretation = build_interpretation(state_df, gene_df)
    with open(ROOT / 'pfkfb3_interpretation_with_null.json', 'w', encoding='utf-8') as f:
        json.dump(interpretation, f, ensure_ascii=False, indent=2)

    sheets = [
        ('state_shift_with_null', state_df),
        ('top_genes_with_null', gene_df),
        ('manuscript_stats', manuscript_df),
    ]
    write_xlsx(sheets, ROOT / 'pfkfb3_summary_with_null.xlsx')

    plot_main_figure(
        state_df=state_df,
        gene_df=gene_df,
        out_png=ROOT / 'pfkfb3_main_figure.png',
        out_pdf=ROOT / 'pfkfb3_main_figure.pdf',
    )

    print(ROOT / 'pfkfb3_summary_with_null.xlsx')
    print(ROOT / 'pfkfb3_main_figure.png')


if __name__ == '__main__':
    main()
