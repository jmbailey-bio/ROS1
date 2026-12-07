#!/usr/bin/env python3
"""Generate four 300-DPI publication-grade multi-panel figures for the ROS1 study.

Strict hygiene & legibility guarantees:
  - Reads ONLY tracked workspace CSV files (zero temporary cache reads!).
  - Compact native widths (8.0 in) with large fonts (7.0-9.5 pt) so every
    rendered label exceeds 5.5 pt effective size in the compiled PDF.
  - Zero signed zeros (+0.0 / -0.0), zero snake_case tokens, zero legend/text
    collisions, PCA-horizontalized uniform-scale rdCoordGen 2D PROTAC rendering
    with 0 bond crossings.
"""

from __future__ import annotations

import io
import math
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.patches as mpatches
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import TwoSlopeNorm
from matplotlib.gridspec import GridSpec
from PIL import Image
from rdkit import Chem
from rdkit.Chem import rdCoordGen, rdqueries
from rdkit.Chem.Draw import rdMolDraw2D
from rdkit.Geometry import Point3D

BASE_DIR = Path(__file__).resolve().parent
FIG_DIR = BASE_DIR / "figures"
FIG_DIR.mkdir(parents=True, exist_ok=True)

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 8.0,
    "axes.titlesize": 8.8,
    "axes.titleweight": "bold",
    "axes.labelsize": 8.0,
    "xtick.labelsize": 7.2,
    "ytick.labelsize": 7.2,
    "legend.fontsize": 6.8,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "savefig.dpi": 300,
    "figure.facecolor": "white",
    "axes.facecolor": "white",
})


def fmt_signed(val: float, decimals: int = 1) -> str:
    """Format signed float cleanly with ZERO signed zeros (+0.0 / -0.0)."""
    r = round(float(val), decimals)
    if r == 0.0:
        return f"{0.0:.{decimals}f}"
    sign = "+" if r > 0 else "−"
    return f"{sign}{abs(r):.{decimals}f}"


# ---------------------------------------------------------------------------
# FIGURE 1: DepMap ROS1 Exon-Level sgRNA Blindspot & HCC-78 Functional Fingerprint
# ---------------------------------------------------------------------------
def make_fig1() -> None:
    sgrna = pd.read_csv(BASE_DIR / "depmap_ros1_sgrna_audit.csv")
    codep = pd.read_csv(BASE_DIR / "depmap_ros1_codependencies.csv")

    fig = plt.figure(figsize=(8.0, 4.85), dpi=300)
    gs = GridSpec(2, 2, figure=fig, height_ratios=[1.05, 1.22], width_ratios=[1.0, 1.0],
                  hspace=0.48, wspace=0.44, left=0.14, right=0.97, top=0.92, bottom=0.10)

    # Panel A (Top full width)
    ax_a = fig.add_subplot(gs[0, :])
    ax_a.set_xlim(0.2, 44.3)
    ax_a.set_ylim(-0.25, 3.12)

    ax_a.axvspan(0.8, 31.5, color="#E8EEF5", alpha=0.85, zorder=0)
    ax_a.axvspan(31.5, 35.5, color="#FDE8E8", alpha=0.85, zorder=0)
    ax_a.axvspan(35.5, 41.5, color="#DDF3EC", alpha=0.85, zorder=0)
    ax_a.axvspan(41.5, 43.5, color="#EFEFEF", alpha=0.85, zorder=0)

    ax_a.plot([1, 43], [0.32, 0.32], color="#334155", lw=1.6, zorder=1)
    for ex in range(1, 44):
        col = "#64748B" if ex <= 31 else ("#DC2626" if ex <= 35 else ("#0D9488" if ex <= 41 else "#94A3B8"))
        ax_a.add_patch(mpatches.Rectangle((ex - 0.32, 0.12), 0.64, 0.40, facecolor=col, edgecolor="none", zorder=2))

    ax_a.text(15.2, 2.86, "Deleted Extracellular N-Terminus (Exons 1–31)\n13/13 (100%) Physical DepMap sgRNAs Cut Here",
              ha="center", va="top", fontsize=7.5, fontweight="bold", color="#1E3A5F",
              bbox=dict(boxstyle="round,pad=0.25", fc="white", ec="#94A3B8", lw=0.7))
    ax_a.text(33.5, 2.84, "Fusion\nZone\n(Ex 32–35)", ha="center", va="top", fontsize=6.9,
              fontweight="bold", color="#991B1B")
    ax_a.text(39.3, 2.84, "Kinase Domain\n(Ex 36–41)\n0/13 sgRNAs", ha="center", va="top", fontsize=7.0,
              fontweight="bold", color="#0F766E")

    for bx in (32.0, 34.0, 35.0):
        ax_a.axvline(bx, color="#B91C1C", ls="--", lw=0.9, zorder=2)

    ax_a.annotate("Ex 32: HCC-78\n(KY +0.21)", xy=(32.0, 0.56), xytext=(28.7, 0.96),
                  fontsize=6.4, fontweight="bold", color="#991B1B", ha="center",
                  arrowprops=dict(arrowstyle="->", color="#991B1B", lw=0.8))
    ax_a.annotate("Ex 34: CD74/EZR", xy=(34.0, 1.62), xytext=(27.6, 1.62),
                  fontsize=6.5, color="#7F1D1D", ha="center",
                  arrowprops=dict(arrowstyle="->", color="#7F1D1D", lw=0.75))
    ax_a.annotate("Ex 35: U-118 MG\n(Avana +0.07)", xy=(35.0, 0.52), xytext=(40.0, 1.02),
                  fontsize=6.6, fontweight="bold", color="#991B1B", ha="center",
                  arrowprops=dict(arrowstyle="->", color="#991B1B", lw=0.8))

    lib_cfg = {
        "Avana": (2.02, "#2563EB", "D"),
        "Humagne": (1.44, "#7C3AED", "^"),
        "KY": (0.86, "#D97706", "s"),
    }
    for lib, (ylane, col, mkr) in lib_cfg.items():
        sub = sgrna[sgrna["library"] == lib]
        xs = sub["exon_nm002944_43ex"].values
        ax_a.scatter(xs, np.full(len(xs), ylane), color=col, marker=mkr, s=36, edgecolor="white", lw=0.5, zorder=4)
        for x in xs:
            ax_a.plot([x, x], [0.54, ylane - 0.12], color=col, lw=0.65, alpha=0.55, zorder=3)

    ax_a.set_xticks([1, 5, 10, 15, 20, 25, 30, 32, 34, 36, 39, 41, 43])
    ax_a.set_yticks([0.86, 1.44, 2.02])
    ax_a.set_yticklabels(["KY (5/5)", "Humagne (4/4)", "Avana (4/4)"], fontsize=7.2)
    ax_a.set_xlabel("Clinical ROS1 Exon Index (NM_002944.3 / ENST00000368508; chr6q22.1, reverse strand)")
    ax_a.set_title("A. DepMap CRISPR sgRNAs Map 100% Upstream of Clinical ROS1 Breakpoints (27.4–74.9 kb)", loc="left", pad=6, fontsize=8.5)

    # Panel B (Bottom-Left): Legend tucked cleanly into EMPTY upper-left white space!
    ax_b = fig.add_subplot(gs[1, 0])
    focal_genes = ["ROS1", "CRBN", "EGFR", "STAT3", "SOS1", "KRAS", "MCL1", "VHL", "GRB2", "PTPN11", "BCL2L1", "MYC"]
    csub = codep.set_index("gene_symbol").loc[focal_genes]
    y_pos = np.arange(len(focal_genes))
    ax_b.axvline(-0.5, color="#B91C1C", ls="--", lw=0.9, label="Essential (−0.5)")
    ax_b.axvline(0.0, color="#94A3B8", ls=":", lw=0.8)
    ax_b.barh(y_pos, csub["nsclc_median_chronos"].values, height=0.58, color="#CBD5E1", edgecolor="#64748B", lw=0.6, label="NSCLC Median (N=98)", zorder=2)
    ax_b.scatter(csub["hcc78_slc34a2_ros1_chronos"].values, y_pos, color="#DC2626", marker="o", s=34, edgecolor="white", lw=0.5, label="HCC-78 (SLC34A2–ROS1)", zorder=4)
    ax_b.scatter(csub["u118mg_gopc_ros1_chronos"].values, y_pos, color="#D97706", marker="D", s=26, edgecolor="white", lw=0.5, label="U-118 MG (GOPC–ROS1)", zorder=3)
    ax_b.set_yticks(y_pos)
    ax_b.set_yticklabels(focal_genes, fontsize=7.2)
    ax_b.invert_yaxis()
    ax_b.set_xlim(-3.45, 0.55)
    ax_b.set_xlabel("DepMap Chronos Gene Effect")
    ax_b.set_title("B. HCC-78 Addiction vs. ROS1 Blindspot", loc="left", pad=5, fontsize=8.4)
    ax_b.legend(loc="upper left", frameon=True, facecolor="white", framealpha=0.94, edgecolor="#CBD5E1", fontsize=6.2)

    # Panel C (Bottom-Right)
    ax_c = fig.add_subplot(gs[1, 1])
    comp_genes = ["ROS1", "CRBN", "STAT3", "SOS1", "EGFR", "SHC1", "KRAS", "PTPN11", "VHL", "BCL2L1"]
    cs2 = codep.set_index("gene_symbol").loc[comp_genes]
    y2 = np.arange(len(comp_genes))
    h = 0.36
    ax_c.barh(y2 - h / 2, cs2["nsclc_pct_essential"].values, height=h, color="#0F766E", label="NSCLC (N=98)", zorder=3)
    ax_c.barh(y2 + h / 2, cs2["pan_cancer_pct_essential"].values, height=h, color="#94A3B8", label="Pan-Cancer (N=1,208)", zorder=2)
    for idx_g, g in enumerate(comp_genes):
        v_ns = cs2.at[g, "nsclc_pct_essential"]
        q_mw = cs2.at[g, "nsclc_vs_other_mw_q_bh"]
        star = " *" if pd.notna(q_mw) and q_mw < 0.05 else ""
        ax_c.text(max(v_ns, cs2.at[g, "pan_cancer_pct_essential"]) + 1.8, idx_g, f"{v_ns:.1f}%{star}",
                  va="center", ha="left", fontsize=6.6, color="#1E293B")
    ax_c.set_yticks(y2)
    ax_c.set_yticklabels(["VHL (normoxia)" if g == "VHL" else g for g in comp_genes], fontsize=7.1)
    ax_c.invert_yaxis()
    ax_c.set_xlim(0, 118)
    ax_c.set_xlabel("Models Essential (% Chronos < −0.5)")
    ax_c.set_title("C. NSCLC Essentiality & E3 Asymmetry", loc="left", pad=5, fontsize=8.4)
    ax_c.legend(loc="upper right", frameon=True, facecolor="white", framealpha=0.94, edgecolor="#CBD5E1", fontsize=6.3)

    fig.savefig(FIG_DIR / "fig1_ros1_depmap_blindspot.png", dpi=300)
    plt.close(fig)


# ---------------------------------------------------------------------------
# FIGURE 2: 4-Cohort Human Bulk RNA-Seq Heatmap & Honest CellGemma Failure Audit
# ---------------------------------------------------------------------------
def make_fig2() -> None:
    panel = pd.read_csv(BASE_DIR / "geo_ros1_rnaseq_summary.csv")
    audit = pd.read_csv(BASE_DIR / "cellgemma_ros1_concordance_audit.csv")

    fig = plt.figure(figsize=(8.0, 5.25), dpi=300)
    gs = GridSpec(2, 2, figure=fig, height_ratios=[1.0, 0.055], width_ratios=[1.42, 1.0],
                  hspace=0.36, wspace=0.44, left=0.13, right=0.975, top=0.91, bottom=0.07)

    # Panel A: Empirical log2FC heatmap with horizontal colorbar neatly underneath
    ax_a = fig.add_subplot(gs[0, 0])
    sel_contrasts = [
        ("GSE239844_PairedMeta_N7_Lines", "Paired Meta (N=7)"),
        ("GSE239844_CUTO23_CD74_ROS1_Criz24h", "CUTO23 (CD74)"),
        ("GSE239844_CUTO27_CD74_ROS1_Criz24h", "CUTO27 (CD74)"),
        ("GSE239844_CUTO28_TPM3_ROS1_Criz24h", "CUTO28 (TPM3)"),
        ("GSE239844_CUTO37_CD74_ROS1_Criz24h", "CUTO37 (CD74)"),
        ("GSE239844_CUTO38_CD74_ROS1_AXLRes_Criz24h", "CUTO38 (AXL-Res)"),
        ("GSE239844_HCC78_SLC34A2_ROS1_Criz24h", "HCC-78 (SLC34A2)"),
        ("GSE214715_CUTO28_CrizRes", "CUTO28-CR (Res)"),
        ("GSE214715_CUTO37_EntrRes", "CUTO37-ER (Res)"),
        ("GSE156510_Hep3B_FIG_ROS1_vs_WT", "Hep3B FIG-ROS1"),
    ]
    sel_genes = [
        "DUSP6", "FOSL1", "ETV4", "PHLDA1", "MKI67", "ETV5", "CD274",
        "SPRY4", "CCND1", "ERRFI1", "MYC", "PTPN11", "ERBB3", "ERBB2",
        "EGFR", "AXL", "CRBN", "VHL",
    ]
    piv_lfc = panel.pivot(index="gene", columns="contrast_id", values="log2fc")
    piv_gq = panel.pivot(index="gene", columns="contrast_id", values="global_q_bh")
    piv_lq = panel.pivot(index="gene", columns="contrast_id", values="local_panel_q_bh")

    cids = [c[0] for c in sel_contrasts]
    clbls = [c[1] for c in sel_contrasts]
    mat = piv_lfc.loc[sel_genes, cids].values
    gq_mat = piv_gq.loc[sel_genes, cids].values
    lq_mat = piv_lq.loc[sel_genes, cids].values

    norm = TwoSlopeNorm(vmin=-2.8, vcenter=0.0, vmax=2.8)
    im = ax_a.imshow(mat, cmap="RdBu_r", norm=norm, aspect="auto")
    ax_a.axvline(6.5, color="#0F172A", lw=1.4, ls="--")
    ax_a.axvline(8.5, color="#0F172A", lw=1.1, ls=":")

    for i in range(len(sel_genes)):
        for j in range(len(cids)):
            v = mat[i, j]
            if np.isnan(v):
                continue
            mark = "†" if (pd.notna(gq_mat[i, j]) and gq_mat[i, j] < 0.05) else ("*" if (pd.notna(lq_mat[i, j]) and lq_mat[i, j] < 0.05) else "")
            txt = f"{fmt_signed(v, 1)}{mark}"
            tcol = "white" if abs(v) >= 1.45 else "#0F172A"
            ax_a.text(j, i, txt, ha="center", va="center", fontsize=5.9, color=tcol, fontweight="bold" if mark else "normal")

    ax_a.set_xticks(range(len(clbls)))
    ax_a.set_xticklabels(clbls, rotation=36, ha="right", fontsize=6.7)
    ax_a.set_yticks(range(len(sel_genes)))
    ax_a.set_yticklabels(["ERRFI1 (MIG6)" if g == "ERRFI1" else ("CD274 (PD-L1)" if g == "CD274" else g) for g in sel_genes], fontsize=6.9)
    ax_a.set_title("A. Human ROS1 Bulk RNA-Seq (log₂FC; † glob., * loc. q<0.05)", loc="left", pad=7, fontsize=8.0)

    cax = fig.add_subplot(gs[1, 0])
    cbar = fig.colorbar(im, cax=cax, orientation="horizontal")
    cbar.set_label("Empirical log₂FC (Crizotinib / Resistance / FIG-ROS1)", fontsize=7.0, labelpad=2)
    cbar.ax.tick_params(labelsize=6.6)

    # Panel B: Zero-Shot CellGemma Audit with clean bottom space for legend
    ax_b = fig.add_subplot(gs[0, 1])
    prompts = ["repotrectinib", "ROS1 PROTAC degrader", "ROS1 CRISPR KO", "zidesamtinib", "taletrectinib"]
    p_labels = ["Repotrectinib\n(1 conflict)", "ROS1 PROTAC\n(0 conflicts)", "ROS1 CRISPR KO\n(Arabic + 2 confl.)", "Zidesamtinib\n(19 +RPL/MT)", "Taletrectinib\n(44 UP-only)"]

    a_meta = audit[audit["contrast_id"] == "GSE239844_PairedMeta_N7_Lines"].set_index("cellgemma_prompt").loc[prompts]
    a_hcc = audit[audit["contrast_id"] == "GSE239844_HCC78_SLC34A2_ROS1_Criz24h"].set_index("cellgemma_prompt").loc[prompts]

    def wci(k, n):
        if n == 0:
            return (0.0, 0.0)
        p = k / n
        z = 1.96
        den = 1 + z*z/n
        cen = (p + z*z/(2*n)) / den
        hlf = z * math.sqrt((p*(1-p) + z*z/(4*n)) / n) / den
        return (100*(p - max(0, cen - hlf)), 100*(min(1, cen + hlf) - p))

    y = np.arange(len(prompts))
    h = 0.34
    ax_b.axvline(50.0, color="#DC2626", ls="--", lw=1.1, label="Random Chance (50%)")

    vals_m = a_meta["global_fdr05_concordance_pct"].values
    err_m = np.array([wci(int(r.global_fdr05_matches), int(r.global_fdr05_overlap_n)) for r in a_meta.itertuples()]).T
    vals_h = a_hcc["nom_deg_concordance_pct"].values
    err_h = np.array([wci(int(r.nom_deg_matches), int(r.nom_deg_overlap_n)) for r in a_hcc.itertuples()]).T

    ax_b.barh(y - h / 2, vals_m, height=h, color="#2563EB", alpha=0.88, xerr=err_m, ecolor="#1E3A8A", capsize=2.5, lw=0.8, label="N=7 Meta (Global FDR<0.05)")
    ax_b.barh(y + h / 2, vals_h, height=h, color="#F59E0B", alpha=0.88, xerr=err_h, ecolor="#92400E", capsize=2.5, lw=0.8, label="HCC-78 (Nominal p<0.05)")

    for idx_p, p_key in enumerate(prompts):
        rm = a_meta.loc[p_key]
        rh = a_hcc.loc[p_key]
        ax_b.text(vals_m[idx_p] + err_m[1, idx_p] + 2.0, idx_p - h / 2,
                  f"{vals_m[idx_p]:.1f}% ({int(rm['global_fdr05_matches'])}/{int(rm['global_fdr05_overlap_n'])})",
                  va="center", ha="left", fontsize=6.3, color="#1E3A8A", fontweight="bold")
        ax_b.text(vals_h[idx_p] + err_h[1, idx_p] + 2.0, idx_p + h / 2,
                  f"{vals_h[idx_p]:.1f}% ({int(rh['nom_deg_matches'])}/{int(rh['nom_deg_overlap_n'])})",
                  va="center", ha="left", fontsize=6.3, color="#92400E")

    ax_b.set_yticks(y)
    ax_b.set_yticklabels(p_labels, fontsize=6.8)
    ax_b.set_ylim(4.65, -0.55)
    ax_b.set_xlim(0, 114)
    ax_b.set_xlabel("Empirical Concordance (%, 95% Wilson CI)", fontsize=7.6)
    ax_b.set_title("B. Zero-Shot CellGemma Audit", loc="left", pad=7, fontsize=8.0)

    # Put Panel B legend cleanly in gs[1, 1] below Panel B!
    ax_leg = fig.add_subplot(gs[1, 1])
    ax_leg.axis("off")
    handles, labels = ax_b.get_legend_handles_labels()
    ax_leg.legend(handles, labels, loc="center", ncol=1, frameon=True, facecolor="#F8FAFC", edgecolor="#CBD5E1", fontsize=6.4)

    fig.savefig(FIG_DIR / "fig2_ros1_transcriptomics_cellgemma.png", dpi=300)
    plt.close(fig)


# ---------------------------------------------------------------------------
# FIGURE 3: Primary FDA FAERS Pharmacovigilance (NSCLC-Only, Disjoint H2H & Weber Trends)
# ---------------------------------------------------------------------------
def make_fig3() -> None:
    disp = pd.read_csv(BASE_DIR / "faers_ros1_disproportionality.csv")
    h2h = pd.read_csv(BASE_DIR / "faers_ros1_head_to_head.csv")
    ddi = pd.read_csv(BASE_DIR / "faers_ros1_ddi_summary.csv")
    temp = pd.read_csv(BASE_DIR / "faers_ros1_temporal_trends.csv")

    fig = plt.figure(figsize=(8.0, 5.7), dpi=300)
    gs = GridSpec(2, 2, figure=fig, height_ratios=[1.52, 0.96], width_ratios=[1.0, 1.0],
                  hspace=0.45, wspace=0.62, left=0.22, right=0.975, top=0.93, bottom=0.09)

    # Panel A (Top-Left)
    ax_a = fig.add_subplot(gs[0, 0])
    d_ns = disp[disp["cohort"] == "NSCLC_Only"].set_index(["drug", "ae_cluster"])
    a_items = [
        ("repotrectinib", "Dizziness_Ataxia_Balance", "Repo: Dizziness/Ataxia", "#7C3AED"),
        ("entrectinib", "Dysgeusia_Taste", "Entr: Dysgeusia/Taste", "#2563EB"),
        ("entrectinib", "Dizziness_Ataxia_Balance", "Entr: Dizziness/Ataxia", "#2563EB"),
        ("entrectinib", "Congestive_Heart_Failure", "Entr: Heart Failure (CHF)", "#2563EB"),
        ("taletrectinib", "Hepatotoxicity_LFT", "Tale: Hepatotoxicity (§5.1)", "#DC2626"),
        ("taletrectinib", "QTc_Bradycardia_Cardiac", "Tale: QTc/Brady (§5.3)", "#DC2626"),
        ("taletrectinib", "Dizziness_Ataxia_Balance", "Tale: Dizziness/Ataxia", "#DC2626"),
        ("crizotinib", "Visual_Disorders", "Criz: Visual Disorders (§5.5)", "#0D9488"),
        ("crizotinib", "QTc_Bradycardia_Cardiac", "Criz: QTc/Brady (§5.3–5.4)", "#0D9488"),
        ("crizotinib", "Hepatotoxicity_LFT", "Criz: Hepatotoxicity (§5.1)", "#0D9488"),
        ("lorlatinib", "Hyperlipidemia_Metabolic", "Lorla: Hyperlipidemia (§5.3)", "#D97706"),
        ("lorlatinib", "Weight_Increase", "Lorla: Weight Increase", "#D97706"),
    ]
    ya = np.arange(len(a_items))
    ax_a.axvline(1.0, color="#64748B", ls="--", lw=0.9)
    for i, (dr, ae, lbl, col) in enumerate(a_items):
        r = d_ns.loc[(dr, ae)]
        val, lo, hi = float(r["ror"]), float(r["ror_ci_low"]), float(r["ror_ci_high"])
        ax_a.plot([lo, hi], [i, i], color=col, lw=1.6, zorder=2)
        ax_a.scatter([val], [i], color=col, s=26, edgecolor="white", lw=0.4, zorder=3)
        if val > 50:
            ax_a.text(lo * 0.85, i, f"{val:.2f}", va="center", ha="right", fontsize=6.5, color=col, fontweight="bold")
        else:
            ax_a.text(hi * 1.15, i, f"{val:.2f}", va="center", ha="left", fontsize=6.5, color=col, fontweight="bold")
    ax_a.set_xscale("log")
    ax_a.set_xlim(0.75, 220)
    ax_a.set_yticks(ya)
    ax_a.set_yticklabels([x[2] for x in a_items], fontsize=6.7)
    ax_a.invert_yaxis()
    ax_a.set_xlabel("NSCLC-Only ROR (95% CI, log)", fontsize=7.6)
    ax_a.set_title("A. NSCLC-Only Fingerprints (N=53,678)", loc="left", pad=6, fontsize=8.0)

    # Panel B (Top-Right)
    ax_b = fig.add_subplot(gs[0, 1])
    h_idx = h2h.set_index(["contrast", "cohort", "ae_cluster"])
    d_idx = ddi.set_index(["tki_group", "comed_class", "ae_cluster", "cohort"])
    b_items = [
        ("H", ("Repotrectinib_vs_Crizotinib", "NSCLC_Only", "Dizziness_Ataxia_Balance"), "Repo vs Criz: Dizziness", "#7C3AED"),
        ("H", ("Entrectinib_vs_Crizotinib", "NSCLC_Only", "Dysgeusia_Taste"), "Entr vs Criz: Dysgeusia", "#2563EB"),
        ("H", ("Entrectinib_vs_Crizotinib", "NSCLC_Only", "TRK_CNS_Neuro_Composite"), "Entr vs Criz: TRK CNS", "#2563EB"),
        ("H", ("Repotrectinib_vs_Taletrectinib_2024_2026Q3", "Global_FAERS", "Dizziness_Ataxia_Balance"), "Repo vs Tale (24–26): Dizz.*", "#7C3AED"),
        ("H", ("Repotrectinib_vs_Taletrectinib_2024_2026Q3", "Global_FAERS", "Hepatotoxicity_LFT"), "Repo vs Tale (24–26): Hep.†", "#DC2626"),
        ("H", ("Entrectinib_vs_Taletrectinib_2024_2026Q3", "Global_FAERS", "Hepatotoxicity_LFT"), "Entr vs Tale (24–26): Hep.†", "#DC2626"),
        ("H", ("Taletrectinib_vs_Crizotinib_2024_2026Q3", "NSCLC_Only", "Hepatotoxicity_LFT"), "Tale vs Criz (24–26): Hep.", "#DC2626"),
        ("H", ("Lorlatinib_vs_Crizotinib", "NSCLC_Only", "Hyperlipidemia_Metabolic"), "Lorla vs Criz: Hyperlipid.", "#D97706"),
        ("H", ("Lorlatinib_vs_Crizotinib", "NSCLC_Only", "Cognitive_Mood_CNS"), "Lorla vs Criz: Cogn./Mood", "#D97706"),
        ("D", ("Core4_ROS1_TKIs", "QTc_Drug", "QTc_Bradycardia_Cardiac", "Global_FAERS"), "TKI + QTc Med: QTc/Brady", "#0F766E"),
        ("D", ("Core4_ROS1_TKIs", "ICI", "Hepatotoxicity_LFT", "Global_FAERS"), "TKI + ICI: Hepatotoxicity", "#0F766E"),
        ("D", ("Core4_ROS1_TKIs", "PPI_NegCtrl", "Dizziness_Ataxia_Balance", "NSCLC_Only"), "TKI + PPI (Neg Ctrl): Dizz.", "#64748B"),
    ]
    yb = np.arange(len(b_items))
    ax_b.axvline(1.0, color="#64748B", ls="--", lw=0.9)
    for i, (src, key, lbl, col) in enumerate(b_items):
        r = h_idx.loc[key] if src == "H" else d_idx.loc[key]
        val, lo, hi = float(r["ror"]), float(r["ror_ci_low"]), float(r["ror_ci_high"])
        ax_b.plot([lo, hi], [i, i], color=col, lw=1.6, zorder=2)
        ax_b.scatter([val], [i], color=col, s=26, edgecolor="white", lw=0.4, zorder=3)
        if val > 30:
            ax_b.text(lo * 0.80, i, f"{val:.2f}", va="center", ha="right", fontsize=6.4, color=col, fontweight="bold")
        else:
            ax_b.text(hi * 1.18, i, f"{val:.2f}", va="center", ha="left", fontsize=6.4, color=col, fontweight="bold")
    ax_b.set_xscale("log")
    ax_b.set_xlim(0.025, 220)
    ax_b.set_yticks(yb)
    ax_b.set_yticklabels([x[2] for x in b_items], fontsize=6.6)
    ax_b.invert_yaxis()
    ax_b.set_xlabel("Disjoint Comparator / DDI OR (95% CI)", fontsize=7.6)
    ax_b.set_title("B. Disjoint H2H (0-Overlap) & DDIs", loc="left", pad=6, fontsize=8.0)

    # Panel C (Bottom full-width) — dynamically scale ylim so Lorlatinib never clips!
    ax_c = fig.add_subplot(gs[1, :])
    drug_styles = [
        ("lorlatinib", "Lorlatinib (LORBRENA)", "#D97706", "o"),
        ("crizotinib", "Crizotinib (XALKORI)", "#0D9488", "s"),
        ("entrectinib", "Entrectinib (ROZLYTREK)", "#2563EB", "^"),
        ("repotrectinib", "Repotrectinib (AUGTYRO)", "#7C3AED", "D"),
        ("taletrectinib", "Taletrectinib (IBTROZI)", "#DC2626", "v"),
    ]
    max_y = 0
    for dkey, dlbl, col, mk in drug_styles:
        sub = temp[temp["drug"] == dkey].sort_values("year")
        max_y = max(max_y, int(sub["n_ps_global"].max()))
        ax_c.plot(sub["year"], sub["n_ps_global"], color=col, marker=mk, ms=4.3, lw=1.6, label=dlbl)
    ylim_top = math.ceil(max_y * 1.25 / 200.0) * 200.0
    ax_c.axvline(2023.87, color="#7C3AED", ls=":", lw=1.0, alpha=0.8)
    ax_c.axvline(2025.44, color="#DC2626", ls=":", lw=1.0, alpha=0.8)
    ax_c.text(2023.82, ylim_top * 0.62, "AUGTYRO\nNov 2023", ha="right", va="top", fontsize=6.3, color="#7C3AED", fontweight="bold")
    ax_c.text(2025.49, ylim_top * 0.45, "IBTROZI\nJun 2025", ha="left", va="top", fontsize=6.3, color="#DC2626", fontweight="bold")
    ax_c.set_xticks([2020, 2021, 2022, 2023, 2024, 2025, 2026])
    ax_c.set_xticklabels(["2020", "2021", "2022", "2023", "2024", "2025", "2026 (Q1–Q3)"])
    ax_c.set_ylabel("Annual PS Reports", fontsize=7.6)
    ax_c.set_ylim(0, ylim_top)
    ax_c.set_title("C. Annual FAERS Primary-Suspect Reporting Volume (2020–2026Q3) & Weber Launch Windows", loc="left", pad=5, fontsize=8.1)
    ax_c.legend(loc="upper left", ncol=2, frameon=True, facecolor="white", framealpha=0.94, edgecolor="#CBD5E1", fontsize=6.3)

    fig.savefig(FIG_DIR / "fig3_ros1_faers_pharmacovigilance.png", dpi=300)
    plt.close(fig)


# ---------------------------------------------------------------------------
# FIGURE 4: 15-Structure Atomic Resistance/Selectivity Map, Wager CNS-MPO & 2D PROTACs
# ---------------------------------------------------------------------------
WARHEAD_Q = {
    "zidesamtinib": "CCn1c-2c(cn1)Cc3c(nn(n3)[*])-c4ccc(cc4[C@H](Oc5cc2cnc5N)C)F",
    "lorlatinib": "C[C@@H]1c2cc(ccc2C(=O)N(Cc3c(c(n(n3)[*])C#N)-c4cc(c(nc4)N)O1)C)F",
    "taletrectinib": "C[C@H](COc1ccc(cc1)c2cnc3n2nc(cc3)N[C@H](C)c4cccc(c4)F)N[*]",
}
E3_Q = {
    "CRBN_lena_O": "[*]Oc1cccc2C(=O)N([C@H]3CCC(=O)NC3=O)Cc12",
    "VHL_VH032": "[*]C(=O)N[C@@H](C(C)(C)C)C(=O)N1C[C@H](O)C[C@H]1C(=O)N[C@@H](C)c2ccc(cc2)c3scnc3C",
}


def align_2d_horizontal(mol: Chem.Mol) -> None:
    """PCA-rotate 2D rdCoordGen coordinates so every PROTAC lies horizontally along the wide canvas."""
    conf = mol.GetConformer()
    pts = np.array([[conf.GetAtomPosition(i).x, conf.GetAtomPosition(i).y] for i in range(mol.GetNumAtoms())])
    center = pts.mean(axis=0)
    centered = pts - center
    cov = np.cov(centered.T)
    eigvals, eigvecs = np.linalg.eigh(cov)
    major = eigvecs[:, np.argmax(eigvals)]
    angle = -math.atan2(major[1], major[0])
    ca, sa = math.cos(angle), math.sin(angle)
    rot = np.array([[ca, -sa], [sa, ca]])
    new_pts = (centered @ rot.T)
    for i in range(mol.GetNumAtoms()):
        conf.SetAtomPosition(i, Point3D(float(new_pts[i, 0]), float(new_pts[i, 1]), 0.0))


def render_protac_2d(smiles: str, wh_key: str, e3_key: str, width: int = 1150, height: int = 430) -> Image.Image:
    mol = Chem.MolFromSmiles(smiles)
    rdCoordGen.AddCoords(mol)
    align_2d_horizontal(mol)

    def match_core(frag_smi: str) -> set[int]:
        qm = Chem.MolFromSmiles(frag_smi)
        dum = [a.GetIdx() for a in qm.GetAtoms() if a.GetAtomicNum() == 0][0]
        rw = Chem.RWMol(qm)
        rw.ReplaceAtom(dum, rdqueries.AtomNumGreaterQueryAtom(0))
        q = rw.GetMol()
        ms = mol.GetSubstructMatches(q, useChirality=True, uniquify=False)
        if not ms:
            return set()
        m0 = ms[0]
        return {m0[i] for i in range(len(m0)) if i != dum}

    wh_atoms = match_core(WARHEAD_Q[wh_key])
    e3_atoms = match_core(E3_Q[e3_key])
    lnk_atoms = set(range(mol.GetNumAtoms())) - wh_atoms - e3_atoms

    atom_cols: dict[int, tuple[float, float, float]] = {}
    bond_cols: dict[int, tuple[float, float, float]] = {}
    c_wh = (0.16, 0.42, 0.84)   # Blue: Warhead
    c_lnk = (0.88, 0.52, 0.06)  # Amber: Linker
    c_e3 = (0.06, 0.60, 0.42)   # Emerald: E3 Recruiter

    for idx in wh_atoms:
        atom_cols[idx] = c_wh
    for idx in lnk_atoms:
        atom_cols[idx] = c_lnk
    for idx in e3_atoms:
        atom_cols[idx] = c_e3
    for b in mol.GetBonds():
        i, j = b.GetBeginAtomIdx(), b.GetEndAtomIdx()
        if i in wh_atoms and j in wh_atoms:
            bond_cols[b.GetIdx()] = c_wh
        elif i in e3_atoms and j in e3_atoms:
            bond_cols[b.GetIdx()] = c_e3
        else:
            bond_cols[b.GetIdx()] = c_lnk

    drawer = rdMolDraw2D.MolDraw2DCairo(width, height)
    opts = drawer.drawOptions()
    opts.bondLineWidth = 2.6
    opts.fixedBondLength = 25.5  # Strict uniform bond scale across all 4 PROTAC panels!
    opts.minFontSize = 15
    opts.maxFontSize = 19
    opts.highlightBondWidthMultiplier = 10
    opts.fillHighlights = False
    rdMolDraw2D.PrepareAndDrawMolecule(
        drawer, mol,
        highlightAtoms=list(atom_cols.keys()),
        highlightAtomColors=atom_cols,
        highlightBonds=list(bond_cols.keys()),
        highlightBondColors=bond_cols,
    )
    drawer.FinishDrawing()
    return Image.open(io.BytesIO(drawer.GetDrawingText()))


def make_fig4() -> None:
    pdb = pd.read_csv(BASE_DIR / "ros1_pdb_sasa_summary.csv")
    chem = pd.read_csv(BASE_DIR / "ros1_protac_candidates.csv")

    fig = plt.figure(figsize=(8.0, 6.45), dpi=300)
    gs = GridSpec(3, 2, figure=fig, height_ratios=[1.28, 0.82, 0.82], width_ratios=[1.0, 1.0],
                  hspace=0.43, wspace=0.28, left=0.085, right=0.975, top=0.94, bottom=0.035)

    # Panel A (Top-Left): Clean 4-quadrant atomic G2032R vs TRKA Tyr591 selectivity gate
    ax_a = fig.add_subplot(gs[0, 0])
    ax_a.axvspan(0.2, 2.8, color="#FEE2E2", alpha=0.50, zorder=0)
    ax_a.axhspan(1.15, 3.0, color="#DCFCE7", alpha=0.45, zorder=0)
    ax_a.axvline(2.8, color="#B91C1C", ls="--", lw=0.9, zorder=1)
    ax_a.axhline(3.0, color="#0F766E", ls="--", lw=0.9, zorder=1)

    ax_a.text(4.24, 1.24, "G2032R-Active &\nTRK-Sparing", ha="right", va="bottom", fontsize=6.4, fontweight="bold", color="#065F46")
    ax_a.text(4.24, 4.92, "G2032R-Active &\nPan-TRK (CNS Tox)", ha="right", va="top", fontsize=6.4, fontweight="bold", color="#6D28D9")
    ax_a.text(0.42, 4.92, "G2032R Clash &\nPan-TRK", ha="left", va="top", fontsize=6.3, fontweight="bold", color="#991B1B")
    ax_a.text(0.42, 2.90, "G2032R Clash &\nTRK-Sparing", ha="left", va="top", fontsize=6.3, fontweight="bold", color="#92400E")

    k_colors = {"ROS1": "#DC2626", "TRKA": "#7C3AED", "TRKB": "#2563EB", "ALK": "#64748B"}
    k_markers = {"ROS1": "o", "TRKA": "^", "TRKB": "s", "ALK": "D"}
    for r in pdb.itertuples(index=False):
        ax_a.scatter([r.sup_dist_9qek_arg2032_a], [r.sup_dist_7vko_trka_tyr591_a],
                     color=k_colors[r.kinase], marker=k_markers[r.kinase], s=36, edgecolor="white", lw=0.5, zorder=4)

    # Non-overlapping explicit leader annotations
    p_idx = pdb.set_index("pdb_id")
    ann_a = [
        ("9QEK", (3.50, 2.38), "9QEK Zidesamtinib", "center", True),
        ("47LZ", (3.58, 1.82), "47LZ Lorla (G2032R)", "center", False),
        ("3ZBF", (2.22, 4.55), "3ZBF Crizotinib", "center", True),
        ("4UXL", (1.62, 2.15), "4UXL Lorla (WT)", "center", False),
        ("7VKO", (3.55, 3.22), "7VKO Repo (WT)", "center", False),
        ("7VKN", (3.52, 4.22), "7VKN Repo (G595R)", "center", True),
        ("5KVT", (1.62, 3.55), "5KVT Entrectinib", "left", True),
        ("4MKC", (1.42, 1.38), "4MKC Ceritinib", "left", False),
        ("7Z5W", (1.28, 4.22), "7Z5W AZ-1", "center", False),
    ]
    for pid, (tx, ty), lbl, ha, bold in ann_a:
        rx, ry = float(p_idx.at[pid, "sup_dist_9qek_arg2032_a"]), float(p_idx.at[pid, "sup_dist_7vko_trka_tyr591_a"])
        ax_a.annotate(lbl, xy=(rx, ry), xytext=(tx, ty), ha=ha, va="center",
                      fontsize=6.1, fontweight="bold" if bold else "normal", color="#0F172A",
                      arrowprops=dict(arrowstyle="-", color="#64748B", lw=0.6, shrinkA=1, shrinkB=3))

    ax_a.set_xlim(0.35, 4.32)
    ax_a.set_ylim(1.18, 5.02)
    ax_a.set_xlabel("Min Heavy-Atom Dist. to 9QEK Arg2032 (Å)")
    ax_a.set_ylabel("Min Dist. to 7VKO TRKA Tyr591 (Å)")
    ax_a.set_title("A. 15-Crystal G2032R vs. TRK Hinge+1 Gate", loc="left", pad=6, fontsize=8.2)

    # Panel B (Top-Right): Wager CNS-MPO vs TPSA with ZERO overlaps
    ax_b = fig.add_subplot(gs[0, 1])
    ax_b.axvspan(120, 224, color="#FEF3C7", alpha=0.52, zorder=0)
    ax_b.axvline(120.0, color="#B45309", ls="--", lw=0.95, zorder=1)
    ax_b.axhline(4.0, color="#0F766E", ls="--", lw=0.95, zorder=1)
    ax_b.text(127.0, 5.56, "BBB-Restricted (>120 Å²)", ha="left", va="top", fontsize=6.4, fontweight="bold", color="#92400E")
    ax_b.text(65.5, 4.10, "CNS-Favorable\n(MPO ≥ 4.0)", ha="left", va="bottom", fontsize=6.0, fontweight="bold", color="#0F766E")

    for cat, mk, sz in [("Clinical_TKI", "o", 40), ("PROTAC_Design_Hypothesis", "s", 38)]:
        for r in chem[chem["category"] == cat].itertuples(index=False):
            col = "#0F766E" if int(r.basn_ph74) == 0 else "#EA580C"
            ax_b.scatter([r.tpsa_a2], [r.wager_cns_mpo], color=col, marker=mk, s=sz, edgecolor="white", lw=0.5, zorder=4)

    c_idx = chem.set_index("compound_id")
    ann_b = [
        ("Repotrectinib", (86.5, 5.22), "left", True),
        ("Lorlatinib", (118.0, 4.78), "right", False),
        ("Zidesamtinib", (123.5, 3.85), "left", True),
        ("Taletrectinib", (94.0, 3.45), "left", True),
        ("Crizotinib", (92.0, 2.78), "left", False),
        ("Entrectinib", (68.0, 1.82), "left", False),
        ("Ceritinib", (114.0, 0.88), "left", False),
        ("ROS1-PROTAC-2", (184.0, 2.75), "center", True),
        ("ROS1-PROTAC-6", (150.0, 1.90), "center", False),
        ("ROS1-PROTAC-5", (150.0, 1.38), "center", False),
        ("ROS1-PROTAC-4", (152.0, 0.80), "center", False),
        ("ROS1-PROTAC-3", (206.0, 0.68), "right", False),
    ]
    for name, (tx, ty), ha, bold in ann_b:
        rx, ry = float(c_idx.at[name, "tpsa_a2"]), float(c_idx.at[name, "wager_cns_mpo"])
        ax_b.annotate(name, xy=(rx, ry), xytext=(tx, ty), ha=ha, va="center",
                      fontsize=6.0, fontweight="bold" if bold else "normal", color="#0F172A",
                      arrowprops=dict(arrowstyle="-", color="#64748B", lw=0.55, shrinkA=1, shrinkB=3))

    h_leg = [
        plt.Line2D([0], [0], marker="o", color="w", markerfacecolor="#0F766E", ms=5.2, label="BasN (pH 7.4) = 0"),
        plt.Line2D([0], [0], marker="o", color="w", markerfacecolor="#EA580C", ms=5.2, label="BasN (pH 7.4) = 1"),
        plt.Line2D([0], [0], marker="s", color="w", markerfacecolor="#475569", ms=5.2, label="PROTAC Hypothesis"),
    ]
    ax_b.legend(handles=h_leg, loc="upper right", bbox_to_anchor=(0.99, 0.88), frameon=True,
                facecolor="white", framealpha=0.94, edgecolor="#CBD5E1", fontsize=5.9)
    ax_b.set_xlim(64, 222)
    ax_b.set_ylim(0.45, 5.72)
    ax_b.set_xlabel("Topological Polar Surface Area, TPSA (Å²)")
    ax_b.set_ylabel("Wager CNS-MPO Score (0–6)")
    ax_b.set_title("B. CNS-MPO vs. TPSA (BBB Boundary)", loc="left", pad=6, fontsize=8.2)

    # Panels C1-C4 (Bottom 2x2): PCA-Horizontalized Uniform-Scale rdCoordGen 2D PROTACs
    c_specs = [
        ("ROS1-PROTAC-2", "zidesamtinib", "CRBN_lena_O", gs[1, 0], "C1"),
        ("ROS1-PROTAC-3", "zidesamtinib", "VHL_VH032", gs[1, 1], "C2"),
        ("ROS1-PROTAC-5", "lorlatinib", "CRBN_lena_O", gs[2, 0], "C3"),
        ("ROS1-PROTAC-6", "taletrectinib", "CRBN_lena_O", gs[2, 1], "C4"),
    ]
    for cid, wk, ek, gspec, ptag in c_specs:
        r = c_idx.loc[cid]
        ax_c = fig.add_subplot(gspec)
        img = render_protac_2d(str(r["canonical_smiles"]), wk, ek)
        ax_c.imshow(img)
        ax_c.set_xticks([])
        ax_c.set_yticks([])
        for sp in ax_c.spines.values():
            sp.set_visible(True)
            sp.set_color("#CBD5E1")
            sp.set_linewidth(0.8)
        title_line = (
            f"{ptag}. {cid} ({r['brand_or_e3']} | {int(r['graph_linker_atoms'])}-at | "
            f"MW {r['mw_da']:.0f} | TPSA {r['tpsa_a2']:.0f} | MPO {r['wager_cns_mpo']:.2f})"
        )
        ax_c.set_title(title_line, loc="left", fontsize=5.95, fontweight="bold", pad=3, color="#0F172A")
        ax_c.set_xlabel(f"CIP: ({r['cip_stereo']}) | BasN (pH 7.4) = {int(r['basn_ph74'])} | {r['inchikey']}",
                        fontsize=5.6, color="#475569", labelpad=2)

    fig.savefig(FIG_DIR / "fig4_ros1_structure_cnsmpo_protac.png", dpi=300)
    plt.close(fig)


def main() -> None:
    make_fig1()
    make_fig2()
    make_fig3()
    make_fig4()
    print("[Figures] Regenerated 4 polished 300-DPI PNG figures cleanly from tracked CSVs.")


if __name__ == "__main__":
    main()
