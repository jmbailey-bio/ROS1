#!/usr/bin/env python3
"""Module 2: Multi-Cohort Human ROS1 Bulk RNA-Seq Re-Analysis & CellGemma Audit.

Analyzes 4 independent public NCBI GEO human bulk RNA-seq series (72 unique analyzed
RNA-seq profiles across 14 contrasts + biological-unit paired meta-analyses; zero
double-counting of shared controls):
  1. GSE239844 (N = 42 unique samples, 7 distinct human ROS1-rearranged NSCLC lines:
     CUTO23, CUTO27, CUTO33, CUTO37, CUTO38 [CD74-ROS1], CUTO28 [TPM3-ROS1], and
     HCC-78 [SLC34A2-ROS1]; 250 nM crizotinib vs DMSO 24 h, n=3 vs n=3 each).
     Includes paired biological-unit sensitivity meta-analyses across N=7 lines and
     N=6 TKI-sensitive lines (excluding intrinsically AXL-resistant CUTO38).
  2. GSE214715 (N = 17 unique RNA-seq samples, excluding 3 gDNA GSM6614841-6614843:
     chronic crizotinib [CR] and entrectinib [ER] acquired-resistance derivatives vs
     shared parental CUTO28 [TPM3-ROS1] and CUTO37 [CD74-ROS1] lines; 4 contrasts).
  3. GSE156510 (N = 4 unique focal samples: FIG/GOPC-ROS1 fusion gain-of-function vs
     WT Hep3B; excluding 2 unrelated RNase7 samples) — orthogonal ROS1-ON benchmark.
  4. GSE229195 (N = 9 unique focal samples out of 12 total: crizotinib monotherapy
     and crizotinib + FAKi IN10018 vs shared DMSO control in CDH1-deficient NUGC-4).

Strict normalization & statistical rigor:
  - Total library sizes computed on ALL raw gene counts BEFORE any expression filtering.
  - CPM = count / unfiltered_library_size * 1e6; log2_cpm = log2(CPM + 1.0).
  - Global BH-FDR across all expressed genes (mean CPM >= 1.0 in >=1 arm) AND local
    BH-FDR across the curated 30-gene ROS1/MAPK/bypass/E3 signature panel.
  - Honest CellGemma diagnostic audit of all 5 archived runs in cellgemma_ros1_predictions.json,
    explicitly exposing taletrectinib's 44-token all-positive collapse, ROS1 CRISPR KO's
    non-ASCII Arabic token and sign conflicts, ribosomal/mitochondrial inflation, source-gene
    echo bias, and matched shared-gene directional concordance.
"""

from __future__ import annotations

import json
import math
import ssl
import time
import urllib.request
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from scipy import stats

BASE_DIR = Path(__file__).resolve().parent
CACHE_DIR = BASE_DIR / ".cache" / "geo"
CACHE_DIR.mkdir(parents=True, exist_ok=True)

try:
    import certifi
    SSL_CTX = ssl.create_default_context(cafile=certifi.where())
except Exception:
    SSL_CTX = ssl.create_default_context()

GEO_URLS = {
    "Homo_sapiens.gene_info.gz": "https://ftp.ncbi.nlm.nih.gov/gene/DATA/GENE_INFO/Mammalia/Homo_sapiens.gene_info.gz",
    "GSE239844_raw_counts_GRCh38.p13_NCBI.tsv.gz": (
        "https://www.ncbi.nlm.nih.gov/geo/download/?type=rnaseq_counts&acc=GSE239844"
        "&format=file&file=GSE239844_raw_counts_GRCh38.p13_NCBI.tsv.gz"
    ),
    "GSE214715_raw_counts_GRCh38.p13_NCBI.tsv.gz": (
        "https://www.ncbi.nlm.nih.gov/geo/download/?type=rnaseq_counts&acc=GSE214715"
        "&format=file&file=GSE214715_raw_counts_GRCh38.p13_NCBI.tsv.gz"
    ),
    "GSE156510_raw_counts_GRCh38.p13_NCBI.tsv.gz": (
        "https://www.ncbi.nlm.nih.gov/geo/download/?type=rnaseq_counts&acc=GSE156510"
        "&format=file&file=GSE156510_raw_counts_GRCh38.p13_NCBI.tsv.gz"
    ),
    "GSE229195_Raw_gene_counts_matrix.txt.gz": (
        "https://ftp.ncbi.nlm.nih.gov/geo/series/GSE229nnn/GSE229195/suppl/"
        "GSE229195_Raw_gene_counts_matrix.txt.gz"
    ),
}

# 30-gene curated ROS1 signaling, MAPK output, MIG6/AXL/RTK bypass, survival, IFN & E3-ligase panel
PANEL_GENES = [
    ("ROS1", "Target"),
    ("DUSP6", "MAPK Output"),
    ("DUSP4", "MAPK Output"),
    ("SPRY2", "MAPK Output"),
    ("SPRY4", "MAPK Output"),
    ("ETV4", "MAPK Output"),
    ("ETV5", "MAPK Output"),
    ("FOSL1", "MAPK Output"),
    ("ERRFI1", "MIG6/EGFR Feedback"),
    ("PHLDA1", "MAPK Output"),
    ("CCND1", "Cell Cycle"),
    ("MYC", "Cell Cycle"),
    ("MKI67", "Cell Cycle"),
    ("CDKN1A", "p53/Arrest"),
    ("EGFR", "RTK Bypass"),
    ("MET", "RTK Bypass"),
    ("AXL", "RTK Bypass"),
    ("ERBB2", "RTK Bypass"),
    ("ERBB3", "RTK Bypass"),
    ("FGFR1", "RTK Bypass"),
    ("PTPN11", "SHP2/Proximal"),
    ("SOS1", "RAS-GEF"),
    ("KRAS", "MAPK/RAS"),
    ("STAT3", "JAK/STAT"),
    ("BCL2L1", "Apoptosis"),
    ("MCL1", "Apoptosis"),
    ("CD274", "Immune Checkpoint"),
    ("ISG15", "IFN/Stress"),
    ("CRBN", "E3 Ligase"),
    ("VHL", "E3 Ligase"),
]
CORE_MAPK_10 = ["DUSP6", "DUSP4", "SPRY2", "SPRY4", "ETV4", "ETV5", "ERRFI1", "FOSL1", "CCND1", "MYC"]
PANEL_SET = {g for g, _ in PANEL_GENES}
PANEL_CAT = dict(PANEL_GENES)


def ensure_cached(fname: str) -> Path:
    dest = CACHE_DIR / fname
    if dest.exists() and dest.stat().st_size > 1000:
        return dest
    url = GEO_URLS[fname]
    req = urllib.request.Request(url, headers={"User-Agent": "ROS1-Translational-Pharmacology/1.0"})
    with urllib.request.urlopen(req, context=SSL_CTX, timeout=90) as resp:
        dest.write_bytes(resp.read())
    time.sleep(0.4)
    return dest


def bh_fdr(pvals: np.ndarray) -> np.ndarray:
    arr = np.asarray(pvals, dtype=float)
    out = np.full(len(arr), np.nan)
    valid = np.where(~np.isnan(arr))[0]
    if len(valid) == 0:
        return out
    vp = arr[valid]
    order = np.argsort(vp)
    m = len(vp)
    adj = np.empty(m, dtype=float)
    prev = 1.0
    for r_rev in range(m - 1, -1, -1):
        rank = r_rev + 1
        val = min(prev, vp[order[r_rev]] * m / rank)
        adj[order[r_rev]] = val
        prev = val
    out[valid] = np.clip(adj, 0.0, 1.0)
    return out


def wilson_ci(k: int, n: int, z: float = 1.959963984540054) -> tuple[float, float]:
    if n == 0:
        return (np.nan, np.nan)
    p = k / n
    denom = 1.0 + z * z / n
    center = (p + z * z / (2.0 * n)) / denom
    half = (z * math.sqrt((p * (1.0 - p) + z * z / (4.0 * n)) / n)) / denom
    return (max(0.0, center - half), min(1.0, center + half))


def load_ncbi_counts(fname: str, gid_to_sym: dict[int, str]) -> tuple[pd.DataFrame, dict[str, float]]:
    """Load NCBI GRCh38.p13 raw count TSV, compute UNFILTERED library sizes first, map to Symbols."""
    df = pd.read_csv(ensure_cached(fname), sep="\t")
    sample_cols = [c for c in df.columns if c != "GeneID"]
    raw_mat = df[sample_cols].apply(pd.to_numeric, errors="coerce").fillna(0.0)
    # CRITICAL: Total library sizes computed on ALL raw counts BEFORE any gene filtering or symbol drop!
    lib_sizes = raw_mat.sum(axis=0).to_dict()
    df["Symbol"] = df["GeneID"].map(gid_to_sym)
    df = df.dropna(subset=["Symbol"]).copy()
    df["Symbol"] = df["Symbol"].astype(str).str.strip()
    # Aggregate rare duplicate symbols by summing raw counts
    grouped = df.groupby("Symbol", sort=False)[sample_cols].sum()
    # Convert to CPM using the UNFILTERED total library size
    cpm = pd.DataFrame(index=grouped.index)
    for col in sample_cols:
        cpm[col] = grouped[col].values * (1e6 / float(lib_sizes[col]))
    return cpm, {k: float(v) for k, v in lib_sizes.items()}


def load_gse229195_counts() -> tuple[pd.DataFrame, dict[str, float]]:
    """Load author raw counts for GSE229195, compute UNFILTERED library sizes BEFORE filtering."""
    df = pd.read_csv(ensure_cached("GSE229195_Raw_gene_counts_matrix.txt.gz"), sep="\t")
    sample_cols = [c for c in df.columns if c.startswith(("G1_", "G2_", "G3_", "G4_"))]
    raw_mat = df[sample_cols].apply(pd.to_numeric, errors="coerce").fillna(0.0)
    # CRITICAL: Unfiltered library sizes on ALL 60,623 features!
    lib_sizes = raw_mat.sum(axis=0).to_dict()
    df["Symbol"] = df["Symbol"].astype(str).str.strip()
    df = df[df["Symbol"].notna() & (df["Symbol"] != "") & (df["Symbol"] != "nan")].copy()
    grouped = df.groupby("Symbol", sort=False)[sample_cols].sum()
    cpm = pd.DataFrame(index=grouped.index)
    for col in sample_cols:
        cpm[col] = grouped[col].values * (1e6 / float(lib_sizes[col]))
    return cpm, {k: float(v) for k, v in lib_sizes.items()}


def run_two_arm_de(cpm: pd.DataFrame, treat_cols: list[str], ctrl_cols: list[str]) -> pd.DataFrame:
    """Compute log2FC, Welch t-test p-value, global BH-FDR (on expressed genes) and local panel BH-FDR."""
    t_cpm = cpm[treat_cols].values
    c_cpm = cpm[ctrl_cols].values
    mean_t_cpm = t_cpm.mean(axis=1)
    mean_c_cpm = c_cpm.mean(axis=1)
    expressed = (mean_t_cpm >= 1.0) | (mean_c_cpm >= 1.0)

    log_t = np.log2(t_cpm + 1.0)
    log_c = np.log2(c_cpm + 1.0)
    log2fc = log_t.mean(axis=1) - log_c.mean(axis=1)
    with np.errstate(divide="ignore", invalid="ignore"):
        t_stat, p_val = stats.ttest_ind(log_t, log_c, axis=1, equal_var=False)
    p_val = np.where(np.isfinite(p_val), p_val, 1.0)

    res = pd.DataFrame({
        "gene": cpm.index.values,
        "mean_cpm_ctrl": mean_c_cpm,
        "mean_cpm_treat": mean_t_cpm,
        "log2fc": log2fc,
        "t_stat": np.where(np.isfinite(t_stat), t_stat, 0.0),
        "p_value": p_val,
        "expressed_cpm_ge1": expressed,
    })
    res["global_q_bh"] = np.nan
    exp_mask = res["expressed_cpm_ge1"].values
    res.loc[exp_mask, "global_q_bh"] = bh_fdr(res.loc[exp_mask, "p_value"].values)

    res["local_panel_q_bh"] = np.nan
    pan_mask = res["gene"].isin(PANEL_SET).values
    res.loc[pan_mask, "local_panel_q_bh"] = bh_fdr(res.loc[pan_mask, "p_value"].values)
    return res


def run_paired_unit_meta(cpm: pd.DataFrame, line_pairs: list[tuple[str, list[str], list[str]]]) -> pd.DataFrame:
    """Biological-unit paired meta-analysis across distinct parental cell lines (eliminates replicate pseudoreplication)."""
    n_genes = len(cpm)
    n_units = len(line_pairs)
    unit_t = np.zeros((n_genes, n_units), dtype=float)
    unit_c = np.zeros((n_genes, n_units), dtype=float)
    unit_t_cpm = np.zeros((n_genes, n_units), dtype=float)
    unit_c_cpm = np.zeros((n_genes, n_units), dtype=float)
    for j, (_lname, t_cols, c_cols) in enumerate(line_pairs):
        tc = cpm[t_cols].values
        cc = cpm[c_cols].values
        unit_t_cpm[:, j] = tc.mean(axis=1)
        unit_c_cpm[:, j] = cc.mean(axis=1)
        unit_t[:, j] = np.log2(tc + 1.0).mean(axis=1)
        unit_c[:, j] = np.log2(cc + 1.0).mean(axis=1)

    diffs = unit_t - unit_c
    mean_log2fc = diffs.mean(axis=1)
    mean_t_cpm = unit_t_cpm.mean(axis=1)
    mean_c_cpm = unit_c_cpm.mean(axis=1)
    expressed = (mean_t_cpm >= 1.0) | (mean_c_cpm >= 1.0)

    with np.errstate(divide="ignore", invalid="ignore"):
        t_stat, p_val = stats.ttest_rel(unit_t, unit_c, axis=1)
    p_val = np.where(np.isfinite(p_val), p_val, 1.0)

    res = pd.DataFrame({
        "gene": cpm.index.values,
        "mean_cpm_ctrl": mean_c_cpm,
        "mean_cpm_treat": mean_t_cpm,
        "log2fc": mean_log2fc,
        "t_stat": np.where(np.isfinite(t_stat), t_stat, 0.0),
        "p_value": p_val,
        "expressed_cpm_ge1": expressed,
        "n_lines_down": (diffs < 0).sum(axis=1),
        "n_lines_up": (diffs > 0).sum(axis=1),
    })
    res["global_q_bh"] = np.nan
    exp_mask = res["expressed_cpm_ge1"].values
    res.loc[exp_mask, "global_q_bh"] = bh_fdr(res.loc[exp_mask, "p_value"].values)
    res["local_panel_q_bh"] = np.nan
    pan_mask = res["gene"].isin(PANEL_SET).values
    res.loc[pan_mask, "local_panel_q_bh"] = bh_fdr(res.loc[pan_mask, "p_value"].values)
    return res


def main() -> None:
    # 1. Load Entrez GeneID -> Symbol mapping from NCBI Homo_sapiens.gene_info.gz
    ginfo = pd.read_csv(
        ensure_cached("Homo_sapiens.gene_info.gz"),
        sep="\t",
        usecols=["GeneID", "Symbol"],
    )
    gid_to_sym = dict(zip(ginfo["GeneID"].astype(int), ginfo["Symbol"].astype(str)))

    # 2. Load all 4 human bulk RNA-seq count matrices (unfiltered library sizes computed first)
    cpm_239844, lib_239844 = load_ncbi_counts("GSE239844_raw_counts_GRCh38.p13_NCBI.tsv.gz", gid_to_sym)
    cpm_214715, lib_214715 = load_ncbi_counts("GSE214715_raw_counts_GRCh38.p13_NCBI.tsv.gz", gid_to_sym)
    cpm_156510, lib_156510 = load_ncbi_counts("GSE156510_raw_counts_GRCh38.p13_NCBI.tsv.gz", gid_to_sym)
    cpm_229195, lib_229195 = load_gse229195_counts()

    # Define all exact sample contrasts (verified against GEO GSM metadata)
    gse239844_lines = [
        ("CUTO23_CD74_ROS1", "CD74-ROS1", ["GSM7675358", "GSM7675359", "GSM7675360"], ["GSM7675355", "GSM7675356", "GSM7675357"]),
        ("CUTO27_CD74_ROS1", "CD74-ROS1", ["GSM7675364", "GSM7675365", "GSM7675366"], ["GSM7675361", "GSM7675362", "GSM7675363"]),
        ("CUTO28_TPM3_ROS1", "TPM3-ROS1", ["GSM7675370", "GSM7675371", "GSM7675372"], ["GSM7675367", "GSM7675368", "GSM7675369"]),
        ("CUTO33_CD74_ROS1", "CD74-ROS1", ["GSM7675376", "GSM7675377", "GSM7675378"], ["GSM7675373", "GSM7675374", "GSM7675375"]),
        ("CUTO37_CD74_ROS1", "CD74-ROS1", ["GSM7675382", "GSM7675383", "GSM7675384"], ["GSM7675379", "GSM7675380", "GSM7675381"]),
        ("CUTO38_CD74_ROS1_AXLRes", "CD74-ROS1 (AXL-intrinsic-res)", ["GSM7675388", "GSM7675389", "GSM7675390"], ["GSM7675385", "GSM7675386", "GSM7675387"]),
        ("HCC78_SLC34A2_ROS1", "SLC34A2-ROS1", ["GSM7675394", "GSM7675395", "GSM7675396"], ["GSM7675391", "GSM7675392", "GSM7675393"]),
    ]

    contrasts_spec = []
    for cname, fus, tcols, ccols in gse239844_lines:
        contrasts_spec.append({
            "contrast_id": f"GSE239844_{cname}_Criz24h",
            "gse_id": "GSE239844",
            "pmid": "37748191;37727007",
            "cell_line": cname.split("_")[0],
            "fusion_genotype": fus,
            "contrast_class": "Acute_ROS1_TKI_24h",
            "perturbation": "Crizotinib 250 nM (24 h) vs DMSO",
            "cpm": cpm_239844,
            "libs": lib_239844,
            "treat_cols": tcols,
            "ctrl_cols": ccols,
            "shared_control_group": "",
        })

    # GSE214715 acquired resistance contrasts (note shared parental controls CUTO28 & CUTO37!)
    gse214715_specs = [
        ("GSE214715_CUTO28_CrizRes", "CUTO28", "TPM3-ROS1", "Acquired_TKI_Resistance",
         "CUTO28-CR (crizotinib-resistant) vs parental CUTO28",
         ["GSM6614827", "GSM6614828", "GSM6614829"], ["GSM6614824", "GSM6614825", "GSM6614826"], "GSE214715_CUTO28_parental"),
        ("GSE214715_CUTO28_EntrRes", "CUTO28", "TPM3-ROS1", "Acquired_TKI_Resistance",
         "CUTO28-ER (entrectinib-resistant, n=2) vs parental CUTO28",
         ["GSM6614830", "GSM6614831"], ["GSM6614824", "GSM6614825", "GSM6614826"], "GSE214715_CUTO28_parental"),
        ("GSE214715_CUTO37_CrizRes", "CUTO37", "CD74-ROS1", "Acquired_TKI_Resistance",
         "CUTO37-CR (crizotinib-resistant) vs parental CUTO37",
         ["GSM6614835", "GSM6614836", "GSM6614837"], ["GSM6614832", "GSM6614833", "GSM6614834"], "GSE214715_CUTO37_parental"),
        ("GSE214715_CUTO37_EntrRes", "CUTO37", "CD74-ROS1", "Acquired_TKI_Resistance",
         "CUTO37-ER (entrectinib-resistant) vs parental CUTO37",
         ["GSM6614838", "GSM6614839", "GSM6614840"], ["GSM6614832", "GSM6614833", "GSM6614834"], "GSE214715_CUTO37_parental"),
    ]
    for cid, cl, fus, ccls, pert, tcols, ccols, scg in gse214715_specs:
        contrasts_spec.append({
            "contrast_id": cid, "gse_id": "GSE214715", "pmid": "37748191",
            "cell_line": cl, "fusion_genotype": fus, "contrast_class": ccls,
            "perturbation": pert, "cpm": cpm_214715, "libs": lib_214715,
            "treat_cols": tcols, "ctrl_cols": ccols, "shared_control_group": scg,
        })

    # GSE156510: FIG-ROS1 gain-of-function vs WT Hep3B (orthogonal ROS1-ON benchmark)
    contrasts_spec.append({
        "contrast_id": "GSE156510_Hep3B_FIG_ROS1_vs_WT", "gse_id": "GSE156510", "pmid": "",
        "cell_line": "Hep3B", "fusion_genotype": "GOPC/FIG-ROS1 vs WT", "contrast_class": "ROS1_Fusion_GainOfFunction",
        "perturbation": "FIG-ROS1 (GOPC-ROS1) fusion vs WT Hep3B",
        "cpm": cpm_156510, "libs": lib_156510,
        "treat_cols": ["GSM4732756", "GSM4732757"], "ctrl_cols": ["GSM4732758", "GSM4732759"],
        "shared_control_group": "",
    })

    # GSE229195: Non-fusion CDH1-deficient NUGC-4 crizotinib monotherapy & crizotinib+FAKi (shared G1 control)
    contrasts_spec.append({
        "contrast_id": "GSE229195_NUGC4_Criz24h", "gse_id": "GSE229195", "pmid": "",
        "cell_line": "NUGC-4", "fusion_genotype": "WT ROS1 (CDH1-deficient gastric)", "contrast_class": "NonFusion_Criz_Comparator",
        "perturbation": "Crizotinib monotherapy (24 h) vs Control",
        "cpm": cpm_229195, "libs": lib_229195,
        "treat_cols": ["G3_1", "G3_2", "G3_3"], "ctrl_cols": ["G1_1", "G1_2", "G1_3"],
        "shared_control_group": "GSE229195_NUGC4_G1_ctrl",
    })
    contrasts_spec.append({
        "contrast_id": "GSE229195_NUGC4_Criz_FAKi24h", "gse_id": "GSE229195", "pmid": "",
        "cell_line": "NUGC-4", "fusion_genotype": "WT ROS1 (CDH1-deficient gastric)", "contrast_class": "NonFusion_Criz_Comparator",
        "perturbation": "Crizotinib + FAKi IN10018 (24 h) vs Control",
        "cpm": cpm_229195, "libs": lib_229195,
        "treat_cols": ["G4_1", "G4_2", "G4_3"], "ctrl_cols": ["G1_1", "G1_2", "G1_3"],
        "shared_control_group": "GSE229195_NUGC4_G1_ctrl",
    })

    # Verify exact unique sample counts across all 4 GEO series (ZERO double-counting!)
    unique_samples_by_gse: dict[str, set[str]] = {}
    for sp in contrasts_spec:
        unique_samples_by_gse.setdefault(sp["gse_id"], set()).update(sp["treat_cols"] + sp["ctrl_cols"])
    total_unique_samples = sum(len(s) for s in unique_samples_by_gse.values())
    assert total_unique_samples == 72, f"Expected 72 unique focal profiles, got {total_unique_samples}"

    # 3. Execute DE across all 14 contrasts + 2 biological-unit paired meta-contrasts
    all_de: dict[str, pd.DataFrame] = {}
    meta_rows: list[dict[str, Any]] = []
    panel_rows: list[dict[str, Any]] = []

    for sp in contrasts_spec:
        cid = sp["contrast_id"]
        de = run_two_arm_de(sp["cpm"], sp["treat_cols"], sp["ctrl_cols"])
        all_de[cid] = de

        n_exp = int(de["expressed_cpm_ge1"].sum())
        n_glob_deg = int(((de["global_q_bh"] < 0.05) & (de["log2fc"].abs() >= 0.5)).sum())
        n_nom_deg = int(((de["p_value"] < 0.05) & (de["log2fc"].abs() >= 0.5) & de["expressed_cpm_ge1"]).sum())
        libs_used = [sp["libs"][c] for c in (sp["treat_cols"] + sp["ctrl_cols"])]

        # Core 10-gene MAPK/MIG6 summary
        mapk_sub = de[de["gene"].isin(CORE_MAPK_10)]
        mapk_med = float(mapk_sub["log2fc"].median()) if len(mapk_sub) else np.nan
        mapk_n_down = int((mapk_sub["log2fc"] < 0).sum())

        meta_rows.append({
            "contrast_id": cid,
            "gse_id": sp["gse_id"],
            "pmid": sp["pmid"],
            "cell_line": sp["cell_line"],
            "fusion_genotype": sp["fusion_genotype"],
            "contrast_class": sp["contrast_class"],
            "perturbation": sp["perturbation"],
            "n_treat": len(sp["treat_cols"]),
            "n_ctrl": len(sp["ctrl_cols"]),
            "unique_samples_in_gse": len(unique_samples_by_gse[sp["gse_id"]]),
            "shared_control_group": sp["shared_control_group"],
            "median_unfiltered_lib_size": round(float(np.median(libs_used)), 1),
            "n_expressed_genes": n_exp,
            "n_global_fdr05_lfc05": n_glob_deg,
            "n_nominal_p05_lfc05": n_nom_deg,
            "core_mapk10_median_log2fc": round(mapk_med, 4),
            "core_mapk10_n_down": mapk_n_down,
        })

        p_sub = de[de["gene"].isin(PANEL_SET)].copy()
        for r in p_sub.itertuples(index=False):
            panel_rows.append({
                "contrast_id": cid,
                "gse_id": sp["gse_id"],
                "contrast_class": sp["contrast_class"],
                "gene": r.gene,
                "pathway_category": PANEL_CAT[r.gene],
                "mean_cpm_ctrl": round(float(r.mean_cpm_ctrl), 3),
                "mean_cpm_treat": round(float(r.mean_cpm_treat), 3),
                "log2fc": round(float(r.log2fc), 4),
                "t_stat": round(float(r.t_stat), 4),
                "p_value": float(r.p_value),
                "global_q_bh": float(r.global_q_bh) if pd.notna(r.global_q_bh) else np.nan,
                "local_panel_q_bh": float(r.local_panel_q_bh) if pd.notna(r.local_panel_q_bh) else np.nan,
            })

    # Biological-unit paired meta-analyses (N=7 all ROS1+ lines; N=6 sensitive lines excluding AXL-resistant CUTO38)
    pairs_7 = [(c, t, ct) for c, _f, t, ct in gse239844_lines]
    pairs_6 = [(c, t, ct) for c, _f, t, ct in gse239844_lines if "CUTO38" not in c]
    for meta_id, pairs, desc in [
        ("GSE239844_PairedMeta_N7_Lines", pairs_7, "Paired biological-unit meta (N=7 distinct ROS1+ NSCLC lines, Criz 24h vs DMSO)"),
        ("GSE239844_PairedMeta_N6_Sensitive", pairs_6, "Paired biological-unit sensitivity meta (N=6 TKI-sensitive lines excl. CUTO38)"),
    ]:
        de_m = run_paired_unit_meta(cpm_239844, pairs)
        all_de[meta_id] = de_m
        n_exp = int(de_m["expressed_cpm_ge1"].sum())
        n_glob_deg = int(((de_m["global_q_bh"] < 0.05) & (de_m["log2fc"].abs() >= 0.5)).sum())
        n_nom_deg = int(((de_m["p_value"] < 0.05) & (de_m["log2fc"].abs() >= 0.5) & de_m["expressed_cpm_ge1"]).sum())
        mapk_sub = de_m[de_m["gene"].isin(CORE_MAPK_10)]
        meta_rows.append({
            "contrast_id": meta_id,
            "gse_id": "GSE239844",
            "pmid": "37748191;37727007",
            "cell_line": f"Meta ({len(pairs)} lines)",
            "fusion_genotype": "CD74/TPM3/SLC34A2-ROS1",
            "contrast_class": "Paired_BiologicalUnit_Meta",
            "perturbation": desc,
            "n_treat": len(pairs),
            "n_ctrl": len(pairs),
            "unique_samples_in_gse": len(unique_samples_by_gse["GSE239844"]),
            "shared_control_group": "Unit-level paired aggregation of GSE239844",
            "median_unfiltered_lib_size": round(float(np.median(list(lib_239844.values()))), 1),
            "n_expressed_genes": n_exp,
            "n_global_fdr05_lfc05": n_glob_deg,
            "n_nominal_p05_lfc05": n_nom_deg,
            "core_mapk10_median_log2fc": round(float(mapk_sub["log2fc"].median()), 4),
            "core_mapk10_n_down": int((mapk_sub["log2fc"] < 0).sum()),
        })
        for r in de_m[de_m["gene"].isin(PANEL_SET)].itertuples(index=False):
            panel_rows.append({
                "contrast_id": meta_id,
                "gse_id": "GSE239844",
                "contrast_class": "Paired_BiologicalUnit_Meta",
                "gene": r.gene,
                "pathway_category": PANEL_CAT[r.gene],
                "mean_cpm_ctrl": round(float(r.mean_cpm_ctrl), 3),
                "mean_cpm_treat": round(float(r.mean_cpm_treat), 3),
                "log2fc": round(float(r.log2fc), 4),
                "t_stat": round(float(r.t_stat), 4),
                "p_value": float(r.p_value),
                "global_q_bh": float(r.global_q_bh) if pd.notna(r.global_q_bh) else np.nan,
                "local_panel_q_bh": float(r.local_panel_q_bh) if pd.notna(r.local_panel_q_bh) else np.nan,
            })

    meta_df = pd.DataFrame(meta_rows)
    panel_df = pd.DataFrame(panel_rows)
    meta_df.to_csv(BASE_DIR / "geo_ros1_cohort_metadata.csv", index=False)
    panel_df.to_csv(BASE_DIR / "geo_ros1_rnaseq_summary.csv", index=False)

    # 4. Honest Zero-Shot CellGemma Perturbation Concordance & Pathology Audit
    cg = json.loads((BASE_DIR / "cellgemma_ros1_predictions.json").read_text(encoding="utf-8"))
    source_set = set(cg["source_genes"])

    # Build clean non-conflicting predicted sign map per CellGemma run
    cg_maps: dict[str, dict[str, int]] = {}
    cg_diag: dict[str, dict[str, Any]] = {}
    for run_name, run in cg["runs"].items():
        conflicts = set(run.get("sign_conflict_genes", []))
        ups = set(run["up_genes"]) - conflicts
        dns = set(run["down_genes"]) - conflicts
        smap = {g: 1 for g in ups}
        smap.update({g: -1 for g in dns})
        cg_maps[run_name] = smap
        rpl_mt_up = sum(1 for g in ups if g.startswith(("RPL", "RPS", "MT-")))
        rpl_mt_dn = sum(1 for g in dns if g.startswith(("RPL", "RPS", "MT-")))
        core_hits = [g for g in CORE_MAPK_10 if smap.get(g) == -1]
        src_down = sorted(g for g in source_set if smap.get(g) == -1)
        src_up = sorted(g for g in source_set if smap.get(g) == 1)
        cg_diag[run_name] = {
            "token_count": int(run["token_count"]),
            "up_unique_clean": len(ups),
            "down_unique_clean": len(dns),
            "sign_conflicts_n": len(conflicts),
            "sign_conflicts_genes": ";".join(sorted(conflicts)),
            "malformed_tokens_n": len(run.get("malformed_tokens", [])),
            "malformed_tokens": ";".join(run.get("malformed_tokens", [])),
            "rpl_rps_mt_up": rpl_mt_up,
            "rpl_rps_mt_down": rpl_mt_dn,
            "core_mapk10_down_n": len(core_hits),
            "core_mapk10_down_genes": ";".join(core_hits),
            "source_genes_down_n": len(src_down),
            "source_genes_down": ";".join(src_down),
            "source_genes_up_n": len(src_up),
        }

    # Shared genes across the 4 non-collapsed CellGemma runs (excluding collapsed taletrectinib)
    non_collapsed = ["repotrectinib", "zidesamtinib", "ROS1 CRISPR KO", "ROS1 PROTAC degrader"]
    shared_4_genes = set.intersection(*(set(cg_maps[r].keys()) for r in non_collapsed))

    audit_rows: list[dict[str, Any]] = []
    for cid, de in all_de.items():
        de_idx = de.set_index("gene")
        # Define empirical DEG sets: (a) global BH-FDR q < 0.05 & |lfc| >= 0.5; (b) nominal p < 0.05 & |lfc| >= 0.5 & expressed
        glob_degs = de_idx[(de_idx["global_q_bh"] < 0.05) & (de_idx["log2fc"].abs() >= 0.5)]
        nom_degs = de_idx[(de_idx["p_value"] < 0.05) & (de_idx["log2fc"].abs() >= 0.5) & (de_idx["expressed_cpm_ge1"])]
        all_exp = de_idx[de_idx["expressed_cpm_ge1"]]

        for run_name, smap in cg_maps.items():
            diag = cg_diag[run_name]
            # Evaluate on nominal DEGs (consistent denominator across all contrasts even when n=2-3 limits global FDR power)
            # AND on global FDR < 0.05 DEGs!
            def eval_subset(sub_df: pd.DataFrame, restrict_genes: set[str] | None = None) -> tuple[int, int, float, float, float, float]:
                genes = [g for g in smap.keys() if g in sub_df.index and (restrict_genes is None or g in restrict_genes)]
                if not genes:
                    return (0, 0, np.nan, np.nan, np.nan, np.nan)
                matches = sum(1 for g in genes if (smap[g] > 0 and sub_df.at[g, "log2fc"] > 0) or (smap[g] < 0 and sub_df.at[g, "log2fc"] < 0))
                n = len(genes)
                pct = 100.0 * matches / n
                lo, hi = wilson_ci(matches, n)
                bp = float(stats.binomtest(matches, n, 0.5, alternative="two-sided").pvalue)
                return (matches, n, round(pct, 2), round(100.0 * lo, 2), round(100.0 * hi, 2), bp)

            m_nom, n_nom, pct_nom, lo_nom, hi_nom, p_nom = eval_subset(nom_degs)
            m_glb, n_glb, pct_glb, lo_glb, hi_glb, p_glb = eval_subset(glob_degs)
            m_sh, n_sh, pct_sh, _, _, _ = eval_subset(nom_degs, shared_4_genes)

            # Separate UP-token and DOWN-token directional accuracy on nominal DEGs
            up_genes_nom = [g for g, s in smap.items() if s == 1 and g in nom_degs.index]
            dn_genes_nom = [g for g, s in smap.items() if s == -1 and g in nom_degs.index]
            up_match = sum(1 for g in up_genes_nom if nom_degs.at[g, "log2fc"] > 0)
            dn_match = sum(1 for g in dn_genes_nom if nom_degs.at[g, "log2fc"] < 0)

            # Median empirical log2FC of CellGemma-predicted +RPL/RPS/MT tokens
            rpl_genes = [g for g, s in smap.items() if s == 1 and g.startswith(("RPL", "RPS", "MT-")) and g in all_exp.index]
            rpl_med_lfc = round(float(all_exp.loc[rpl_genes, "log2fc"].median()), 4) if rpl_genes else np.nan

            audit_rows.append({
                "contrast_id": cid,
                "cellgemma_prompt": run_name,
                "token_count": diag["token_count"],
                "up_unique_clean": diag["up_unique_clean"],
                "down_unique_clean": diag["down_unique_clean"],
                "sign_conflicts_n": diag["sign_conflicts_n"],
                "malformed_tokens_n": diag["malformed_tokens_n"],
                "core_mapk10_down_n": diag["core_mapk10_down_n"],
                "source_genes_down_n": diag["source_genes_down_n"],
                "nom_deg_matches": m_nom,
                "nom_deg_overlap_n": n_nom,
                "nom_deg_concordance_pct": pct_nom,
                "nom_deg_ci95_low_pct": lo_nom,
                "nom_deg_ci95_high_pct": hi_nom,
                "nom_deg_binom_p": p_nom,
                "global_fdr05_matches": m_glb,
                "global_fdr05_overlap_n": n_glb,
                "global_fdr05_concordance_pct": pct_glb,
                "global_fdr05_binom_p": p_glb,
                "shared4_nom_matches": m_sh,
                "shared4_nom_overlap_n": n_sh,
                "shared4_nom_concordance_pct": pct_sh,
                "up_nom_matches": up_match,
                "up_nom_n": len(up_genes_nom),
                "down_nom_matches": dn_match,
                "down_nom_n": len(dn_genes_nom),
                "rpl_rps_mt_up_n": diag["rpl_rps_mt_up"],
                "rpl_rps_mt_up_emp_median_lfc": rpl_med_lfc,
            })

    audit_df = pd.DataFrame(audit_rows)
    audit_df.to_csv(BASE_DIR / "cellgemma_ros1_concordance_audit.csv", index=False)

    # Save metadata summary JSON in .cache/geo
    summary_meta = {
        "total_unique_analyzed_samples": total_unique_samples,
        "unique_samples_by_gse": {k: len(v) for k, v in unique_samples_by_gse.items()},
        "shared_genes_across_4_noncollapsed_cellgemma": len(shared_4_genes),
        "cellgemma_diagnostics": cg_diag,
    }
    (CACHE_DIR / "geo_ros1_meta.json").write_text(json.dumps(summary_meta, indent=2), encoding="utf-8")

    print("=== MODULE 2: GEO HUMAN ROS1 BULK RNA-SEQ SUMMARY ===")
    print(f"Total unique analyzed RNA-seq samples: {total_unique_samples} ({summary_meta['unique_samples_by_gse']})")
    print(meta_df[["contrast_id", "n_treat", "n_ctrl", "n_global_fdr05_lfc05", "n_nominal_p05_lfc05", "core_mapk10_median_log2fc", "core_mapk10_n_down"]].to_string(index=False))

    print("\n--- Paired Biological-Unit Meta (N=7 ROS1+ Lines, Criz 24h vs DMSO) Top Panel Genes ---")
    m7 = panel_df[panel_df["contrast_id"] == "GSE239844_PairedMeta_N7_Lines"].sort_values("log2fc")
    print(m7[["gene", "pathway_category", "mean_cpm_ctrl", "mean_cpm_treat", "log2fc", "p_value", "local_panel_q_bh", "global_q_bh"]].to_string(index=False))

    print("\n--- HCC-78 (SLC34A2-ROS1) & CUTO38 (AXL-intrinsic-res) Spotlight ---")
    spot = panel_df[
        panel_df["contrast_id"].isin(["GSE239844_HCC78_SLC34A2_ROS1_Criz24h", "GSE239844_CUTO38_CD74_ROS1_AXLRes_Criz24h", "GSE214715_CUTO28_CrizRes", "GSE214715_CUTO37_EntrRes", "GSE156510_Hep3B_FIG_ROS1_vs_WT"])
        & panel_df["gene"].isin(["ROS1", "DUSP6", "SPRY4", "ETV4", "ETV5", "ERRFI1", "CCND1", "MYC", "AXL", "EGFR", "MET"])
    ]
    print(spot.pivot(index="gene", columns="contrast_id", values="log2fc").to_string())

    print("\n--- CellGemma Audit on GSE239844 PairedMeta_N7 & HCC-78 & FIG-ROS1 ---")
    sub_cg = audit_df[audit_df["contrast_id"].isin(["GSE239844_PairedMeta_N7_Lines", "GSE239844_HCC78_SLC34A2_ROS1_Criz24h", "GSE156510_Hep3B_FIG_ROS1_vs_WT"])]
    print(sub_cg[["contrast_id", "cellgemma_prompt", "nom_deg_matches", "nom_deg_overlap_n", "nom_deg_concordance_pct", "global_fdr05_matches", "global_fdr05_overlap_n", "global_fdr05_concordance_pct", "up_nom_matches", "up_nom_n", "down_nom_matches", "down_nom_n", "rpl_rps_mt_up_emp_median_lfc"]].to_string(index=False))


if __name__ == "__main__":
    main()
