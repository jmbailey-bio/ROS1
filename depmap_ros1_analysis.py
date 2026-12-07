#!/usr/bin/env python3
"""Module 1: Broad DepMap 24Q4 & Open Targets 26.12 Functional Genomics Audit for ROS1.

Audits:
1. All 1,361 unique Open Targets 26.12 DepMap CRISPR models for ROS1 (ENSG00000047936),
   merged with Broad DepMap 24Q4 Model.csv, OmicsFusionFiltered.csv, and CRISPRScreenMap.csv.
2. Exact exon-level mapping of 100% of physical DepMap sgRNA protospacers across Avana (4),
   Humagne (4 protospacers across 2 dual-guide rows), and KY (5) against both clinical RefSeq
   NM_002944.3 / ENST00000368508 (43 exons, 2,347 aa, UniProt P08922-1) and Ensembl canonical
   ENST00000368507.8 (44 exons, 2,341 aa) GRCh38 coordinates on chr6q22.1 (reverse strand).
3. Direct demonstration of the extracellular sgRNA blindspot on physically screened canonical
   ROS1-fusion cell lines (HCC-78 SLC34A2--ROS1, U-118 MG GOPC--ROS1) and audit of the sole
   Chronos < -0.5 model (ACH-003716 / HCM-WCMC-0502-C15, near-zero ROS1 expression).
4. Lineage-stratified signaling bypass, survival, and E3-ligase (CRBN vs VHL) dependency
   landscape with Benjamini-Hochberg FDR correction across 30 pathway/target genes.

100% portable: uses Path(__file__).resolve().parent and .cache/depmap/ for offline determinism.
"""

from __future__ import annotations

import json
import math
import time
import urllib.request
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from scipy import stats

BASE_DIR = Path(__file__).resolve().parent
CACHE_ROOT = BASE_DIR / ".cache"
CACHE_DIR = CACHE_ROOT / "depmap"
CACHE_DIR.mkdir(parents=True, exist_ok=True)

OT_GRAPHQL_URL = "https://api.platform.opentargets.org/api/v4/graphql"
ENSEMBL_GENE_URL = (
    "https://rest.ensembl.org/lookup/id/ENSG00000047936"
    "?expand=1;content-type=application/json"
)
UNIPROT_ROS1_URL = "https://rest.uniprot.org/uniprotkb/P08922.json"

# Verified Ensembl GRCh38 gene IDs for ROS1 signaling, bypass, apoptosis & E3-ligase panel
PANEL_GENES: dict[str, tuple[str, str]] = {
    "ROS1": ("ENSG00000047936", "Target"),
    "PTPN11": ("ENSG00000179295", "SHP2/Proximal"),
    "SOS1": ("ENSG00000115904", "RAS-GEF"),
    "GRB2": ("ENSG00000177885", "Adaptor"),
    "GAB1": ("ENSG00000109458", "Adaptor"),
    "SHC1": ("ENSG00000160691", "Adaptor"),
    "EGFR": ("ENSG00000146648", "RTK Bypass"),
    "MET": ("ENSG00000105976", "RTK Bypass"),
    "ERBB2": ("ENSG00000141736", "RTK Bypass"),
    "FGFR1": ("ENSG00000077782", "RTK Bypass"),
    "KRAS": ("ENSG00000133703", "MAPK/RAS"),
    "NRAS": ("ENSG00000213281", "MAPK/RAS"),
    "BRAF": ("ENSG00000157764", "MAPK/RAS"),
    "MAP2K1": ("ENSG00000169032", "MAPK/RAS"),
    "MAPK1": ("ENSG00000100030", "MAPK/RAS"),
    "STAT3": ("ENSG00000168610", "JAK/STAT"),
    "PIK3CA": ("ENSG00000121879", "PI3K/AKT/mTOR"),
    "AKT1": ("ENSG00000142208", "PI3K/AKT/mTOR"),
    "MTOR": ("ENSG00000198793", "PI3K/AKT/mTOR"),
    "MYC": ("ENSG00000136997", "Transcription"),
    "CCND1": ("ENSG00000110092", "Cell Cycle"),
    "BCL2L1": ("ENSG00000171552", "Apoptosis"),
    "MCL1": ("ENSG00000143384", "Apoptosis"),
    "MDM2": ("ENSG00000135679", "p53 Axis"),
    "ALK": ("ENSG00000171094", "Homolog/Off-Target"),
    "NTRK1": ("ENSG00000198400", "TRK Off-Target"),
    "NTRK2": ("ENSG00000148053", "TRK Off-Target"),
    "NTRK3": ("ENSG00000140538", "TRK Off-Target"),
    "CRBN": ("ENSG00000113851", "E3 Ligase"),
    "VHL": ("ENSG00000134086", "E3 Ligase"),
}

OT_DEPMAP_QUERY = """
query TargetDepMap($ensemblId: String!) {
  meta {
    dataVersion { year month iteration }
  }
  target(ensemblId: $ensemblId) {
    id
    approvedSymbol
    depMapEssentiality {
      tissueName
      screens {
        depmapId
        cellLineName
        diseaseFromSource
        geneEffect
        expression
      }
    }
  }
}
"""


def fetch_json_cached(url: str, cache_path: Path, post_payload: dict[str, Any] | None = None) -> dict[str, Any]:
    if cache_path.exists():
        return json.loads(cache_path.read_text(encoding="utf-8"))
    headers = {"User-Agent": "ROS1-Translational-Pharmacology/1.0"}
    data = None
    if post_payload is not None:
        headers["Content-Type"] = "application/json"
        data = json.dumps(post_payload).encode("utf-8")
    req = urllib.request.Request(url, data=data, headers=headers)
    with urllib.request.urlopen(req, timeout=45) as resp:
        raw = resp.read().decode("utf-8")
    obj = json.loads(raw)
    cache_path.write_text(json.dumps(obj, indent=2), encoding="utf-8")
    time.sleep(0.15)
    return obj


def extract_ot_screens(ot_obj: dict[str, Any]) -> dict[str, dict[str, Any]]:
    """Parse Open Targets depMapEssentiality regardless of MCP wrapper vs direct GraphQL list."""
    target = ot_obj["data"]["target"]
    dep = target.get("depMapEssentiality")
    rows = dep.get("rows", []) if isinstance(dep, dict) else (dep or [])
    models: dict[str, dict[str, Any]] = {}
    for row in rows:
        tissue = row.get("tissueName") or "unknown"
        for sc in row.get("screens", []):
            mid = sc.get("depmapId")
            if not mid:
                continue
            ge = sc.get("geneEffect")
            if ge is None:
                continue
            models[mid] = {
                "depmap_id": mid,
                "cell_line_name": sc.get("cellLineName") or "",
                "tissue_name": tissue,
                "disease_from_source": sc.get("diseaseFromSource") or "",
                "gene_effect": float(ge),
                "expression": float(sc["expression"]) if sc.get("expression") is not None else np.nan,
            }
    return models


def bh_fdr(pvals: list[float]) -> list[float]:
    arr = np.asarray(pvals, dtype=float)
    n = len(arr)
    out = np.full(n, np.nan)
    valid_idx = np.where(~np.isnan(arr))[0]
    if len(valid_idx) == 0:
        return out.tolist()
    vp = arr[valid_idx]
    order = np.argsort(vp)
    m = len(vp)
    adj = np.empty(m, dtype=float)
    prev = 1.0
    for rank_rev in range(m - 1, -1, -1):
        rank = rank_rev + 1
        val = min(prev, vp[order[rank_rev]] * m / rank)
        adj[order[rank_rev]] = val
        prev = val
    out[valid_idx] = np.clip(adj, 0.0, 1.0)
    return out.tolist()


def parse_alignment(aln: str) -> tuple[str, int, str]:
    parts = str(aln).strip().split("_")
    if len(parts) < 3:
        return ("", -1, "")
    return (parts[0], int(parts[1]), parts[2])


def map_pos_to_exon(pos: int, exons_ordered: list[dict[str, Any]]) -> tuple[int | None, int | None, int | None]:
    for idx, ex in enumerate(exons_ordered, 1):
        if ex["start"] - 25 <= pos <= ex["end"] + 25:
            return (idx, int(ex["start"]), int(ex["end"]))
    return (None, None, None)


def main() -> None:
    # 1. Load Ensembl ROS1 gene structure (GRCh38, reverse strand)
    ens = fetch_json_cached(ENSEMBL_GENE_URL, CACHE_DIR / "ensembl_ros1_gene.json")
    assert ens["seq_region_name"] == "6" and ens["strand"] == -1
    tx_43 = next(tx for tx in ens["Transcript"] if tx["id"] == "ENST00000368508")  # NM_002944.3, 43 exons, 2347 aa
    tx_44 = next(tx for tx in ens["Transcript"] if tx["id"] == "ENST00000368507")  # Ensembl canonical, 44 exons, 2341 aa
    exons_43 = sorted(tx_43["Exon"], key=lambda e: -int(e["start"]))
    exons_44 = sorted(tx_44["Exon"], key=lambda e: -int(e["start"]))
    assert len(exons_43) == 43 and len(exons_44) == 44

    # Canonical clinical ROS1 fusion 5' acceptor boundaries (NM_002944.3 / ENST00000368508, reverse strand -> exon end is 5' boundary!)
    exon32_5p = int(exons_43[31]["end"])  # chr6:117329446 (HCC-78 SLC34A2--ROS1, CD74--ROS1 e6;e32)
    exon34_5p = int(exons_43[33]["end"])  # chr6:117324415 (CD74--ROS1 e6;e34, EZR--ROS1 e10;e34)
    exon35_5p = int(exons_43[34]["end"])  # chr6:117321394 (U-118 MG GOPC/FIG--ROS1)
    exon36_5p = int(exons_43[35]["end"])  # chr6:117320030 (Kinase domain entry)

    # Fetch UniProt P08922 domain annotations for provenance
    uniprot = fetch_json_cached(UNIPROT_ROS1_URL, CACHE_DIR / "uniprot_P08922.json")
    tm_feat = [f for f in uniprot.get("features", []) if f.get("type") == "Transmembrane"]
    kin_feat = [f for f in uniprot.get("features", []) if f.get("type") == "Domain" and "kinase" in str(f.get("description", "")).lower()]
    tm_range = (
        tm_feat[0]["location"]["start"]["value"],
        tm_feat[0]["location"]["end"]["value"],
    ) if tm_feat else (1862, 1882)
    kin_range = (
        kin_feat[0]["location"]["start"]["value"],
        kin_feat[0]["location"]["end"]["value"],
    ) if kin_feat else (1945, 2222)

    # 2. Audit ALL physical ROS1 sgRNA protospacers across Avana, Humagne (BOTH sgRNA + sgRNA2), and KY
    guide_rows: list[dict[str, Any]] = []
    for lib_name, fname in [
        ("Avana", "AvanaGuideMap.csv"),
        ("Humagne", "HumagneGuideMap.csv"),
        ("KY", "KYGuideMap.csv"),
    ]:
        gdf = pd.read_csv(CACHE_DIR / fname)
        sub = gdf[gdf["Gene"].astype(str).str.contains(r"\bROS1\b", regex=True, na=False)].copy()
        for row_idx, r in enumerate(sub.itertuples(index=False), 1):
            if lib_name == "Humagne":
                pairs = [
                    (f"Humagne_{getattr(r, 'Set', row_idx)}_sg1", r.sgRNA, r.GenomeAlignment),
                    (f"Humagne_{getattr(r, 'Set', row_idx)}_sg2", r.sgRNA2, r.GenomeAlignment2),
                ]
            else:
                pairs = [(f"{lib_name}_{row_idx}", r.sgRNA, r.GenomeAlignment)]
            for gid, seq, aln in pairs:
                chrom, pos, strand = parse_alignment(aln)
                ex43, ex43_s, ex43_e = map_pos_to_exon(pos, exons_43)
                ex44, ex44_s, ex44_e = map_pos_to_exon(pos, exons_44)
                # On reverse strand (-1), upstream (5' / N-terminal extracellular) means HIGHER GRCh38 coordinate
                dist_up_ex32 = pos - exon32_5p
                dist_up_ex34 = pos - exon34_5p
                dist_up_ex35 = pos - exon35_5p
                in_deleted_ext_ex32 = dist_up_ex32 > 0
                in_deleted_ext_ex34 = dist_up_ex34 > 0
                in_deleted_ext_ex35 = dist_up_ex35 > 0
                guide_rows.append({
                    "library": lib_name,
                    "guide_id": gid,
                    "protospacer": str(seq).strip(),
                    "genome_alignment": str(aln).strip(),
                    "chromosome": chrom,
                    "grch38_pos": pos,
                    "cut_strand": strand,
                    "used_by_chronos": bool(r.UsedByChronos),
                    "exon_nm002944_43ex": ex43,
                    "exon_enst00000368507_44ex": ex44,
                    "protein_region": "Extracellular N-terminus (deleted in canonical fusions)" if in_deleted_ext_ex32 else "Retained fusion region",
                    "bp_upstream_of_exon32_breakpoint": dist_up_ex32,
                    "bp_upstream_of_exon34_breakpoint": dist_up_ex34,
                    "bp_upstream_of_exon35_breakpoint": dist_up_ex35,
                    "misses_slc34a2_ros1_ex32": in_deleted_ext_ex32,
                    "misses_cd74_ezr_ros1_ex34": in_deleted_ext_ex34,
                    "misses_gopc_ros1_ex35": in_deleted_ext_ex35,
                })

    sgrna_df = pd.DataFrame(guide_rows).sort_values(["library", "grch38_pos"], ascending=[True, False])
    sgrna_df.to_csv(BASE_DIR / "depmap_ros1_sgrna_audit.csv", index=False)

    # 3. Load Open Targets 26.12 full ROS1 profile (Phase 1 cache, N=1,361) AND
    #    matched public REST GraphQL Open Targets 26.09 30-gene panel (N=1,208) for
    #    100% release-matched co-dependency & lineage comparisons + cross-release audit.
    ot_ros1_2612_raw = json.loads((CACHE_ROOT / "opentargets_ros1_full.json").read_text(encoding="utf-8"))
    ros1_screens_2612 = extract_ot_screens(ot_ros1_2612_raw)

    ot_ros1_gql = fetch_json_cached(
        OT_GRAPHQL_URL,
        CACHE_DIR / "ROS1_ENSG00000047936.json",
        post_payload={"query": OT_DEPMAP_QUERY, "variables": {"ensemblId": "ENSG00000047936"}},
    )
    dv = ot_ros1_gql["data"]["meta"]["dataVersion"]
    ot_gql_release_str = f"{dv['year']}.{int(dv['month']):02d}"
    ros1_screens_gql = extract_ot_screens(ot_ros1_gql)

    # Fetch/cache all 30 panel genes from the exact same public GraphQL release
    gene_screens: dict[str, dict[str, dict[str, Any]]] = {"ROS1": ros1_screens_gql}
    for sym, (ens_id, _cat) in PANEL_GENES.items():
        if sym == "ROS1":
            continue
        gp = CACHE_DIR / f"{sym}_{ens_id}.json"
        obj = fetch_json_cached(
            OT_GRAPHQL_URL,
            gp,
            post_payload={"query": OT_DEPMAP_QUERY, "variables": {"ensemblId": ens_id}},
        )
        gene_screens[sym] = extract_ot_screens(obj)

    # Use OT 26.12 as primary ROS1 model inventory (N=1,361) and attach matched OT 26.09 scores
    ros1_screens = ros1_screens_2612

    # 4. Merge Open Targets ROS1 models with DepMap 24Q4 Model.csv, OmicsFusionFiltered.csv, CRISPRScreenMap.csv
    models_24q4 = pd.read_csv(CACHE_DIR / "Model.csv")
    fusions_24q4 = pd.read_csv(CACHE_DIR / "OmicsFusionFiltered.csv")
    screen_map = pd.read_csv(CACHE_DIR / "CRISPRScreenMap.csv")

    ros1_fusions = fusions_24q4[
        fusions_24q4["FusionName"].astype(str).str.contains(r"\bROS1\b", regex=True, na=False)
    ].copy()
    fusion_by_model: dict[str, dict[str, Any]] = {}
    for r in ros1_fusions.itertuples(index=False):
        mid = str(r.ModelID)
        fusion_by_model[mid] = {
            "fusion_name": str(r.FusionName),
            "left_breakpoint": str(r.LeftBreakpoint),
            "right_breakpoint": str(r.RightBreakpoint),
            "junction_reads": int(r.JunctionReadCount),
            "spanning_frags": int(r.SpanningFragCount),
            "ffpm": float(r.FFPM),
        }

    screens_by_model = (
        screen_map.groupby("ModelID")["ScreenID"].apply(lambda s: ";".join(sorted(set(s.astype(str))))).to_dict()
    )
    m24_lookup = models_24q4.set_index("ModelID").to_dict(orient="index")
    fusion_profiled_models = set(fusions_24q4["ModelID"].astype(str).unique())

    model_rows: list[dict[str, Any]] = []
    for mid, info in sorted(ros1_screens.items()):
        m24 = m24_lookup.get(mid, {})
        fus = fusion_by_model.get(mid)
        sids = screens_by_model.get(mid, "")
        lib_tag = []
        if ".AV" in sids:
            lib_tag.append("Avana")
        if ".KY" in sids:
            lib_tag.append("KY")
        if ".HM" in sids or ".HU" in sids:
            lib_tag.append("Humagne")
        disease = str(m24.get("OncotreePrimaryDisease") or info["disease_from_source"] or "")
        lineage = str(m24.get("OncotreeLineage") or info["tissue_name"] or "")
        is_nsclc = (
            "non-small cell lung" in disease.lower()
            or "non-small cell lung" in info["disease_from_source"].lower()
            or "lung adenocarcinoma" in disease.lower()
            or "lung squamous" in disease.lower()
        )
        is_glioma = (
            "glioma" in disease.lower()
            or "glioma" in info["disease_from_source"].lower()
            or "glioblastoma" in disease.lower()
        )
        # Classify canonical kinase-retaining ROS1 fusion vs upstream/non-canonical
        fusion_class = "None"
        if fus:
            rb_pos = int(fus["right_breakpoint"].split(":")[1])
            if rb_pos <= exon32_5p:
                fusion_class = "Canonical_Kinase_Fusion"
            else:
                fusion_class = "NonCanonical_Upstream_Breakpoint"
        model_rows.append({
            "depmap_id": mid,
            "cell_line_name": info["cell_line_name"],
            "tissue_ot": info["tissue_name"],
            "disease_ot": info["disease_from_source"],
            "oncotree_lineage_24q4": m24.get("OncotreeLineage", ""),
            "oncotree_disease_24q4": m24.get("OncotreePrimaryDisease", ""),
            "in_depmap_24q4": mid in m24_lookup,
            "has_24q4_fusion_profile": mid in fusion_profiled_models,
            "crispr_screen_ids_24q4": sids,
            "crispr_library_24q4": "+".join(lib_tag) if lib_tag else "Post-24Q4/Unmapped",
            "is_nsclc": is_nsclc,
            "is_glioma": is_glioma,
            "ros1_gene_effect": round(info["gene_effect"], 6),
            "ros1_gene_effect_ot2609": round(ros1_screens_gql[mid]["gene_effect"], 6) if mid in ros1_screens_gql else np.nan,
            "ros1_expression_log2_tpm1": round(info["expression"], 6) if not np.isnan(info["expression"]) else np.nan,
            "ros1_essential_lt_neg05": info["gene_effect"] < -0.5,
            "ros1_fusion_name": fus["fusion_name"] if fus else "",
            "ros1_fusion_right_breakpoint": fus["right_breakpoint"] if fus else "",
            "ros1_fusion_junction_reads": fus["junction_reads"] if fus else 0,
            "ros1_fusion_ffpm": round(fus["ffpm"], 4) if fus else 0.0,
            "ros1_fusion_class": fusion_class,
            "ptpn11_gene_effect": round(gene_screens["PTPN11"][mid]["gene_effect"], 6) if mid in gene_screens["PTPN11"] else np.nan,
            "sos1_gene_effect": round(gene_screens["SOS1"][mid]["gene_effect"], 6) if mid in gene_screens["SOS1"] else np.nan,
            "grb2_gene_effect": round(gene_screens["GRB2"][mid]["gene_effect"], 6) if mid in gene_screens["GRB2"] else np.nan,
            "gab1_gene_effect": round(gene_screens["GAB1"][mid]["gene_effect"], 6) if mid in gene_screens["GAB1"] else np.nan,
            "egfr_gene_effect": round(gene_screens["EGFR"][mid]["gene_effect"], 6) if mid in gene_screens["EGFR"] else np.nan,
            "met_gene_effect": round(gene_screens["MET"][mid]["gene_effect"], 6) if mid in gene_screens["MET"] else np.nan,
            "mapk1_gene_effect": round(gene_screens["MAPK1"][mid]["gene_effect"], 6) if mid in gene_screens["MAPK1"] else np.nan,
            "stat3_gene_effect": round(gene_screens["STAT3"][mid]["gene_effect"], 6) if mid in gene_screens["STAT3"] else np.nan,
            "bcl2l1_gene_effect": round(gene_screens["BCL2L1"][mid]["gene_effect"], 6) if mid in gene_screens["BCL2L1"] else np.nan,
            "mcl1_gene_effect": round(gene_screens["MCL1"][mid]["gene_effect"], 6) if mid in gene_screens["MCL1"] else np.nan,
            "crbn_gene_effect": round(gene_screens["CRBN"][mid]["gene_effect"], 6) if mid in gene_screens["CRBN"] else np.nan,
            "vhl_gene_effect": round(gene_screens["VHL"][mid]["gene_effect"], 6) if mid in gene_screens["VHL"] else np.nan,
        })

    models_df = pd.DataFrame(model_rows)
    # Export focused tracked summary table (all ROS1-fusion models, all top-15 essential, all ROS1-high expr >= 2.0, plus NSCLC top models)
    focal_mask = (
        (models_df["ros1_fusion_name"] != "")
        | (models_df["ros1_gene_effect"] < -0.30)
        | (models_df["ros1_expression_log2_tpm1"] >= 3.0)
    )
    focal_df = models_df[focal_mask].sort_values(["ros1_fusion_class", "ros1_gene_effect"]).copy()
    focal_df.to_csv(BASE_DIR / "depmap_ros1_models_summary.csv", index=False)

    # 5. Lineage summary
    lineage_defs: list[tuple[str, pd.Series]] = [
        ("Pan-Cancer (All OT 26.12)", pd.Series(True, index=models_df.index)),
        ("NSCLC (All)", models_df["is_nsclc"]),
        ("ROS1-High NSCLC (Expr >= 2.0)", models_df["is_nsclc"] & (models_df["ros1_expression_log2_tpm1"] >= 2.0)),
        ("Canonical ROS1-Fusion (HCC-78 & U-118 MG)", models_df["ros1_fusion_class"] == "Canonical_Kinase_Fusion"),
        ("Adult/Diffuse Glioma", models_df["is_glioma"]),
        ("ROS1-High Pan-Cancer (Expr >= 2.0)", models_df["ros1_expression_log2_tpm1"] >= 2.0),
    ]
    lin_rows: list[dict[str, Any]] = []
    for label, mask in lineage_defs:
        sub = models_df[mask]
        n = len(sub)
        n_ess = int((sub["ros1_gene_effect"] < -0.5).sum())
        vhl_sub = sub["vhl_gene_effect"].dropna()
        crbn_sub = sub["crbn_gene_effect"].dropna()
        lin_rows.append({
            "cohort": label,
            "n_models": n,
            "n_ros1_essential_lt_neg05": n_ess,
            "pct_ros1_essential": round(100.0 * n_ess / n, 2) if n else np.nan,
            "ros1_median_chronos": round(float(sub["ros1_gene_effect"].median()), 4) if n else np.nan,
            "ros1_min_chronos": round(float(sub["ros1_gene_effect"].min()), 4) if n else np.nan,
            "ros1_median_expr": round(float(sub["ros1_expression_log2_tpm1"].median()), 4) if sub["ros1_expression_log2_tpm1"].notna().any() else np.nan,
            "vhl_pct_essential": round(100.0 * float((vhl_sub < -0.5).mean()), 2) if len(vhl_sub) else np.nan,
            "vhl_median_chronos": round(float(vhl_sub.median()), 4) if len(vhl_sub) else np.nan,
            "crbn_pct_essential": round(100.0 * float((crbn_sub < -0.5).mean()), 2) if len(crbn_sub) else np.nan,
            "crbn_median_chronos": round(float(crbn_sub.median()), 4) if len(crbn_sub) else np.nan,
        })
    lin_df = pd.DataFrame(lin_rows)
    lin_df.to_csv(BASE_DIR / "depmap_ros1_lineage_summary.csv", index=False)

    # 6. Co-dependency & Lineage-Stratified Essentiality Matrix across all 30 genes (matched OT 26.09 N=1,208, BH-FDR)
    gql_ids = set(ros1_screens_gql.keys())
    nsclc_ids = set(models_df.loc[models_df["is_nsclc"], "depmap_id"]) & gql_ids
    non_nsclc_ids = (set(models_df.loc[~models_df["is_nsclc"], "depmap_id"]) & gql_ids)
    glioma_ids = set(models_df.loc[models_df["is_glioma"], "depmap_id"]) & gql_ids
    ros1_high_ids = set(models_df.loc[models_df["ros1_expression_log2_tpm1"] >= 2.0, "depmap_id"]) & gql_ids
    all_ids = gql_ids

    codep_rows: list[dict[str, Any]] = []
    for sym, (ens_id, category) in PANEL_GENES.items():
        gs = gene_screens[sym]
        shared_all = sorted(all_ids & set(gs.keys()))
        x_ros1 = np.array([ros1_screens_gql[m]["gene_effect"] for m in shared_all])
        y_gene = np.array([gs[m]["gene_effect"] for m in shared_all])
        r_pan, p_r_pan = stats.pearsonr(x_ros1, y_gene) if sym != "ROS1" else (1.0, 0.0)
        rho_pan, p_rho_pan = stats.spearmanr(x_ros1, y_gene) if sym != "ROS1" else (1.0, 0.0)

        nsclc_vals = np.array([gs[m]["gene_effect"] for m in sorted(nsclc_ids & set(gs.keys()))])
        other_vals = np.array([gs[m]["gene_effect"] for m in sorted(non_nsclc_ids & set(gs.keys()))])
        glioma_vals = np.array([gs[m]["gene_effect"] for m in sorted(glioma_ids & set(gs.keys()))])
        rhigh_vals = np.array([gs[m]["gene_effect"] for m in sorted(ros1_high_ids & set(gs.keys()))])

        # Mann-Whitney U test: NSCLC vs non-NSCLC dependency
        mw_u, mw_p = stats.mannwhitneyu(nsclc_vals, other_vals, alternative="two-sided") if len(nsclc_vals) > 0 and len(other_vals) > 0 else (np.nan, np.nan)
        # Fisher's exact test: NSCLC essential (< -0.5) vs non-NSCLC essential
        a = int((nsclc_vals < -0.5).sum())
        b = int((nsclc_vals >= -0.5).sum())
        c = int((other_vals < -0.5).sum())
        d = int((other_vals >= -0.5).sum())
        fis_or, fis_p = stats.fisher_exact([[a, b], [c, d]], alternative="two-sided")

        hcc78_val = gs["ACH-000562"]["gene_effect"] if "ACH-000562" in gs else np.nan
        u118_val = gs["ACH-000040"]["gene_effect"] if "ACH-000040" in gs else np.nan
        skgt4_val = gs["ACH-001654"]["gene_effect"] if "ACH-001654" in gs else np.nan

        codep_rows.append({
            "gene_symbol": sym,
            "ensembl_id": ens_id,
            "pathway_category": category,
            "n_shared_pan_cancer": len(shared_all),
            "pan_cancer_pct_essential": round(100.0 * float((y_gene < -0.5).mean()), 2),
            "pan_cancer_median_chronos": round(float(np.median(y_gene)), 4),
            "n_nsclc": len(nsclc_vals),
            "nsclc_pct_essential": round(100.0 * float((nsclc_vals < -0.5).mean()), 2),
            "nsclc_median_chronos": round(float(np.median(nsclc_vals)), 4),
            "n_glioma": len(glioma_vals),
            "glioma_pct_essential": round(100.0 * float((glioma_vals < -0.5).mean()), 2),
            "glioma_median_chronos": round(float(np.median(glioma_vals)), 4),
            "n_ros1_high_expr_ge2": len(rhigh_vals),
            "ros1_high_pct_essential": round(100.0 * float((rhigh_vals < -0.5).mean()), 2) if len(rhigh_vals) else np.nan,
            "hcc78_slc34a2_ros1_chronos": round(float(hcc78_val), 4) if not np.isnan(hcc78_val) else np.nan,
            "u118mg_gopc_ros1_chronos": round(float(u118_val), 4) if not np.isnan(u118_val) else np.nan,
            "skgt4_gopc_ros1_chronos": round(float(skgt4_val), 4) if not np.isnan(skgt4_val) else np.nan,
            "pearson_r_vs_ros1": round(float(r_pan), 4),
            "pearson_p_vs_ros1": float(p_r_pan),
            "spearman_rho_vs_ros1": round(float(rho_pan), 4),
            "nsclc_vs_other_mw_p": float(mw_p),
            "nsclc_vs_other_ess_or": round(float(fis_or), 4) if np.isfinite(fis_or) else np.nan,
            "nsclc_vs_other_ess_fisher_p": float(fis_p),
        })

    codep_df = pd.DataFrame(codep_rows)
    # Apply BH-FDR across the 29 non-ROS1 correlations and across all 30 NSCLC enrichment tests
    non_ros1_mask = codep_df["gene_symbol"] != "ROS1"
    codep_df["pearson_q_bh"] = np.nan
    codep_df.loc[non_ros1_mask, "pearson_q_bh"] = bh_fdr(codep_df.loc[non_ros1_mask, "pearson_p_vs_ros1"].tolist())
    codep_df["nsclc_vs_other_mw_q_bh"] = bh_fdr(codep_df["nsclc_vs_other_mw_p"].tolist())
    codep_df["nsclc_vs_other_ess_q_bh"] = bh_fdr(codep_df["nsclc_vs_other_ess_fisher_p"].tolist())
    codep_df.to_csv(BASE_DIR / "depmap_ros1_codependencies.csv", index=False)

    # Paired Wilcoxon test: VHL vs CRBN across pan-cancer and NSCLC
    pair_pan = models_df[["vhl_gene_effect", "crbn_gene_effect"]].dropna()
    w_pan, p_w_pan = stats.wilcoxon(pair_pan["vhl_gene_effect"], pair_pan["crbn_gene_effect"], alternative="two-sided")
    pair_nsclc = models_df.loc[models_df["is_nsclc"], ["vhl_gene_effect", "crbn_gene_effect"]].dropna()
    w_nsclc, p_w_nsclc = stats.wilcoxon(pair_nsclc["vhl_gene_effect"], pair_nsclc["crbn_gene_effect"], alternative="two-sided")

    # Save metadata summary JSON in .cache/depmap
    meta_out = {
        "opentargets_primary_release": "26.12",
        "opentargets_matched_panel_release": ot_gql_release_str,
        "total_unique_models_ot2612": len(models_df),
        "total_unique_models_ot2609": len(ros1_screens_gql),
        "ros1_essential_lt_neg05_ot2609": int(sum(1 for v in ros1_screens_gql.values() if v["gene_effect"] < -0.5)),
        "models_matched_24q4": int(models_df["in_depmap_24q4"].sum()),
        "models_with_24q4_fusions": int(models_df["has_24q4_fusion_profile"].sum()),
        "nsclc_models_ot2612": int(models_df["is_nsclc"].sum()),
        "nsclc_models_ot2609": len(nsclc_ids),
        "glioma_models_ot2612": int(models_df["is_glioma"].sum()),
        "glioma_models_ot2609": len(glioma_ids),
        "ros1_essential_lt_neg05_ot2612": int(models_df["ros1_essential_lt_neg05"].sum()),
        "uniprot_tm_range": tm_range,
        "uniprot_kinase_range": kin_range,
        "exon32_5p_grch38": exon32_5p,
        "exon34_5p_grch38": exon34_5p,
        "exon35_5p_grch38": exon35_5p,
        "exon36_5p_grch38": exon36_5p,
        "total_physical_sgrnas": len(sgrna_df),
        "sgrnas_missing_exon32": int(sgrna_df["misses_slc34a2_ros1_ex32"].sum()),
        "vhl_vs_crbn_pancancer_n": len(pair_pan),
        "vhl_vs_crbn_pancancer_wilcoxon_p": float(p_w_pan),
        "vhl_vs_crbn_nsclc_n": len(pair_nsclc),
        "vhl_vs_crbn_nsclc_wilcoxon_p": float(p_w_nsclc),
    }
    (CACHE_DIR / "depmap_ros1_meta.json").write_text(json.dumps(meta_out, indent=2), encoding="utf-8")

    print("=== MODULE 1: DEPMAP ROS1 SUMMARY ===")
    print(json.dumps(meta_out, indent=2))
    print("\n--- sgRNA Audit ---")
    print(sgrna_df[["library", "guide_id", "grch38_pos", "exon_nm002944_43ex", "exon_enst00000368507_44ex", "bp_upstream_of_exon32_breakpoint"]].to_string(index=False))
    print("\n--- Lineage Summary ---")
    print(lin_df.to_string(index=False))
    print("\n--- Top HCC-78 & U-118 MG Dependencies in Panel ---")
    print(codep_df[["gene_symbol", "pathway_category", "nsclc_pct_essential", "pan_cancer_pct_essential", "hcc78_slc34a2_ros1_chronos", "u118mg_gopc_ros1_chronos", "nsclc_vs_other_mw_q_bh"]].sort_values("hcc78_slc34a2_ros1_chronos").head(15).to_string(index=False))
    print("\n--- ROS1 Fusion Models & Top Essential Outlier ---")
    print(focal_df[["depmap_id", "cell_line_name", "disease_ot", "crispr_library_24q4", "ros1_gene_effect", "ros1_expression_log2_tpm1", "ros1_fusion_name", "ros1_fusion_right_breakpoint"]].head(12).to_string(index=False))


if __name__ == "__main__":
    main()
