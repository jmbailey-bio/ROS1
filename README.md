# Oncogenic ROS1 Translational Pharmacology

Not yet passed internal AI review.

[![Verified Reproducible](https://github.com/jmbailey-bio/ROS1/actions/workflows/verify.yml/badge.svg)](https://github.com/jmbailey-bio/ROS1/actions/workflows/verify.yml)

**Functional Genomics Blindspots, Multi-Cohort Transcriptomics, Indication-Stratified Pharmacovigilance, and Structure-Guided Degrader Design for Oncogenic ROS1**

- **Author:** Jacob M. Bailey (Independent Researcher) | ORCID: [0009-0000-6433-5772](https://orcid.org/0009-0000-6433-5772)
- **Date:** December 7, 2026
- **Preprint PDF:** [ROS1_Translational_Pharmacology_Preprint.pdf](ROS1_Translational_Pharmacology_Preprint.pdf)
- **Preprint Manuscript:** [ROS1_Translational_Pharmacology_Preprint.md](ROS1_Translational_Pharmacology_Preprint.md)
- **Preprint DOI:** [10.5281/zenodo.24926209](https://doi.org/10.5281/zenodo.24926209)

---

## Executive Summary

This repository provides a fully reproducible, five-module primary-data translational pharmacology study of oncogenic **ROS1** (`ENSG00000047936`, UniProt `P08922`):

1. **Module 1 — DepMap Fusion-Guide Blindspot & Functional Genomics ([depmap_ros1_analysis.py](depmap_ros1_analysis.py)):**
   - Audits all **1,361** unique Open Targets `26.12` models (cross-checked against matched Open Targets `26.09`, `N = 1,208`) merged with Broad DepMap `24Q4`.
   - Demonstrates that **13/13 (100.0%)** physical CRISPR protospacers across Avana (`4/4`), Humagne (`4/4` across 2 dual-guide rows), and KY (`5/5`) map strictly inside deleted extracellular exons 5–25 (`NM_002944.3`; `27,410–74,920 bp` upstream of the Exon 32 fusion acceptor `chr6:117,329,446`).
   - Physically screened canonical fusion models **HCC-78** (`SLC34A2–ROS1`, KY screen, expression `6.52`) and **U-118 MG** (`GOPC–ROS1`, Avana screen) score false-negatively (`+0.208` and `+0.072`), while HCC-78 displays profound proximal addiction to `PTPN11`/SHP2 (`−2.271`), `GRB2` (`−2.267`), `SOS1` (`−0.816`), `STAT3` (`−0.618`), and `BCL2L1` (`−2.464`). The sole `< −0.5` model in Open Targets `26.12` (`ACH-003716`, `−0.741`) has near-zero `ROS1` expression (`0.0069`).
   - Quantifies 2D-normoxia `VHL` (`78.6%` NSCLC essential) versus `CRBN` (`0.0%`; paired Wilcoxon `p = 1.10 × 10⁻¹⁷`) asymmetry (framed strictly as a normoxic HIF1α stabilization hypothesis).

2. **Module 2 — Multi-Cohort Human GEO Bulk RNA-Seq & `CellGemma` Audit ([geo_ros1_rnaseq_audit.py](geo_ros1_rnaseq_audit.py)):**
   - Re-analyzes **72** unique human bulk RNA-seq profiles across four NCBI GEO cohorts (`GSE239844`, `GSE214715`, `GSE156510`, `GSE229195`) using unfiltered pre-filter library-size normalization.
   - Paired biological-unit meta-analysis (`N = 7` distinct *ROS1*-fusion NSCLC lines, `GSE239844`) identifies `2,051` global BH-FDR `q < 0.05` DEGs, confirming conserved 24 h MAPK/MIG6/PD-L1 repression (`DUSP6 −2.25`, `FOSL1 −2.02`, `ETV4 −1.54`, `CD274 −1.14`, `ERRFI1/MIG6 −0.76`) paired with immediate adaptive `ERBB3` (`+0.97`, `q = 0.0185`) and `ERBB2` (`+0.74`, `q = 0.0262`) induction, plus `AXL` (`+5.70`) and `EGFR`/`MIG6`-loss acquired resistance (`GSE214715`).
   - Audits all five archived zero-shot `CellGemma` runs ([cellgemma_ros1_predictions.json](cellgemma_ros1_predictions.json)): none of the five prompts beat 50% random chance (`0.0%–52.2%`), exposing `taletrectinib`'s 44-token all-positive collapse, `ROS1 CRISPR KO`'s malformed Arabic token and sign conflicts, and universal `+RPL/+RPS/+MT-` bias.

3. **Module 3 — Primary FDA FAERS QDEs (`2020Q1–2026Q3`) & Verbatim 2026 DailyMed SPL Audit ([faers_ros1_analysis.py](faers_ros1_analysis.py)):**
   - Deduplicates **9,779,939** unique undeleted FAERS reports across 27 quarters (purging all **60,429** FDA-deleted cases across every quarterly `*DELET*.txt` file; adjudicated `NSCLC_Only` `N = 53,640`, with `98.98%` ROS1 PS-sequence linkage via `INDI.indi_drug_seq`) alongside seven version-verified 2026 NIH DailyMed FDA SPL XMLs (`JIDEYTRO`, `IBTROZI`, `AUGTYRO`, `ROZLYTREK`, `XALKORI`, `LORBRENA`, `ZYKADIA`).
   - Quantifies pan-TRK neurologic toxicity on repotrectinib (`NSCLC_Only` dizziness/ataxia `ROR = 13.20`; disjoint vs. crizotinib `OR = 6.34 [2.89–13.91]`, `q = 2.09 × 10⁻⁴`) and entrectinib (`dysgeusia ROR = 11.08`, `CHF ROR = 3.99`).
   - Contemporaneous Weber-controlled (`2024–2026Q3`) head-to-head comparison confirms `2.22`-fold higher global dizziness/ataxia on repotrectinib versus taletrectinib (`OR = 2.22 [1.20–4.11]`, `q = 0.028`; `NSCLC_Only` null `OR = 1.61`, `q = 0.634`), but uncovers an **`8.0–11.0`-fold hepatotoxicity surge on taletrectinib** (`NSCLC_Only` `33.3%`, `ROR = 8.38 [4.30–16.33]`, `q = 5.58 × 10⁻⁷`; `Repotrectinib vs. Taletrectinib OR = 0.091 [0.039–0.216]`, `q = 4.41 × 10⁻⁹`), mirroring `IBTROZI` §5.1 (`85%–88%` transaminase elevations), while PPI negative controls remain null (`OR = 0.94 [0.40–2.21]`, `q = 1.00`).

4. **Module 4 — 15-Crystal Atomic Resistance & TRK-Selectivity Atlas ([pdb_ros1_structure_sasa.py](pdb_ros1_structure_sasa.py)):**
   - Kabsch-aligns 15 human ROS1, TRKA/TRKB, and ALK crystals (`1.66–3.25 Å`, RMSD `0.23–0.93 Å` to `9QEK`), including 2025 `G2032R`–zidesamtinib (`9QEK`) and November 2026 `G2032R`–lorlatinib (`47LZ`).
   - Resolves the dual structural gate separating `G2032R` clearance (`3.34 Å` for `9QEK` vs. `0.60–1.00 Å` clash for ceritinib/entrectinib) from TRK hinge+1 exclusion (`2.74 Å` to TRKA `Tyr591` for `9QEK` vs. `3.70–3.79 Å` for pan-TRK repotrectinib `7VKO`/`7VKN`), with full space-group symmetry-mate SASA, bond-based exit vectors, and resolved-`NZ` surface lysine audits.

5. **Module 5 — Standalone Offline RDKit CNS-MPO & PROTAC Validation ([validate_ros1_protacs_rdkit.py](validate_ros1_protacs_rdkit.py)):**
   - Locks all eight clinical ROS1 TKIs to external RCSB CCD/PubChem InChIKeys and scores Wager CNS-MPO (`repotrectinib 5.22`, `lorlatinib 4.35`, `zidesamtinib 4.07` vs. `taletrectinib 3.55`, `crizotinib 2.64`).
   - Validates six crystal-anchored, stereochemically explicit, untested ROS1 PROTAC design hypotheses (`10/10` automated negative-control `AssertionError` unit tests, graph-computed `7–8` atom linkers, `0` PAINS/reactive alerts, `0` `rdCoordGen` 2D bond crossings), quantifying peripheral BBB exclusion (`TPSA 175–208 Å²`, `CNS-MPO 0.95–2.14`).

---

## Reproduction

All scripts use portable relative workspace paths (`Path(__file__).resolve().parent`) and cache primary source files in `.cache/` so every CSV, figure, and PDF regenerates offline once cached:

```bash
python3 depmap_ros1_analysis.py
python3 geo_ros1_rnaseq_audit.py
python3 faers_ros1_analysis.py
python3 pdb_ros1_structure_sasa.py
python3 validate_ros1_protacs_rdkit.py
python3 make_ros1_figures.py
python3 build_pdf.py
```

## License

- Source code is released under the [MIT License](LICENSE).
- Manuscript text and figures are released under [CC-BY-4.0](https://creativecommons.org/licenses/by/4.0/).
