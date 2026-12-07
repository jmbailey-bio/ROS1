#!/usr/bin/env python3
"""Compile ROS1_Translational_Pharmacology_Preprint.md into a publication-grade 300-DPI PDF.

Rewrites all relative repository links to public GitHub HTTPS URLs, embeds all four
300-DPI figures as inline base64 PNGs at ~1.0x native scale, enforces non-wrapping
exponents/CIs/PMIDs/InChIKeys strictly on HTML text nodes, and asserts via PyMuPDF
that ZERO local filesystem (file:// or user-home) URIs remain in the compiled PDF.
"""

from __future__ import annotations

import base64
import re
import shutil
import subprocess
import sys
from pathlib import Path

import markdown

BASE_DIR = Path(__file__).resolve().parent
MD_PATH = BASE_DIR / "ROS1_Translational_Pharmacology_Preprint.md"
PDF_PATH = BASE_DIR / "ROS1_Translational_Pharmacology_Preprint.pdf"
TMP_HTML = BASE_DIR / ".cache" / "manuscript_build.html"
TMP_HTML.parent.mkdir(parents=True, exist_ok=True)

GITHUB_BLOB_BASE = "https://github.com/jmbailey-bio/ROS1/blob/main/"
PAPER_TITLE = (
    "Functional Genomics Blindspots, Multi-Cohort Transcriptomics, "
    "Indication-Stratified Pharmacovigilance, and Structure-Guided "
    "Degrader Design for Oncogenic ROS1"
)

CHROME_CANDIDATES = [
    "/Applications/Google Chrome.app/Contents/MacOS/Google Chrome",
    "/Applications/Chromium.app/Contents/MacOS/Chromium",
    shutil.which("google-chrome"),
    shutil.which("chromium"),
    shutil.which("chromium-browser"),
]

FIGURE_CAPTIONS = {
    "figures/fig1_ros1_depmap_blindspot.png": (
        "Figure 1. Direct Functional Genomics Blindspot for Oncogenic ROS1 in Open Targets 26.12 (N = 1,361) and "
        "Broad DepMap 24Q4. (A) GRCh38 reverse-strand exon map of clinical ROS1 (NM_002944.3 / ENST00000368508, "
        "exons 1–43) showing that 13/13 (100.0%) physical DepMap CRISPR sgRNAs across Avana (4/4), Humagne (4/4 "
        "across 2 dual-guide rows), and KY (5/5) cut inside deleted extracellular exons 5–25 (27.4–74.9 kb upstream "
        "of the Exon 32 fusion acceptor chr6:117,329,446). Physically screened canonical fusion lines HCC-78 "
        "(SLC34A2–ROS1, KY screen) and U-118 MG (GOPC–ROS1, Avana screen) score false-negatively (+0.21 and +0.07 in "
        "OT 26.12). (B) Matched OT 26.09 30-gene proximal signaling panel demonstrating profound addiction in HCC-78 "
        "(PTPN11 −2.27, GRB2 −2.27, SOS1 −0.82, STAT3 −0.62, BCL2L1 −2.46) contrasting directly against its "
        "false-negative ROS1 score (+0.25 in OT 26.09; +0.15 in U-118 MG). (C) NSCLC (N = 98) versus Pan-Cancer "
        "(N = 1,208, matched OT 26.09) essentiality rates (* Mann–Whitney BH-FDR q < 0.05) and 2D-normoxia VHL "
        "(78.6%) vs. CRBN (0.0%; paired Wilcoxon p = 1.10 × 10⁻¹⁷) asymmetry (strictly framed as a normoxic HIF1α hypothesis)."
    ),
    "figures/fig2_ros1_transcriptomics_cellgemma.png": (
        "Figure 2. Four-Cohort Human ROS1 Bulk RNA-Seq Atlas (72 Unique Profiles, Unfiltered Library-Size CPM) and "
        "Zero-Shot CellGemma Diagnostic Audit. (A) Empirical log₂FC heatmap (TwoSlopeNorm vcenter = 0.0) across the "
        "paired biological-unit meta-analysis (N = 7 distinct ROS1-fusion NSCLC lines, GSE239844) and individual acute "
        "24 h crizotinib lines (left of dashed line: CUTO23/27/28/37/38 and HCC-78), acquired TKI resistance "
        "(GSE214715: CUTO28-CR AXL +5.70†, exploratory CUTO37-ER ERRFI1 −3.32 / EGFR +1.55), and exploratory "
        "FIG–ROS1 gain-of-function (GSE156510; † global BH-FDR q < 0.05, * local panel q < 0.05). (B) Empirical DEG "
        "directional concordance (95% Wilson CI) for all five archived CellGemma prompts: none beat 50% random chance "
        "on N = 7 global DEGs or HCC-78 nominal DEGs, exposing taletrectinib's 44-token all-positive collapse (0/6 "
        "Meta, p = 0.031; 0/7 HCC-78, p = 0.016), ROS1 CRISPR KO's Arabic token and two sign conflicts, and universal "
        "+RPL/+RPS/+MT- inflation."
    ),
    "figures/fig3_ros1_faers_pharmacovigilance.png": (
        "Figure 3. Primary-Source FDA FAERS Pharmacovigilance (2020Q1–2026Q3, N = 9,779,939 Unique Deduplicated Cases "
        "After Purging 60,429 FDA-Deleted Cases; Adjudicated NSCLC_Only N = 53,640, 98.98% ROS1 PS-Sequence-Linked) "
        "and Weber Launch Audit. (A) Log-scale NSCLC_Only RORs (95% CI) contrasting pan-TRK repotrectinib "
        "dizziness/ataxia (13.20) and entrectinib dysgeusia (11.08) / CHF (3.99) against taletrectinib hepatotoxicity "
        "(8.38; IBTROZI §5.1) / QTc (8.12), crizotinib visual disorders (5.53), and lorlatinib hyperlipidemia (83.13). "
        "(B) Strictly disjoint (0-overlap) active-comparator head-to-head and DDI odds ratios, including "
        "contemporaneous 2024–2026Q3 Weber-controlled contrasts (* Repo vs. Tale global dizziness OR = 2.22, q = 0.028; "
        "NSCLC_Only OR = 1.61, q = 0.634; † hepatotoxicity contrasts for both Repo vs. Tale [OR = 0.091, q = 4.41 × 10⁻⁹, "
        "11.0× higher on taletrectinib] and Entr vs. Tale [OR = 0.126, q = 5.51 × 10⁻¹¹, 7.9× higher on taletrectinib]) "
        "and the null NSCLC_Only PPI negative control (OR = 0.94 [0.40–2.21], q = 1.00). (C) Annual global PS volume "
        "(2020–2026Q3; 2026 = 9 months) highlighting AUGTYRO (Nov 2023) and IBTROZI (Jun 2025) launch dynamics."
    ),
    "figures/fig4_ros1_structure_cnsmpo_protac.png": (
        "Figure 4. 15-Crystal Atomic Resistance/Selectivity Geometry (0.23–0.93 Å RMSD to 9QEK), Wager CNS-MPO "
        "Benchmarking, and RDKit-Validated ROS1 PROTAC Design Hypotheses. (A) Minimum heavy-atom distance to "
        "experimental 9QEK Arg2032 (G2032R solvent-front, x-axis) vs. 7VKO TRKA Tyr591 (hinge+1 gate vs. ROS1 Leu2028, "
        "y-axis) with kinase marker legend, isolating 9QEK zidesamtinib (3.34 Å Arg2032; 2.74 Å Tyr591) in the unique "
        "G2032R-active and TRK-sparing quadrant versus pan-TRK repotrectinib (7VKO/7VKN) and entrectinib (5KVT/5FTO). "
        "(B) Wager CNS-MPO vs. TPSA colored by BasN (pH 7.4) with all 14 molecules labeled, separating CNS-favorable "
        "macrocycles (MPO 4.07–5.22) from BBB-excluded peripheral PROTAC hypotheses (TPSA 175–208 Å², MPO 0.95–2.14). "
        "(C1–C4) PCA-horizontalized, high-contrast rdCoordGen 2D structures (0 crossings, 0 alerts; pastel Warhead "
        "blue, Linker amber, E3 Recruiter emerald) with explicit modern CIP stereochemistry and InChIKeys for four "
        "neutral (BasN = 0) CRBN and VHL design hypotheses."
    ),
}


def img_to_data_uri(rel_path: str) -> str:
    b64 = base64.b64encode((BASE_DIR / rel_path).read_bytes()).decode("ascii")
    return f"data:image/png;base64,{b64}"


def make_figure_html(rel_path: str, max_h_in: float) -> str:
    cap = FIGURE_CAPTIONS[rel_path]
    return (
        f'<figure class="pub-fig">\n'
        f'  <img src="{img_to_data_uri(rel_path)}" style="width:100%;max-height:{max_h_in}in;object-fit:contain;" alt="{cap[:60]}" />\n'
        f'  <figcaption>{cap}</figcaption>\n'
        f'</figure>\n'
    )


def inject_figures(html: str) -> str:
    reps = [
        (
            r"<p><em>\(See <strong>Figure 1</strong>, <a[^>]*>fig1_ros1_depmap_blindspot\.png</a>\.\)</em></p>",
            make_figure_html("figures/fig1_ros1_depmap_blindspot.png", 4.65),
        ),
        (
            r"<p><em>\(See <strong>Figure 2</strong>, <a[^>]*>fig2_ros1_transcriptomics_cellgemma\.png</a>\.\)</em></p>",
            make_figure_html("figures/fig2_ros1_transcriptomics_cellgemma.png", 5.05),
        ),
        (
            r"<p><em>\(See <strong>Figure 3</strong>, <a[^>]*>fig3_ros1_faers_pharmacovigilance\.png</a>\.\)</em></p>",
            make_figure_html("figures/fig3_ros1_faers_pharmacovigilance.png", 5.35),
        ),
        (
            r"<p><em>\(See <strong>Figure 4</strong>, <a[^>]*>fig4_ros1_structure_cnsmpo_protac\.png</a>\.\)</em></p>",
            make_figure_html("figures/fig4_ros1_structure_cnsmpo_protac.png", 6.85),
        ),
    ]
    for pat, rep in reps:
        html, n = re.subn(pat, rep, html)
        assert n == 1, f"Expected 1 match for {pat}, got {n}"
    return html


def rewrite_relative_links_to_github(html: str) -> str:
    def _repl(m: re.Match[str]) -> str:
        href = m.group(1).strip()
        if href.startswith(("http://", "https://", "mailto:", "#")):
            return f'href="{href}"'
        cleaned = href.lstrip("./")
        return f'href="{GITHUB_BLOB_BASE}{cleaned}"'

    return re.sub(r'href="([^"]+)"', _repl, html)


def apply_text_node_transforms(html: str) -> str:
    """Apply non-wrapping typographic guards strictly to HTML text nodes (never inside tags/attributes)."""
    parts = re.split(r"(<[^>]+>)", html)
    in_anchor = False
    for idx in range(len(parts)):
        tok = parts[idx]
        if tok.startswith("<"):
            tl = tok.lower()
            if tl.startswith("<a "):
                in_anchor = True
            elif tl.startswith("</a>"):
                in_anchor = False
            continue
        if in_anchor and ("http://" in tok or "https://" in tok or "orcid" in tok.lower()):
            continue
        # 1. Scientific notation: bind both sides of × (e.g., 4.41 × 10⁻⁹)
        tok = re.sub(r"(\d)\s*×\s*10", r"\1&nbsp;×&nbsp;10", tok)
        # 2. Keep PMID / Table / Figure labels bound to their numbers
        tok = re.sub(r"\b(PMID:|PMID|Table|Figure)\s+(\d+)", r"\1&nbsp;\2", tok)
        # 3. Keep ROR = / OR = bound across both sides of =
        tok = re.sub(r"\b(ROR|OR)\s*=\s*", r"\1&nbsp;=&nbsp;", tok)
        tok = re.sub(r"\b(ROR|OR)\s+(\d)", r"\1&nbsp;\2", tok)
        # 4. Keep units and sample sizes bound
        tok = re.sub(r"(\d)\s+(Å²|Å|Da|nM|µM|bp|kb|h\b)", r"\1&nbsp;\2", tok)
        tok = re.sub(r"\(N\s*=\s*(\d[\d,]*)\)", r"(N&nbsp;=&nbsp;\1)", tok)
        # 5. Keep Exon ranges (Ex 13–23) and numeric en-dash intervals (4.07–5.22, [1.20–4.11]) non-wrapping
        tok = re.sub(r"\b(Ex\s+\d+–\d+)\b", r'<span class="ci-nowrap">\1</span>', tok)
        tok = re.sub(r"(\[?\d+(?:\.\d+)?–\d+(?:\.\d+)?\]?)", r'<span class="ci-nowrap">\1</span>', tok)
        parts[idx] = tok
    return "".join(parts)


def postprocess_html(html: str) -> str:
    html = rewrite_relative_links_to_github(html)
    html = re.sub(r"(</h1>\s*)<p>", r'\1<p class="meta-block">', html, count=1)
    html = re.sub(r"<p>(<strong>Table \d+\.)", r'<p class="table-title">\1', html)
    html = re.sub(r"<p><em>(\*?Source:)", r'<p class="table-footnote"><em>\1', html)
    html = re.sub(r"(<h2>5\. Data &amp; Code Availability</h2>\s*)<p>", r'\1<p class="left-p">', html, count=1)
    html = re.sub(r'(<p class="left-p">.*?</p>\s*)<ul>', r'\1<ul class="data-list">', html, count=1, flags=re.DOTALL)
    html = re.sub(r"(<h2>6\. References</h2>\s*)<ol>", r'\1<ol class="refs-list">', html, count=1)

    idx = [0]

    def repl_tbl(_):
        idx[0] += 1
        return f'<table class="tbl tbl-{idx[0]}">'

    html = re.sub(r"<table>", repl_tbl, html)

    # Also keep "Table 4." or "Table 3" non-breaking even when bolded: <strong>Table 4</strong>
    html = re.sub(r"<strong>(Table|Figure)\s+(\d+[^<]*)</strong>", r"<strong>\1&nbsp;\2</strong>", html)
    html = apply_text_node_transforms(html)

    def wrap_short_code(m):
        inner = m.group(1)
        plain = re.sub(r"<[^>]+>", "", inner).replace("\u00a0", "").replace("&nbsp;", "")
        if len(plain) <= 30 and (
            " " not in plain
            or re.match(r"^(p\s*=|q\s*=|r\s*=|N\s*=|n\s*=|OR[\s&]|ROR[\s&]|PMID:|NCT|MW\s|cLogP|TPSA|BasN|HBD|DOI:|PDB:|Chronos|FFPM|a/N|c/N)", plain)
        ):
            return f'<code class="nowrap">{inner}</code>'
        return f"<code>{inner}</code>"

    html = re.sub(r"<code>(.*?)</code>", wrap_short_code, html)
    return html


CSS = """
@page {
  size: letter;
  margin: 0.44in 0.46in 0.48in 0.46in;
  @bottom-center {
    content: counter(page);
    font-family: -apple-system, BlinkMacSystemFont, "Helvetica Neue", Arial, sans-serif;
    font-size: 8pt;
    color: #64748b;
  }
}
* { box-sizing: border-box; }
body {
  font-family: -apple-system, BlinkMacSystemFont, "Helvetica Neue", "Segoe UI", Arial, sans-serif;
  font-size: 7.95pt;
  line-height: 1.30;
  color: #111827;
  margin: 0;
  padding: 0;
}
h1 {
  font-size: 12.2pt;
  line-height: 1.24;
  color: #0f172a;
  margin: 0 0 6pt 0;
  padding-bottom: 5pt;
  border-bottom: 1.5pt solid #1d4ed8;
}
h2 {
  font-size: 10.1pt;
  color: #0f172a;
  margin: 9pt 0 3.8pt 0;
  padding-bottom: 2pt;
  border-bottom: 0.75pt solid #cbd5e1;
  break-after: avoid;
  page-break-after: avoid;
}
h3 {
  font-size: 8.95pt;
  color: #1e3a8a;
  margin: 7.2pt 0 2.8pt 0;
  break-after: avoid;
  page-break-after: avoid;
}
h3 code, h2 code, h1 code {
  font-size: inherit;
  color: inherit;
  background: none;
  padding: 0;
  font-family: inherit;
  font-weight: inherit;
}
p { margin: 0 0 4.8pt 0; text-align: justify; hyphens: auto; }
p.meta-block { text-align: left; hyphens: none; line-height: 1.38; font-size: 8.05pt; }
p.left-p { text-align: left; hyphens: none; }
p.table-title { margin: 6.0pt 0 2.4pt 0; break-after: avoid; page-break-after: avoid; text-align: left; hyphens: none; }
p.table-footnote { font-size: 6.8pt; line-height: 1.24; color: #334155; text-align: left; hyphens: none; margin: -3.8pt 0 6.0pt 0; }
hr { border: none; border-top: 0.75pt solid #e2e8f0; margin: 6pt 0; }
ul, ol { margin: 2pt 0 4.5pt 0; padding-left: 14pt; }
li { margin-bottom: 2.2pt; text-align: justify; hyphens: auto; }
ul.data-list li { text-align: left; hyphens: none; font-size: 7.65pt; }
ol.refs-list { font-size: 6.25pt; line-height: 1.17; margin-top: 2pt; }
ol.refs-list li { margin-bottom: 1.05pt; text-align: left; hyphens: none; }
code {
  font-family: "SFMono-Regular", Menlo, Consolas, monospace;
  font-size: 6.8pt;
  background: #f1f5f9;
  padding: 0.25pt 1.3pt;
  border-radius: 2pt;
  color: #0f172a;
  overflow-wrap: anywhere;
  hyphens: none;
  -webkit-hyphens: none;
}
code.nowrap {
  white-space: nowrap;
  overflow-wrap: normal;
  hyphens: none;
}
span.ci-nowrap { white-space: nowrap; }
a { color: #1d4ed8; text-decoration: none; hyphens: none; }

table.tbl {
  width: 100%;
  border-collapse: collapse;
  margin: 2.6pt 0 5.6pt 0;
  font-size: 6.05pt;
  line-height: 1.20;
  table-layout: fixed;
}
table.tbl th {
  background: #f1f5f9;
  color: #0f172a;
  font-weight: 700;
  text-align: left;
  padding: 2.3pt 2.1pt;
  border-top: 1.1pt solid #334155;
  border-bottom: 0.8pt solid #475569;
  vertical-align: bottom;
  overflow-wrap: break-word;
  hyphens: none;
}
table.tbl th code { font-size: 5.75pt; }
table.tbl td {
  padding: 2.0pt 2.1pt;
  border-bottom: 0.5pt solid #cbd5e1;
  vertical-align: top;
  overflow-wrap: break-word;
  hyphens: none;
}
table.tbl tr { break-inside: avoid; page-break-inside: avoid; }
table.tbl tbody tr:nth-child(even) { background: #f8fafc; }
table.tbl td em { white-space: nowrap; }
table.tbl td code { font-size: 5.7pt; padding: 0.15pt 0.8pt; }

/* Table 1: DepMap 8 cols */
table.tbl-1 th:nth-child(1) { width: 13.5%; }
table.tbl-1 th:nth-child(2) { width: 12.0%; }
table.tbl-1 th:nth-child(3) { width: 16.0%; }
table.tbl-1 th:nth-child(4) { width: 11.5%; text-align: center; }
table.tbl-1 th:nth-child(5) { width: 9.5%; text-align: center; }
table.tbl-1 th:nth-child(6) { width: 10.0%; text-align: center; }
table.tbl-1 th:nth-child(7) { width: 7.5%; text-align: center; }
table.tbl-1 th:nth-child(8) { width: 20.0%; }
table.tbl-1 td:nth-child(4), table.tbl-1 td:nth-child(5), table.tbl-1 td:nth-child(6), table.tbl-1 td:nth-child(7) { text-align: center; }

/* Table 2: GEO + CellGemma 5 cols */
table.tbl-2 th:nth-child(1) { width: 23.0%; }
table.tbl-2 th:nth-child(2) { width: 13.0%; text-align: center; }
table.tbl-2 th:nth-child(3) { width: 12.5%; text-align: center; }
table.tbl-2 th:nth-child(4) { width: 12.5%; text-align: center; }
table.tbl-2 th:nth-child(5) { width: 39.0%; }
table.tbl-2 td:nth-child(2), table.tbl-2 td:nth-child(3), table.tbl-2 td:nth-child(4) { text-align: center; }

/* Table 3: FAERS + DailyMed 6 cols */
table.tbl-3 { font-size: 5.9pt; }
table.tbl-3 th:nth-child(1) { width: 21.5%; }
table.tbl-3 th:nth-child(2) { width: 11.5%; text-align: center; }
table.tbl-3 th:nth-child(3) { width: 11.5%; text-align: center; }
table.tbl-3 th:nth-child(4) { width: 13.5%; text-align: center; }
table.tbl-3 th:nth-child(5) { width: 8.5%; text-align: center; }
table.tbl-3 th:nth-child(6) { width: 33.5%; }
table.tbl-3 td:nth-child(2), table.tbl-3 td:nth-child(3), table.tbl-3 td:nth-child(4), table.tbl-3 td:nth-child(5) { text-align: center; }

/* Table 4: 15-PDB Structural Atlas 10 cols */
table.tbl-4 { font-size: 5.65pt; }
table.tbl-4 th, table.tbl-4 td { padding: 1.75pt 1.4pt; }
table.tbl-4 th:nth-child(1) { width: 11.5%; }
table.tbl-4 th:nth-child(2) { width: 11.0%; }
table.tbl-4 th:nth-child(3) { width: 12.0%; text-align: center; }
table.tbl-4 th:nth-child(4) { width: 6.2%; text-align: center; }
table.tbl-4 th:nth-child(5) { width: 7.2%; text-align: center; }
table.tbl-4 th:nth-child(6) { width: 7.2%; text-align: center; }
table.tbl-4 th:nth-child(7) { width: 7.2%; text-align: center; }
table.tbl-4 th:nth-child(8) { width: 14.2%; text-align: center; }
table.tbl-4 th:nth-child(9) { width: 9.5%; text-align: center; }
table.tbl-4 th:nth-child(10) { width: 14.0%; text-align: center; }
table.tbl-4 td:nth-child(3) { white-space: nowrap; }
table.tbl-4 td:nth-child(n+3) { text-align: center; }

/* Table 5: RDKit CNS-MPO & PROTACs 10 cols (unwrapped InChIKey >= 5.5pt!) */
table.tbl-5 { font-size: 5.65pt; }
table.tbl-5 th, table.tbl-5 td { padding: 1.75pt 1.4pt; }
table.tbl-5 td code { font-size: 5.55pt; padding: 0.1pt 0.6pt; }
table.tbl-5 th:nth-child(1) { width: 15.0%; }
table.tbl-5 th:nth-child(2) { width: 12.5%; }
table.tbl-5 th:nth-child(3) { width: 4.5%; text-align: center; }
table.tbl-5 th:nth-child(4) { width: 6.2%; text-align: center; }
table.tbl-5 th:nth-child(5) { width: 5.2%; text-align: center; }
table.tbl-5 th:nth-child(6) { width: 6.2%; text-align: center; }
table.tbl-5 th:nth-child(7) { width: 6.4%; text-align: center; }
table.tbl-5 th:nth-child(8) { width: 6.8%; text-align: center; }
table.tbl-5 th:nth-child(9) { width: 9.2%; text-align: center; }
table.tbl-5 th:nth-child(10) { width: 28.0%; }
table.tbl-5 td:nth-child(n+3):nth-child(-n+9) { text-align: center; }
table.tbl-5 td:nth-child(10) code { white-space: nowrap; font-size: 5.50pt; letter-spacing: -0.10pt; }

figure.pub-fig {
  margin: 4.2pt 0 5.6pt 0;
  padding: 3.5pt 4.5pt;
  border: 0.6pt solid #e2e8f0;
  border-radius: 3pt;
  background: #ffffff;
  text-align: center;
  break-inside: avoid;
  page-break-inside: avoid;
}
figure.pub-fig img { width: 100%; max-width: 100%; height: auto; display: block; margin: 0 auto 3.0pt auto; }
figure.pub-fig figcaption { font-size: 6.7pt; line-height: 1.23; color: #334155; text-align: left; hyphens: none; }
"""


def find_chrome() -> str:
    for c in CHROME_CANDIDATES:
        if c and Path(c).exists():
            return str(c)
    raise FileNotFoundError("Google Chrome / Chromium not found.")


def main() -> None:
    md_text = MD_PATH.read_text(encoding="utf-8")
    body = markdown.markdown(md_text, extensions=["tables", "fenced_code", "sane_lists"])
    body = inject_figures(body)
    body = postprocess_html(body)
    TMP_HTML.write_text(
        f'<!DOCTYPE html><html lang="en"><head><meta charset="utf-8" />'
        f'<meta name="author" content="Jacob M. Bailey" />'
        f"<title>ROS1 Translational Pharmacology Preprint</title><style>{CSS}</style></head>"
        f"<body>{body}</body></html>",
        encoding="utf-8",
    )
    cmd = [
        find_chrome(), "--headless=new", "--disable-gpu", "--no-sandbox",
        "--disable-background-networking", "--disable-component-update",
        "--disable-default-apps", "--disable-sync", "--no-first-run",
        "--disable-extensions", "--no-pdf-header-footer",
        f"--print-to-pdf={PDF_PATH}", TMP_HTML.as_uri(),
    ]
    res = subprocess.run(cmd, capture_output=True, text=True)
    if res.returncode != 0 or not PDF_PATH.exists():
        print(res.stdout, res.stderr, file=sys.stderr)
        sys.exit(1)

    import pymupdf
    doc = pymupdf.open(PDF_PATH)
    # Mandatory link hygiene verification: assert ZERO file:// or local home URIs exist anywhere in PDF!
    bad_prefixes = ("file://", "/" + "Users/", "/" + "home/", "/.cache/")
    bad_links: list[str] = []
    total_links = 0
    min_font_size = 999.0
    for pno in range(len(doc)):
        page = doc[pno]
        for lnk in page.get_links():
            uri = lnk.get("uri", "")
            if uri:
                total_links += 1
                if any(bp in uri for bp in bad_prefixes):
                    bad_links.append(f"p.{pno+1}: {uri}")
        for blk in page.get_text("dict").get("blocks", []):
            for ln in blk.get("lines", []):
                for sp in ln.get("spans", []):
                    if sp.get("text", "").strip():
                        min_font_size = min(min_font_size, float(sp["size"]))
    if bad_links:
        doc.close()
        raise RuntimeError(f"PDF link hygiene FAILED ({len(bad_links)} local URIs): {bad_links[:5]}")

    doc.set_metadata(
        {
            "title": PAPER_TITLE,
            "author": "Jacob M. Bailey (ORCID: 0009-0000-6433-5772)",
            "subject": "Translational Pharmacology of Oncogenic ROS1 (ENSG00000047936)",
            "keywords": "ROS1, zidesamtinib, taletrectinib, repotrectinib, entrectinib, crizotinib, lorlatinib, DepMap, GEO RNA-seq, FDA FAERS, PROTAC, G2032R, CNS-MPO",
        }
    )
    n_pages = len(doc)
    tmp_out = PDF_PATH.with_suffix(".tmp.pdf")
    doc.save(tmp_out, deflate=True, garbage=3)
    doc.close()
    tmp_out.replace(PDF_PATH)
    print(
        f"[PDF Build] Compiled {PDF_PATH.name} ({n_pages} pages, {PDF_PATH.stat().st_size:,} bytes, "
        f"{total_links} HTTPS links verified, 0 local URIs, min PDF text span = {min_font_size:.2f} pt)."
    )


if __name__ == "__main__":
    main()
