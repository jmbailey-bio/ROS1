#!/usr/bin/env python3
"""Module 3: Primary FDA FAERS QDE (2020Q1-2026Q3) & Verbatim 2026 DailyMed SPL Audit for ROS1 TKIs.

Streams all 27 quarterly FDA FAERS ASCII Quarterly Data Extract (QDE) ZIPs (2020Q1-2026Q3):
  - Exact FDA case-level deduplication (excluding every *DELET*.txt member across all 27
    quarters; retaining latest caseversion, then fda_dt, then primaryid).
  - Evaluates 7 ROS1-active TKIs: crizotinib (XALKORI), entrectinib (ROZLYTREK),
    repotrectinib (AUGTYRO), taletrectinib (IBTROZI / DOVBLERON / AB-106 / DS-6051b),
    lorlatinib (LORBRENA), ceritinib (ZYKADIA), and zidesamtinib (JIDEYTRO / NVL-520),
    excluding role_cod == 'DN' (Drug Not Administered).
  - Builds both Global_FAERS and an adjudicated NSCLC_Only cohort (explicitly excluding
    BRONCHOALVEOLAR LAVAGE and unambiguous competing primary malignancies while preserving
    benign concomitant indications and NSCLC metastatic-site codes), and parses
    INDI.indi_drug_seq alongside report-level indications to audit PS-sequence linkage.
  - Tests the headline translational contrast: TRK-mediated CNS/neurologic toxicity
    (dizziness/ataxia, dysgeusia, paresthesia, cognitive/mood, weight increase) for
    TRK-active repotrectinib & entrectinib versus TRK-sparing taletrectinib & crizotinib,
    including contemporaneous 2024-2026Q3 and 2025-2026Q3 calendar-window sensitivities to
    control for launch-era Weber reporting bias.
  - Computes strictly disjoint (0-overlap) active-comparator head-to-head ORs and co-reporting
    DDIs (ICI, QTc-prolonging co-meds, strong CYP3A4 inhibitors/inducers, and PPI negative
    control) with calendar-validated both-bounds THER date overlap forensics, full 95% CIs,
    and raw-float Benjamini-Hochberg FDR q-values.
  - Fetches & verifies verbatim 2026 NIH DailyMed FDA SPL XMLs (<versionNumber> == spl_version)
    for IBTROZI, AUGTYRO, ROZLYTREK, XALKORI, LORBRENA, and ZYKADIA.

100% portable: uses Path(__file__).resolve().parent and .cache/faers/ for offline determinism.
"""

from __future__ import annotations

import calendar
import datetime as dt
import json
import math
import re
import ssl
import time
import urllib.error
import urllib.parse
import urllib.request
import xml.etree.ElementTree as ET
import zipfile
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from scipy import stats

BASE_DIR = Path(__file__).resolve().parent
CACHE_DIR = BASE_DIR / ".cache" / "faers"
QDE_DIR = CACHE_DIR / "qde"
LABEL_DIR = CACHE_DIR / "labels"
QDE_DIR.mkdir(parents=True, exist_ok=True)
LABEL_DIR.mkdir(parents=True, exist_ok=True)

try:
    import certifi
    SSL_CTX = ssl.create_default_context(cafile=certifi.where())
except Exception:
    SSL_CTX = ssl.create_default_context()

QUARTERS = [
    f"{yr}q{q}"
    for yr in range(2020, 2027)
    for q in range(1, 5)
    if not (yr == 2026 and q > 3)
]

# Official FDA FAERS QDE download base
FDA_QDE_URL_TMPL = "https://fis.fda.gov/content/Exports/faers_ascii_{q}.zip"

# OpenFDA / DailyMed resilient fetch helper (explicit NOT_FOUND vs RuntimeError handling)
def fetch_api_json(url: str, cache_path: Path | None = None) -> dict[str, Any] | None:
    if cache_path is not None and cache_path.exists():
        return json.loads(cache_path.read_text(encoding="utf-8"))
    req = urllib.request.Request(url, headers={"User-Agent": "ROS1-Translational-Pharmacology/1.0"})
    try:
        with urllib.request.urlopen(req, context=SSL_CTX, timeout=45) as resp:
            obj = json.loads(resp.read().decode("utf-8"))
        if cache_path is not None:
            cache_path.write_text(json.dumps(obj, indent=2), encoding="utf-8")
        time.sleep(0.25)
        return obj
    except urllib.error.HTTPError as exc:
        body = exc.read().decode("utf-8", errors="replace")
        if exc.code == 404 and "NOT_FOUND" in body and "ENDPOINT_NOT_FOUND" not in body:
            return None
        raise RuntimeError(f"API HTTP {exc.code} for {url}: {body[:200]}") from exc


def ensure_qde_zip(q: str) -> Path:
    zp = QDE_DIR / f"faers_ascii_{q}.zip"
    if zp.exists() and zp.stat().st_size > 100_000:
        return zp
    url = FDA_QDE_URL_TMPL.format(q=q)
    req = urllib.request.Request(url, headers={"User-Agent": "ROS1-Translational-Pharmacology/1.0"})
    with urllib.request.urlopen(req, context=SSL_CTX, timeout=180) as resp:
        zp.write_bytes(resp.read())
    time.sleep(0.3)
    return zp


# ---------------------------------------------------------------------------
# Normalized drug matchers (Brand + Generic + Dev Code; DN excluded downstream)
# ---------------------------------------------------------------------------
ROS1_DRUG_PATTERNS: dict[str, re.Pattern[str]] = {
    "crizotinib": re.compile(r"\b(CRIZOTINIB|XALKORI|PF-?0?2341066)\b"),
    "entrectinib": re.compile(r"\b(ENTRECTINIB|ROZLYTREK|RXDX-?101|NMS-?E628)\b"),
    "repotrectinib": re.compile(r"\b(REPOTRECTINIB|AUGTYRO|TPX-?0005)\b"),
    "taletrectinib": re.compile(r"\b(TALETRECTINIB|IBTROZI|DOVBLERON|DS-?6051B?|AB-?106)\b"),
    "lorlatinib": re.compile(r"\b(LORLATINIB|LORBRENA|PF-?0?6463922)\b"),
    "ceritinib": re.compile(r"\b(CERITINIB|ZYKADIA|LDK-?378)\b"),
    "zidesamtinib": re.compile(r"\b(ZIDESAMTINIB|JIDEYTRO|NVL-?520)\b"),
}
DRUG_LIST = list(ROS1_DRUG_PATTERNS.keys())
DRUG_BIT = {d: (1 << i) for i, d in enumerate(DRUG_LIST)}

COMED_PATTERNS: dict[str, re.Pattern[str]] = {
    "ICI": re.compile(
        r"\b(PEMBROLIZUMAB|KEYTRUDA|NIVOLUMAB|OPDIVO|ATEZOLIZUMAB|TECENTRIQ|"
        r"DURVALUMAB|IMFINZI|IPILIMUMAB|YERVOY|CEMIPLIMAB|LIBTAYO|TREMELIMUMAB|"
        r"IMJUDO|AVELUMAB|BAVENCIO|SINTILIMAB|CAMRELIZUMAB|TISLELIZUMAB|TORIPALIMAB)\b"
    ),
    "QTc_Drug": re.compile(
        r"\b(ONDANSETRON|ZOFRAN|AMIODARONE|CORDARONE|SOTALOL|DOFETILIDE|HALOPERIDOL|"
        r"QUETIAPINE|SEROQUEL|CITALOPRAM|ESCITALOPRAM|LEXAPRO|CLARITHROMYCIN|"
        r"AZITHROMYCIN|LEVOFLOXACIN|MOXIFLOXACIN|CIPROFLOXACIN|FLUCONAZOLE|"
        r"VORICONAZOLE|POSACONAZOLE|DOMPERIDONE|METHADONE|HYDROXYCHLOROQUINE)\b"
    ),
    "Strong_CYP3A_Inhib": re.compile(
        r"\b(KETOCONAZOLE|ITRACONAZOLE|POSACONAZOLE|VORICONAZOLE|CLARITHROMYCIN|"
        r"RITONAVIR|COBICISTAT|PAXLOVID|NIRMATRELVIR|NEFAZODONE|TELITHROMYCIN)\b"
    ),
    "Strong_CYP3A_Induc": re.compile(
        r"\b(RIFAMPIN|RIFAMPICIN|PHENYTOIN|CARBAMAZEPINE|PHENOBARBITAL|"
        r"ENZALUTAMIDE|APALUTAMIDE|MITOTANE|ST\.?\s*JOHN'?S\s*WORT|HYPERICUM)\b"
    ),
    "PPI_NegCtrl": re.compile(
        r"\b(OMEPRAZOLE|PRILOSEC|PANTOPRAZOLE|PROTONIX|ESOMEPRAZOLE|NEXIUM|"
        r"LANSOPRAZOLE|PREVACID|RABEPRAZOLE|DEXLANSOPRAZOLE)\b"
    ),
}
COMED_LIST = list(COMED_PATTERNS.keys())
COMED_BIT = {c: (1 << i) for i, c in enumerate(COMED_LIST)}

# ---------------------------------------------------------------------------
# Adjudicated NSCLC_Only indication filters
# ---------------------------------------------------------------------------
NSCLC_INCLUDE_RE = re.compile(
    r"(NON-SMALL CELL LUNG|LUNG ADENOCARCINOMA|ADENOCARCINOMA OF LUNG|"
    r"LUNG NEOPLASM MALIGNANT|LUNG CANCER|SQUAMOUS CELL CARCINOMA OF LUNG|"
    r"LARGE CELL LUNG|BRONCHOGENIC CARCINOMA|LUNG CARCINOMA|NSCLC|"
    r"ROS1[\-\s]*POSITIVE.*LUNG|ALK[\-\s]*POSITIVE.*LUNG|BRONCHIOLOALVEOLAR CARCINOMA)"
)
NSCLC_FALSE_POS_RE = re.compile(
    r"(BRONCHOALVEOLAR LAVAGE|SMALL CELL LUNG|LUNG TRANSPLANT|METASTASES TO LUNG|"
    r"LUNG METASTAS|SECONDARY MALIGNANT NEOPLASM OF LUNG)"
)
COMPETING_PRIMARY_RE = re.compile(
    r"(BREAST CANCER|BREAST NEOPLASM|INVASIVE DUCTAL|INVASIVE LOBULAR|"
    r"PROSTATE CANCER|PROSTATIC|COLON CANCER|COLORECTAL|RECTAL CANCER|RECTAL NEOPLASM|"
    r"MELANOMA|LEUKAEMIA|LEUKEMIA|LYMPHOMA|MYELOMA|MYELODYSPLASTIC|MYELOFIBROSIS|"
    r"RENAL CELL|KIDNEY CANCER|PANCREATIC|GASTRIC CANCER|STOMACH CANCER|"
    r"HEPATOCELLULAR|CHOLANGIOCARCINOMA|GALLBLADDER CANCER|BILIARY|"
    r"THYROID CANCER|THYROID NEOPLASM|MEDULLARY THYROID|PAPILLARY THYROID|"
    r"OVARIAN CANCER|OVARIAN NEOPLASM|ENDOMETRIAL|UTERINE CANCER|CERVICAL CANCER|"
    r"BLADDER CANCER|UROTHELIAL|SARCOMA|NEUROBLASTOMA|GLIOBLASTOMA|GLIOMA|"
    r"ASTROCYTOMA|MENINGIOMA|MEDULLOBLASTOMA|OLIGODENDROGLIOMA|"
    r"SALIVARY GLAND|PAROTID|INFLAMMATORY MYOFIBROBLASTIC|MESOTHELIOMA|"
    r"OESOPHAGEAL|ESOPHAGEAL|HEAD AND NECK|OROPHARYNGEAL|NASOPHARYNGEAL|LARYNGEAL|"
    r"TESTICULAR|THYMOMA|MERKEL CELL|BASAL CELL CARCINOMA|SKIN CANCER|"
    r"SMALL CELL LUNG|GASTROINTESTINAL STROMAL|PHEOCHROMOCYTOMA|NEUROENDOCRINE TUMOUR|"
    r"NEUROENDOCRINE CARCINOMA|CARCINOID)"
)

# ---------------------------------------------------------------------------
# 15 Clinically Anchored MedDRA PT Clusters (upper-case exact / substring rules)
# ---------------------------------------------------------------------------
DIZZINESS_ATAXIA_PTS = {
    "DIZZINESS", "DIZZINESS POSTURAL", "DIZZINESS EXERTIONAL", "VERTIGO",
    "VERTIGO POSITIONAL", "ATAXIA", "BALANCE DISORDER", "GAIT DISTURBANCE",
    "COORDINATION ABNORMAL", "CEREBELLAR SYNDROME", "FALL", "PRESYNCOPE",
}
DYSGEUSIA_PTS = {"DYSGEUSIA", "AGEUSIA", "HYPOGEUSIA", "TASTE DISORDER", "HYPERGEUSIA"}
PARESTHESIA_PTS = {
    "PARAESTHESIA", "PARESTHESIA", "PERIPHERAL SENSORY NEUROPATHY",
    "NEUROPATHY PERIPHERAL", "HYPOAESTHESIA", "HYPOESTHESIA", "DYSAESTHESIA",
    "POLYNEUROPATHY", "SENSORY DISTURBANCE", "PARAESTHESIA ORAL", "BURNING SENSATION",
}
COGNITIVE_MOOD_PTS = {
    "COGNITIVE DISORDER", "MEMORY IMPAIRMENT", "AMNESIA", "CONFUSIONAL STATE",
    "MENTAL STATUS CHANGES", "HALLUCINATION", "HALLUCINATION, VISUAL",
    "HALLUCINATION, AUDITORY", "SPEECH DISORDER", "DYSARTHRIA", "APHASIA",
    "DISTURBANCE IN ATTENTION", "SOMNOLENCE", "DELIRIUM", "DEPRESSION",
    "MOOD ALTERED", "MOOD SWINGS", "ANXIETY", "IRRITABILITY", "INSOMNIA",
    "SLEEP DISORDER", "PSYCHOTIC DISORDER", "DELUSION", "AGITATION",
    "MENTAL IMPAIRMENT", "THINKING ABNORMAL", "DISORIENTATION",
}
WEIGHT_INCREASE_PTS = {"WEIGHT INCREASED", "INCREASED APPETITE", "HYPERPHAGIA", "OBESITY"}
TRK_CNS_COMPOSITE_PTS = (
    DIZZINESS_ATAXIA_PTS | DYSGEUSIA_PTS | PARESTHESIA_PTS | COGNITIVE_MOOD_PTS | WEIGHT_INCREASE_PTS
)
HEPATO_PTS = {
    "ALANINE AMINOTRANSFERASE INCREASED", "ASPARTATE AMINOTRANSFERASE INCREASED",
    "TRANSAMINASES INCREASED", "HEPATIC ENZYME INCREASED", "LIVER FUNCTION TEST INCREASED",
    "LIVER FUNCTION TEST ABNORMAL", "HEPATIC FUNCTION ABNORMAL", "HEPATOTOXICITY",
    "DRUG-INDUCED LIVER INJURY", "LIVER INJURY", "HEPATITIS", "HEPATITIS ACUTE",
    "HEPATITIS FULMINANT", "HEPATIC FAILURE", "ACUTE HEPATIC FAILURE",
    "BLOOD BILIRUBIN INCREASED", "HYPERBILIRUBINAEMIA", "JAUNDICE",
    "GAMMA-GLUTAMYLTRANSFERASE INCREASED", "HEPATOCELLULAR INJURY",
}
QTC_BRADY_PTS = {
    "ELECTROCARDIOGRAM QT PROLONGED", "LONG QT SYNDROME", "TORSADE DE POINTES",
    "BRADYCARDIA", "SINUS BRADYCARDIA", "HEART RATE DECREASED",
    "ATRIOVENTRICULAR BLOCK", "ATRIOVENTRICULAR BLOCK COMPLETE",
    "ATRIOVENTRICULAR BLOCK SECOND DEGREE", "ATRIOVENTRICULAR BLOCK FIRST DEGREE",
    "SYNCOPE", "VENTRICULAR TACHYCARDIA", "VENTRICULAR FIBRILLATION", "CARDIAC ARREST",
}
CHF_PTS = {
    "CARDIAC FAILURE", "CARDIAC FAILURE CONGESTIVE", "CARDIAC FAILURE ACUTE",
    "CARDIAC FAILURE CHRONIC", "LEFT VENTRICULAR DYSFUNCTION",
    "EJECTION FRACTION DECREASED", "CARDIOMYOPATHY", "CARDIOGENIC SHOCK",
    "PULMONARY OEDEMA", "ACUTE PULMONARY OEDEMA", "VENTRICULAR DYSFUNCTION",
}
ILD_PTS = {
    "INTERSTITIAL LUNG DISEASE", "PNEUMONITIS", "PULMONARY FIBROSIS",
    "ORGANISING PNEUMONIA", "ACUTE INTERSTITIAL PNEUMONITIS", "LUNG INFILTRATION",
    "ALVEOLITIS", "IDIOPATHIC INTERSTITIAL PNEUMONIA", "RADIATION PNEUMONITIS",
    "EOSINOPHILIC PNEUMONIA", "DIFFUSE ALVEOLAR DAMAGE",
}
FRACTURE_RE = re.compile(r"\b(FRACTURE|OSTEOPOROSIS|OSTEOPENIA)\b")
HYPERURICEMIA_PTS = {"HYPERURICAEMIA", "HYPERURICEMIA", "BLOOD URIC ACID INCREASED", "GOUT", "GOUTY ARTHRITIS"}
VISUAL_PTS = {
    "VISION BLURRED", "VISUAL IMPAIRMENT", "PHOTOPSIA", "DIPLOPIA",
    "VITREOUS FLOATERS", "VISUAL FIELD DEFECT", "VISUAL ACUITY REDUCED",
    "BLINDNESS", "BLINDNESS TRANSIENT", "PHOTOPHOBIA", "OPTIC NEUROPATHY",
    "CHROMATOPSIA", "VISUAL BRIGHTNESS", "HALO VISION", "VISUAL DISTURBANCE",
}
HYPERLIPIDEMIA_PTS = {
    "HYPERCHOLESTEROLAEMIA", "HYPERCHOLESTEROLEMIA", "HYPERTRIGLYCERIDAEMIA",
    "HYPERTRIGLYCERIDEMIA", "HYPERLIPIDAEMIA", "HYPERLIPIDEMIA",
    "DYSLIPIDAEMIA", "DYSLIPIDEMIA", "BLOOD CHOLESTEROL INCREASED",
    "BLOOD TRIGLYCERIDES INCREASED", "LOW DENSITY LIPOPROTEIN INCREASED",
}
MYALGIA_CPK_PTS = {
    "MYALGIA", "BLOOD CREATINE PHOSPHOKINASE INCREASED", "RHABDOMYOLYSIS",
    "MUSCULAR WEAKNESS", "MYOPATHY", "MYOSITIS", "MUSCLE SPASMS",
}

AE_CLUSTERS = [
    "TRK_CNS_Neuro_Composite",
    "Dizziness_Ataxia_Balance",
    "Dysgeusia_Taste",
    "Paresthesia_Neuropathy",
    "Cognitive_Mood_CNS",
    "Weight_Increase",
    "Hepatotoxicity_LFT",
    "QTc_Bradycardia_Cardiac",
    "Congestive_Heart_Failure",
    "ILD_Pneumonitis",
    "Skeletal_Fractures",
    "Hyperuricemia_Gout",
    "Visual_Disorders",
    "Hyperlipidemia_Metabolic",
    "Myalgia_CPK",
]
AE_BIT = {ae: (1 << i) for i, ae in enumerate(AE_CLUSTERS)}


def pt_to_ae_mask(pt_u: str) -> int:
    m = 0
    if pt_u in TRK_CNS_COMPOSITE_PTS:
        m |= AE_BIT["TRK_CNS_Neuro_Composite"]
    if pt_u in DIZZINESS_ATAXIA_PTS:
        m |= AE_BIT["Dizziness_Ataxia_Balance"]
    if pt_u in DYSGEUSIA_PTS:
        m |= AE_BIT["Dysgeusia_Taste"]
    if pt_u in PARESTHESIA_PTS:
        m |= AE_BIT["Paresthesia_Neuropathy"]
    if pt_u in COGNITIVE_MOOD_PTS:
        m |= AE_BIT["Cognitive_Mood_CNS"]
    if pt_u in WEIGHT_INCREASE_PTS:
        m |= AE_BIT["Weight_Increase"]
    if pt_u in HEPATO_PTS:
        m |= AE_BIT["Hepatotoxicity_LFT"]
    if pt_u in QTC_BRADY_PTS:
        m |= AE_BIT["QTc_Bradycardia_Cardiac"]
    if pt_u in CHF_PTS:
        m |= AE_BIT["Congestive_Heart_Failure"]
    if pt_u in ILD_PTS:
        m |= AE_BIT["ILD_Pneumonitis"]
    if FRACTURE_RE.search(pt_u):
        m |= AE_BIT["Skeletal_Fractures"]
    if pt_u in HYPERURICEMIA_PTS:
        m |= AE_BIT["Hyperuricemia_Gout"]
    if pt_u in VISUAL_PTS:
        m |= AE_BIT["Visual_Disorders"]
    if pt_u in HYPERLIPIDEMIA_PTS:
        m |= AE_BIT["Hyperlipidemia_Metabolic"]
    if pt_u in MYALGIA_CPK_PTS:
        m |= AE_BIT["Myalgia_CPK"]
    return m


def find_zip_member(zf: zipfile.ZipFile, prefix: str) -> str | None:
    pu = prefix.upper()
    for name in zf.namelist():
        base = Path(name).name.upper()
        if base.startswith(pu) and base.endswith(".TXT"):
            return name
    return None


def find_delete_members(zf: zipfile.ZipFile) -> list[str]:
    """Match every FDA quarterly deleted-case file across 2020Q1-2026Q3 naming conventions
    (e.g., DELETED/ADR20Q1DeletedCases.txt, Deleted/20Q4DeletedCases.txt, Deleted/DELETE21Q4.txt).
    """
    return [
        name
        for name in zf.namelist()
        if "DELET" in name.upper() and name.upper().endswith(".TXT")
    ]


def parse_age_years(age_str: str, cod: str) -> float | None:
    try:
        val = float(age_str)
    except Exception:
        return None
    if val < 0 or val > 120 and cod in ("YR", ""):
        return None
    c = cod.upper().strip()
    if c == "YR":
        return val if 0 <= val <= 120 else None
    if c == "MON":
        return val / 12.0 if 0 <= val <= 1440 else None
    if c == "WK":
        return val / 52.1775 if 0 <= val <= 6260 else None
    if c == "DY":
        return val / 365.25 if 0 <= val <= 43830 else None
    if c == "DEC":
        return val * 10.0 if 0 <= val <= 12 else None
    return None


def parse_valid_yyyymmdd(s: str) -> dt.date | None:
    s = s.strip()
    if len(s) != 8 or not s.isdigit():
        return None
    y, m, d = int(s[0:4]), int(s[4:6]), int(s[6:8])
    if y < 1990 or y > 2027 or m < 1 or m > 12:
        return None
    max_d = calendar.monthrange(y, m)[1]
    if d < 1 or d > max_d:
        return None
    return dt.date(y, m, d)


def compute_2x2_metrics(a: int, b: int, c: int, d: int) -> dict[str, Any]:
    """Exact Fisher two-sided p-value + ROR/PRR (with Haldane-Anscombe 0.5 only when a cell==0) + IC025."""
    n = a + b + c + d
    if n == 0 or (a + b) == 0 or (c + d) == 0:
        return {
            "a": a, "b": b, "c": c, "d": d,
            "pct_exposed": np.nan, "pct_comparator": np.nan,
            "ror": np.nan, "ror_ci_low": np.nan, "ror_ci_high": np.nan,
            "prr": np.nan, "ic": np.nan, "ic025": np.nan, "fisher_p": np.nan,
        }
    pct_e = 100.0 * a / (a + b)
    pct_c = 100.0 * c / (c + d)
    if a == 0 or b == 0 or c == 0 or d == 0:
        aa, bb, cc, dd = a + 0.5, b + 0.5, c + 0.5, d + 0.5
    else:
        aa, bb, cc, dd = float(a), float(b), float(c), float(d)
    ror = (aa * dd) / (bb * cc)
    se = math.sqrt(1.0 / aa + 1.0 / bb + 1.0 / cc + 1.0 / dd)
    ci_lo = math.exp(math.log(ror) - 1.959963984540054 * se)
    ci_hi = math.exp(math.log(ror) + 1.959963984540054 * se)
    prr = (aa / (aa + bb)) / (cc / (cc + dd))
    # WHO-UMC Information Component (Bate / Noren shrinkage IC & IC025)
    n11 = float(a)
    e11 = float(a + b) * float(a + c) / float(n)
    ic = math.log2((n11 + 0.5) / (e11 + 0.5))
    ic025 = ic - 3.3 * ((n11 + 0.5) ** -0.5) - 2.0 * ((n11 + 0.5) ** -1.5)
    _, fp = stats.fisher_exact([[a, b], [c, d]], alternative="two-sided")
    return {
        "a": a, "b": b, "c": c, "d": d,
        "pct_exposed": round(pct_e, 3),
        "pct_comparator": round(pct_c, 3),
        "ror": round(ror, 4),
        "ror_ci_low": round(ci_lo, 4),
        "ror_ci_high": round(ci_hi, 4),
        "prr": round(prr, 4),
        "ic": round(ic, 4),
        "ic025": round(ic025, 4),
        "fisher_p": float(fp),
    }


def bh_fdr(pvals: list[float]) -> list[float]:
    arr = np.asarray(pvals, dtype=float)
    out = np.full(len(arr), np.nan)
    valid = np.where(~np.isnan(arr))[0]
    if len(valid) == 0:
        return out.tolist()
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
    return out.tolist()


# ---------------------------------------------------------------------------
# Verbatim 2026 NIH DailyMed FDA SPL XML Audit
# ---------------------------------------------------------------------------
DAILYMED_TARGETS = [
    ("zidesamtinib", "JIDEYTRO", "3760e421-b523-4d9b-e063-6394a90ab94b"),
    ("taletrectinib", "IBTROZI", "51ac8e52-3269-4102-8dc8-dba22d82128c"),
    ("repotrectinib", "AUGTYRO", "fb526827-40ba-4462-94cf-179ae3b0cb8a"),
    ("entrectinib", "ROZLYTREK", "c7c71b0c-2549-4495-86b6-c2807fa54908"),
    ("crizotinib", "XALKORI", "2a51b0de-47d6-455e-a94c-d2c737b04ff7"),
    ("lorlatinib", "LORBRENA", "2b34d62d-e02a-4af3-bc0d-1571dd4ee76d"),
    ("ceritinib", "ZYKADIA", "fff5d805-4ffd-4e8e-8e63-6f129697563e"),
]


def audit_dailymed_labels() -> pd.DataFrame:
    rows: list[dict[str, Any]] = []
    ns = {"hl7": "urn:hl7-org:v3"}
    for generic, brand, setid in DAILYMED_TARGETS:
        meta_path = LABEL_DIR / f"{brand}_spl_meta.json"
        xml_path = LABEL_DIR / f"{brand}_{setid}.xml"
        meta_url = f"https://dailymed.nlm.nih.gov/dailymed/services/v2/spls.json?setid={setid}"
        meta = fetch_api_json(meta_url, meta_path)
        assert meta is not None and meta.get("data"), f"Missing DailyMed metadata for {brand}"
        rec = meta["data"][0]
        api_ver = str(rec.get("spl_version", ""))
        pub_date = str(rec.get("published_date", ""))

        if not xml_path.exists() or xml_path.stat().st_size < 1000:
            xml_url = f"https://dailymed.nlm.nih.gov/dailymed/services/v2/spls/{setid}.xml"
            req = urllib.request.Request(xml_url, headers={"User-Agent": "ROS1-Translational-Pharmacology/1.0"})
            with urllib.request.urlopen(req, context=SSL_CTX, timeout=60) as resp:
                xml_path.write_bytes(resp.read())
            time.sleep(0.25)

        root = ET.fromstring(xml_path.read_bytes())
        vn_el = root.find("hl7:versionNumber", ns)
        xml_ver = vn_el.attrib.get("value", "") if vn_el is not None else ""
        assert xml_ver == api_ver, f"{brand} XML versionNumber ({xml_ver}) != API spl_version ({api_ver})"

        eff_el = root.find("hl7:effectiveTime", ns)
        eff_time = eff_el.attrib.get("value", "") if eff_el is not None else ""

        # Extract Boxed Warning (LOINC 34066-1) and Warnings & Precautions (LOINC 43685-7)
        boxed_titles: list[str] = []
        warn_titles: list[str] = []
        cns_mentioned = False
        hepato_mentioned = False
        qtc_mentioned = False
        chf_mentioned = False
        ild_mentioned = False
        fracture_mentioned = False
        hyperuric_mentioned = False
        visual_mentioned = False
        hyperlip_mentioned = False
        myalgia_mentioned = False
        cyp3a_induc_ci = False

        for sec in root.findall(".//hl7:section", ns):
            code_el = sec.find("hl7:code", ns)
            code_val = code_el.attrib.get("code", "") if code_el is not None else ""
            if code_val == "34066-1":
                txt = " ".join(" ".join(sec.itertext()).split())
                boxed_titles.append(txt[:260])
            elif code_val == "43685-7":
                # Collect subsection titles (5.1, 5.2, ...)
                for sub in sec.findall(".//hl7:section", ns):
                    t_el = sub.find("hl7:title", ns)
                    if t_el is not None:
                        tt = " ".join(" ".join(t_el.itertext()).split())
                        if tt and tt not in warn_titles:
                            warn_titles.append(tt)
                full_w = " ".join(" ".join(sec.itertext()).split()).upper()
                cns_mentioned = any(k in full_w for k in ["CENTRAL NERVOUS SYSTEM", "CNS EFFECTS", "DIZZINESS", "COGNITIVE"])
                hepato_mentioned = any(k in full_w for k in ["HEPATOTOXICITY", "TRANSAMINASE", "DRUG-INDUCED LIVER"])
                qtc_mentioned = any(k in full_w for k in ["QT INTERVAL PROLONGATION", "QTC INTERVAL PROLONGATION", "QT PROLONGATION", "BRADYCARDIA", "ATRIOVENTRICULAR BLOCK"])
                chf_mentioned = any(k in full_w for k in ["CONGESTIVE HEART FAILURE", "CARDIAC FAILURE"])
                ild_mentioned = any(k in full_w for k in ["INTERSTITIAL LUNG DISEASE", "PNEUMONITIS"])
                fracture_mentioned = "SKELETAL FRACTURES" in full_w
                hyperuric_mentioned = "HYPERURICEMIA" in full_w
                visual_mentioned = any(k in full_w for k in ["VISION DISORDERS", "VISUAL LOSS", "VISUAL EFFECTS"])
                hyperlip_mentioned = "HYPERLIPIDEMIA" in full_w
                myalgia_mentioned = any(k in full_w for k in ["MYALGIA", "CREATINE PHOSPHOKINASE"])
                cyp3a_induc_ci = "STRONG CYP3A INDUCERS" in full_w and "HEPATOTOXICITY" in full_w

        rows.append({
            "generic_name": generic,
            "brand_name": brand,
            "dailymed_setid": setid,
            "spl_version_verified": xml_ver,
            "published_date": pub_date,
            "effective_time": eff_time,
            "has_boxed_warning": bool(boxed_titles),
            "boxed_warning_excerpt": "; ".join(boxed_titles)[:240],
            "section5_warning_subsections": " | ".join(warn_titles),
            "warn_cns": cns_mentioned,
            "warn_hepatotoxicity": hepato_mentioned,
            "warn_qtc_brady_av": qtc_mentioned,
            "warn_chf": chf_mentioned,
            "warn_ild": ild_mentioned,
            "warn_skeletal_fractures": fracture_mentioned,
            "warn_hyperuricemia": hyperuric_mentioned,
            "warn_visual": visual_mentioned,
            "warn_hyperlipidemia": hyperlip_mentioned,
            "warn_myalgia_cpk": myalgia_mentioned,
            "warn_cyp3a_inducer_hepato": cyp3a_induc_ci,
        })
    df = pd.DataFrame(rows)
    df.to_csv(BASE_DIR / "faers_ros1_label_audit.csv", index=False)
    return df


def main() -> None:
    t0 = time.time()
    # 0. Audit verbatim 2026 NIH DailyMed FDA SPL XMLs first
    label_df = audit_dailymed_labels()
    print(f"[Labels] Verified {len(label_df)} 2026 DailyMed FDA SPL XMLs (<versionNumber> matched).")

    # Ensure all 27 QDE ZIPs are cached
    zip_paths = [(q, ensure_qde_zip(q)) for q in QUARTERS]

    # -----------------------------------------------------------------------
    # PASS 1: Deduplicate across all 27 QDEs using DEMO + every *DELET*.txt
    # -----------------------------------------------------------------------
    deleted_cases: set[str] = set()
    delete_members_loaded: list[str] = []
    # caseid -> (caseversion_int, fda_dt_int, pid_int, year_int, age_yrs_or_None, sex_str)
    best_case: dict[str, tuple[int, int, int, int, float | None, str]] = {}

    for q, zp in zip_paths:
        q_year = int(q[:4])
        with zipfile.ZipFile(zp, "r") as zf:
            for del_mem in find_delete_members(zf):
                delete_members_loaded.append(f"{zp.name}:{del_mem}")
                with zf.open(del_mem) as f:
                    for raw_line in f:
                        cid = raw_line.decode("utf-8", errors="replace").strip()
                        if cid and cid.isdigit():
                            deleted_cases.add(cid)

            demo_mem = find_zip_member(zf, "DEMO")
            assert demo_mem is not None, f"Missing DEMO in {zp.name}"
            with zf.open(demo_mem) as f:
                header = f.readline().decode("utf-8", errors="replace").strip().lower().split("$")
                idx_pid = header.index("primaryid")
                idx_cid = header.index("caseid")
                idx_ver = header.index("caseversion")
                idx_fda = header.index("fda_dt")
                idx_age = header.index("age")
                idx_acod = header.index("age_cod")
                idx_sex = header.index("sex") if "sex" in header else header.index("gndr_cod")
                for raw_line in f:
                    parts = raw_line.decode("utf-8", errors="replace").rstrip("\r\n").split("$")
                    if len(parts) <= max(idx_pid, idx_cid, idx_ver, idx_fda, idx_sex):
                        continue
                    cid = parts[idx_cid]
                    try:
                        pid = int(parts[idx_pid])
                        ver = int(parts[idx_ver]) if parts[idx_ver].isdigit() else 0
                        fdt = int(parts[idx_fda][:8]) if len(parts[idx_fda]) >= 8 and parts[idx_fda][:8].isdigit() else 0
                    except Exception:
                        continue
                    prev = best_case.get(cid)
                    if prev is None or (ver, fdt, pid) > (prev[0], prev[1], prev[2]):
                        yr = int(str(fdt)[:4]) if fdt >= 20000101 else q_year
                        if yr < 2020 or yr > 2026:
                            yr = q_year
                        age_y = parse_age_years(parts[idx_age], parts[idx_acod]) if len(parts) > idx_acod else None
                        sex = parts[idx_sex].strip().upper()
                        best_case[cid] = (ver, fdt, pid, yr, age_y, sex)

    # Remove FDA-deleted cases and build winning primaryid index (dense integer indices!)
    n_deleted_removed = 0
    for cid in deleted_cases:
        if best_case.pop(cid, None) is not None:
            n_deleted_removed += 1

    n_cases = len(best_case)
    pid_to_idx: dict[int, int] = {}
    case_year = np.zeros(n_cases, dtype=np.int16)
    case_age = np.full(n_cases, np.nan, dtype=np.float32)
    case_sex = np.zeros(n_cases, dtype=np.int8)  # 1=F, 2=M, 0=Other/Unk

    for idx, rec in enumerate(best_case.values()):
        pid_to_idx[rec[2]] = idx
        case_year[idx] = rec[3]
        if rec[4] is not None:
            case_age[idx] = rec[4]
        if rec[5] == "F":
            case_sex[idx] = 1
        elif rec[5] == "M":
            case_sex[idx] = 2
    del best_case
    print(
        f"[Pass 1] Deduplicated {n_cases:,} unique undeleted FAERS cases across {len(QUARTERS)} quarters "
        f"(purged {n_deleted_removed:,} FDA-deleted cases from {len(deleted_cases):,} catalog IDs across "
        f"{len(delete_members_loaded)} *DELET*.txt files; {time.time()-t0:.1f}s)."
    )

    # Dense numpy bitmask arrays for all ~9.78M cases (tiny memory: ~80 MB total!)
    ps_drug_mask = np.zeros(n_cases, dtype=np.uint16)
    any_drug_mask = np.zeros(n_cases, dtype=np.uint16)
    comed_mask = np.zeros(n_cases, dtype=np.uint16)
    ae_mask = np.zeros(n_cases, dtype=np.uint32)
    outc_mask = np.zeros(n_cases, dtype=np.uint8)  # bit0=DE, bit1=HO
    has_nsclc_indi = np.zeros(n_cases, dtype=np.bool_)
    has_ps_linked_nsclc_indi = np.zeros(n_cases, dtype=np.bool_)
    has_ros1_ps_linked_nsclc_indi = np.zeros(n_cases, dtype=np.bool_)
    has_competing_prim = np.zeros(n_cases, dtype=np.bool_)

    # Track drug_seq per ROS1-TKI case for strict calendar-validated THER date overlap & INDI linkage forensics
    # pid_idx -> set[drug_seq]
    ros1_drug_seqs: dict[int, set[str]] = defaultdict(set)
    ros1_ps_drug_seqs: dict[int, set[str]] = defaultdict(set)
    comed_drug_seqs: dict[int, dict[str, set[str]]] = defaultdict(lambda: defaultdict(set))
    nsclc_indi_counter: Counter[str] = Counter()
    nsclc_ps_linked_indi_counter: Counter[str] = Counter()

    # O(1) string memoization caches (huge speedup: ~80k unique strings vs 120M rows!)
    indi_cache: dict[str, tuple[bool, bool]] = {}
    drug_cache: dict[str, tuple[int, int]] = {}
    reac_cache: dict[str, int] = {}

    def classify_indi(ipt: str) -> tuple[bool, bool]:
        hit = indi_cache.get(ipt)
        if hit is not None:
            return hit
        is_comp = bool(COMPETING_PRIMARY_RE.search(ipt))
        is_ns = bool(NSCLC_INCLUDE_RE.search(ipt) and not NSCLC_FALSE_POS_RE.search(ipt))
        res = (is_ns, is_comp)
        indi_cache[ipt] = res
        return res

    def classify_drug(dtxt: str) -> tuple[int, int]:
        hit = drug_cache.get(dtxt)
        if hit is not None:
            return hit
        r_bits = 0
        for dname, pat in ROS1_DRUG_PATTERNS.items():
            if pat.search(dtxt):
                r_bits |= DRUG_BIT[dname]
        c_bits = 0
        for cname, pat in COMED_PATTERNS.items():
            if pat.search(dtxt):
                c_bits |= COMED_BIT[cname]
        res = (r_bits, c_bits)
        drug_cache[dtxt] = res
        return res

    # -----------------------------------------------------------------------
    # PASS 2: Stream DRUG (first to capture PS drug_seq), INDI (with indi_drug_seq
    #         PS-sequence linkage audit), REAC, OUTC across all 27 QDEs
    # -----------------------------------------------------------------------
    for q, zp in zip_paths:
        with zipfile.ZipFile(zp, "r") as zf:
            # Quarter-local PS drug_seq map for INDI.indi_drug_seq -> DRUG.drug_seq linkage
            q_ps_seqs: dict[int, set[str]] = defaultdict(set)

            # DRUG
            drug_mem = find_zip_member(zf, "DRUG")
            if drug_mem:
                with zf.open(drug_mem) as f:
                    hdr = f.readline().decode("utf-8", errors="replace").strip().lower().split("$")
                    i_pid = hdr.index("primaryid")
                    i_seq = hdr.index("drug_seq")
                    i_role = hdr.index("role_cod")
                    i_dn = hdr.index("drugname")
                    i_ai = hdr.index("prod_ai") if "prod_ai" in hdr else i_dn
                    for raw_line in f:
                        parts = raw_line.decode("utf-8", errors="replace").rstrip("\r\n").split("$")
                        if len(parts) <= max(i_pid, i_seq, i_role, i_dn):
                            continue
                        role = parts[i_role].strip().upper()
                        if role == "DN":
                            continue  # Strictly exclude Drug Not Administered
                        cidx = pid_to_idx.get(int(parts[i_pid])) if parts[i_pid].isdigit() else None
                        if cidx is None:
                            continue
                        seq = parts[i_seq].strip()
                        if role == "PS":
                            q_ps_seqs[cidx].add(seq)
                        dtxt = (parts[i_dn] + " " + (parts[i_ai] if len(parts) > i_ai else "")).upper()
                        r_bits, c_bits = classify_drug(dtxt)
                        if r_bits:
                            any_drug_mask[cidx] |= r_bits
                            if role == "PS":
                                ps_drug_mask[cidx] |= r_bits
                                ros1_ps_drug_seqs[cidx].add(seq)
                            ros1_drug_seqs[cidx].add(seq)
                        if c_bits:
                            comed_mask[cidx] |= c_bits

            # INDI (report-level + indi_drug_seq -> PS drug_seq linkage audit)
            indi_mem = find_zip_member(zf, "INDI")
            if indi_mem:
                with zf.open(indi_mem) as f:
                    hdr = f.readline().decode("utf-8", errors="replace").strip().lower().split("$")
                    i_pid = hdr.index("primaryid")
                    i_iseq = hdr.index("indi_drug_seq")
                    i_pt = hdr.index("indi_pt")
                    for raw_line in f:
                        parts = raw_line.decode("utf-8", errors="replace").rstrip("\r\n").split("$")
                        if len(parts) <= max(i_pid, i_iseq, i_pt):
                            continue
                        cidx = pid_to_idx.get(int(parts[i_pid])) if parts[i_pid].isdigit() else None
                        if cidx is None:
                            continue
                        ipt = parts[i_pt].strip().upper()
                        if not ipt:
                            continue
                        is_ns, is_comp = classify_indi(ipt)
                        if is_comp:
                            has_competing_prim[cidx] = True
                        if is_ns:
                            has_nsclc_indi[cidx] = True
                            iseq = parts[i_iseq].strip()
                            if iseq in q_ps_seqs.get(cidx, ()):
                                has_ps_linked_nsclc_indi[cidx] = True
                            if iseq in ros1_ps_drug_seqs.get(cidx, ()):
                                has_ros1_ps_linked_nsclc_indi[cidx] = True
            del q_ps_seqs

            # REAC
            reac_mem = find_zip_member(zf, "REAC")
            if reac_mem:
                with zf.open(reac_mem) as f:
                    hdr = f.readline().decode("utf-8", errors="replace").strip().lower().split("$")
                    i_pid = hdr.index("primaryid")
                    i_pt = hdr.index("pt")
                    for raw_line in f:
                        parts = raw_line.decode("utf-8", errors="replace").rstrip("\r\n").split("$")
                        if len(parts) <= i_pt:
                            continue
                        cidx = pid_to_idx.get(int(parts[i_pid])) if parts[i_pid].isdigit() else None
                        if cidx is None:
                            continue
                        pt_u = parts[i_pt].strip().upper()
                        m = reac_cache.get(pt_u)
                        if m is None:
                            m = pt_to_ae_mask(pt_u)
                            reac_cache[pt_u] = m
                        if m:
                            ae_mask[cidx] |= m

            # OUTC
            outc_mem = find_zip_member(zf, "OUTC")
            if outc_mem:
                with zf.open(outc_mem) as f:
                    hdr = f.readline().decode("utf-8", errors="replace").strip().lower().split("$")
                    i_pid = hdr.index("primaryid")
                    i_oc = hdr.index("outc_cod")
                    for raw_line in f:
                        parts = raw_line.decode("utf-8", errors="replace").rstrip("\r\n").split("$")
                        if len(parts) <= i_oc:
                            continue
                        cidx = pid_to_idx.get(int(parts[i_pid])) if parts[i_pid].isdigit() else None
                        if cidx is None:
                            continue
                        oc = parts[i_oc].strip().upper()
                        if oc == "DE":
                            outc_mask[cidx] |= 1
                        elif oc == "HO":
                            outc_mask[cidx] |= 2

    nsclc_only_mask = has_nsclc_indi & (~has_competing_prim)
    nsclc_only_ps_linked_mask = has_ps_linked_nsclc_indi & (~has_competing_prim)
    n_nsclc_only = int(nsclc_only_mask.sum())
    n_nsclc_only_ps_linked = int(nsclc_only_ps_linked_mask.sum())
    print(
        f"[Pass 2] Streamed all 27 QDEs ({time.time()-t0:.1f}s). "
        f"Adjudicated NSCLC_Only (report-level) N = {n_nsclc_only:,}; "
        f"PS-sequence-linked (indi_drug_seq == PS drug_seq) N = {n_nsclc_only_ps_linked:,} "
        f"({100.0 * n_nsclc_only_ps_linked / max(1, n_nsclc_only):.2f}%)."
    )

    # -----------------------------------------------------------------------
    # PASS 3 (Fast Targeted Audit): Collect retained NSCLC_Only indication audit
    #   + strict calendar-validated both-bounds THER date intervals ONLY for ROS1 cases!
    # -----------------------------------------------------------------------
    ros1_case_set = set(np.where(any_drug_mask > 0)[0].tolist())
    # pid_idx -> dict[drug_seq, tuple[date, date]]
    ther_intervals: dict[int, dict[str, tuple[dt.date, dt.date]]] = defaultdict(dict)
    for q, zp in zip_paths:
        with zipfile.ZipFile(zp, "r") as zf:
            # Record comed drug_seqs ONLY on ROS1 cases
            drug_mem = find_zip_member(zf, "DRUG")
            if drug_mem:
                with zf.open(drug_mem) as f:
                    hdr = f.readline().decode("utf-8", errors="replace").strip().lower().split("$")
                    i_pid = hdr.index("primaryid")
                    i_seq = hdr.index("drug_seq")
                    i_role = hdr.index("role_cod")
                    i_dn = hdr.index("drugname")
                    i_ai = hdr.index("prod_ai") if "prod_ai" in hdr else i_dn
                    for raw_line in f:
                        parts = raw_line.decode("utf-8", errors="replace").rstrip("\r\n").split("$")
                        if len(parts) <= max(i_pid, i_role, i_dn):
                            continue
                        if parts[i_role].strip().upper() == "DN":
                            continue
                        try:
                            cidx = pid_to_idx.get(int(parts[i_pid]))
                        except Exception:
                            continue
                        if cidx not in ros1_case_set:
                            continue
                        dtxt = (parts[i_dn] + " " + (parts[i_ai] if len(parts) > i_ai else "")).upper()
                        seq = parts[i_seq].strip()
                        for cname, pat in COMED_PATTERNS.items():
                            if pat.search(dtxt):
                                comed_drug_seqs[cidx][cname].add(seq)

            # THER dates on ROS1 cases (strict calendar-validated both bounds!)
            ther_mem = find_zip_member(zf, "THER")
            if ther_mem:
                with zf.open(ther_mem) as f:
                    hdr = f.readline().decode("utf-8", errors="replace").strip().lower().split("$")
                    i_pid = hdr.index("primaryid")
                    i_seq = hdr.index("dsg_drug_seq")
                    i_st = hdr.index("start_dt")
                    i_en = hdr.index("end_dt")
                    for raw_line in f:
                        parts = raw_line.decode("utf-8", errors="replace").rstrip("\r\n").split("$")
                        if len(parts) <= max(i_pid, i_seq, i_st, i_en):
                            continue
                        try:
                            cidx = pid_to_idx.get(int(parts[i_pid]))
                        except Exception:
                            continue
                        if cidx not in ros1_case_set:
                            continue
                        d1 = parse_valid_yyyymmdd(parts[i_st])
                        d2 = parse_valid_yyyymmdd(parts[i_en])
                        if d1 is not None and d2 is not None and d1 <= d2:
                            ther_intervals[cidx][parts[i_seq].strip()] = (d1, d2)

            # Audit retained indication terms in NSCLC_Only ROS1 cases (both report-level & PS-sequence-linked)
            indi_mem = find_zip_member(zf, "INDI")
            if indi_mem:
                with zf.open(indi_mem) as f:
                    hdr = f.readline().decode("utf-8", errors="replace").strip().lower().split("$")
                    i_pid = hdr.index("primaryid")
                    i_iseq = hdr.index("indi_drug_seq")
                    i_pt = hdr.index("indi_pt")
                    for raw_line in f:
                        parts = raw_line.decode("utf-8", errors="replace").rstrip("\r\n").split("$")
                        if len(parts) <= max(i_pid, i_iseq, i_pt):
                            continue
                        try:
                            cidx = pid_to_idx.get(int(parts[i_pid]))
                        except Exception:
                            continue
                        if cidx is not None and nsclc_only_mask[cidx] and (ps_drug_mask[cidx] > 0):
                            ipt = parts[i_pt].strip().upper()
                            if ipt:
                                nsclc_indi_counter[ipt] += 1
                                if parts[i_iseq].strip() in ros1_ps_drug_seqs.get(cidx, ()):
                                    nsclc_ps_linked_indi_counter[ipt] += 1

    print(f"[Pass 3] THER & indication audit complete ({time.time()-t0:.1f}s).")

    # -----------------------------------------------------------------------
    # 1. Cohort Demographics & All-Cause Report-Level Mortality Table
    # -----------------------------------------------------------------------
    demo_rows: list[dict[str, Any]] = []
    for dname in DRUG_LIST:
        bit = DRUG_BIT[dname]
        m_ps_g = (ps_drug_mask & bit) != 0
        m_any_g = (any_drug_mask & bit) != 0
        m_ps_n = m_ps_g & nsclc_only_mask
        m_ps_n_seq = m_ps_n & has_ros1_ps_linked_nsclc_indi
        n_ps_g = int(m_ps_g.sum())
        n_any_g = int(m_any_g.sum())
        n_ps_n = int(m_ps_n.sum())
        n_ps_n_seq = int(m_ps_n_seq.sum())
        ages_g = case_age[m_ps_g]
        ages_g = ages_g[~np.isnan(ages_g)]
        sex_g = case_sex[m_ps_g]
        known_sex = int((sex_g > 0).sum())
        pct_f = round(100.0 * float((sex_g == 1).sum()) / known_sex, 2) if known_sex else np.nan
        de_g = int(((outc_mask[m_ps_g] & 1) != 0).sum())
        ho_g = int(((outc_mask[m_ps_g] & 2) != 0).sum())
        de_n = int(((outc_mask[m_ps_n] & 1) != 0).sum())
        ho_n = int(((outc_mask[m_ps_n] & 2) != 0).sum())
        demo_rows.append({
            "drug": dname,
            "n_ps_global": n_ps_g,
            "n_any_role_global": n_any_g,
            "n_ps_nsclc_only": n_ps_n,
            "n_ps_nsclc_indi_seq_linked": n_ps_n_seq,
            "pct_ps_nsclc_indi_seq_linked": round(100.0 * n_ps_n_seq / n_ps_n, 2) if n_ps_n else np.nan,
            "pct_ps_in_nsclc_only": round(100.0 * n_ps_n / n_ps_g, 2) if n_ps_g else np.nan,
            "median_age_yr_global": round(float(np.median(ages_g)), 1) if len(ages_g) else np.nan,
            "pct_female_known_sex": pct_f,
            "all_cause_mortality_de_global_n": de_g,
            "all_cause_mortality_de_global_pct": round(100.0 * de_g / n_ps_g, 2) if n_ps_g else np.nan,
            "all_cause_mortality_de_nsclc_n": de_n,
            "all_cause_mortality_de_nsclc_pct": round(100.0 * de_n / n_ps_n, 2) if n_ps_n else np.nan,
            "hospitalization_ho_nsclc_n": ho_n,
            "hospitalization_ho_nsclc_pct": round(100.0 * ho_n / n_ps_n, 2) if n_ps_n else np.nan,
        })
    demo_df = pd.DataFrame(demo_rows)
    demo_df.to_csv(BASE_DIR / "faers_ros1_cohort_demographics.csv", index=False)

    # -----------------------------------------------------------------------
    # 2. Global_FAERS & NSCLC_Only Disproportionality (PS only, BH-FDR)
    # -----------------------------------------------------------------------
    disp_rows: list[dict[str, Any]] = []
    for cohort_name, cmask in [("Global_FAERS", np.ones(n_cases, dtype=np.bool_)), ("NSCLC_Only", nsclc_only_mask)]:
        n_coh = int(cmask.sum())
        for dname in DRUG_LIST:
            bit = DRUG_BIT[dname]
            dmask = cmask & ((ps_drug_mask & bit) != 0)
            n_d = int(dmask.sum())
            comp_mask = cmask & (~dmask)
            n_comp = int(comp_mask.sum())
            for ae in AE_CLUSTERS:
                abit = AE_BIT[ae]
                amask = (ae_mask & abit) != 0
                a = int((dmask & amask).sum())
                b = n_d - a
                c = int((comp_mask & amask).sum())
                d = n_comp - c
                met = compute_2x2_metrics(a, b, c, d)
                disp_rows.append({
                    "cohort": cohort_name,
                    "cohort_total_n": n_coh,
                    "drug": dname,
                    "ae_cluster": ae,
                    "drug_ps_n": n_d,
                    **met,
                })
    disp_df = pd.DataFrame(disp_rows)
    disp_df["q_bh"] = np.nan
    for cohort_name in ["Global_FAERS", "NSCLC_Only"]:
        idx_c = disp_df["cohort"] == cohort_name
        disp_df.loc[idx_c, "q_bh"] = bh_fdr(disp_df.loc[idx_c, "fisher_p"].tolist())
    disp_df.to_csv(BASE_DIR / "faers_ros1_disproportionality.csv", index=False)

    # -----------------------------------------------------------------------
    # 3. Strictly Disjoint (0-Overlap) Head-to-Head Active-Comparator Contrasts
    #    Including Contemporaneous 2024-2026Q3 & 2025-2026Q3 Weber Sensitivities!
    # -----------------------------------------------------------------------
    h2h_specs = [
        # (contrast_label, cohort_name, cohort_mask, year_min, drug_a, drug_b, ae_list)
        ("Repotrectinib_vs_Crizotinib", "NSCLC_Only", nsclc_only_mask, 2020, "repotrectinib", "crizotinib",
         ["TRK_CNS_Neuro_Composite", "Dizziness_Ataxia_Balance", "Dysgeusia_Taste", "Paresthesia_Neuropathy", "Cognitive_Mood_CNS", "Weight_Increase", "Hepatotoxicity_LFT", "ILD_Pneumonitis", "Visual_Disorders"]),
        ("Repotrectinib_vs_Crizotinib", "Global_FAERS", np.ones(n_cases, dtype=np.bool_), 2020, "repotrectinib", "crizotinib",
         ["TRK_CNS_Neuro_Composite", "Dizziness_Ataxia_Balance", "Dysgeusia_Taste", "Paresthesia_Neuropathy", "Cognitive_Mood_CNS", "Weight_Increase", "Hepatotoxicity_LFT"]),
        ("Entrectinib_vs_Crizotinib", "NSCLC_Only", nsclc_only_mask, 2020, "entrectinib", "crizotinib",
         ["TRK_CNS_Neuro_Composite", "Dizziness_Ataxia_Balance", "Dysgeusia_Taste", "Paresthesia_Neuropathy", "Cognitive_Mood_CNS", "Weight_Increase", "Congestive_Heart_Failure", "Skeletal_Fractures", "Visual_Disorders"]),
        ("Repotrectinib_vs_Taletrectinib_2024_2026Q3", "NSCLC_Only", nsclc_only_mask & (case_year >= 2024), 2024, "repotrectinib", "taletrectinib",
         ["TRK_CNS_Neuro_Composite", "Dizziness_Ataxia_Balance", "Dysgeusia_Taste", "Paresthesia_Neuropathy", "Cognitive_Mood_CNS", "Weight_Increase", "Hepatotoxicity_LFT", "QTc_Bradycardia_Cardiac", "ILD_Pneumonitis"]),
        ("Repotrectinib_vs_Taletrectinib_2024_2026Q3", "Global_FAERS", (case_year >= 2024), 2024, "repotrectinib", "taletrectinib",
         ["TRK_CNS_Neuro_Composite", "Dizziness_Ataxia_Balance", "Dysgeusia_Taste", "Paresthesia_Neuropathy", "Cognitive_Mood_CNS", "Weight_Increase", "Hepatotoxicity_LFT", "QTc_Bradycardia_Cardiac", "ILD_Pneumonitis"]),
        ("Repotrectinib_vs_Taletrectinib_2025_2026Q3", "Global_FAERS", (case_year >= 2025), 2025, "repotrectinib", "taletrectinib",
         ["TRK_CNS_Neuro_Composite", "Dizziness_Ataxia_Balance", "Dysgeusia_Taste", "Paresthesia_Neuropathy", "Hepatotoxicity_LFT"]),
        ("Entrectinib_vs_Taletrectinib_2024_2026Q3", "Global_FAERS", (case_year >= 2024), 2024, "entrectinib", "taletrectinib",
         ["TRK_CNS_Neuro_Composite", "Dizziness_Ataxia_Balance", "Dysgeusia_Taste", "Congestive_Heart_Failure", "Hepatotoxicity_LFT"]),
        ("Taletrectinib_vs_Crizotinib_2024_2026Q3", "NSCLC_Only", nsclc_only_mask & (case_year >= 2024), 2024, "taletrectinib", "crizotinib",
         ["TRK_CNS_Neuro_Composite", "Dizziness_Ataxia_Balance", "Hepatotoxicity_LFT", "QTc_Bradycardia_Cardiac", "ILD_Pneumonitis"]),
        ("Taletrectinib_vs_Crizotinib_2024_2026Q3", "Global_FAERS", (case_year >= 2024), 2024, "taletrectinib", "crizotinib",
         ["TRK_CNS_Neuro_Composite", "Dizziness_Ataxia_Balance", "Hepatotoxicity_LFT", "QTc_Bradycardia_Cardiac", "ILD_Pneumonitis"]),
        ("Lorlatinib_vs_Crizotinib", "NSCLC_Only", nsclc_only_mask, 2020, "lorlatinib", "crizotinib",
         ["Hyperlipidemia_Metabolic", "Cognitive_Mood_CNS", "Weight_Increase", "Paresthesia_Neuropathy", "Visual_Disorders"]),
    ]
    h2h_rows: list[dict[str, Any]] = []
    for label, cname, cmask, ymin, da, db, aes in h2h_specs:
        ba, bb = DRUG_BIT[da], DRUG_BIT[db]
        # STRICTLY DISJOINT: exclude any case mentioning BOTH drug_a and drug_b (in any role!)
        m_a = cmask & ((ps_drug_mask & ba) != 0) & ((any_drug_mask & bb) == 0)
        m_b = cmask & ((ps_drug_mask & bb) != 0) & ((any_drug_mask & ba) == 0)
        assert int((m_a & m_b).sum()) == 0
        na, nb = int(m_a.sum()), int(m_b.sum())
        for ae in aes:
            amask = (ae_mask & AE_BIT[ae]) != 0
            a = int((m_a & amask).sum())
            b = na - a
            c = int((m_b & amask).sum())
            d = nb - c
            met = compute_2x2_metrics(a, b, c, d)
            h2h_rows.append({
                "contrast": label,
                "cohort": cname,
                "window": f"{ymin}-2026Q3",
                "drug_a": da,
                "drug_b": db,
                "ae_cluster": ae,
                "n_drug_a_disjoint": na,
                "n_drug_b_disjoint": nb,
                "overlap_excluded_n": int((cmask & ((any_drug_mask & ba) != 0) & ((any_drug_mask & bb) != 0)).sum()),
                **met,
            })
    h2h_df = pd.DataFrame(h2h_rows)
    h2h_df["q_bh"] = bh_fdr(h2h_df["fisher_p"].tolist())
    h2h_df.to_csv(BASE_DIR / "faers_ros1_head_to_head.csv", index=False)

    # -----------------------------------------------------------------------
    # 4. Disjoint Co-Reporting DDIs + Strict Calendar-Validated THER Forensics + PPI Negative Control
    # -----------------------------------------------------------------------
    # Pool all 4 core FDA-approved ROS1 NSCLC TKIs (crizotinib, entrectinib, repotrectinib, taletrectinib)
    # plus crizotinib-specific and lorlatinib-specific DDI contrasts
    core_ros1_bits = DRUG_BIT["crizotinib"] | DRUG_BIT["entrectinib"] | DRUG_BIT["repotrectinib"] | DRUG_BIT["taletrectinib"]
    all_ros1_bits = core_ros1_bits | DRUG_BIT["lorlatinib"] | DRUG_BIT["ceritinib"]

    ddi_specs = [
        ("Core4_ROS1_TKIs", core_ros1_bits, "ICI", "Hepatotoxicity_LFT", "NSCLC_Only", nsclc_only_mask),
        ("Core4_ROS1_TKIs", core_ros1_bits, "ICI", "ILD_Pneumonitis", "NSCLC_Only", nsclc_only_mask),
        ("Core4_ROS1_TKIs", core_ros1_bits, "ICI", "Hepatotoxicity_LFT", "Global_FAERS", np.ones(n_cases, dtype=np.bool_)),
        ("Core4_ROS1_TKIs", core_ros1_bits, "ICI", "ILD_Pneumonitis", "Global_FAERS", np.ones(n_cases, dtype=np.bool_)),
        ("Crizotinib", DRUG_BIT["crizotinib"], "ICI", "Hepatotoxicity_LFT", "NSCLC_Only", nsclc_only_mask),
        ("Crizotinib", DRUG_BIT["crizotinib"], "ICI", "ILD_Pneumonitis", "NSCLC_Only", nsclc_only_mask),
        ("Core4_ROS1_TKIs", core_ros1_bits, "QTc_Drug", "QTc_Bradycardia_Cardiac", "NSCLC_Only", nsclc_only_mask),
        ("Core4_ROS1_TKIs", core_ros1_bits, "QTc_Drug", "QTc_Bradycardia_Cardiac", "Global_FAERS", np.ones(n_cases, dtype=np.bool_)),
        ("Core4_ROS1_TKIs", core_ros1_bits, "Strong_CYP3A_Inhib", "QTc_Bradycardia_Cardiac", "Global_FAERS", np.ones(n_cases, dtype=np.bool_)),
        ("Core4_ROS1_TKIs", core_ros1_bits, "Strong_CYP3A_Inhib", "Hepatotoxicity_LFT", "Global_FAERS", np.ones(n_cases, dtype=np.bool_)),
        ("All6_ROS1_TKIs", all_ros1_bits, "Strong_CYP3A_Induc", "Hepatotoxicity_LFT", "Global_FAERS", np.ones(n_cases, dtype=np.bool_)),
        ("Lorlatinib", DRUG_BIT["lorlatinib"], "Strong_CYP3A_Induc", "Hepatotoxicity_LFT", "Global_FAERS", np.ones(n_cases, dtype=np.bool_)),
        # Negative controls: PPI co-reporting vs TKI alone
        ("Core4_ROS1_TKIs", core_ros1_bits, "PPI_NegCtrl", "Dizziness_Ataxia_Balance", "NSCLC_Only", nsclc_only_mask),
        ("Core4_ROS1_TKIs", core_ros1_bits, "PPI_NegCtrl", "Visual_Disorders", "NSCLC_Only", nsclc_only_mask),
        ("Core4_ROS1_TKIs", core_ros1_bits, "PPI_NegCtrl", "Skeletal_Fractures", "NSCLC_Only", nsclc_only_mask),
        ("Core4_ROS1_TKIs", core_ros1_bits, "PPI_NegCtrl", "Dysgeusia_Taste", "NSCLC_Only", nsclc_only_mask),
    ]
    ddi_rows: list[dict[str, Any]] = []
    for dlabel, dbits, clabel, ae, cohort_name, cmask in ddi_specs:
        cbit = COMED_BIT[clabel]
        # Exposed: ROS1 TKI (PS or SS/C? Use PS for ROS1 TKI to minimize secondary-suspect bias, plus check PS+SS in sensitivity)
        base_tki = cmask & ((ps_drug_mask & dbits) != 0)
        m_exp = base_tki & ((comed_mask & cbit) != 0)
        m_ref = base_tki & ((comed_mask & cbit) == 0)
        amask = (ae_mask & AE_BIT[ae]) != 0
        a_idx = np.where(m_exp & amask)[0]
        a = len(a_idx)
        b = int(m_exp.sum()) - a
        c = int((m_ref & amask).sum())
        d = int(m_ref.sum()) - c
        met = compute_2x2_metrics(a, b, c, d)

        # Strict calendar-validated both-bounds THER date overlap forensics on the 'a' exposed AE cases
        n_both_complete = 0
        n_date_overlap = 0
        for ci in a_idx:
            t_map = ther_intervals.get(int(ci), {})
            if not t_map:
                continue
            r_seqs = ros1_drug_seqs.get(int(ci), set())
            c_seqs = comed_drug_seqs.get(int(ci), {}).get(clabel, set())
            r_ints = [t_map[s] for s in r_seqs if s in t_map]
            c_ints = [t_map[s] for s in c_seqs if s in t_map]
            if r_ints and c_ints:
                n_both_complete += 1
                if any(max(r1, c1) <= min(r2, c2) for (r1, r2) in r_ints for (c1, c2) in c_ints):
                    n_date_overlap += 1

        ddi_rows.append({
            "tki_group": dlabel,
            "comed_class": clabel,
            "ae_cluster": ae,
            "cohort": cohort_name,
            "n_tki_plus_comed": int(m_exp.sum()),
            "n_tki_alone": int(m_ref.sum()),
            "ther_ae_cases_with_both_valid_bounds": n_both_complete,
            "ther_ae_cases_with_confirmed_overlap": n_date_overlap,
            **met,
        })
    ddi_df = pd.DataFrame(ddi_rows)
    ddi_df["q_bh"] = bh_fdr(ddi_df["fisher_p"].tolist())
    ddi_df.to_csv(BASE_DIR / "faers_ros1_ddi_summary.csv", index=False)

    # -----------------------------------------------------------------------
    # 5. Annual Temporal Reporting Trends (2020-2026Q3) — Weber Launch Audit
    # -----------------------------------------------------------------------
    temp_rows: list[dict[str, Any]] = []
    for yr in range(2020, 2027):
        ymask = case_year == yr
        for dname in DRUG_LIST:
            bit = DRUG_BIT[dname]
            m_g = ymask & ((ps_drug_mask & bit) != 0)
            m_n = m_g & nsclc_only_mask
            n_g = int(m_g.sum())
            n_n = int(m_n.sum())
            n_cns = int((m_g & ((ae_mask & AE_BIT["TRK_CNS_Neuro_Composite"]) != 0)).sum())
            n_hep = int((m_g & ((ae_mask & AE_BIT["Hepatotoxicity_LFT"]) != 0)).sum())
            temp_rows.append({
                "year": yr,
                "year_note": "9 months (Q1-Q3)" if yr == 2026 else "Full year",
                "drug": dname,
                "n_ps_global": n_g,
                "n_ps_nsclc_only": n_n,
                "n_trk_cns_global": n_cns,
                "pct_trk_cns_global": round(100.0 * n_cns / n_g, 2) if n_g else np.nan,
                "n_hepato_global": n_hep,
                "pct_hepato_global": round(100.0 * n_hep / n_g, 2) if n_g else np.nan,
            })
    temp_df = pd.DataFrame(temp_rows)
    temp_df.to_csv(BASE_DIR / "faers_ros1_temporal_trends.csv", index=False)

    # Save audit metadata + top retained NSCLC_Only indication terms to .cache/faers/
    ros1_ps_nsclc_mask = nsclc_only_mask & (ps_drug_mask > 0)
    ros1_ps_nsclc_seq_mask = ros1_ps_nsclc_mask & has_ros1_ps_linked_nsclc_indi
    meta_out = {
        "quarters": f"{QUARTERS[0]}-{QUARTERS[-1]} ({len(QUARTERS)} quarters)",
        "delete_files_loaded": len(delete_members_loaded),
        "deleted_caseids_catalog_size": len(deleted_cases),
        "fda_deleted_cases_removed": n_deleted_removed,
        "total_unique_dedup_cases": n_cases,
        "nsclc_only_cases_report_level": n_nsclc_only,
        "nsclc_only_cases_ps_seq_linked": n_nsclc_only_ps_linked,
        "pct_nsclc_only_ps_seq_linked": round(100.0 * n_nsclc_only_ps_linked / max(1, n_nsclc_only), 2),
        "ros1_ps_nsclc_only_report_level": int(ros1_ps_nsclc_mask.sum()),
        "ros1_ps_nsclc_only_ros1_seq_linked": int(ros1_ps_nsclc_seq_mask.sum()),
        "pct_ros1_ps_nsclc_seq_linked": round(
            100.0 * int(ros1_ps_nsclc_seq_mask.sum()) / max(1, int(ros1_ps_nsclc_mask.sum())), 2
        ),
        "residual_neoplasm_malignant_report_level_n": int(nsclc_indi_counter.get("NEOPLASM MALIGNANT", 0)),
        "residual_neoplasm_malignant_ps_linked_n": int(nsclc_ps_linked_indi_counter.get("NEOPLASM MALIGNANT", 0)),
        "top_40_retained_indications_in_nsclc_only_ros1_ps": nsclc_indi_counter.most_common(40),
        "top_40_ps_linked_indications_in_nsclc_only_ros1_ps": nsclc_ps_linked_indi_counter.most_common(40),
    }
    (CACHE_DIR / "faers_ros1_audit_meta.json").write_text(json.dumps(meta_out, indent=2), encoding="utf-8")

    print("\n=== MODULE 3: FAERS ROS1 SUMMARY ===")
    print(f"FDA Deleted Purged: {n_deleted_removed:,} (Catalog: {len(deleted_cases):,}) | Unique Cases: {n_cases:,}")
    print(
        f"NSCLC_Only Report-Level: {n_nsclc_only:,} | PS-Seq-Linked: {n_nsclc_only_ps_linked:,} "
        f"({meta_out['pct_nsclc_only_ps_seq_linked']:.2f}%) | "
        f"ROS1 PS Seq-Linked: {meta_out['ros1_ps_nsclc_only_ros1_seq_linked']:,}/"
        f"{meta_out['ros1_ps_nsclc_only_report_level']:,} ({meta_out['pct_ros1_ps_nsclc_seq_linked']:.2f}%) | "
        f"Residual NEOPLASM MALIGNANT: {meta_out['residual_neoplasm_malignant_report_level_n']} report-level / "
        f"{meta_out['residual_neoplasm_malignant_ps_linked_n']} PS-linked"
    )
    print(demo_df.to_string(index=False))
    print("\n--- Top 25 Retained Indications in Adjudicated NSCLC_Only (ROS1 PS Cases) ---")
    for term, cnt in nsclc_indi_counter.most_common(25):
        print(f"  {cnt:5d} | {term}")
    print("\n--- Key NSCLC_Only Disproportionality (TRK CNS, Hepato, QTc, CHF, ILD, Fractures, Visual, Lipid) ---")
    key_aes = ["TRK_CNS_Neuro_Composite", "Dizziness_Ataxia_Balance", "Dysgeusia_Taste", "Paresthesia_Neuropathy", "Weight_Increase", "Hepatotoxicity_LFT", "QTc_Bradycardia_Cardiac", "Congestive_Heart_Failure", "ILD_Pneumonitis", "Skeletal_Fractures", "Visual_Disorders", "Hyperlipidemia_Metabolic"]
    sub_d = disp_df[(disp_df["cohort"] == "NSCLC_Only") & (disp_df["ae_cluster"].isin(key_aes)) & (disp_df["drug"].isin(["crizotinib", "entrectinib", "repotrectinib", "taletrectinib", "lorlatinib"]))]
    print(sub_d[["drug", "ae_cluster", "a", "drug_ps_n", "pct_exposed", "ror", "ror_ci_low", "ror_ci_high", "ic025", "q_bh"]].to_string(index=False))
    print("\n--- Disjoint Head-to-Head Active-Comparator Contrasts (q_bh < 0.05 or Taletrectinib) ---")
    print(h2h_df[["contrast", "cohort", "ae_cluster", "a", "n_drug_a_disjoint", "c", "n_drug_b_disjoint", "ror", "ror_ci_low", "ror_ci_high", "q_bh"]].to_string(index=False))
    print("\n--- Disjoint Co-Reporting DDIs & PPI Negative Controls ---")
    print(ddi_df[["tki_group", "comed_class", "ae_cluster", "cohort", "a", "n_tki_plus_comed", "ror", "ror_ci_low", "ror_ci_high", "q_bh", "ther_ae_cases_with_both_valid_bounds", "ther_ae_cases_with_confirmed_overlap"]].to_string(index=False))
    print("\n--- 2026 DailyMed FDA SPL XML Verification ---")
    print(label_df[["brand_name", "generic_name", "spl_version_verified", "published_date", "has_boxed_warning", "section5_warning_subsections"]].to_string(index=False))


if __name__ == "__main__":
    main()
