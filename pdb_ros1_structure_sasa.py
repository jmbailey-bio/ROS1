#!/usr/bin/env python3
"""Module 4: 15-Structure Human ROS1, TRKA/TRKB & ALK Atomic Resistance/Selectivity Atlas.

Computes directly from experimental RCSB PDB mmCIF coordinates:
  1. Kabsch active-site superposition of all 15 crystals (6 human ROS1 including 2025
     G2032R-zidesamtinib 9QEK and Nov 2026 G2032R-lorlatinib 47LZ, 5 human TRKA/TRKB
     including repotrectinib WT 7VKO / G595R 7VKN and entrectinib 5KVT + TRKB 4AT3/4AT5,
     and 4 matched ALK structures including gatekeeper L1196M 4CLJ) onto 9QEK (G2032R ROS1).
  2. Exact heavy-atom distances quantifying:
       - Solvent-front G2032R resistance geometry against experimental 9QEK & 47LZ Arg2032
         side chains (no virtual-ray-only approximation).
       - Gatekeeper L2026M orthologue clearance/clash against experimental 4CLJ Met1196.
       - TRK-sparing structural selectivity against experimental 4AT3 TRKB Phe633 (gatekeeper)
         and Tyr635 (hinge+1) vs ROS1 Leu2026/Leu2028.
  3. Full crystallographic space-group symmetry-mate (P 64, P 31 2 1, P 1 21 1, H 3 2,
     P 21 21 2, P 21 21 21) 160-point Fibonacci Shrake-Rupley SASA (1.40 A water probe),
     explicitly comparing monomer Chain A vs full crystallographic symmetry-mate burial.
  4. Bond-based outward exit-vector geometry (covalent r_atom - r_parent vector angle and
     minimum clearance along a 3.0-6.0 A ray extending along the exit bond, NOT centroid rays).
  5. Strict resolved-NZ surface lysine audit within 30 A of each ROS1 ligand exit atom
     (never backfilling unresolved NZ with CA; disclosing resolution, B-factors & missing loops).

100% portable: uses Path(__file__).resolve().parent and .cache/pdb/ for offline determinism.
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
from Bio.PDB import MMCIFParser
from Bio.PDB.MMCIF2Dict import MMCIF2Dict

BASE_DIR = Path(__file__).resolve().parent
CACHE_DIR = BASE_DIR / ".cache" / "pdb"
CACHE_DIR.mkdir(parents=True, exist_ok=True)

try:
    import certifi
    SSL_CTX = ssl.create_default_context(cafile=certifi.where())
except Exception:
    SSL_CTX = ssl.create_default_context()

# 15 experimental RCSB structures: (pdb_id, kinase, variant, drug_name, lig_ccd, gk_res, hinge_e, sf_res, d_res, a_loop_start, a_loop_end)
STRUCTURES = [
    ("9QEK", "ROS1", "G2032R", "zidesamtinib", "A1I6Z", 2026, 2027, 2032, 2033, 2102, 2126),
    ("47LZ", "ROS1", "G2032R", "lorlatinib", "5P8", 2026, 2027, 2032, 2033, 2102, 2126),
    ("3ZBF", "ROS1", "WT", "crizotinib", "VGH", 2026, 2027, 2032, 2033, 2102, 2126),
    ("4UXL", "ROS1", "WT", "lorlatinib", "5P8", 2026, 2027, 2032, 2033, 2102, 2126),
    ("7Z5W", "ROS1", "WT", "AZ-ligand-1", "IDW", 2026, 2027, 2032, 2033, 2102, 2126),
    ("7Z5X", "ROS1", "WT", "AZ-ligand-2", "AWJ", 2026, 2027, 2032, 2033, 2102, 2126),
    ("7VKO", "TRKA", "WT", "repotrectinib", "7GI", 589, 590, 595, 596, 668, 692),
    ("7VKN", "TRKA", "G595R", "repotrectinib", "7GI", 589, 590, 595, 596, 668, 692),
    ("5KVT", "TRKA", "WT", "entrectinib", "YMX", 589, 590, 595, 596, 668, 692),
    ("4AT3", "TRKB", "WT", "TRKB-cpd5n", "LTI", 633, 634, 639, 640, 710, 734),
    ("4AT5", "TRKB", "WT", "GW2580", "MUJ", 633, 634, 639, 640, 710, 734),
    ("5FTO", "ALK", "WT", "entrectinib", "YMX", 1196, 1197, 1202, 1203, 1270, 1294),
    ("4CLI", "ALK", "WT", "lorlatinib", "5P8", 1196, 1197, 1202, 1203, 1270, 1294),
    ("4CLJ", "ALK", "L1196M", "lorlatinib", "5P8", 1196, 1197, 1202, 1203, 1270, 1294),
    ("4MKC", "ALK", "WT", "ceritinib", "4MK", 1196, 1197, 1202, 1203, 1270, 1294),
]

# Conserved catalytic-site C-alpha anchor offsets:
#  - 15 residues around gatekeeper/hinge/αD: [gk-4 .. gk+10]
#  - 9 residues around the universal kinase HRD catalytic loop: [hrd-2 .. hrd+6]
GK_OFFSETS = list(range(-4, 11))
HRD_OFFSETS = list(range(-2, 7))
AA3_TO_1 = {
    "ALA": "A", "ARG": "R", "ASN": "N", "ASP": "D", "CYS": "C",
    "GLN": "Q", "GLU": "E", "GLY": "G", "HIS": "H", "ILE": "I",
    "LEU": "L", "LYS": "K", "MET": "M", "PHE": "F", "PRO": "P",
    "SER": "S", "THR": "T", "TRP": "W", "TYR": "Y", "VAL": "V",
}


def find_hrd_resnum(res_by_num: dict[int, Any], gk_res: int) -> int:
    nums = sorted(n for n in res_by_num.keys() if n > gk_res + 35)
    seq = "".join(AA3_TO_1.get(res_by_num[n].resname.strip(), "X") for n in nums)
    for pat in ("HRDL", "HRDI", "HRDV", "HRD"):
        idx = seq.find(pat)
        if idx >= 0:
            return nums[idx]
    raise ValueError("Conserved HRD catalytic motif not found")

VDW_RADII = {
    "C": 1.70, "N": 1.55, "O": 1.52, "S": 1.80, "P": 1.80,
    "F": 1.47, "CL": 1.75, "BR": 1.85, "I": 1.98, "B": 1.92,
}
PROBE_RADIUS = 1.40

# Exact International Tables fractional space-group symmetry operations for our 6 space groups
def get_symops(sg: str) -> list[tuple[np.ndarray, np.ndarray]]:
    sg_n = " ".join(sg.strip().split())
    ops_expr: dict[str, list[str]] = {
        "P 1 21 1": [
            "x,y,z", "-x,y+1/2,-z",
        ],
        "P 21 21 2": [
            "x,y,z", "-x,-y,z", "-x+1/2,y+1/2,-z", "x+1/2,-y+1/2,-z",
        ],
        "P 21 21 21": [
            "x,y,z", "-x+1/2,-y,z+1/2", "-x,y+1/2,-z+1/2", "x+1/2,-y+1/2,-z",
        ],
        "P 64": [
            "x,y,z", "-y,x-y,z+2/3", "-x+y,-x,z+1/3",
            "-x,-y,z", "y,-x+y,z+2/3", "x-y,x,z+1/3",
        ],
        "P 31 2 1": [
            "x,y,z", "-y,x-y,z+1/3", "-x+y,-x,z+2/3",
            "y,x,-z", "x-y,-y,-z+2/3", "-x,-x+y,-z+1/3",
        ],
        "H 3 2": [
            # Hexagonal obverse centering (0,0,0), (2/3,1/3,1/3), (1/3,2/3,2/3) x 6 point ops
            "x,y,z", "-y,x-y,z", "-x+y,-x,z", "y,x,-z", "x-y,-y,-z", "-x,-x+y,-z",
            "x+2/3,y+1/3,z+1/3", "-y+2/3,x-y+1/3,z+1/3", "-x+y+2/3,-x+1/3,z+1/3",
            "y+2/3,x+1/3,-z+1/3", "x-y+2/3,-y+1/3,-z+1/3", "-x+2/3,-x+y+1/3,-z+1/3",
            "x+1/3,y+2/3,z+2/3", "-y+1/3,x-y+2/3,z+2/3", "-x+y+1/3,-x+2/3,z+2/3",
            "y+1/3,x+2/3,-z+2/3", "x-y+1/3,-y+2/3,-z+2/3", "-x+1/3,-x+y+2/3,-z+2/3",
        ],
    }
    if sg_n not in ops_expr:
        raise ValueError(f"Unsupported space group: {sg_n}")

    def parse_op(expr: str) -> tuple[np.ndarray, np.ndarray]:
        R = np.zeros((3, 3), dtype=float)
        t = np.zeros(3, dtype=float)
        for i, comp in enumerate(expr.split(",")):
            s = comp.replace(" ", "")
            # parse linear terms in x, y, z and fractional constant
            pos = 0
            while pos < len(s):
                sign = 1.0
                if s[pos] == "+":
                    pos += 1
                elif s[pos] == "-":
                    sign = -1.0
                    pos += 1
                j = pos
                while j < len(s) and s[j] not in "+-":
                    j += 1
                tok = s[pos:j]
                if tok == "x":
                    R[i, 0] += sign
                elif tok == "y":
                    R[i, 1] += sign
                elif tok == "z":
                    R[i, 2] += sign
                elif "/" in tok:
                    num, den = tok.split("/")
                    t[i] += sign * float(num) / float(den)
                elif tok:
                    t[i] += sign * float(tok)
                pos = j
        return R, t

    return [parse_op(e) for e in ops_expr[sg_n]]


def cell_frac_to_cart_matrix(a: float, b: float, c: float, alpha: float, beta: float, gamma: float) -> np.ndarray:
    """Standard PDB/mmCIF orthogonalization matrix (a along X, b in XY plane)."""
    ar, br, gr = math.radians(alpha), math.radians(beta), math.radians(gamma)
    ca, cb, cg = math.cos(ar), math.cos(br), math.cos(gr)
    sg = math.sin(gr)
    v = math.sqrt(max(1e-12, 1.0 - ca * ca - cb * cb - cg * cg + 2.0 * ca * cb * cg))
    return np.array([
        [a, b * cg, c * cb],
        [0.0, b * sg, c * (ca - cb * cg) / sg],
        [0.0, 0.0, c * v / sg],
    ], dtype=float)


def fibonacci_sphere(n_pts: int = 160) -> np.ndarray:
    idx = np.arange(n_pts, dtype=float)
    phi = np.arccos(1.0 - 2.0 * (idx + 0.5) / n_pts)
    theta = math.pi * (1.0 + math.sqrt(5.0)) * idx
    return np.stack([np.sin(phi) * np.cos(theta), np.sin(phi) * np.sin(theta), np.cos(phi)], axis=1)


SPHERE_160 = fibonacci_sphere(160)


def compute_sasa_for_subset(
    target_coords: np.ndarray,
    target_radii: np.ndarray,
    env_coords: np.ndarray,
    env_radii: np.ndarray,
    self_indices_in_env: list[int] | None = None,
) -> np.ndarray:
    """Exact 160-point Fibonacci Shrake-Rupley SASA for target atoms against full environment."""
    n_t = len(target_coords)
    out = np.zeros(n_t, dtype=float)
    env_r_ext = env_radii + PROBE_RADIUS
    env_r_ext2 = env_r_ext * env_r_ext
    for i in range(n_t):
        c_i = target_coords[i]
        r_i = target_radii[i] + PROBE_RADIUS
        # Pre-filter neighbors within r_i + env_r_ext
        diffs = env_coords - c_i
        dist2 = np.einsum("ij,ij->i", diffs, diffs)
        cutoff2 = (r_i + env_r_ext) ** 2
        nbr_mask = dist2 < cutoff2
        if self_indices_in_env is not None:
            nbr_mask[self_indices_in_env[i]] = False
        else:
            nbr_mask &= dist2 > 1e-6
        nbr_c = env_coords[nbr_mask]
        nbr_r2 = env_r_ext2[nbr_mask]
        pts = c_i + r_i * SPHERE_160  # (160, 3)
        if len(nbr_c) == 0:
            frac = 1.0
        else:
            # Broadcast (160, 1, 3) - (1, M, 3) -> (160, M)
            d2 = np.sum((pts[:, None, :] - nbr_c[None, :, :]) ** 2, axis=2)
            occluded = np.any(d2 < nbr_r2[None, :], axis=1)
            frac = float(np.mean(~occluded))
        out[i] = 4.0 * math.pi * (r_i ** 2) * frac
    return out


def kabsch_align(mobile: np.ndarray, ref: np.ndarray) -> tuple[np.ndarray, np.ndarray, float]:
    """Return (R, t, rmsd) such that mobile @ R.T + t aligns onto ref."""
    mc = mobile.mean(axis=0)
    rc = ref.mean(axis=0)
    P = mobile - mc
    Q = ref - rc
    H = P.T @ Q
    U, _S, Vt = np.linalg.svd(H)
    d = np.linalg.det(Vt.T @ U.T)
    D = np.diag([1.0, 1.0, 1.0 if d >= 0 else -1.0])
    R = Vt.T @ D @ U.T
    t = rc - (R @ mc)
    aligned = (mobile @ R.T) + t
    rmsd = float(np.sqrt(np.mean(np.sum((aligned - ref) ** 2, axis=1))))
    return R, t, rmsd


def ensure_mmcif(pdb_id: str) -> Path:
    fp = CACHE_DIR / f"{pdb_id}.cif"
    if fp.exists() and fp.stat().st_size > 1000:
        return fp
    url = f"https://files.rcsb.org/download/{pdb_id}.cif"
    req = urllib.request.Request(url, headers={"User-Agent": "ROS1-Translational-Pharmacology/1.0"})
    with urllib.request.urlopen(req, context=SSL_CTX, timeout=60) as resp:
        fp.write_bytes(resp.read())
    time.sleep(0.15)
    return fp


def heavy_atoms_of_residue(res) -> list[Any]:
    out = []
    for a in res.get_atoms():
        el = str(a.element or a.get_name()[0]).strip().upper()
        if el != "H":
            out.append(a)
    return out


def extract_chain_heavy_atoms(chain, exclude_res=None) -> tuple[np.ndarray, np.ndarray]:
    coords, radii = [], []
    for res in chain:
        if res.id[0] != " ":
            continue
        if exclude_res is not None and res is exclude_res:
            continue
        for a in heavy_atoms_of_residue(res):
            el = str(a.element or a.get_name()[0]).strip().upper()
            coords.append(a.get_coord())
            radii.append(VDW_RADII.get(el, 1.70))
    return np.asarray(coords, dtype=float), np.asarray(radii, dtype=float)


def generate_symmetry_env(
    st,
    cif_dict: dict[str, Any],
    focal_center: np.ndarray,
    cutoff_a: float = 38.0,
) -> tuple[np.ndarray, np.ndarray, int]:
    """Generate full crystallographic assembly + space-group symmetry-mate protein heavy atoms near focal_center."""
    a = float(cif_dict["_cell.length_a"][0])
    b = float(cif_dict["_cell.length_b"][0])
    c = float(cif_dict["_cell.length_c"][0])
    al = float(cif_dict["_cell.angle_alpha"][0])
    be = float(cif_dict["_cell.angle_beta"][0])
    ga = float(cif_dict["_cell.angle_gamma"][0])
    sg = cif_dict["_symmetry.space_group_name_H-M"][0]
    M = cell_frac_to_cart_matrix(a, b, c, al, be, ga)
    Minv = np.linalg.inv(M)
    symops = get_symops(sg)

    # Gather ALL asymmetric-unit protein heavy atoms (all polymer chains in ASU!)
    asu_coords, asu_radii = [], []
    for ch in st[0]:
        for res in ch:
            if res.id[0] != " ":
                continue
            for atom in heavy_atoms_of_residue(res):
                el = str(atom.element or atom.get_name()[0]).strip().upper()
                asu_coords.append(atom.get_coord())
                asu_radii.append(VDW_RADII.get(el, 1.70))
    asu_coords = np.asarray(asu_coords, dtype=float)
    asu_radii = np.asarray(asu_radii, dtype=float)
    asu_frac = (Minv @ asu_coords.T).T  # (N, 3)

    env_coords_list = [asu_coords]
    env_radii_list = [asu_radii]
    n_sym_mates = 0
    cutoff2 = cutoff_a * cutoff_a

    for op_idx, (R, t) in enumerate(symops):
        base_frac = (asu_frac @ R.T) + t[None, :]
        for dx in (-1, 0, 1):
            for dy in (-1, 0, 1):
                for dz in (-1, 0, 1):
                    if op_idx == 0 and dx == 0 and dy == 0 and dz == 0:
                        continue  # identity ASU already included
                    shifted = base_frac + np.array([dx, dy, dz], dtype=float)[None, :]
                    cart = (M @ shifted.T).T
                    d2 = np.sum((cart - focal_center[None, :]) ** 2, axis=1)
                    keep = d2 < cutoff2
                    if np.any(keep):
                        n_sym_mates += 1
                        env_coords_list.append(cart[keep])
                        env_radii_list.append(asu_radii[keep])

    return np.vstack(env_coords_list), np.concatenate(env_radii_list), n_sym_mates


def min_dist(pts_a: np.ndarray, pts_b: np.ndarray) -> float:
    if len(pts_a) == 0 or len(pts_b) == 0:
        return float("nan")
    d2 = np.sum((pts_a[:, None, :] - pts_b[None, :, :]) ** 2, axis=2)
    return float(np.sqrt(np.min(d2)))


def main() -> None:
    parser = MMCIFParser(QUIET=True)
    loaded: dict[str, dict[str, Any]] = {}

    # 1. Load all 15 mmCIF structures, verify motifs, missing loops & resolution
    for row in STRUCTURES:
        pid, kinase, variant, drug, lig_ccd, gk_res, hinge_e, sf_res, d_res, al_s, al_e = row
        fp = ensure_mmcif(pid)
        cdict = MMCIF2Dict(str(fp))
        st = parser.get_structure(pid, str(fp))
        ch = st[0]["A"]
        res_by_num = {r.id[1]: r for r in ch if r.id[0] == " "}

        # Find ligand in Chain A
        lig_res = None
        for r in ch:
            if r.resname.strip() == lig_ccd:
                lig_res = r
                break
        assert lig_res is not None, f"Ligand {lig_ccd} not found in {pid} chain A"
        lig_atoms = heavy_atoms_of_residue(lig_res)
        lig_coords = np.asarray([a.get_coord() for a in lig_atoms], dtype=float)
        lig_names = [a.get_name().strip() for a in lig_atoms]
        lig_els = [str(a.element or a.get_name()[0]).strip().upper() for a in lig_atoms]
        lig_radii = np.asarray([VDW_RADII.get(e, 1.70) for e in lig_els], dtype=float)
        lig_bfac = float(np.mean([a.get_bfactor() for a in lig_atoms]))

        # Check missing residues in kinase domain (especially activation loop al_s..al_e)
        al_missing = [n for n in range(al_s, al_e + 1) if n not in res_by_num]
        ploop_missing = [n for n in range(gk_res - 76, gk_res - 62) if n not in res_by_num]
        # Verify gatekeeper & solvent-front residues
        gk_r = res_by_num[gk_res]
        sf_r = res_by_num[sf_res]
        hinge_r = res_by_num[hinge_e + 2]  # Met2029 / Met592 / Met636 / Met1199
        hinge_p1_r = res_by_num[hinge_e + 1]  # Leu2028 / Tyr591 / Tyr635 / Leu1198
        d_r = res_by_num[d_res]

        res_val = cdict.get("_refine.ls_d_res_high", ["?"])[0]
        sg = cdict.get("_symmetry.space_group_name_H-M", ["?"])[0]
        method = cdict.get("_exptl.method", ["X-RAY DIFFRACTION"])[0]
        n_asu_chains = len([c for c in st[0] if any(r.id[0] == " " for r in c)])

        loaded[pid] = {
            "meta": row,
            "st": st,
            "cdict": cdict,
            "ch": ch,
            "res_by_num": res_by_num,
            "lig_res": lig_res,
            "lig_atoms": lig_atoms,
            "lig_coords": lig_coords,
            "lig_names": lig_names,
            "lig_els": lig_els,
            "lig_radii": lig_radii,
            "lig_bfac": lig_bfac,
            "resolution": float(res_val),
            "space_group": sg,
            "method": method,
            "n_asu_chains": n_asu_chains,
            "al_missing_n": len(al_missing),
            "ploop_missing_n": len(ploop_missing),
            "gk_name": f"{gk_r.resname.strip()}{gk_res}",
            "hinge_p1_name": f"{hinge_p1_r.resname.strip()}{hinge_e+1}",
            "sf_name": f"{sf_r.resname.strip()}{sf_res}",
            "gk_coords": np.asarray([a.get_coord() for a in heavy_atoms_of_residue(gk_r)], dtype=float),
            "hinge_p1_coords": np.asarray([a.get_coord() for a in heavy_atoms_of_residue(hinge_p1_r)], dtype=float),
            "hinge_m_coords": np.asarray([a.get_coord() for a in heavy_atoms_of_residue(hinge_r)], dtype=float),
            "sf_coords": np.asarray([a.get_coord() for a in heavy_atoms_of_residue(sf_r)], dtype=float),
            "d_coords": np.asarray([a.get_coord() for a in heavy_atoms_of_residue(d_r)], dtype=float),
        }

    # 2. Kabsch-align all 15 structures onto 9QEK (G2032R ROS1 + zidesamtinib)
    #    using exact gatekeeper/hinge [gk-4..gk+10] + universal catalytic HRD [hrd-2..hrd+6] C-alpha anchors!
    ref_pid = "9QEK"
    ref_obj = loaded[ref_pid]
    ref_gk = ref_obj["meta"][5]
    ref_hrd = find_hrd_resnum(ref_obj["res_by_num"], ref_gk)

    aligned_ligs: dict[str, np.ndarray] = {}
    aligned_res: dict[str, dict[str, np.ndarray]] = {}
    align_rmsds: dict[str, float] = {}

    for pid, obj in loaded.items():
        gk = obj["meta"][5]
        hrd = find_hrd_resnum(obj["res_by_num"], gk)
        mob_pts, ref_pts = [], []
        for off in GK_OFFSETS:
            rm = obj["res_by_num"].get(gk + off)
            rr = ref_obj["res_by_num"].get(ref_gk + off)
            if rm is not None and rr is not None and "CA" in rm and "CA" in rr:
                mob_pts.append(rm["CA"].get_coord())
                ref_pts.append(rr["CA"].get_coord())
        for off in HRD_OFFSETS:
            rm = obj["res_by_num"].get(hrd + off)
            rr = ref_obj["res_by_num"].get(ref_hrd + off)
            if rm is not None and rr is not None and "CA" in rm and "CA" in rr:
                mob_pts.append(rm["CA"].get_coord())
                ref_pts.append(rr["CA"].get_coord())
        assert len(mob_pts) >= 20, f"Too few C-alpha anchors for {pid}: {len(mob_pts)}"
        R, t, rmsd = kabsch_align(np.asarray(mob_pts), np.asarray(ref_pts))
        assert rmsd < 1.0, f"Unexpectedly high active-site RMSD for {pid}: {rmsd:.3f}"
        align_rmsds[pid] = rmsd
        aligned_ligs[pid] = (obj["lig_coords"] @ R.T) + t
        aligned_res[pid] = {
            "gk": (obj["gk_coords"] @ R.T) + t,
            "hinge_p1": (obj["hinge_p1_coords"] @ R.T) + t,
            "sf": (obj["sf_coords"] @ R.T) + t,
            "d": (obj["d_coords"] @ R.T) + t,
        }

    # Key superposed experimental resistance & TRK-selectivity coordinate probes (in 9QEK frame!)
    arg2032_9qek = aligned_res["9QEK"]["sf"]         # Experimental Arg2032 (G2032R ROS1 + zidesamtinib)
    arg2032_47lz = aligned_res["47LZ"]["sf"]         # Experimental Arg2032 (G2032R ROS1 + lorlatinib, Nov 2026)
    arg595_7vkn = aligned_res["7VKN"]["sf"]          # Experimental Arg595 (G595R TRKA + repotrectinib)
    met1196_4clj = aligned_res["4CLJ"]["gk"]         # Experimental Met1196 (L1196M ALK gatekeeper orthologue)
    trkb_phe633_4at3 = aligned_res["4AT3"]["gk"]     # Experimental TRKB Phe633 gatekeeper
    trkb_tyr635_4at3 = aligned_res["4AT3"]["hinge_p1"]  # Experimental TRKB Tyr635 hinge+1
    trka_phe589_7vko = aligned_res["7VKO"]["gk"]     # Experimental TRKA Phe589 gatekeeper
    trka_tyr591_7vko = aligned_res["7VKO"]["hinge_p1"]  # Experimental TRKA Tyr591 hinge+1

    # 3. Compute SASA (Monomer vs Full Space-Group Symmetry-Mate), Bond-Based Exit Vectors, and Resolved-NZ Lysines
    summary_rows: list[dict[str, Any]] = []
    exit_rows: list[dict[str, Any]] = []
    lysine_rows: list[dict[str, Any]] = []

    for row in STRUCTURES:
        pid, kinase, variant, drug, lig_ccd, gk_res, hinge_e, sf_res, d_res, al_s, al_e = row
        obj = loaded[pid]
        lig_c = obj["lig_coords"]
        lig_r = obj["lig_radii"]
        lig_center = lig_c.mean(axis=0)

        # Native distances (Å)
        d_nat_gk = min_dist(lig_c, obj["gk_coords"])
        d_nat_hp1 = min_dist(lig_c, obj["hinge_p1_coords"])
        d_nat_hm = min_dist(lig_c, obj["hinge_m_coords"])
        d_nat_sf = min_dist(lig_c, obj["sf_coords"])
        d_nat_d = min_dist(lig_c, obj["d_coords"])

        # Superposed cross-structure resistance & TRK-selectivity distances (in 9QEK frame!)
        al_c = aligned_ligs[pid]
        d_9qek_arg = min_dist(al_c, arg2032_9qek)
        d_47lz_arg = min_dist(al_c, arg2032_47lz)
        d_7vkn_arg = min_dist(al_c, arg595_7vkn)
        d_4clj_met = min_dist(al_c, met1196_4clj)
        d_trkb_phe = min_dist(al_c, trkb_phe633_4at3)
        d_trkb_tyr = min_dist(al_c, trkb_tyr635_4at3)
        d_trka_phe = min_dist(al_c, trka_phe589_7vko)
        d_trka_tyr = min_dist(al_c, trka_tyr591_7vko)

        # Monomer (Chain A + ligand) vs Full Crystallographic Space-Group Symmetry-Mate SASA
        prot_mono_c, prot_mono_r = extract_chain_heavy_atoms(obj["ch"])
        env_mono_c = np.vstack([prot_mono_c, lig_c])
        env_mono_r = np.concatenate([prot_mono_r, lig_r])
        lig_idx_mono = list(range(len(prot_mono_c), len(env_mono_c)))
        sasa_mono = compute_sasa_for_subset(lig_c, lig_r, env_mono_c, env_mono_r, lig_idx_mono)

        prot_sym_c, prot_sym_r, n_sym_mates = generate_symmetry_env(obj["st"], obj["cdict"], lig_center, cutoff_a=36.0)
        env_sym_c = np.vstack([prot_sym_c, lig_c])
        env_sym_r = np.concatenate([prot_sym_r, lig_r])
        lig_idx_sym = list(range(len(prot_sym_c), len(env_sym_c)))
        sasa_sym = compute_sasa_for_subset(lig_c, lig_r, env_sym_c, env_sym_r, lig_idx_sym)

        # Pocket-outward channel direction = from gatekeeper CA toward solvent-front CA/centroid
        gk_ca = obj["res_by_num"][gk_res]["CA"].get_coord()
        sf_ca = obj["res_by_num"][sf_res]["CA"].get_coord()
        pocket_out = sf_ca - gk_ca
        pocket_out = pocket_out / np.linalg.norm(pocket_out)

        # Bond-based outward exit-vector analysis for every heavy atom on the ligand
        n_lig = len(lig_c)
        dist_mat = np.sqrt(np.sum((lig_c[:, None, :] - lig_c[None, :, :]) ** 2, axis=2))
        best_exit_idx = int(np.argmax(sasa_sym))
        best_bond_clear = np.nan
        best_bond_ang = np.nan

        for i in range(n_lig):
            nbrs = [j for j in range(n_lig) if j != i and dist_mat[i, j] <= 1.92]
            if nbrs:
                # Outward covalent bond vector = mean unit vector from bonded parent(s) to atom i
                vecs = [lig_c[i] - lig_c[j] for j in nbrs]
                bvec = np.mean(vecs, axis=0)
                bnorm = np.linalg.norm(bvec)
                bunit = bvec / bnorm if bnorm > 1e-6 else pocket_out
            else:
                bunit = pocket_out
            cos_a = float(np.clip(np.dot(bunit, pocket_out), -1.0, 1.0))
            ang_deg = math.degrees(math.acos(cos_a))
            # Check unobstructed protein clearance along bond-extension ray (3.0, 4.0, 5.0, 6.0 A from atom i)
            ray_pts = np.asarray([lig_c[i] + step * bunit for step in (3.0, 4.0, 5.0, 6.0)])
            ray_clear_mono = min_dist(ray_pts, prot_mono_c)
            ray_clear_sym = min_dist(ray_pts, prot_sym_c)
            if i == best_exit_idx:
                best_bond_clear = ray_clear_mono
                best_bond_ang = ang_deg
            if kinase == "ROS1":
                exit_rows.append({
                    "pdb_id": pid,
                    "variant": variant,
                    "drug": drug,
                    "lig_ccd": lig_ccd,
                    "atom_name": obj["lig_names"][i],
                    "element": obj["lig_els"][i],
                    "n_bonded_heavy": len(nbrs),
                    "sasa_monomer_a2": round(float(sasa_mono[i]), 2),
                    "sasa_symmate_a2": round(float(sasa_sym[i]), 2),
                    "delta_sasa_packing_a2": round(float(sasa_sym[i] - sasa_mono[i]), 2),
                    "bond_angle_to_channel_deg": round(ang_deg, 1),
                    "bond_ray_3to6a_min_clear_mono_a": round(ray_clear_mono, 2),
                    "bond_ray_3to6a_min_clear_sym_a": round(ray_clear_sym, 2),
                    "is_top_sym_exit": i == best_exit_idx,
                })

        # Resolved-NZ surface lysine audit across all 6 human ROS1 structures
        n_lys_acc = 0
        if kinase == "ROS1":
            top_exit_coord = lig_c[best_exit_idx]
            # Map chain A protein atoms to residue so we can measure exact side-chain SASA!
            prot_atoms_list = []
            res_sc_indices: dict[int, list[int]] = {}
            idx_counter = 0
            for res in obj["ch"]:
                if res.id[0] != " ":
                    continue
                rnum = res.id[1]
                for atom in heavy_atoms_of_residue(res):
                    el = str(atom.element or atom.get_name()[0]).strip().upper()
                    prot_atoms_list.append((atom.get_coord(), VDW_RADII.get(el, 1.70)))
                    if res.resname.strip() == "LYS" and atom.get_name().strip() not in {"N", "CA", "C", "O", "OXT"}:
                        res_sc_indices.setdefault(rnum, []).append(idx_counter)
                    idx_counter += 1

            for rnum, res in sorted(obj["res_by_num"].items()):
                if res.resname.strip() != "LYS":
                    continue
                nz_resolved = "NZ" in res
                ca_dist = float(np.linalg.norm(res["CA"].get_coord() - top_exit_coord)) if "CA" in res else np.nan
                nz_dist = float(np.linalg.norm(res["NZ"].get_coord() - top_exit_coord)) if nz_resolved else np.nan
                # Keep lysines whose NZ (if resolved) or CA (if NZ unresolved) is within 30 A of exit atom
                ref_d = nz_dist if nz_resolved else ca_dist
                if np.isnan(ref_d) or ref_d > 30.0:
                    continue
                sc_idxs = res_sc_indices.get(rnum, [])
                if sc_idxs:
                    sc_c = np.asarray([prot_atoms_list[k][0] for k in sc_idxs], dtype=float)
                    sc_r = np.asarray([prot_atoms_list[k][1] for k in sc_idxs], dtype=float)
                    sc_sasa_mono = float(np.sum(compute_sasa_for_subset(sc_c, sc_r, env_mono_c, env_mono_r, sc_idxs)))
                    # In env_sym_c, Chain A atoms start at index 0 in the same order!
                    sc_sasa_sym = float(np.sum(compute_sasa_for_subset(sc_c, sc_r, env_sym_c, env_sym_r, sc_idxs)))
                else:
                    sc_sasa_mono, sc_sasa_sym = 0.0, 0.0
                nz_bfac = round(float(res["NZ"].get_bfactor()), 1) if nz_resolved else np.nan
                accessible = bool(nz_resolved and sc_sasa_sym >= 40.0 and nz_dist <= 28.0)
                if accessible:
                    n_lys_acc += 1
                lysine_rows.append({
                    "pdb_id": pid,
                    "variant": variant,
                    "drug": drug,
                    "top_exit_atom": obj["lig_names"][best_exit_idx],
                    "lys_resnum": rnum,
                    "nz_resolved": nz_resolved,
                    "nz_to_exit_dist_a": round(nz_dist, 2) if nz_resolved else np.nan,
                    "ca_to_exit_dist_a": round(ca_dist, 2),
                    "sc_sasa_monomer_a2": round(sc_sasa_mono, 2),
                    "sc_sasa_symmate_a2": round(sc_sasa_sym, 2),
                    "delta_sc_sasa_packing_a2": round(sc_sasa_sym - sc_sasa_mono, 2),
                    "nz_bfactor": nz_bfac,
                    "accessible_surface_lys_ge40": accessible,
                })

        summary_rows.append({
            "pdb_id": pid,
            "kinase": kinase,
            "variant": variant,
            "drug": drug,
            "lig_ccd": lig_ccd,
            "resolution_a": obj["resolution"],
            "method": obj["method"],
            "space_group": obj["space_group"],
            "asu_protein_chains": obj["n_asu_chains"],
            "sym_mates_within_36a": n_sym_mates,
            "active_site_ca_rmsd_to_9qek_a": round(align_rmsds[pid], 3),
            "lig_mean_bfactor": round(obj["lig_bfac"], 1),
            "missing_aloop_residues": obj["al_missing_n"],
            "missing_ploop_residues": obj["ploop_missing_n"],
            "gatekeeper_res": obj["gk_name"],
            "hinge_p1_res": obj["hinge_p1_name"],
            "solvent_front_res": obj["sf_name"],
            "native_min_dist_gk_a": round(d_nat_gk, 2),
            "native_min_dist_hinge_p1_a": round(d_nat_hp1, 2),
            "native_min_dist_hinge_met_a": round(d_nat_hm, 2),
            "native_min_dist_sf_a": round(d_nat_sf, 2),
            "native_min_dist_d2033_a": round(d_nat_d, 2),
            "sup_dist_9qek_arg2032_a": round(d_9qek_arg, 2),
            "sup_dist_47lz_arg2032_a": round(d_47lz_arg, 2),
            "sup_dist_7vkn_arg595_a": round(d_7vkn_arg, 2),
            "sup_dist_4clj_met1196_a": round(d_4clj_met, 2),
            "sup_dist_4at3_trkb_phe633_a": round(d_trkb_phe, 2),
            "sup_dist_4at3_trkb_tyr635_a": round(d_trkb_tyr, 2),
            "sup_dist_7vko_trka_phe589_a": round(d_trka_phe, 2),
            "sup_dist_7vko_trka_tyr591_a": round(d_trka_tyr, 2),
            "lig_total_sasa_mono_a2": round(float(np.sum(sasa_mono)), 2),
            "lig_total_sasa_sym_a2": round(float(np.sum(sasa_sym)), 2),
            "top_exit_atom": obj["lig_names"][best_exit_idx],
            "top_exit_sasa_mono_a2": round(float(sasa_mono[best_exit_idx]), 2),
            "top_exit_sasa_sym_a2": round(float(sasa_sym[best_exit_idx]), 2),
            "top_exit_bond_angle_deg": round(best_bond_ang, 1),
            "top_exit_bond_ray_clear_mono_a": round(best_bond_clear, 2),
            "n_accessible_resolved_nz_lys": n_lys_acc if kinase == "ROS1" else np.nan,
        })

    sum_df = pd.DataFrame(summary_rows)
    exit_df = pd.DataFrame(exit_rows)
    lys_df = pd.DataFrame(lysine_rows)
    sum_df.to_csv(BASE_DIR / "ros1_pdb_sasa_summary.csv", index=False)
    exit_df.to_csv(BASE_DIR / "ros1_pdb_exit_vectors.csv", index=False)
    lys_df.to_csv(BASE_DIR / "ros1_pdb_lysines.csv", index=False)

    print("=== MODULE 4: 15-STRUCTURE HUMAN ROS1/TRK/ALK ATOMIC ATLAS ===")
    print(sum_df[["pdb_id", "kinase", "variant", "drug", "resolution_a", "active_site_ca_rmsd_to_9qek_a", "sup_dist_9qek_arg2032_a", "sup_dist_47lz_arg2032_a", "sup_dist_4clj_met1196_a", "sup_dist_4at3_trkb_phe633_a", "sup_dist_4at3_trkb_tyr635_a", "top_exit_atom", "top_exit_sasa_sym_a2", "n_accessible_resolved_nz_lys"]].to_string(index=False))
    print("\n--- Top Resolved-NZ Accessible Surface Lysines in 9QEK (G2032R ROS1 + Zidesamtinib) & 3ZBF (WT + Crizotinib) ---")
    print(lys_df[(lys_df["pdb_id"].isin(["9QEK", "3ZBF"])) & (lys_df["accessible_surface_lys_ge40"])].sort_values(["pdb_id", "nz_to_exit_dist_a"]).to_string(index=False))


if __name__ == "__main__":
    main()
