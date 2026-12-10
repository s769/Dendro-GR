#!/usr/bin/env python3
"""Build a curated 120-simulation multi-resolution SXS v3.0.0 BBH dataset for:
  1. Cross-code (SpEC vs Dendro-GR) generalized clock validation:
       - Nonspinning (high-q up to q=15)
       - Aligned spin (strong hang-up, long inspirals)
       - 3D Precessing spins (orbital clock tau(u) + coprecessing SO(3) frame delta_q(u))
       - Eccentric orbits (1-clock vs 2-clock orbital + radial/periastron anomaly)
  2. Training & benchmarking the Diagnostic-Conditioned In-Context Clock Transformer
     against Raw Coarse, Peak-Aligned Fine-only GP, and Polynomial Clock-GP.
"""
import concurrent.futures
import json
import os
import sys
import urllib.request
from pathlib import Path
import numpy as np

sys.path.insert(0, "/ccs/home/srvenkat/Dendro-GR/campaign-notes")
import sxs_rpdmb_reader as rpdmb

AUDIT_ROOT = Path("/lustre/orion/geo165/proj-shared/srvenkat/Dendro-GR-runs/sxs_audit")
SIMS_JSON = AUDIT_ROOT / "sxs_v3_simulations.json"
OUT_DIR = AUDIT_ROOT / "dataset"


def pick_sims(sims, n_per_cat=30):
    buckets = {"nonspinning": [], "aligned": [], "precessing": [], "eccentric": []}
    for sid, meta in sorted(sims.items()):
        if not sid.startswith("SXS:BBH:"):
            continue
        files = meta.get("files", {})
        levs = sorted(meta.get("lev_numbers", []))
        valid_levs = [lv for lv in levs if f"Lev{lv}:Strain_N2.h5" in files]
        if len(valid_levs) < 2:
            continue
        q = meta.get("reference_mass_ratio")
        ecc = meta.get("reference_eccentricity")
        s1 = meta.get("reference_dimensionless_spin1")
        s2 = meta.get("reference_dimensionless_spin2")
        if not isinstance(q, (int, float)) or not isinstance(ecc, (int, float)):
            continue
        if not (isinstance(s1, list) and len(s1) == 3 and isinstance(s2, list) and len(s2) == 3):
            continue
        if q < 0.99 or q > 20.0:
            continue
        s1p = float(np.hypot(s1[0], s1[1]))
        s2p = float(np.hypot(s2[0], s2[1]))
        s1m = float(np.linalg.norm(s1))
        s2m = float(np.linalg.norm(s2))
        n_orbs = meta.get("number_of_orbits") or 0.0
        if not isinstance(n_orbs, (int, float)) or n_orbs < 6.0:
            continue

        # Sort key prefers >=3 Levs and spread in (q, chi, ecc)
        has3 = 1 if len(valid_levs) >= 3 else 0
        rec = {
            "sid": sid,
            "levs": valid_levs,
            "q": float(q),
            "ecc": float(ecc),
            "s1": [float(x) for x in s1],
            "s2": [float(x) for x in s2],
            "n_orbs": float(n_orbs),
            "ref_time": float(meta.get("reference_time") or 0.0),
            "has3": has3,
        }
        if ecc >= 0.05 and ecc <= 0.55 and q <= 6.0:
            buckets["eccentric"].append(rec)
        elif ecc < 0.01:
            if max(s1p, s2p) >= 0.25 and q <= 8.5:
                buckets["precessing"].append(rec)
            elif max(s1p, s2p) < 0.01 and max(abs(s1[2]), abs(s2[2])) >= 0.15 and q <= 8.5:
                buckets["aligned"].append(rec)
            elif max(s1m, s2m) < 0.01:
                buckets["nonspinning"].append(rec)

    selected = []
    rng = np.random.default_rng(42)
    for cat, items in buckets.items():
        # Prefer 3+ Lev simulations first, stratified across primary parameter
        if cat == "nonspinning":
            items.sort(key=lambda r: (-r["has3"], r["q"]))
        elif cat == "aligned":
            items.sort(key=lambda r: (-r["has3"], r["q"], r["s1"][2] + r["s2"][2]))
        elif cat == "precessing":
            items.sort(key=lambda r: (-r["has3"], r["q"], max(np.hypot(*r["s1"][:2]), np.hypot(*r["s2"][:2]))))
        else:
            items.sort(key=lambda r: (-r["has3"], r["ecc"]))
        if len(items) <= n_per_cat:
            chosen = items
        else:
            # Take evenly spaced indices across the sorted list (prioritizing has3 pool if >= n_per_cat)
            pool3 = [r for r in items if r["has3"]]
            pool = pool3 if len(pool3) >= n_per_cat else items
            idx = np.linspace(0, len(pool) - 1, n_per_cat, dtype=int)
            chosen = [pool[i] for i in sorted(set(idx))]
        for r in chosen:
            r["category"] = cat
            selected.append(r)
        print(f"  Category {cat:12s}: {len(items):4d} available -> selected {len(chosen):2d} (3+ Lev: {sum(r['has3'] for r in chosen)})")
    return selected


def download_and_convert(rec, sims):
    sid = rec["sid"]
    tag = sid.replace(":", "_")
    out_npz = OUT_DIR / f"{tag}.npz"
    if out_npz.exists():
        return {"sid": sid, "status": "cached", **rec}

    files = sims[sid]["files"]
    levs = rec["levs"]
    # Pick lowest, middle (if >=3), and highest Lev
    if len(levs) >= 3:
        pick_levs = [levs[0], levs[len(levs) // 2], levs[-1]]
    else:
        pick_levs = [levs[0], levs[-1]]

    h5_dir = AUDIT_ROOT / "raw_h5" / tag
    h5_dir.mkdir(parents=True, exist_ok=True)
    decoded = {}
    for lv in pick_levs:
        fk = f"Lev{lv}:Strain_N2.h5"
        url = files[fk]["link"]
        h5p = h5_dir / f"Lev{lv}_Strain_N2.h5"
        if not h5p.exists() or h5p.stat().st_size < 1000:
            req = urllib.request.Request(url, headers={"User-Agent": "DendroGR-FrontierAudit/1.0"})
            with urllib.request.urlopen(req, timeout=60) as resp:
                h5p.write_bytes(resp.read())
        decoded[lv] = rpdmb.load_sxs_rpdmb(str(h5p), ell_keep=(2, 3, 4), to_inertial_l2=True)
        # Remove raw h5 after decoding to keep Lustre clean and lean
        h5p.unlink(missing_ok=True)

    # Save uniform-dt (0.5 M) arrays over [max(ref_time, t_pk_hi - 2500), t_pk_hi + 90]
    # Keep BOTH exact raw t_pk_lo and t_pk_hi so merger-time shift is preserved!
    lv_lo, lv_hi = pick_levs[0], pick_levs[-1]
    w_hi = decoded[lv_hi]
    t_hi = w_hi["t"]
    # Total l=2 norm peak (frame-invariant!)
    n2_hi = np.sqrt(sum(np.abs(w_hi["modes_corot"][(2, m)]) ** 2 for m in (-2, -1, 0, 1, 2)))
    t_pk_hi = float(t_hi[int(np.argmax(n2_hi))])
    w_lo = decoded[lv_lo]
    t_lo = w_lo["t"]
    n2_lo = np.sqrt(sum(np.abs(w_lo["modes_corot"][(2, m)]) ** 2 for m in (-2, -1, 0, 1, 2)))
    t_pk_lo = float(t_lo[int(np.argmax(n2_lo))])

    t_start = max(rec["ref_time"], float(t_lo[0]), float(t_hi[0]), min(t_pk_lo, t_pk_hi) - 2500.0)
    t_end = min(float(t_lo[-1]), float(t_hi[-1]), max(t_pk_lo, t_pk_hi) + 90.0)
    if t_end - t_start < 400.0:
        return {"sid": sid, "status": "too_short", **rec}

    t_grid = np.arange(t_start, t_end, 0.5)
    save_dict = {
        "t": t_grid,
        "levs": np.array(pick_levs, dtype=np.int32),
        "t_pk_lo": np.float64(t_pk_lo),
        "t_pk_hi": np.float64(t_pk_hi),
    }

    def interp_complex(t_src, z_src, tg):
        return np.interp(tg, t_src, z_src.real) + 1j * np.interp(tg, t_src, z_src.imag)

    def interp_quat(t_src, q_src, tg):
        # Continuous sign along time before linear interp + normalize
        q = q_src.copy()
        dots = np.sum(q[1:] * q[:-1], axis=1)
        flips = np.cumprod(np.where(dots < 0, -1.0, 1.0))
        q[1:] *= flips[:, None]
        qo = np.column_stack([np.interp(tg, t_src, q[:, k]) for k in range(4)])
        qo /= np.linalg.norm(qo, axis=1, keepdims=True)
        return qo

    # Store l=2 (all m=-2..2) + (3,3), (3,2), (4,4) in both corotating and inertial frames + q_frame
    keep_modes = [(2, -2), (2, -1), (2, 0), (2, 1), (2, 2), (3, -3), (3, 2), (3, 3), (4, -4), (4, 4)]
    for lv in pick_levs:
        w = decoded[lv]
        ts = w["t"]
        save_dict[f"q_L{lv}"] = interp_quat(ts, w["q_frame"], t_grid)
        save_dict[f"lf_L{lv}"] = np.column_stack([np.interp(t_grid, ts, w["log_frame"][:, k]) for k in range(3)])
        for l, m in keep_modes:
            save_dict[f"cor_L{lv}_l{l}_m{m}"] = interp_complex(ts, w["modes_corot"][(l, m)], t_grid).astype(np.complex64)
            save_dict[f"ine_L{lv}_l{l}_m{m}"] = interp_complex(ts, w["modes_inertial"][(l, m)], t_grid).astype(np.complex64)

    np.savez_compressed(out_npz, **save_dict)
    return {
        "sid": sid,
        "status": "ok",
        "pick_levs": pick_levs,
        "t_start": float(t_start),
        "t_end": float(t_end),
        "t_pk_lo": t_pk_lo,
        "t_pk_hi": t_pk_hi,
        "dt_pk": t_pk_lo - t_pk_hi,
        **rec,
    }


def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    sims = json.load(open(SIMS_JSON))
    selected = pick_sims(sims, n_per_cat=30)
    print(f"Downloading & decoding {len(selected)} SXS multi-Lev simulations into {OUT_DIR} ...")
    results = []
    with concurrent.futures.ThreadPoolExecutor(max_workers=8) as ex:
        futs = [ex.submit(download_and_convert, rec, sims) for rec in selected]
        for i, fut in enumerate(concurrent.futures.as_completed(futs), 1):
            try:
                res = fut.result()
                results.append(res)
                if i % 15 == 0 or i == len(selected):
                    ok = sum(1 for r in results if r["status"] in ("ok", "cached"))
                    print(f"  Progress: {i}/{len(selected)} ({ok} ok)")
            except Exception as e:
                print(f"  [ERR] {e}")
    manifest = OUT_DIR / "manifest.json"
    manifest.write_text(json.dumps(results, indent=2))
    ok = [r for r in results if r["status"] in ("ok", "cached")]
    print(f"DONE: {len(ok)}/{len(selected)} SXS multi-Lev simulations saved to {manifest}")


if __name__ == "__main__":
    main()
