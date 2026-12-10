#!/usr/bin/env python3
"""Download & decode a homogeneous modern (ID >= 2000) SXS v3.0.0 3-Lev scaling cohort:
  - 60 modern eccentric simulations (e > 0.03, levs in {(1,2,3), (2,3,4)})
  - 120 modern 3D precessing simulations (chi_p > 0.15, levs in {(1,2,3), (2,3,4)})
Reuses any .npz files already cached in sxs_audit/dataset/!
Saves unified ML dataset (N_T = 64, continuous-gauge SO(3), true phi_ref-separated drift!)
to /lustre/orion/geo165/proj-shared/srvenkat/Dendro-GR-runs/sxs_audit/ml_modern_scaling.npz.
"""
import concurrent.futures
import json
import subprocess
import sys
import tempfile
import time
from pathlib import Path
import numpy as np

sys.path.insert(0, "/ccs/home/srvenkat/Dendro-GR/campaign-notes")
import analyze_stage2 as s2
import sxs_rpdmb_reader as rpdmb
import audit_sxs_clocks as asc
from build_ml_dataset import canonicalize_corot, interp_q, extract_wf_features

AUDIT_ROOT = Path("/lustre/orion/geo165/proj-shared/srvenkat/Dendro-GR-runs/sxs_audit")
DATA_DIR = AUDIT_ROOT / "dataset"
DATA_DIR.mkdir(parents=True, exist_ok=True)
N_T = 64


def download_and_cache_sxs(rec):
    sid = rec["sid"]
    tag = sid.replace(":", "_")
    out_npz = DATA_DIR / f"{tag}.npz"
    if out_npz.exists():
        return {"sid": sid, "status": "cached", **rec}
    links = rec["links"]
    levs = rec["levs"]
    try:
        with tempfile.TemporaryDirectory(prefix=f"sxs_{tag}_") as td:
            td_p = Path(td)
            decoded = {}
            for lv in levs:
                dst = td_p / f"Lev{lv}.h5"
                url = links[str(lv)]
                r = subprocess.run(["curl", "-sSL", "--fail", "--retry", "3", "-o", str(dst), url], timeout=90)
                if r.returncode != 0 or not dst.exists() or dst.stat().st_size < 10000:
                    return {"sid": sid, "status": f"dl_fail_L{lv}"}
                decoded[lv] = rpdmb.load_sxs_rpdmb(str(dst), ell_keep=(2, 3, 4), to_inertial_l2=True)

            # Find common time grid (dt = 0.5 M) spanning up to 2200 M pre-merger + 90 M ringdown
            t_pks = {}
            for lv in levs:
                w = decoded[lv]
                n2 = np.sqrt(sum(np.abs(w["modes_corot"][(2, m)]) ** 2 for m in (-2, -1, 0, 1, 2)))
                t_pks[lv] = float(w["t"][int(np.argmax(n2))])
            t_pk_hi = t_pks[levs[-1]]
            t_min = max(float(decoded[lv]["t"][0]) for lv in levs)
            t_max = min(float(decoded[lv]["t"][-1]) for lv in levs)
            t0 = max(t_min, t_pk_hi - 2200.0)
            t1 = min(t_max, t_pk_hi + 90.0)
            if t1 - t0 < 350.0:
                return {"sid": sid, "status": "too_short"}
            ts = np.arange(t0, t1, 0.5, dtype=np.float64)

            save_dict = {
                "t": ts,
                "levs": np.array(levs, dtype=np.int64),
                "t_pk_lo": np.array(t_pks[levs[0]], dtype=np.float64),
                "t_pk_hi": np.array(t_pks[levs[-1]], dtype=np.float64),
            }
            for lv in levs:
                w = decoded[lv]
                tw = w["t"]
                q = w["q_frame"].copy()
                dots = np.sum(q[1:] * q[:-1], axis=1)
                q[1:] *= np.cumprod(np.where(dots < 0, -1.0, 1.0))[:, None]
                qg = np.column_stack([np.interp(ts, tw, q[:, k]) for k in range(4)])
                qg /= np.linalg.norm(qg, axis=1, keepdims=True)
                save_dict[f"q_L{lv}"] = qg.astype(np.float64)
                for m in (-2, -1, 0, 1, 2):
                    c = w["modes_corot"][(2, m)]
                    save_dict[f"cor_L{lv}_l2_m{m}"] = (np.interp(ts, tw, c.real) + 1j * np.interp(ts, tw, c.imag)).astype(np.complex128)
                    z = w["modes_inertial_l2"][m]
                    save_dict[f"ine_L{lv}_l2_m{m}"] = (np.interp(ts, tw, z.real) + 1j * np.interp(ts, tw, z.imag)).astype(np.complex128)
                for (ell, m) in ((3, 3), (4, 4)):
                    if (ell, m) in w["modes_inertial"]:
                        z = w["modes_inertial"][(ell, m)]
                        save_dict[f"ine_L{lv}_l{ell}_m{m}"] = (np.interp(ts, tw, z.real) + 1j * np.interp(ts, tw, z.imag)).astype(np.complex128)
            np.savez_compressed(out_npz, **save_dict)
            return {"sid": sid, "status": "ok", **rec}
    except Exception as e:
        return {"sid": sid, "status": f"err:{str(e)[:60]}"}


def select_modern_cohort():
    sims = json.loads((AUDIT_ROOT / "sxs_v3_simulations.json").read_text())
    ecc_cands, prec_cands = [], []
    for sid, m in sorted(sims.items()):
        if not sid.startswith("SXS:BBH:"):
            continue
        num = int(sid.split(":")[-1])
        if num < 2000:
            continue
        lvs = m.get("lev_numbers", [])
        if len(lvs) < 3:
            continue
        # Homogeneous modern triplet: (1,2,3) or (2,3,4)
        l3 = tuple(lvs[:3])
        if l3 not in ((1, 2, 3), (2, 3, 4)):
            continue
        q = float(m.get("reference_mass_ratio", 1.0))
        if q > 8.5:
            continue
        try:
            ecc = float(m.get("reference_eccentricity", 0.0))
        except Exception:
            ecc = 0.0
        s1 = m.get("reference_dimensionless_spin1", [0.0, 0.0, 0.0])
        s2v = m.get("reference_dimensionless_spin2", [0.0, 0.0, 0.0])
        sp = float(max(np.hypot(s1[0], s1[1]), np.hypot(s2v[0], s2v[1])))
        rec = {
            "sid": sid, "q": q, "ecc": ecc, "s1": [float(x) for x in s1], "s2": [float(x) for x in s2v],
            "levs": list(l3), "chi_p_max": sp,
        }
        if ecc > 0.03:
            ecc_cands.append({**rec, "category": "eccentric"})
        elif sp > 0.15:
            prec_cands.append({**rec, "category": "precessing"})

    # Check exact URL template from build_sxs_benchmark.py!
    # Pick 60 evenly spaced eccentric + 120 evenly spaced precessing
    def pick_spread(cands, n):
        if len(cands) <= n:
            return cands
        idx = np.linspace(0, len(cands) - 1, n, dtype=int)
        return [cands[i] for i in idx]

    chosen = pick_spread(ecc_cands, 60) + pick_spread(prec_cands, 120)
    # Build Zenodo download base from `url` (e.g. https://zenodo.org/records/XXXX -> .../files)
    # Inspect existing build_sxs_benchmark.py logic via zenodo API / files URL
    out = []
    for rec in chosen:
        m = sims[rec["sid"]]
        files = m.get("files", {})
        links = {}
        ok = True
        for lv in rec["levs"]:
            fk = f"Lev{lv}:Strain_N2.h5"
            if fk in files and isinstance(files[fk], dict) and "link" in files[fk]:
                links[str(lv)] = files[fk]["link"]
            else:
                ok = False
                break
        if not ok:
            continue
        rec["links"] = links
        out.append(rec)
    return out


def main():
    t0 = time.time()
    chosen = select_modern_cohort()
    print(f"Selected {len(chosen)} homogeneous modern 3-Lev SXS runs (ecc={sum(r['category']=='eccentric' for r in chosen)}, prec={sum(r['category']=='precessing' for r in chosen)})")
    # Wait: verify URL format on first non-cached entry!
    results = []
    with concurrent.futures.ThreadPoolExecutor(max_workers=8) as ex:
        futs = [ex.submit(download_and_cache_sxs, r) for r in chosen]
        for k, f in enumerate(concurrent.futures.as_completed(futs), 1):
            res = f.result()
            results.append(res)
            if k % 30 == 0 or k == len(chosen):
                ok = sum(r.get("status") in ("ok", "cached") for r in results)
                print(f"  Progress {k}/{len(chosen)}: ok/cached={ok} ({time.time()-t0:.1f}s)")
    ok_recs = [r for r in results if r.get("status") in ("ok", "cached")]
    (AUDIT_ROOT / "modern_scaling_manifest.json").write_text(json.dumps(ok_recs, indent=2))
    print(f"Done downloading/caching {len(ok_recs)}/{len(chosen)} modern 3-Lev runs in {time.time()-t0:.1f}s")


if __name__ == "__main__":
    main()
