#!/usr/bin/env python3
"""Assemble the full SXS v3.0.0 multi-resolution aligned/nonspinning eccentric BBH catalog (~198 runs).

Downloads and decodes Lev_lo and Lev_hi (plus Lev_mid if >=3 levs) for every SXS v3.0.0 BBH
simulation with reference_eccentricity >= 0.02 and chi_p < 0.05, reusing any .npz files already
cached in /lustre/orion/geo165/proj-shared/srvenkat/Dendro-GR-runs/sxs_audit/dataset/.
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
import sxs_rpdmb_reader as rpdmb

AUDIT_ROOT = Path("/lustre/orion/geo165/proj-shared/srvenkat/Dendro-GR-runs/sxs_audit")
DATA_DIR = AUDIT_ROOT / "dataset"
OED_ROOT = Path("/lustre/orion/geo165/proj-shared/srvenkat/Dendro-GR-runs/oed_eccentric")
OED_ROOT.mkdir(parents=True, exist_ok=True)


def download_one(rec):
    sid = rec["sid"]
    tag = sid.replace(":", "_")
    out_npz = DATA_DIR / f"{tag}.npz"
    if out_npz.exists():
        # Verify it has at least 2 levs and modes
        try:
            d = np.load(out_npz)
            if len(d["levs"]) >= 2:
                return {**rec, "status": "cached", "levs_saved": [int(x) for x in d["levs"]]}
        except Exception:
            pass
    levs = rec["levs"]
    links = rec["links"]
    try:
        with tempfile.TemporaryDirectory(prefix=f"ecc_{tag}_") as td:
            td_p = Path(td)
            decoded = {}
            for lv in levs:
                dst = td_p / f"Lev{lv}.h5"
                r = subprocess.run(["curl", "-sSL", "--fail", "--retry", "3", "-o", str(dst), links[str(lv)]], timeout=90)
                if r.returncode != 0 or not dst.exists() or dst.stat().st_size < 10000:
                    return {**rec, "status": f"dl_fail_L{lv}"}
                decoded[lv] = rpdmb.load_sxs_rpdmb(str(dst), ell_keep=(2, 3, 4), to_inertial_l2=True)

            t_pks = {}
            for lv in levs:
                w = decoded[lv]
                n2 = np.sqrt(sum(np.abs(w["modes_corot"][(2, m)]) ** 2 for m in (-2, -1, 0, 1, 2)))
                t_pks[lv] = float(w["t"][int(np.argmax(n2))])
            t_pk_hi = t_pks[levs[-1]]
            t_min = max(float(decoded[lv]["t"][0]) for lv in levs)
            t_max = min(float(decoded[lv]["t"][-1]) for lv in levs)
            t0 = max(t_min, t_pk_hi - 2500.0)
            t1 = min(t_max, t_pk_hi + 95.0)
            if t1 - t0 < 250.0:
                return {**rec, "status": "too_short"}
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
            return {**rec, "status": "ok", "levs_saved": levs}
    except Exception as e:
        return {**rec, "status": f"err:{str(e)[:60]}"}


def main():
    t0 = time.time()
    sims = json.loads((AUDIT_ROOT / "sxs_v3_simulations.json").read_text())
    cands = []
    for sid, m in sorted(sims.items()):
        if not sid.startswith("SXS:BBH:"):
            continue
        lvs = m.get("lev_numbers", [])
        if len(lvs) < 2:
            continue
        try:
            ecc = float(m.get("reference_eccentricity"))
        except Exception:
            continue
        if ecc < 0.02:
            continue
        q = float(m.get("reference_mass_ratio", 1.0))
        s1 = [float(x) for x in m.get("reference_dimensionless_spin1", [0, 0, 0])]
        s2 = [float(x) for x in m.get("reference_dimensionless_spin2", [0, 0, 0])]
        sp = float(max(np.hypot(s1[0], s1[1]), np.hypot(s2[0], s2[1])))
        if sp >= 0.05:
            continue
        files = m.get("files", {})
        ok_lvs = [lv for lv in lvs if f"Lev{lv}:Strain_N2.h5" in files and "link" in files[f"Lev{lv}:Strain_N2.h5"]]
        if len(ok_lvs) < 2:
            continue
        # Keep [lowest, middle, highest] if >=3 else [lowest, highest]
        pick = [ok_lvs[0], ok_lvs[len(ok_lvs) // 2], ok_lvs[-1]] if len(ok_lvs) >= 3 else [ok_lvs[0], ok_lvs[-1]]
        links = {str(lv): files[f"Lev{lv}:Strain_N2.h5"]["link"] for lv in pick}
        # Also keep reference orbital frequency and mean anomaly metadata if present
        cands.append({
            "sid": sid, "q": q, "ecc_meta": ecc, "s1z": s1[2], "s2z": s2[2],
            "levs": pick, "links": links,
            "ref_omega": float(np.linalg.norm(m.get("reference_orbital_frequency", [0, 0, 0.015]))),
            "ref_mean_anom": m.get("reference_mean_anomaly", None),
        })

    print(f"Assembling {len(cands)} multi-Lev aligned/nonspinning eccentric SXS runs...")
    results = []
    with concurrent.futures.ThreadPoolExecutor(max_workers=8) as ex:
        futs = [ex.submit(download_one, r) for r in cands]
        for k, f in enumerate(concurrent.futures.as_completed(futs), 1):
            res = f.result()
            results.append(res)
            if k % 30 == 0 or k == len(cands):
                ok = sum(r.get("status") in ("ok", "cached") for r in results)
                print(f"  Progress {k}/{len(cands)}: ok/cached={ok} ({time.time()-t0:.1f}s)")
    ok_recs = sorted([r for r in results if r.get("status") in ("ok", "cached")], key=lambda x: x["sid"])
    # Strip links before saving manifest
    clean_recs = [{k: v for k, v in r.items() if k != "links"} for r in ok_recs]
    (OED_ROOT / "eccentric_manifest.json").write_text(json.dumps(clean_recs, indent=2))
    print(f"Done! {len(clean_recs)}/{len(cands)} multi-Lev eccentric runs ready in {time.time()-t0:.1f}s -> {OED_ROOT / 'eccentric_manifest.json'}")


if __name__ == "__main__":
    main()
