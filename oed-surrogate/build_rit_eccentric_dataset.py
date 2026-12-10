#!/usr/bin/env python3
"""Download and prepare RIT Release 5 High-q & High-Eccentricity Moving-Puncture BSSN NR Waveforms!

Targets the exact scarce regimes where SXS is sparse and analytical EOB models degrade:
  - High mass ratios Q = 4..32 (including 28 runs at Q=8.55, 9 at Q=6, 5 at Q=7, 45 at Q=4, plus Q=15 & Q=32!)
  - High eccentricities e = 0.20..0.65 across Q = 1..32!
Reconstructs exact LVK NR-HDF5 ROM-splines for (2,2), (2,1), (3,3), (4,4) on u_rel in [-1200, +60] M
(and also saves a [-600, +60] M high-e subset for shorter high-e mergers!), with gauge-invariant
(e_x, e_y) = (e cos l, e sin l) extracted at common t_ref!"""
import concurrent.futures
import html
import json
import re
import sys
import urllib.request
from pathlib import Path
import h5py
import numpy as np
from scipy.interpolate import InterpolatedUnivariateSpline

sys.path.insert(0, "/ccs/home/srvenkat/Dendro-GR/oed-surrogate")
from prepare_eccentric_dataset import extract_ecc_vec_single

RIT_ROOT = Path("/lustre/orion/geo165/proj-shared/srvenkat/Dendro-GR-runs/rit_catalog")
H5_DIR = RIT_ROOT / "h5"
H5_DIR.mkdir(parents=True, exist_ok=True)
BASE_URL = "https://ccrgpages.rit.edu/~RITCatalog/"


def parse_rit_index():
    txt = (RIT_ROOT / "index.html").read_text(errors="ignore")
    rows = re.findall(r"<tr[^>]*>(.*?)</tr>", txt, re.S | re.I)
    recs = []
    for r in rows:
        tds = [re.sub(r"<[^>]+>", "", html.unescape(c)).strip() for c in re.findall(r"<td[^>]*>(.*?)</td>", r, re.S | re.I)]
        hrefs = re.findall(r'href="([^"]+ExtrapStrain[^"]+)"', r)
        if len(tds) < 17 or "RIT:" not in tds[0] or not hrefs:
            continue
        if tds[3] not in ("Aligned", "Nonspinning"):
            continue
        try:
            q_r = float(tds[6])
            Q = (1.0 / q_r) if (0.0 < q_r <= 1.0) else q_r
            s1z = float(tds[9]) if tds[9] not in ("", "-") else 0.0
            s2z = float(tds[12]) if tds[12] not in ("", "-") else 0.0
            # Note RIT convention: m1 <= m2 (q = m1/m2 <= 1), so large BH is BH2 -> swap so m1 >= m2 (SXS convention!)
            if q_r < 1.0:
                chi1z, chi2z = s2z, s1z
            else:
                chi1z, chi2z = s1z, s2z
            ecc = float(tds[13]) if tds[13] not in ("", "-") else 0.0
            tm = float(tds[15]) if tds[15] not in ("", "-") else 0.0
        except Exception:
            continue
        # Select: (a) ALL Q >= 3.9 eccentric inspiral runs (0.02 <= e <= 0.65, t_mrg >= 350 M)
        #         (b) High-eccentricity Q = 1..3 runs (0.20 <= e <= 0.60, t_mrg >= 600 M)
        if (Q >= 3.9 and 0.02 <= ecc <= 0.65 and tm >= 350.0) or (Q < 3.9 and 0.20 <= ecc <= 0.60 and tm >= 600.0):
            recs.append({
                "sid": tds[0], "res": tds[1], "type": tds[3],
                "q": float(Q), "s1z": float(chi1z), "s2z": float(chi2z),
                "ecc_meta": float(ecc), "t_mrg": float(tm), "href": hrefs[0],
            })
    return recs


def download_one(rec):
    fname = Path(rec["href"]).name
    dst = H5_DIR / fname
    if dst.exists() and dst.stat().st_size > 10000:
        return rec, dst, "cached"
    url = BASE_URL + rec["href"]
    try:
        req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
        with urllib.request.urlopen(req, timeout=30) as resp:
            data = resp.read()
        if len(data) < 10000:
            return rec, None, "too_small"
        dst.write_bytes(data)
        return rec, dst, "ok"
    except Exception as e:
        return rec, None, f"err:{e}"


def eval_rom_mode(f, l, m, u_eval):
    ak, pk = f"amp_l{l}_m{m}", f"phase_l{l}_m{m}"
    if ak not in f or pk not in f:
        return None
    xa, ya, da = f[f"{ak}/X"][:], f[f"{ak}/Y"][:], int(f[f"{ak}/deg"][()])
    xp, yp, dp = f[f"{pk}/X"][:], f[f"{pk}/Y"][:], int(f[f"{pk}/deg"][()])
    if u_eval[0] < max(xa[0], xp[0]) - 2.0 or u_eval[-1] > min(xa[-1], xp[-1]) + 2.0:
        return None
    sa = InterpolatedUnivariateSpline(xa, ya, k=min(da, 3), ext=3)
    sp = InterpolatedUnivariateSpline(xp, yp, k=min(dp, 3), ext=3)
    return np.maximum(sa(u_eval), 0.0) * np.exp(1j * sp(u_eval))


def main():
    recs = parse_rit_index()
    # Cap Q<3.9 high-e subset to 50 evenly spaced so total download is ~140 runs (~400 MB, ~30s!)
    hi_q = [r for r in recs if r["q"] >= 3.9]
    lo_q = [r for r in recs if r["q"] < 3.9]
    if len(lo_q) > 50:
        lo_q.sort(key=lambda r: (r["q"], r["ecc_meta"]))
        idx = np.linspace(0, len(lo_q) - 1, 50, dtype=int)
        lo_q = [lo_q[i] for i in idx]
    selected = hi_q + lo_q
    print(f"Selected {len(selected)} RIT Release 5 eccentric runs ({len(hi_q)} with Q>=4, {len(lo_q)} high-e Q<4)...", flush=True)

    ok_pairs = []
    with concurrent.futures.ThreadPoolExecutor(max_workers=8) as ex:
        for rec, dst, st in ex.map(download_one, selected):
            if dst is not None:
                ok_pairs.append((rec, dst))
    print(f"Downloaded/cached {len(ok_pairs)}/{len(selected)} RIT HDF5 waveforms.", flush=True)

    # Extract clean multi-mode waveforms on BOTH u_1200 ([-1200, +60]) and u_600 ([-600, +60])
    for tag, u_start, t_ref in [("1200M", -1200.0, -500.0), ("600M", -600.0, -300.0)]:
        u_rel = np.arange(u_start, 60.0, 2.0, dtype=np.float64)
        ipk = int(np.argmin(np.abs(u_rel)))
        ms = np.array([2, 1, 3, 4], dtype=np.float64)
        sids, theta5, feat7, ecc_meta_l, H_l = [], [], [], [], []
        for rec, dst in ok_pairs:
            try:
                with h5py.File(dst, "r") as f:
                    # Find exact peak of |h22| to align u=0 cleanly!
                    xa = f["amp_l2_m2/X"][:]; ya = f["amp_l2_m2/Y"][:]
                    t_pk = float(xa[int(np.argmax(ya))])
                    u_q = t_pk + u_rel
                    modes = [eval_rom_mode(f, l, m, u_q) for (l, m) in ((2, 2), (2, 1), (3, 3), (4, 4))]
                    if any(x is None for x in modes):
                        continue
                    H4 = np.stack(modes, axis=0)
                    if not np.all(np.isfinite(H4)):
                        continue
                    # Standardize global sign, orbital phase sign, P22(0)=0, and odd-m pi-phase canonically!
                    # (Matches SXS / SEOBNRv5EHM convention: angle(h22(0))=0, Re(h44(0))>0, Re(h33(0))>0)
                    P22 = np.unwrap(np.angle(H4[0]))
                    if P22[0] > P22[ipk]:
                        H4 = np.conj(H4)
                    phi0 = 0.5 * float(np.unwrap(np.angle(H4[0]))[ipk])
                    H4 = H4 * np.exp(-1j * ms[:, None] * phi0)
                    # Fix global strain sign (-1 in RIT LVK convention -> shifts Re(h44(0)) < 0!)
                    if abs(H4[3, ipk]) > 1e-6 and H4[3, ipk].real < 0.0:
                        H4 = -H4
                        phi0 = 0.5 * float(np.angle(H4[0, ipk]))
                        H4 = H4 * np.exp(-1j * ms[:, None] * phi0)
                    # Fix pi orbital-phase ambiguity on odd-m modes (2,1) and (3,3)
                    if abs(H4[2, ipk]) > 1e-4:
                        if H4[2, ipk].real < 0.0:
                            H4[1] = -H4[1]
                            H4[2] = -H4[2]
                    elif abs(H4[1, ipk]) > 1e-4:
                        if (H4[1, ipk] * np.exp(-1j * 0.78)).real < 0.0:
                            H4[1] = -H4[1]
                            H4[2] = -H4[2]
                    ex, ey, ea = extract_ecc_vec_single(u_rel, H4[0], t_ref=t_ref)
                    if not (np.isfinite(ex) and np.isfinite(ey) and ea < 0.85):
                        continue
                    q, s1z, s2z = rec["q"], rec["s1z"], rec["s2z"]
                    eta = q / ((1.0 + q) ** 2)
                    ce = (q * s1z + s2z) / (1.0 + q)
                    ca = 0.5 * (s1z - s2z)
                    sids.append(rec["sid"])
                    theta5.append([q, s1z, s2z, ex, ey])
                    feat7.append([np.log(q), eta, ce, ca, ex, ey, ea])
                    ecc_meta_l.append(rec["ecc_meta"])
                    H_l.append(H4)
            except Exception:
                continue
        out_p = RIT_ROOT / f"rit_eccentric_{tag}.npz"
        np.savez_compressed(
            out_p, sids=np.array(sids), u_rel=u_rel,
            theta5=np.array(theta5, dtype=np.float64), feat7=np.array(feat7, dtype=np.float64),
            ecc_meta=np.array(ecc_meta_l, dtype=np.float64), H_hi=np.array(H_l, dtype=np.complex128),
        )
        if sids:
            th = np.array(theta5); em = np.array(ecc_meta_l)
            print(f"Saved RIT {tag}: N={len(sids)} runs -> {out_p} | Q in [{th[:,0].min():.2f}, {th[:,0].max():.2f}] (Q>=6: {sum(th[:,0]>=5.9)}, Q>=8: {sum(th[:,0]>=7.9)}), e_meta in [{em.min():.3f}, {em.max():.3f}]", flush=True)


if __name__ == "__main__":
    main()
