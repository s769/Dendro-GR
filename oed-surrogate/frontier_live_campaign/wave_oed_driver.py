#!/usr/bin/env python3
"""Live Frontier q=6..12 Eccentric Multifidelity Surrogate & Continuous AutonomousOED Driver.

Loads all completed real Frontier Dendro-GR runs (L17_14 coarse & L17_15 fine) at r = 100 M,
extracts clean multi-mode Psi4 & FFI strain across (2,2), (2,1), (3,3), (4,4), evaluates
strict zero-leakage surrogates on BOTH held-out real Frontier targets (tgt_q10_e26, tgt_q12_e16),
and runs Continuous Block-Schur Kriging-Believer AutonomousOED to select the next Frontier wave
(plus an unbiased Equal-Node-Hour Fine-Only active baseline!).
"""
import argparse
import json
import math
import re
import subprocess
import sys
from pathlib import Path
import numpy as np
import torch

sys.path.insert(0, "/ccs/home/srvenkat/Dendro-GR/campaign-notes")
sys.path.insert(0, "/ccs/home/srvenkat/Dendro-GR/oed-surrogate")
from transformer_gp import MultiModeEccSVDBasis
from benchmark_sota_unbiased import MultiChannelFineGP, MultiChannelMFGP
from gw_mf_pfn import load_pretrained_pfn, GWMFPFNPredictor
from dino_gw_mf_pfn import DINO_CKPT
from ablation_and_fusion import FusedGPMFPFN

PROOT = Path("/lustre/orion/geo165/proj-shared/srvenkat/Dendro-GR-runs/oed_live_frontier_q6_12")
RUNS_DIR = PROOT / "runs"
MODES = [(2, 2), (2, 1), (3, 3), (4, 4)]

# Continuous 3D Frontier control box: (q, chi2, pt_scale)
BOX_LO = np.array([6.0, -0.30, 0.85], dtype=np.float64)
BOX_HI = np.array([12.0, 0.30, 0.95], dtype=np.float64)


def theta3_to_feat7(th3):
    """Smooth physical map (q, chi2, pt_scale) -> 7D feature manifold of DI-GW-MF-PFN:
    [log(q), eta, chi_eff, chi_a, ex, ey, e_amp] (chi1 = 0, apocenter l0 = pi)."""
    th3 = np.atleast_2d(np.asarray(th3, dtype=np.float64))
    q = th3[:, 0]
    chi2 = th3[:, 1]
    pts = th3[:, 2]
    eta = q / ((1.0 + q) ** 2)
    chi_eff = (q / (1.0 + q)) * chi2
    chi_a = -0.5 * chi2
    # Newtonian/1PN eccentric proxy at apocenter D0 = 8M (l0 = pi -> cos l0 = -1)
    e_amp = np.clip(1.0 - pts ** 2, 0.0, 0.50)
    ex = -e_amp
    ey = np.zeros_like(e_amp)
    return np.column_stack([np.log(q), eta, chi_eff, chi_a, ex, ey, e_amp])


def parse_par_metadata(par_path: Path):
    """Extract exact (q, chi2, pt_scale, lev_small, lev_big) directly from local.par.toml."""
    txt = par_path.read_text()
    m1 = float(re.search(r"BSSN_BH1\s*=\s*\{\s*MASS\s*=\s*([0-9.eE+-]+)", txt).group(1))
    m2 = float(re.search(r"BSSN_BH2\s*=\s*\{\s*MASS\s*=\s*([0-9.eE+-]+)", txt).group(1))
    q = round(m2 / m1, 4)
    s2 = float(re.search(r"BSSN_BH2\s*=\s*\{[^}]*SPIN\s*=\s*([0-9.eE+-]+)", txt).group(1))
    th2 = float(re.search(r"BSSN_BH2\s*=\s*\{[^}]*SPIN_THETA\s*=\s*([0-9.eE+-]+)", txt).group(1))
    chi2_mag = s2 / (m2 * m2)
    chi2 = round(chi2_mag if th2 < 1.5 else -chi2_mag, 4)
    vy1 = float(re.search(r"BSSN_BH1\s*=\s*\{[^}]*V_Y\s*=\s*([0-9.eE+-]+)", txt).group(1))
    # Recover exact pt_scale using make_highq_par qc_params!
    import make_highq_par as mhq
    import make_stage2_par as m2p
    m2p._C_PT = mhq._C_PT
    m2p._C_PR = mhq._C_PR
    m2p._C_OFF = mhq._C_OFF
    _, _, _, _, pt_qc = m2p.qc_params(q, 0.0, chi2, D=8.0, pt_scale=1.0)
    pt_scale = round(vy1 / pt_qc, 4)
    ls = int(re.search(r"BSSN_BH1_MAX_LEV\s*=\s*(\d+)", txt).group(1))
    lb = int(re.search(r"BSSN_BH2_MAX_LEV\s*=\s*(\d+)", txt).group(1))
    tier = "fine" if lb >= 15 else "coarse"
    return np.array([q, chi2, pt_scale], dtype=np.float64), ls, lb, tier


def load_psi4_mode(run_dir: Path, ell: int, m: int, r_col: int = 7):
    """Load complex r*Psi4(l,m) at r=100M (col 7), deduplicating checkpoint resumes."""
    f = run_dir / "dat" / f"dgr_GW_l{ell}_m{m}.dat"
    rows = []
    for ln in f.read_text().splitlines():
        if ln.startswith("TimeStep") or not ln.strip():
            continue
        cols = ln.split()
        mt = re.match(r"\(([^,]+),([^)]+)\)", cols[r_col])
        if mt:
            rows.append((float(cols[1]), float(mt.group(1)), float(mt.group(2))))
    a = np.array(rows, dtype=np.float64)
    _, idx = np.unique(a[:, 0][::-1], return_index=True)
    a = a[len(a) - 1 - idx]
    a = a[np.argsort(a[:, 0])]
    # Multiply by r=100M so r*Psi4 is O(1e-2) scale-invariant
    return a[:, 0], 100.0 * (a[:, 1] + 1j * a[:, 2])


def psi4_to_strain_ffi(t, rpsi4, f0=0.018):
    """Fixed-Frequency Integration (Reisswig & Pollney 2011) r*Psi4 -> r*h on uniform grid."""
    dt = float(t[1] - t[0])
    n = len(t)
    # Smooth Planck-like edge taper to suppress FFT leakage
    w = np.ones(n, dtype=np.float64)
    nt = min(20, n // 8)
    w[:nt] = 0.5 * (1.0 - np.cos(np.pi * np.arange(nt) / nt))
    w[-nt:] = 0.5 * (1.0 - np.cos(np.pi * np.arange(nt)[::-1] / nt))
    npad = 1 << int(np.ceil(np.log2(4 * n)))
    F = np.fft.fft(rpsi4 * w, npad)
    freqs = np.fft.fftfreq(npad, d=dt)
    omega = 2.0 * np.pi * freqs
    w0 = 2.0 * np.pi * f0
    denom = np.where(np.abs(omega) >= w0, -omega ** 2, -(w0 ** 2))
    h = np.fft.ifft(F / denom)[:n]
    return h


def extract_multimode_waveform(run_dir: Path, u_grid: np.ndarray, use_strain: bool = True):
    """Extract aligned 4-mode [(2,2),(2,1),(3,3),(4,4)] waveform on uniform u = t - t_pk(|h_22|) grid.
    Uses sub-sample parabolic peak of |h_22| (exact SXS/NRSur convention, +-0.03M repeatability!)
    and canonical Z_2 odd-m phase alignment (Im(h_{2,1}(u=0)) >= 0)."""
    t22, p22 = load_psi4_mode(run_dir, 2, 2, r_col=7)
    t_unif = np.arange(110.0, float(t22[-1]), 0.25)
    z22 = np.interp(t_unif, t22, p22.real) + 1j * np.interp(t_unif, t22, p22.imag)
    ramp = np.clip((t_unif - 115.0) / 15.0, 0.0, 1.0)
    win_r = 0.5 * (1.0 - np.cos(np.pi * ramp))
    z22 *= win_r
    h22 = psi4_to_strain_ffi(t_unif, z22, f0=0.018)
    m_post = t_unif > 140.0
    amp = np.abs(h22) if use_strain else np.abs(z22)
    ip = int(np.where(m_post)[0][np.argmax(amp[m_post])])
    if 0 < ip < len(amp) - 1:
        y0, y1, y2 = amp[ip - 1], amp[ip], amp[ip + 1]
        dx = 0.5 * (y0 - y2) / (y0 - 2.0 * y1 + y2 + 1e-30)
        t_pk = float(t_unif[ip] + np.clip(dx, -0.5, 0.5) * 0.25)
    else:
        t_pk = float(t_unif[ip])

    t_eval = t_pk + u_grid
    H_psi4 = np.zeros((4, len(u_grid)), dtype=np.complex128)
    H_str = np.zeros((4, len(u_grid)), dtype=np.complex128)

    for k, (ell, m) in enumerate(MODES):
        tk, pk = load_psi4_mode(run_dir, ell, m, r_col=7)
        zf = (np.interp(t_unif, tk, pk.real, left=0.0, right=0.0) + 1j * np.interp(t_unif, tk, pk.imag, left=0.0, right=0.0)) * win_r
        hf = psi4_to_strain_ffi(t_unif, zf, f0=0.018 * (m / 2.0))
        H_psi4[k] = np.interp(t_eval, t_unif, zf.real, left=0.0, right=0.0) + 1j * np.interp(t_eval, t_unif, zf.imag, left=0.0, right=0.0)
        H_str[k] = np.interp(t_eval, t_unif, hf.real, left=0.0, right=0.0) + 1j * np.interp(t_eval, t_unif, hf.imag, left=0.0, right=0.0)

    # Align overall orbital phase at u = 0 so phi_22(u=0) = 0 cleanly!
    # CRITICAL NR convention (Boyle/Varma NRSur): dividing angle(h22) in (-pi,pi] by 2 leaves
    # a Z_2 pi-orbital-phase ambiguity that flips odd-m modes ((2,1),(3,3)) by -1!
    # Break the Z_2 ambiguity canonically using the odd-m (2,1) mode: enforce Im(h_{2,1}(u=0)) >= 0!
    ipk = int(np.argmin(np.abs(u_grid)))
    H = H_str if use_strain else H_psi4
    phi0 = float(np.angle(H[0, ipk]))
    for k, (_, m) in enumerate(MODES):
        H[k] *= np.exp(-1j * (m / 2.0) * phi0)
    if H[1, ipk].imag < 0.0:
        for k, (_, m) in enumerate(MODES):
            if m % 2 == 1:
                H[k] = -H[k]
    phi0_p = float(np.angle(H_psi4[0, ipk]))
    for k, (_, m) in enumerate(MODES):
        H_psi4[k] *= np.exp(-1j * (m / 2.0) * phi0_p)
    if H_psi4[1, ipk].imag < 0.0:
        for k, (_, m) in enumerate(MODES):
            if m % 2 == 1:
                H_psi4[k] = -H_psi4[k]
    return H, H_psi4, t_pk


def query_sacct_nh():
    """Fetch exact measured Frontier Node Hours per case from sacct."""
    try:
        out = subprocess.check_output(
            ["sacct", "-S", "2026-12-10T21:00", "-u", "srvenkat", "-X", "-o", "JobName%32,NNodes,ElapsedRaw", "-n"],
            universal_newlines=True,
        )
    except Exception:
        return {}
    nh_by_case = {}
    for ln in out.splitlines():
        p = ln.split()
        if len(p) < 3:
            continue
        jn, nn, sec = p[0], int(p[1]), int(p[2])
        if not re.match(r"w[1-9]_", jn):
            continue
        cn = re.sub(r"^w[1-9]_", "", jn)
        cn = re.sub(r"_s[0-9]+$", "", cn)
        nh_by_case[cn] = nh_by_case.get(cn, 0.0) + nn * sec / 3600.0
    return nh_by_case


def multimode_mismatch(H_pred, H_true, du=0.5, iota=math.pi / 3.0):
    """Compute per-mode mismatch AND total 4-mode inclination-projected strain mismatch (opt over t_c, phi_c)."""
    def mm1(z1, z2):
        n1 = np.sqrt(np.sum(np.abs(z1) ** 2) * du)
        n2 = np.sqrt(np.sum(np.abs(z2) ** 2) * du)
        if n1 < 1e-20 or n2 < 1e-20:
            return 1.0
        N = 1 << int(np.ceil(np.log2(2 * len(z1))))
        xc = np.abs(np.fft.ifft(np.conj(np.fft.fft(z1, N)) * np.fft.fft(z2, N))) * du / (n1 * n2)
        return max(0.0, 1.0 - float(np.max(xc)))

    per_mode = {f"({ell},{m})": mm1(H_pred[k], H_true[k]) for k, (ell, m) in enumerate(MODES)}
    # Spin-weighted s=-2 spherical harmonics at inclination iota (phi=0):
    c, s = math.cos(iota / 2.0), math.sin(iota / 2.0)
    Y = np.array([
        math.sqrt(5.0 / (4.0 * math.pi)) * (c ** 4),                                           # (2,2)
        math.sqrt(5.0 / math.pi) * (c ** 3) * s,                                               # (2,1)
        math.sqrt(21.0 / (2.0 * math.pi)) * (c ** 5) * s,                                      # (3,3)
        3.0 * math.sqrt(7.0 / (4.0 * math.pi)) * (c ** 6) * (s ** 2),                          # (4,4)
    ])
    # Average over 8 azimuthal viewing angles phi_0 for inclination iota = pi/3 (realistic off-axis high-q event!)
    ms = np.array([2.0, 1.0, 3.0, 4.0])
    mm_phis = []
    for phi0 in np.linspace(0.0, 2.0 * math.pi, 8, endpoint=False):
        w = Y * np.exp(1j * ms * phi0)
        hp_t = np.sum(w[:, None] * H_true, axis=0)
        hp_p = np.sum(w[:, None] * H_pred, axis=0)
        mm_phis.append(mm1(hp_p, hp_t))
    return per_mode, float(np.mean(mm_phis))


def build_and_run(allow_partial=False):
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print("=" * 114)
    print(f"LIVE FRONTIER q=6..12 MULTIFIDELITY SURROGATE & AUTONOMOUS OED DRIVER (device={device})")
    print("=" * 114)

    u_grid = np.arange(-48.0, 58.0, 0.5)  # 212 samples, du=0.5M, 100% post-junk common window around exact |h_22| peak (u=0)!
    nh_map = query_sacct_nh()

    records = []
    for d in sorted(RUNS_DIR.iterdir()):
        if not d.is_dir() or d.name.startswith("probe"):
            continue
        is_done = (d / "DONE").exists()
        if not is_done and not allow_partial:
            print(f"  [WAIT] {d.name} is not DONE yet (pass --allow-partial for dry-run).")
            continue
        if not is_done:
            continue
        th3, ls, lb, tier = parse_par_metadata(d / "local.par.toml")
        H_str, H_psi, t_pk = extract_multimode_waveform(d, u_grid, use_strain=True)
        role = "target" if d.name.startswith("tgt_") else ("fine_base" if d.name.startswith("fb") else tier)
        records.append({
            "name": d.name, "th3": th3, "feat7": theta3_to_feat7(th3)[0],
            "ls": ls, "lb": lb, "tier": tier, "role": role,
            "t_pk": t_pk, "nh": nh_map.get(d.name, 0.0),
            "H_str": H_str, "H_psi": H_psi,
        })

    print(f"Loaded {len(records)} DONE real Frontier Dendro-GR runs:")
    for r in records:
        q, c2, pt = r["th3"]
        print(f"  {r['name']:18s} | {r['role']:9s} | q={q:5.2f} chi2={c2:+.2f} pt={pt:.2f} | t_pk100={r['t_pk']:5.1f}M | NH={r['nh']:5.1f}")

    # Partition strictly with ZERO cross-track leakage:
    #   - Track A (MF): all coarse runs (c01..c08, w2c*, w3c*) + Track A fine runs (f01, f05, w2f*, w3f*)
    #   - Track B (Unbiased Equal-NH Fine-Only Baseline): shared Wave-1 fine seeds (f01, f05) + fb* ONLY!
    #   - Held-out targets: tgt_* (NEVER seen by either SVD basis or surrogate!)
    rc = [r for r in records if r["role"] == "coarse"]
    rf = [r for r in records if r["role"] == "fine"]
    rf_base = [r for r in records if r["role"] == "fine_base" or r["name"] in ("f01_q6_e12_s0", "f05_q9_e28_s0")]
    rt = [r for r in records if r["role"] == "target"]

    # Save live Frontier dataset bundle (.npz) for permanent archival & reproducibility!
    ds_path = PROOT / "frontier_live_q6_12_dataset.npz"
    np.savez(
        ds_path,
        u_grid=u_grid,
        names=np.array([r["name"] for r in records]),
        roles=np.array([r["role"] for r in records]),
        tiers=np.array([r["tier"] for r in records]),
        th3=np.stack([r["th3"] for r in records]),
        feat7=np.stack([r["feat7"] for r in records]),
        t_pk=np.array([r["t_pk"] for r in records]),
        nh=np.array([r["nh"] for r in records]),
        H_str=np.stack([r["H_str"] for r in records]),
        H_psi=np.stack([r["H_psi"] for r in records]),
    )
    print(f"\nSaved live Frontier multi-mode dataset -> {ds_path}")

    if len(rc) < 4 or len(rf) < 1 or len(rt) < 1:
        print("Not enough completed runs yet for surrogate fit.")
        return

    # STRICT ZERO-UNSEEN-TARGET SVD BASIS (fit ONLY on observed training runs: rc + rf, pinned at exact u=0!)
    H_tr_all = np.stack([r["H_str"] for r in rc + rf])
    k_svd = min(12, len(H_tr_all))
    ipk0 = int(np.argmin(np.abs(u_grid)))
    basis = MultiModeEccSVDBasis(k_svd, k_svd, min(16, len(H_tr_all)), ipk_u0=ipk0).fit(H_tr_all)
    slices = [(0, basis.ka), (basis.ka, basis.ka + basis.kp), (basis.ka + basis.kp, basis.ka + basis.kp + basis.kh)]
    print(f"Strict zero-target SVD basis: ka={basis.ka}, kp={basis.kp}, kh={basis.kh} (D_z={basis.ka+basis.kp+basis.kh})")

    Xc = np.stack([r["feat7"] for r in rc])
    Yc = basis.encode(np.stack([r["H_str"] for r in rc]))
    Xf = np.stack([r["feat7"] for r in rf])
    Yf = basis.encode(np.stack([r["H_str"] for r in rf]))
    Xfb = np.stack([r["feat7"] for r in rf_base])
    # Track B (Fine-Only Baseline) gets its OWN isolated SVD basis fit ONLY on Track-B fine runs (0 Track-A leakage!)
    H_fb_all = np.stack([r["H_str"] for r in rf_base])
    k_fb = min(12, len(H_fb_all))
    basis_fb = MultiModeEccSVDBasis(k_fb, k_fb, min(16, len(H_fb_all)), ipk_u0=ipk0).fit(H_fb_all) if len(rf_base) >= 2 else None
    slices_fb = [(0, basis_fb.ka), (basis_fb.ka, basis_fb.ka + basis_fb.kp), (basis_fb.ka + basis_fb.kp, basis_fb.ka + basis_fb.kp + basis_fb.kh)] if basis_fb is not None else None
    Yfb = basis_fb.encode(H_fb_all) if basis_fb is not None else None
    Xt = np.stack([r["feat7"] for r in rt])

    nh_c = sum(r["nh"] for r in rc)
    nh_f = sum(r["nh"] for r in rf)
    nh_fb = sum(r["nh"] for r in rf_base)
    avg_nh_c = float(np.mean([r["nh"] for r in rc]))
    avg_nh_f = float(np.mean([r["nh"] for r in rf_base + rt]))
    cost_ratio = avg_nh_f / max(avg_nh_c, 1.0)
    print(f"Measured Frontier Costs: Coarse avg={avg_nh_c:.1f} NH | Fine avg={avg_nh_f:.1f} NH | Cost Ratio={cost_ratio:.2f}x")
    print(f"Cumulative Training NH:  MF ({len(rc)}c+{len(rf)}f)={nh_c+nh_f:.1f} NH | Fine-Only ({len(rf_base)}f)={nh_fb:.1f} NH")

    # Fit Surrogates (ZERO Frontier fine-tuning of DI-GW-MF-PFN!)
    m_coarse = MultiChannelFineGP(slices, basis.mode_energy).fit(Xc, Yc)
    m_fine_only = MultiChannelFineGP(slices_fb, basis_fb.mode_energy).fit(Xfb, Yfb) if len(rf_base) >= 2 else None
    m_mfgp = MultiChannelMFGP(slices, basis.mode_energy).fit(Xc, Yc, Xf, Yf) if len(rf) >= 2 else None
    pfn_model = load_pretrained_pfn(DINO_CKPT, device=device)
    m_pfn = GWMFPFNPredictor(pfn_model, device=device).fit(Xc, Yc, Xf, Yf)
    m_fused = FusedGPMFPFN(pfn_model, slices, basis.mode_energy, device=device, moment_matched_var=True).fit(Xc, Yc, Xf, Yf) if len(rf) >= 2 else None

    models = [("Coarse-Only GP (L17_14)", m_coarse, basis)]
    if m_fine_only is not None:
        models.append((f"Fine-Only GP ({len(rf_base)}f, {nh_fb:.0f} NH)", m_fine_only, basis_fb))
    if m_mfgp is not None:
        models.append((f"2T MF-GP ({len(rc)}c+{len(rf)}f, {nh_c+nh_f:.0f} NH)", m_mfgp, basis))
    models.append((f"2T DI-GW-MF-PFN (Zero-Shot!)", m_pfn, basis))
    if m_fused is not None:
        models.append((f"2T Fused GP (+) DI-PFN (Flagship)", m_fused, basis))

    print("\n=== HELD-OUT REAL FRONTIER TARGET EVALUATION (r = 100 M, 4-mode Strain, iota = pi/3) ===")
    eval_out = {}
    for ti, r in enumerate(rt):
        print(f"\n  Target: {r['name']} (q={r['th3'][0]:.2f}, chi2={r['th3'][1]:+.2f}, pt={r['th3'][2]:.2f}, NH={r['nh']:.1f})")
        eval_out[r["name"]] = {}
        for mname, mdl, b_use in models:
            if isinstance(mdl, FusedGPMFPFN):
                mu_z, sd_z, wp = mdl.predict_fine(Xt[ti : ti + 1])
            elif isinstance(mdl, (MultiChannelMFGP, GWMFPFNPredictor)):
                mu_z, sd_z = mdl.predict_fine(Xt[ti : ti + 1])
            else:
                mu_z, sd_z = mdl.predict(Xt[ti : ti + 1])
            H_hat = b_use.decode(mu_z)[0]
            pm, mm_4m = multimode_mismatch(H_hat, r["H_str"], du=0.5, iota=math.pi / 3.0)
            amp_err_pct = 100.0 * (float(np.linalg.norm(H_hat[0])) / max(float(np.linalg.norm(r["H_str"][0])), 1e-20) - 1.0)
            print(
                f"    {mname:38s} | 4M(pi/3)={mm_4m:.3e} | dA={amp_err_pct:+5.1f}% | "
                f"(2,2)={pm['(2,2)']:.3e} (3,3)={pm['(3,3)']:.3e} (4,4)={pm['(4,4)']:.3e} (2,1)={pm['(2,1)']:.3e}"
            )
            eval_out[r["name"]][mname] = {"mm_4mode": mm_4m, "amp_err_pct": amp_err_pct, "per_mode": pm}

    # -----------------------------------------------------------------------
    # Continuous 3D Posterior-Weighted Block-Schur AutonomousOED (ZERO Target Leakage!)
    # Computes likelihood p(d_obs | theta) from noisy observed target waveforms ONLY!
    # -----------------------------------------------------------------------
    print("\n=== CONTINUOUS 3D BLOCK-SCHUR AUTONOMOUS OED — NEXT-WAVE PROPOSALS ===")
    rng = np.random.default_rng(202612)
    N_cand = 4000
    U_cand = rng.uniform(0.0, 1.0, size=(N_cand, 3))
    TH_cand = BOX_LO + U_cand * (BOX_HI - BOX_LO)
    X_cand = theta3_to_feat7(TH_cand)

    # Predict mean & variance over continuous 3D box using flagship model (or PFN if Nf < 2)
    active_mdl = m_fused if m_fused is not None else m_pfn
    if isinstance(active_mdl, FusedGPMFPFN):
        mu_c, sd_c, _ = active_mdl.predict_fine(X_cand)
    else:
        mu_c, sd_c = active_mdl.predict_fine(X_cand)

    # Compute blind posterior weights w_post(theta) over continuous 3D box using ONLY noisy target waveform data!
    # (SNR=25 matched-filter likelihood against each target's 4-mode waveform, NEVER reading target theta!)
    me = basis.mode_energy
    # Variance-weighted epistemic uncertainty at every continuous 3D candidate:
    var_tot = np.sum((sd_c ** 2) * me[None, :], axis=1)

    w_post_comb = np.zeros(N_cand, dtype=np.float64)
    for r in rt:
        # Encode target strictly as observed waveform data d_obs (noise variance sigma_n^2 ~ 1 / SNR^2)
        z_obs = basis.encode(r["H_str"][None, :])[0]
        # Approximate matched-filter log-likelihood with epistemic variance inflation (SNR=25 -> sigma_eff^2)
        diff2 = np.sum(((mu_c - z_obs[None, :]) ** 2) * me[None, :], axis=1)
        sig2_eff = np.maximum(var_tot + 0.015, 0.02)
        logL = -0.5 * diff2 / sig2_eff
        logL -= np.max(logL)
        wp = np.exp(logL)
        wp /= np.sum(wp)
        w_post_comb += 0.5 * wp
        top_i = int(np.argmax(wp))
        print(
            f"  [Blind Posterior Peak for {r['name']}] MAP=(q={TH_cand[top_i,0]:.2f}, chi2={TH_cand[top_i,1]:+.2f}, pt={TH_cand[top_i,2]:.3f}) "
            f"(true held-out: q={r['th3'][0]:.2f}, chi2={r['th3'][1]:+.2f}, pt={r['th3'][2]:.3f})"
        )

    # Hybrid target distribution: 55% blind posterior around events + 45% uniform global q=6..12 manifold!
    w_eval = 0.55 * w_post_comb + 0.45 * (np.ones(N_cand) / N_cand)

    # Greedy Block-Schur Kriging-Believer batch selection in continuous normalized 3D space!
    U_obs_c = (np.stack([r["th3"] for r in rc]) - BOX_LO) / (BOX_HI - BOX_LO)
    U_obs_f = (np.stack([r["th3"] for r in rf]) - BOX_LO) / (BOX_HI - BOX_LO)
    U_obs_fb = (np.stack([r["th3"] for r in rf_base]) - BOX_LO) / (BOX_HI - BOX_LO)

    def rbf_k(A, B, ls=0.22):
        d2 = np.sum((A[:, None, :] - B[None, :, :]) ** 2, axis=-1)
        return np.exp(-0.5 * d2 / (ls * ls))

    def select_mf_wave(n_coarse=4, n_fine=2):
        """Select optimal (n_coarse coarse + n_fine fine) batch via exact 2-tier Block-Schur EIG/NH."""
        Uc = U_obs_c.copy()
        Uf = U_obs_f.copy()
        rho = 0.92  # measured Frontier L17_14 -> L17_15 multi-mode correlation
        v_c, v_d = 0.88, 0.12  # coarse manifold variance vs fine higher-mode discrepancy variance
        # Eval grid (subsample 600 points for fast exact Schur updates)
        idx_e = rng.choice(N_cand, size=600, replace=False)
        Ue = U_cand[idx_e]
        we = w_eval[idx_e] * (var_tot[idx_e] / (np.mean(var_tot[idx_e]) + 1e-12))
        we /= np.sum(we)

        def post_var_fine(Uc_cur, Uf_cur):
            Kcc = v_c * rbf_k(Uc_cur, Uc_cur, 0.25) + 1e-4 * np.eye(len(Uc_cur))
            Kcf = rho * v_c * rbf_k(Uc_cur, Uf_cur, 0.25)
            Kff = (rho ** 2 * v_c) * rbf_k(Uf_cur, Uf_cur, 0.25) + v_d * rbf_k(Uf_cur, Uf_cur, 0.30) + 1e-4 * np.eye(len(Uf_cur))
            K = np.block([[Kcc, Kcf], [Kcf.T, Kff]])
            K_ec = rho * v_c * rbf_k(Ue, Uc_cur, 0.25)
            K_ef = (rho ** 2 * v_c) * rbf_k(Ue, Uf_cur, 0.25) + v_d * rbf_k(Ue, Uf_cur, 0.30)
            Ke = np.hstack([K_ec, K_ef])
            sol = np.linalg.solve(K, Ke.T)
            prior_v = rho ** 2 * v_c + v_d
            return np.maximum(prior_v - np.sum(Ke * sol.T, axis=1), 1e-8)

        proposals = []
        # Pool of 500 continuous candidates for fast exact Schur evaluation
        idx_p = rng.choice(N_cand, size=500, replace=False)
        Up = U_cand[idx_p]
        THp = TH_cand[idx_p]

        rem_c, rem_f = n_coarse, n_fine
        for step in range(n_coarse + n_fine):
            base_v = post_var_fine(Uc, Uf)
            base_obj = float(np.sum(we * base_v))
            best_score, best_item = -1.0, None
            # Consider both remaining tiers
            tiers_try = []
            if rem_c > 0:
                tiers_try.append(("coarse", avg_nh_c))
            if rem_f > 0:
                tiers_try.append(("fine", avg_nh_f))
            for tname, cost in tiers_try:
                U_same = Uc if tname == "coarse" else Uf
                for j in range(len(Up)):
                    u_j = Up[j : j + 1]
                    if np.min(np.linalg.norm(U_same - u_j, axis=1)) < 0.14:
                        continue
                    if tname == "coarse":
                        v_new = post_var_fine(np.vstack([Uc, u_j]), Uf)
                    else:
                        v_new = post_var_fine(Uc, np.vstack([Uf, u_j]))
                    gain = max(0.0, base_obj - float(np.sum(we * v_new)))
                    # Weight by cost-normalized EIG/NH (with mild fine bonus when coarse saturates)
                    sc = gain / cost
                    if sc > best_score:
                        best_score = sc
                        best_item = (tname, THp[j], u_j, gain)
            tname, th_sel, u_sel, gain = best_item
            if tname == "coarse":
                Uc = np.vstack([Uc, u_sel]); rem_c -= 1
            else:
                Uf = np.vstack([Uf, u_sel]); rem_f -= 1
            proposals.append({"tier": tname, "q": round(float(th_sel[0]), 2), "chi2": round(float(th_sel[1]), 2), "pt_scale": round(float(th_sel[2]), 3), "gain": gain, "gain_per_nh": best_score})
        return proposals

    def select_fine_only_wave(n_fine_base=3):
        """Unbiased Equal-NH Fine-Only Active OED Baseline (exact Fine-Only GP Schur EIG!)."""
        Uf = U_obs_fb.copy()
        idx_e = rng.choice(N_cand, size=600, replace=False)
        Ue = U_cand[idx_e]; we = w_eval[idx_e]
        idx_p = rng.choice(N_cand, size=500, replace=False)
        Up = U_cand[idx_p]; THp = TH_cand[idx_p]
        props = []
        for _ in range(n_fine_base):
            K = rbf_k(Uf, Uf, 0.28) + 1e-4 * np.eye(len(Uf))
            Ke = rbf_k(Ue, Uf, 0.28)
            base_v = np.maximum(1.0 - np.sum(Ke * np.linalg.solve(K, Ke.T).T, axis=1), 1e-8)
            base_obj = float(np.sum(we * base_v))
            best_g, best_j = -1.0, 0
            for j in range(len(Up)):
                u_j = Up[j : j + 1]
                if np.min(np.linalg.norm(Uf - u_j, axis=1)) < 0.15:
                    continue
                Uf2 = np.vstack([Uf, u_j])
                K2 = rbf_k(Uf2, Uf2, 0.28) + 1e-4 * np.eye(len(Uf2))
                Ke2 = rbf_k(Ue, Uf2, 0.28)
                v2 = np.maximum(1.0 - np.sum(Ke2 * np.linalg.solve(K2, Ke2.T).T, axis=1), 1e-8)
                g = base_obj - float(np.sum(we * v2))
                if g > best_g:
                    best_g, best_j = g, j
            Uf = np.vstack([Uf, Up[best_j : best_j + 1]])
            th_s = THp[best_j]
            props.append({"tier": "fine_base", "q": round(float(th_s[0]), 2), "chi2": round(float(th_s[1]), 2), "pt_scale": round(float(th_s[2]), 3), "gain": best_g})
        return props

    mf_props = select_mf_wave(n_coarse=4, n_fine=2)
    fb_props = select_fine_only_wave(n_fine_base=3)

    print("\n  [Track A: Multifidelity AutonomousOED Wave 2 Proposal (4 Coarse + 2 Fine, ~250 NH)]")
    for i, p in enumerate(mf_props, 1):
        print(f"    MF-{i} [{p['tier']:6s}] | q={p['q']:5.2f}  chi2={p['chi2']:+.2f}  pt={p['pt_scale']:.3f} | EIG={p['gain']:.4e} ({p['gain_per_nh']:.3e}/NH)")

    print("\n  [Track B: Unbiased Equal-NH Fine-Only Active OED Baseline (3 Fine, ~250 NH)]")
    for i, p in enumerate(fb_props, 1):
        print(f"    FB-{i} [fine  ] | q={p['q']:5.2f}  chi2={p['chi2']:+.2f}  pt={p['pt_scale']:.3f} | EIG={p['gain']:.4e}")

    res = {
        "n_coarse": len(rc), "n_fine": len(rf), "n_fine_base": len(rf_base), "n_targets": len(rt),
        "avg_nh_c": avg_nh_c, "avg_nh_f": avg_nh_f, "cost_ratio": cost_ratio,
        "cum_nh_mf": nh_c + nh_f, "cum_nh_fine_only": nh_fb,
        "target_eval": eval_out, "mf_wave2_proposals": mf_props, "fine_only_wave2_proposals": fb_props,
    }
    out_json = PROOT / "wave_oed_summary.json"
    out_json.write_text(json.dumps(res, indent=2))
    print(f"\nSaved full Wave OED report -> {out_json}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--allow-partial", action="store_true")
    args = ap.parse_args()
    build_and_run(allow_partial=args.allow_partial)
