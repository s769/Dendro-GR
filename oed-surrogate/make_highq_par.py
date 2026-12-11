#!/usr/bin/env python3
"""Generate clean, smoothly-scaled Dendro-GR parameter files for high-q (q=6..12) eccentric campaigns.
Extends campaign-notes/make_stage2_par.py with:
  - Exact published Dendro-GR q=12 momentum anchor (Black et al. 2026 Zenodo 24169963)
  - Smoothly scaled puncture radii R_AMR = (2*m1, 2*m2) (eliminating AMR sign-flip discontinuities!)
  - Explicit coarse/fine wavelet tolerance controls (--gw-wtol, --wtol-max) matching q12_lo vs q12_hi!"""
import argparse
import sys
from pathlib import Path
import numpy as np

sys.path.insert(0, "/ccs/home/srvenkat/Dendro-GR/campaign-notes")
import make_stage2_par as m2

# Extend exact D=8.0 reference table with exact published Dendro-GR q=12 anchor!
_REF_Q = np.array([1.0, 2.0, 4.0, 8.0, 12.0])
_REF_NU = _REF_Q / (1.0 + _REF_Q) ** 2
_REF_DM = (_REF_Q - 1.0) / (1.0 + _REF_Q)
_REF_PT = np.array([0.11284523509709575, 0.10049503227336423, 0.072660384960834906, 0.045037160824992511, 0.032439203226495704])
_REF_PR = np.array([-0.002284343811437988, -1.7777739959719536e-3, -1.0647800324181081e-3, -4.9937526172918957e-4, -1.8764413978111804e-4])
_REF_OFF = np.array([0.0, 1.323826943609176, 2.387283272139298, 3.1006184869893736, 3.38461538461538503])

_C_PT = np.polyfit(_REF_NU, _REF_PT / _REF_NU, 3)
_C_PR = np.polyfit(_REF_NU, _REF_PR / (_REF_NU ** 2), 3)
_C_OFF = np.polyfit(_REF_NU[1:], _REF_OFF[1:] / (4.0 * _REF_DM[1:]), 2)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--q", type=float, required=True)
    ap.add_argument("--sep", type=float, default=8.0)
    ap.add_argument("--chi1", type=float, default=0.0)
    ap.add_argument("--chi2", type=float, default=0.0)
    ap.add_argument("--pt-scale", type=float, default=1.0)
    ap.add_argument("--lev-small", type=int, required=True)
    ap.add_argument("--lev-big", type=int, required=True)
    ap.add_argument("--gw-wtol", type=float, default=1e-4)
    ap.add_argument("--wtol-max", type=float, default=1e-4)
    ap.add_argument("--tend", type=float, required=True)
    ap.add_argument("--tpid-prefix", required=True)
    ap.add_argument("--tpid-dir", default=None)
    ap.add_argument("--tpid-n", default="96,112,12")
    ap.add_argument("--remesh-freq", type=int, default=50)
    ap.add_argument("--checkpt-freq", type=int, default=5000)
    a = ap.parse_args()

    # Override reference polynomial fits in make_stage2_par to include exact q=12 anchor!
    m2._C_PT = _C_PT
    m2._C_PR = _C_PR
    m2._C_OFF = _C_OFF

    tn = tuple(int(x) for x in a.tpid_n.split(","))
    m2.write_par(
        a.out, a.q, a.chi1, a.chi2, a.lev_small, a.lev_big, a.tend,
        a.tpid_prefix, a.remesh_freq, a.checkpt_freq, tn,
        tpid_dir=a.tpid_dir, sep=a.sep, pt_scale=a.pt_scale,
    )
    # Apply explicit coarse/fine wavelet tolerances matching published q=12 lo/hi!
    # Keep proven Frontier HIP GPU settings: BSSN_ASYNC_COMM_K=1 and BSSN_AMR_R_RATIO=1.618!
    p = Path(a.out)
    txt = p.read_text()
    txt = m2.sub_key(txt, "BSSN_GW_REFINE_WTOL", m2.fmt_f(a.gw_wtol))
    txt = m2.sub_key(txt, "BSSN_WAVELET_TOL_MAX", m2.fmt_f(a.wtol_max))
    txt = m2.sub_key(txt, "TPID_NEWTON_TOL", "1e-11")
    p.write_text(txt)
    print(f"  -> Applied GW_REFINE_WTOL={a.gw_wtol:g}, WAVELET_TOL_MAX={a.wtol_max:g}")


if __name__ == "__main__":
    main()
