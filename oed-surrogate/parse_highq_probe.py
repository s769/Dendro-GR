#!/usr/bin/env python3
"""Parse exact Frontier MI250X timings, AMR mesh counts, stability, and c_hi/c_lo cost ratios
from the q=8 & q=12 Dendro-GR calibration probe runs."""
import re
import subprocess
from pathlib import Path
import numpy as np

PROOT = Path("/lustre/orion/geo165/proj-shared/srvenkat/Dendro-GR-runs/oed_highq_probe")
CASES = [
    ("q8_e15_lo_L15_13",  8.0, 2, 16, 550.0, "6146187"),
    ("q8_e15_hi_L17_14",  8.0, 8, 64, 550.0, "6146188"),
    ("q12_e14_lo_L16_14", 12.0, 4, 32, 750.0, "6146189"),
    ("q12_e14_hi_L18_15", 12.0, 8, 64, 750.0, "6146190"),
]


def parse_elapsed_sec(s):
    s = s.strip()
    if not s or s == "00:00:00":
        return 0.0
    parts = s.split("-")
    days = int(parts[0]) if len(parts) == 2 else 0
    hms = parts[-1].split(":")
    return days * 86400 + int(hms[0]) * 3600 + int(hms[1]) * 60 + int(hms[2])


def main():
    jids = ",".join(c[5] for c in CASES)
    out = subprocess.check_output(
        ["sacct", "-j", jids, "--format=JobID,State,Elapsed,AllocNodes,ExitCode", "-P", "-n"],
        text=True,
    )
    jinfo = {}
    for line in out.splitlines():
        if not line or "." in line.split("|")[0]:
            continue
        jid, st, el, nd, ec = line.split("|")[:5]
        jinfo[jid] = (st, el, parse_elapsed_sec(el), ec)

    print("=" * 116)
    print("FRONTIER MI250X HIGH-q (q=8 & q=12) CALIBRATION PROBE — MEASURED TIMINGS & NODE-HOUR PROJECTION")
    print("=" * 116)
    hdr = f"  {'Case':20s} | {'JobID':7s} {'State':9s} {'Elap':8s} | {'N':>2s} | {'t_max(M)':>8s} {'steps':>6s} | {'M/hr':>7s} | {'NH/100M':>7s} | {'Full NH':>8s} | {'Octants(tot)':>12s} {'MaxLv':>5s}"
    print(hdr)
    print("  " + "-" * (len(hdr) - 2))

    costs = {}
    for cname, q, nodes, np_ranks, t_full, jid in CASES:
        st, el, el_s, ec = jinfo.get(jid, ("UNKNOWN", "0:00:00", 0.0, "?"))
        d = PROOT / "runs" / cname
        bhf = d / "dat" / "dgr_BHLocations.dat"
        t_max, steps = 0.0, 0
        if bhf.exists():
            lines = [ln.strip() for ln in bhf.read_text().splitlines() if ln.strip() and not ln.startswith("TimeStep")]
            if lines:
                cols = lines[-1].split()
                steps, t_max = int(cols[0]), float(cols[1])
        # Parse log for latest step, dt, elements, max level, and startup overhead (~90-180s)
        lg = sorted(d.glob("run_*.log"))
        oct_tot, max_lv, u_alpha = 0, 0, ""
        if lg:
            txt = lg[-1].read_text(errors="ignore")
            m_st = re.findall(r"Executing step\s*:\s*(\d+)\s+current time\s*:([0-9.eE+-]+)", txt)
            if m_st:
                st_l, tm_l = int(m_st[-1][0]), float(m_st[-1][1])
                if tm_l > t_max:
                    steps, t_max = st_l, tm_l
            m_el = re.findall(r"elements=(\d+)", txt)
            if m_el:
                oct_tot = int(m_el[-1]) * np_ranks
            m_lv = re.findall(r"post remesh grid level\s*=\s*\(\d+,\s*(\d+)\)", txt)
            if m_lv:
                max_lv = int(m_lv[-1])
            m_al = re.findall(r"U_ALPHA \(min,max\)\s*:\s*\(([^)]+)\)", txt)
            if m_al:
                u_alpha = m_al[-1].strip()

        # Estimate steady-state M/hr (subtract ~105s grid/TPID init when el_s > 240s, plus report conservative raw rate!)
        eff_hr = max((el_s - 105.0) / 3600.0, 1e-4) if (el_s > 240.0 and t_max > 0) else max(el_s / 3600.0, 1e-4)
        m_per_hr = t_max / eff_hr if t_max > 0 else 0.0
        nh_100 = (nodes * 100.0 / m_per_hr) if m_per_hr > 0 else 0.0
        full_nh = nh_100 * (t_full / 100.0) if nh_100 > 0 else 0.0
        costs[cname] = (m_per_hr, nh_100, full_nh, oct_tot, max_lv, t_max, el_s)
        print(
            f"  {cname:20s} | {jid:7s} {st:9s} {el:8s} | {nodes:2d} | {t_max:8.2f} {steps:6d} | "
            f"{m_per_hr:7.2f} | {nh_100:7.2f} | {full_nh:8.1f} | {oct_tot:12d} {max_lv:5d}"
        )
        if u_alpha:
            print(f"     -> U_ALPHA=(min,max)=({u_alpha}) | full_T={t_full:.0f}M")

    print()
    for qtag, lo_k, hi_k in [("q=8", "q8_e15_lo_L15_13", "q8_e15_hi_L17_14"), ("q=12", "q12_e14_lo_L16_14", "q12_e14_hi_L18_15")]:
        c_lo, c_hi = costs[lo_k][2], costs[hi_k][2]
        if c_lo > 0 and c_hi > 0:
            print(f"  Measured {qtag} cost ratio c_hi / c_lo = {c_hi:.1f} / {c_lo:.1f} = {c_hi/c_lo:.2f}x!")


if __name__ == "__main__":
    main()
