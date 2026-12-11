#!/usr/bin/env python3
"""Live Frontier q=6..12 Dendro-GR Campaign Status & Node-Hour Tracker."""
import re
import subprocess
from pathlib import Path

PROOT = Path("/lustre/orion/geo165/proj-shared/srvenkat/Dendro-GR-runs/oed_live_frontier_q6_12")


def main():
    print("=" * 114)
    print("LIVE FRONTIER q=6..12 DENDRO-GR CLOSED-LOOP CAMPAIGN MONITOR")
    print("=" * 114)
    # Active Slurm jobs for this campaign
    sq = subprocess.check_output(
        ["squeue", "-u", "srvenkat", "-o", "%.10i %.24j %.8T %.10M %.5D %R"],
        universal_newlines=True,
    )
    camp_lines = [ln for ln in sq.splitlines() if "w1_" in ln or "dgr_w1" in ln or "w2_" in ln or "w3_" in ln or "JOBID" in ln]
    print("\n".join(camp_lines))

    runs_dir = PROOT / "runs"
    if not runs_dir.exists():
        return
    print("\n" + "-" * 124)
    print(f"  {'Case':20s} | {'Status':8s} | {'t_max / T_end':>15s} | {'D(t)':>6s} | {'Steps':>7s} | {'Octants':>9s} | {'U_ALPHA (min, max)':>24s} | {'Segs':>4s}")
    print("  " + "-" * 120)
    for d in sorted(runs_dir.iterdir()):
        if not d.is_dir():
            continue
        status = "DONE" if (d / "DONE").exists() else ("FAILED" if (d / "FAILED").exists() else "ACTIVE")
        tend = 0.0
        par = d / "local.par.toml"
        if par.exists():
            m = re.search(r"BSSN_RK_TIME_END\s*=\s*([0-9.eE+-]+)", par.read_text())
            if m: tend = float(m.group(1))
        t_max, steps, sep_d = 0.0, 0, None
        bhf = d / "dat" / "dgr_BHLocations.dat"
        if bhf.exists():
            lines = [ln.strip() for ln in bhf.read_text().splitlines() if ln.strip() and not ln.startswith("TimeStep")]
            if lines:
                c = lines[-1].split()
                steps, t_max = int(c[0]), float(c[1])
                if len(c) >= 8:
                    dx, dy, dz = float(c[2]) - float(c[5]), float(c[3]) - float(c[6]), float(c[4]) - float(c[7])
                    sep_d = (dx * dx + dy * dy + dz * dz) ** 0.5
        logs = sorted(d.glob("run_*.log"))
        octs, u_al = 0, "-"
        if logs:
            txt = logs[-1].read_text(errors="ignore")
            m_st = re.findall(r"Executing step\s*:\s*(\d+)\s+current time\s*:([0-9.eE+-]+)", txt)
            if m_st and float(m_st[-1][1]) > t_max:
                steps, t_max = int(m_st[-1][0]), float(m_st[-1][1])
            m_el = re.findall(r"elements=(\d+)", txt)
            if m_el:
                m_np = re.search(r"npes\s*:(\d+)", txt)
                np_r = int(m_np.group(1)) if m_np else (64 if ("tgt_" in d.name or d.name.startswith("f")) else 16)
                octs = int(m_el[-1]) * np_r
            m_al = re.findall(r"U_ALPHA \(min,max\)\s*:\s*\(([^)]+)\)", txt)
            if m_al:
                u_al = m_al[-1].strip()
        d_str = f"{sep_d:5.2f}M" if sep_d is not None else "     -"
        print(f"  {d.name:20s} | {status:8s} | {t_max:6.1f} / {tend:5.0f}M | {d_str:>6s} | {steps:7d} | {octs:9d} | {u_al:>24s} | {len(logs):4d}")


if __name__ == "__main__":
    main()
