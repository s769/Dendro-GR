#!/usr/bin/env python3
"""Unified Monitor for Phase 1 (q=6..12 Waves 1-3) + Phase 3 (Generic 9D Precessing + Eccentric)
on Frontier. Clean single-command audit of Slurm queue, physics, 3D precession wobble, checkpoints,
and remaining queued segments per chain!"""
import re
import subprocess
from pathlib import Path
import numpy as np

P1_ROOT = Path("/lustre/orion/geo165/proj-shared/srvenkat/Dendro-GR-runs/oed_live_frontier_q6_12")
P3_ROOT = Path("/lustre/orion/geo165/proj-shared/srvenkat/Dendro-GR-runs/oed_live_frontier_prec9d")


def get_squeue():
    import time
    for attempt in range(2):
        try:
            out = subprocess.check_output(
                ["squeue", "-u", "srvenkat", "-h", "-o", "%i|%j|%T|%M|%D|%R"], text=True, timeout=30
            )
            rows = []
            for ln in out.strip().splitlines():
                if not ln.strip():
                    continue
                p = ln.split("|")
                if len(p) >= 6:
                    rows.append({"jid": p[0], "name": p[1], "state": p[2], "time": p[3], "nodes": int(p[4]), "reason": p[5]})
            return rows
        except Exception as e:
            if attempt == 0:
                time.sleep(3)
            else:
                print(f"  [WARN] squeue unavailable ({e}); showing disk state only.")
                return []
    return []


def count_chain_jobs(sq_rows, prefix, cname):
    # Match w3_<cname>_s or p3_<cname>_s (accounting for Slurm 24-char truncation!)
    key = f"{prefix}_{cname}"[:20]
    run_j, pend_j = [], []
    for r in sq_rows:
        if r["name"].startswith(key):
            if r["state"] == "RUNNING":
                run_j.append(r["jid"])
            elif r["state"] == "PENDING":
                pend_j.append(r["jid"])
    return run_j, pend_j


def inspect_run(d: Path, is_p3=False):
    done = (d / "DONE").exists()
    failed = (d / "FAILED").exists()
    fail_msg = (d / "FAILED").read_text().strip() if failed else ""
    status = "DONE" if done else ("FAILED" if failed else "ACTIVE")
    t_max, d_start, d_cur, d_min, d_max, orbits, max_dz, tilt_deg = 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0
    bhf = d / "dat/dgr_BHLocations.dat"
    if bhf.exists():
        rows = []
        for ln in bhf.read_text().splitlines():
            p = ln.split()
            if len(p) >= 8 and p[0].isdigit():
                rows.append([float(x) for x in p[:8]])
        if rows:
            a = np.array(rows)
            t = a[:, 1]
            dx, dy, dz = a[:, 2] - a[:, 5], a[:, 3] - a[:, 6], a[:, 4] - a[:, 7]
            D = np.sqrt(dx * dx + dy * dy + dz * dz)
            t_max = float(t[-1])
            d_start, d_cur, d_min, d_max = float(D[0]), float(D[-1]), float(D.min()), float(D.max())
            phi = np.unwrap(np.arctan2(dy, dx))
            orbits = float(abs(phi[-1] - phi[0]) / (2.0 * np.pi))
            max_dz = float(np.max(np.abs(dz)))
            tilt_deg = float(np.degrees(np.arcsin(np.clip(max_dz / max(float(np.mean(D)), 0.1), 0.0, 1.0))))
    logs = sorted(d.glob("run_*.log"))
    n_segs = len(logs)
    el_str, ua_str = "-", "-"
    if logs:
        tail = logs[-1].read_text()[-25000:]
        els = re.findall(r"elements=(\d+)", tail)
        uas = re.findall(r"U_ALPHA \(min,max\) :\s*\(\s*([^)]+)\)", tail)
        if els:
            el_str = els[-1]
        if uas:
            ua_str = uas[-1].strip()
    ck_step = "-"
    ckf = d / "cp/bssn_cp.latest"
    if ckf.exists():
        m = re.search(r'"step":(\d+)', ckf.read_text())
        if m:
            ck_step = m.group(1)
    return {
        "name": d.name, "status": status, "fail": fail_msg, "t_max": t_max,
        "d_start": d_start, "d_cur": d_cur, "d_min": d_min, "d_max": d_max,
        "orbits": orbits, "max_dz": max_dz, "tilt_deg": tilt_deg,
        "n_segs": n_segs, "el": el_str, "ua": ua_str, "ck": ck_step,
    }


def main():
    sq = get_squeue()
    n_tot = len(sq)
    n_run = sum(1 for r in sq if r["state"] == "RUNNING")
    n_pend = sum(1 for r in sq if r["state"] == "PENDING")
    n_nodes_run = sum(r["nodes"] for r in sq if r["state"] == "RUNNING" and not r["name"].startswith("scrab"))
    from collections import Counter
    reasons = Counter(r["reason"] for r in sq if r["state"] == "PENDING")
    rs_str = ", ".join(f"{k}:{v}" for k, v in reasons.most_common(4)) if reasons else "none"
    print("=" * 124)
    print(f"FRONTIER UNIFIED CAMPAIGN MONITOR | Total squeue: {n_tot}/100 (RUN={n_run}, PEND={n_pend}) | Active Dendro Nodes: {n_nodes_run} | PendReasons: {rs_str}")
    if n_run == 0 and n_pend > 0:
        try:
            st = subprocess.check_output(["squeue", "-u", "srvenkat", "--start", "-h", "-o", "%i|%j|%D|%l|%S|%R"], text=True)
            prio_lns = [ln for ln in st.strip().splitlines() if "(Priority)" in ln][:8]
            if prio_lns:
                print("  [Estimated Start Times for Priority Jobs]")
                for ln in prio_lns:
                    print("    " + ln)
        except Exception:
            pass
        try:
            res = subprocess.check_output(["scontrol", "show", "res", "-o"], text=True)
            for ln in res.strip().splitlines()[:4]:
                if ln.strip():
                    print("  [Reservation] " + ln[:160])
        except Exception:
            pass
    print("=" * 124)

    # Check Wave-3 TPID log summary
    w3_tpid_logs = sorted((P1_ROOT / "logs").glob("w3_tpid-*.out"))
    if w3_tpid_logs:
        txt = w3_tpid_logs[-1].read_text()
        done_lines = [ln for ln in txt.splitlines() if "[done]" in ln or "finished in" in ln]
        print(f"\n[Wave-3 TPID: {w3_tpid_logs[-1].name}]")
        for ln in done_lines[-10:]:
            print(" ", ln)

    # 1. Phase 1 Wave-3 Runs
    print("\n--- PHASE 1 WAVE 3 (q=6..12 Aligned-Spin Eccentric) ---")
    print(f"  {'Case':24s} | {'Status':6s} | {'t_max':6s} | {'D(t)':6s} | {'Segs':4s} | {'Ckpt':6s} | {'El/rk':6s} | {'U_ALPHA':21s} | {'Q(R/P)':7s}")
    p1_done_prev = 0
    for d in sorted((P1_ROOT / "runs").iterdir()):
        if not d.is_dir() or d.name.startswith("probe"):
            continue
        if not (d.name.startswith("w3") or d.name.startswith("fb_w3")):
            if (d / "DONE").exists():
                p1_done_prev += 1
            continue
        inf = inspect_run(d, is_p3=False)
        rj, pj = count_chain_jobs(sq, "w3", d.name)
        print(
            f"  {inf['name']:24s} | {inf['status']:6s} | {inf['t_max']:5.1f}M | {inf['d_cur']:5.2f}M | "
            f"{inf['n_segs']:4d} | {inf['ck']:>6s} | {inf['el']:>6s} | {inf['ua']:21s} | {len(rj)}R/{len(pj)}P"
        )
        if inf["status"] == "DONE" and pj:
            print(f"    -> CAN CANCEL trailing pending jobs: {' '.join(pj)}")
        if inf["fail"]:
            print(f"    -> FAILED: {inf['fail']}")
    print(f"  (Plus {p1_done_prev}/23 Wave-1+Wave-2 DONE runs)")

    # 2. Phase 3 Generic 9D Runs
    print("\n--- PHASE 3 GENERIC 9D PRECESSING + ECCENTRIC (D0 = 10.5M, q = 1.99..3.71) ---")
    print(f"  {'Case':26s} | {'Status':6s} | {'t_max':6s} | {'Orbs':4s} | {'D_cur(min,max)':18s} | {'max|dz|(tilt)':14s} | {'Segs':4s} | {'Ckpt':6s} | {'El/rk':5s} | {'Q(R/P)':6s}")
    for d in sorted((P3_ROOT / "runs").iterdir()):
        if not d.is_dir():
            continue
        inf = inspect_run(d, is_p3=True)
        rj, pj = count_chain_jobs(sq, "p3", d.name)
        d_str = f"{inf['d_cur']:4.2f}({inf['d_min']:4.2f},{inf['d_max']:4.2f})"
        z_str = f"{inf['max_dz']:.3f}M({inf['tilt_deg']:4.2f}d)"
        print(
            f"  {inf['name']:26s} | {inf['status']:6s} | {inf['t_max']:5.1f}M | {inf['orbits']:4.2f} | "
            f"{d_str:18s} | {z_str:14s} | {inf['n_segs']:4d} | {inf['ck']:>6s} | {inf['el']:>5s} | {len(rj)}R/{len(pj)}P"
        )
        if inf["status"] == "DONE" and pj:
            print(f"    -> CAN CANCEL trailing pending jobs: {' '.join(pj)}")
        if inf["fail"]:
            print(f"    -> FAILED: {inf['fail']}")


if __name__ == "__main__":
    main()
