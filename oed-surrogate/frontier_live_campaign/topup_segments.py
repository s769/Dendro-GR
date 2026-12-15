#!/usr/bin/env python3
"""Safe, Queue-Cap-Aware Automatic Segment Top-Up for Live Frontier Wave-3 & Phase-3 Chains.
Reads exact chain definitions from launch_wave3.sh & launch_phase3_r0.sh, inspects live squeue,
skips DONE/FAILED runs, chains new 1h segments with --dependency=afterany:<last_jid>,
and strictly respects Frontier's 100-job per-user queue limit (default cap = 94)!"""
import argparse
import re
import subprocess
from pathlib import Path

CDIR = Path("/ccs/home/srvenkat/Dendro-GR/oed-surrogate/frontier_live_campaign")
P1_ROOT = Path("/lustre/orion/geo165/proj-shared/srvenkat/Dendro-GR-runs/oed_live_frontier_q6_12")
P3_ROOT = Path("/lustre/orion/geo165/proj-shared/srvenkat/Dendro-GR-runs/oed_live_frontier_prec9d")


def get_squeue_full():
    # Use %i|%j|%T|%o (full job name via %j; on Frontier %j is up to 100 chars when width omitted!)
    out = subprocess.check_output(["squeue", "-u", "srvenkat", "-h", "-o", "%i|%j|%T"], text=True)
    rows = []
    for ln in out.strip().splitlines():
        if not ln.strip():
            continue
        p = ln.split("|")
        if len(p) >= 3:
            rows.append({"jid": int(p[0]), "name": p[1], "state": p[2]})
    return rows


def parse_p3_chains():
    chains = []
    seen = set()
    for fname, max_d in (("launch_phase3_r0.sh", "13.0"), ("launch_phase3_w1.sh", "13.5")):
        p = CDIR / fname
        if not p.exists():
            continue
        for ln in p.read_text().splitlines():
            if not ln.startswith("submit_p3_chain "):
                continue
            toks = re.findall(r'"[^"]*"|\S+', ln)[1:]
            toks = [t.strip('"') for t in toks]
            cname, tptag, q, sep, pts = toks[0], toks[1], toks[2], toks[3], toks[4]
            if cname in seen:
                continue
            seen.add(cname)
            c1x, c1y, c1z, c2x, c2y, c2z = toks[5:11]
            ls, lb, gwtol, wmax, nodes, np_ = toks[11:17]
            # Use 1:00:00 wall (fits Frontier 1h backfill slots immediately!) + CKPT_FREQ=1000
            # (at 24k El/rk, 1000 steps takes ~25 min << 60 min, so it NEVER stalls a checkpoint!).
            n_int = int(nodes)
            wall_use = "1:00:00"
            ckpt_use = "1000" if n_int <= 2 else "2500"
            chains.append({
                "kind": "p3", "prefix": "p3", "root": P3_ROOT, "cname": cname, "tptag": tptag,
                "nodes": n_int, "np": int(np_), "wall": wall_use,
                "export": (
                    f"ALL,CASE_DIR={P3_ROOT}/runs/{cname},TPID_DIR={P3_ROOT}/tpid/{tptag},TPID_TAG={tptag},"
                    f"Q_VAL={q},SEP_VAL={sep},CHI1_X={c1x},CHI1_Y={c1y},CHI1_Z={c1z},"
                    f"CHI2_X={c2x},CHI2_Y={c2y},CHI2_Z={c2z},PT_SCALE={pts},"
                    f"LEV_SMALL={ls},LEV_BIG={lb},GW_WTOL={gwtol},WTOL_MAX={wmax},"
                    f"T_END=1200,CKPT_FREQ={ckpt_use},NODES={nodes},NP={np_},MAX_D_UNBOUND={max_d}"
                ),
            })
    return chains


def parse_w3_chains():
    p = CDIR / "launch_wave3.sh"
    if not p.exists():
        return []
    txt = p.read_text()
    chains = []
    for ln in txt.splitlines():
        if not ln.startswith("submit_chain "):
            continue
        toks = re.findall(r'"[^"]*"|\S+', ln)[1:]
        toks = [t.strip('"') for t in toks]
        cname, tptag, q, c1, c2, pts, ls, lb, gwtol, wmax, tend, ckpt, nodes, np_, wall = toks[:15]
        chains.append({
            "kind": "w3", "prefix": "w3", "root": P1_ROOT, "cname": cname, "tptag": tptag,
            "nodes": int(nodes), "np": int(np_), "wall": wall,
            "export": (
                f"ALL,CASE_DIR={P1_ROOT}/runs/{cname},TPID_DIR={P1_ROOT}/tpid/{tptag},TPID_TAG={tptag},"
                f"Q_VAL={q},CHI1_VAL={c1},CHI2_VAL={c2},PT_SCALE={pts},"
                f"LEV_SMALL={ls},LEV_BIG={lb},GW_WTOL={gwtol},WTOL_MAX={wmax},"
                f"T_END={tend},CKPT_FREQ={ckpt},NODES={nodes},NP={np_}"
            ),
        })
    return chains


def find_chain_state(sq, prefix, cname, run_dir: Path):
    # Match exact full job name prefix_<cname>_s<N>
    pat = re.compile(rf"^{re.escape(prefix)}_{re.escape(cname)}_s(\d+)$")
    matched = []
    for r in sq:
        m = pat.match(r["name"])
        if m:
            matched.append((int(m.group(1)), r["jid"], r["state"]))
    matched.sort()
    # Highest segment number already run or queued
    max_seg = matched[-1][0] if matched else 0
    if max_seg == 0:
        # Count existing logs on disk
        logs = list((run_dir.parent.parent / "logs").glob(f"{cname}_s*-*.out"))
        for lg in logs:
            m = re.search(rf"{re.escape(cname)}_s(\d+)-", lg.name)
            if m:
                max_seg = max(max_seg, int(m.group(1)))
    last_jid = matched[-1][1] if matched else None
    n_pend = sum(1 for _, _, st in matched if st == "PENDING")
    n_run = sum(1 for _, _, st in matched if st == "RUNNING")
    pend_jids = [j for _, j, st in matched if st == "PENDING"]
    return max_seg, last_jid, n_run, n_pend, pend_jids


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--target-pend-coarse", type=int, default=2, help="Target pending segs per active coarse chain")
    ap.add_argument("--target-pend-fine", type=int, default=3, help="Target pending segs per active fine chain")
    ap.add_argument("--max-total-jobs", type=int, default=94, help="Hard squeue cap (Frontier max=100)")
    ap.add_argument("--fix-ckpt-stall", action="store_true", help="Detect & replace 1h jobs repeating the same ckpt with CKPT_FREQ=1000")
    ap.add_argument("--requeue-2h-to-1h", action="store_true", help="Replace pending 2:00:00 Phase-3 coarse jobs with 1:00:00 CKPT_FREQ=1000 for faster backfill")
    ap.add_argument("--apply", action="store_true", help="Actually submit/cancel jobs (otherwise dry-run)")
    a = ap.parse_args()

    sq = get_squeue_full()
    cur_total = len(sq)
    chains = parse_p3_chains() + parse_w3_chains()
    print(f"Current squeue: {cur_total}/100 | Cap: {a.max_total_jobs} | Mode: {'APPLY' if a.apply else 'DRY-RUN'}")

    # 0. Optional: detect any active Phase-3 coarse chain stuck repeating the same checkpoint on 1h walltime!
    if a.fix_ckpt_stall:
        stalled_cancel = []
        for ch in chains:
            if ch["kind"] != "p3" or ch["nodes"] > 2:
                continue
            rdir = ch["root"] / "runs" / ch["cname"]
            if (rdir / "DONE").exists() or (rdir / "FAILED").exists():
                continue
            # Check last two finished run_*.log files: did both start from the exact same ckpt_step?
            rlogs = sorted(rdir.glob("run_*.log"), key=lambda p: p.stat().st_mtime)
            if len(rlogs) < 2:
                continue
            # Check Slurm wrapper out logs for ckpt_step=
            olgs = sorted((ch["root"] / "logs").glob(f"{ch['cname']}_s*-*.out"), key=lambda p: p.stat().st_mtime)
            steps = []
            for lg in olgs[-3:]:
                m = re.search(r"ckpt_step=(\d+)", lg.read_text(errors="ignore"))
                if m:
                    steps.append((lg.name, int(m.group(1))))
            if len(steps) >= 2 and steps[-1][1] == steps[-2][1] and steps[-1][1] > 0:
                # Find ALL queued/running jobs for this chain in squeue
                pat = re.compile(rf"^{re.escape(ch['prefix'])}_{re.escape(ch['cname'])}_s(\d+)$")
                jids_all = [r["jid"] for r in sq if pat.match(r["name"])]
                print(f"  [CKPT-STALL] {ch['cname']:22s} repeated ckpt={steps[-1][1]} across {steps[-2][0]} & {steps[-1][0]} -> replace {jids_all} w/ 2h CKPT=1000!")
                stalled_cancel.extend(jids_all)
        if stalled_cancel and a.apply:
            subprocess.check_call(["scancel"] + [str(j) for j in stalled_cancel])
            sq = get_squeue_full()
            cur_total = len(sq)

    if a.requeue_2h_to_1h:
        out_l = subprocess.check_output(["squeue", "-u", "srvenkat", "-h", "-o", "%i|%j|%T|%l"], text=True)
        to_swap = []
        for ln in out_l.strip().splitlines():
            p = ln.split("|")
            if len(p) >= 4 and p[2] == "PENDING" and p[3] == "2:00:00" and p[1].startswith("p3_"):
                print(f"  [BACKFILL-OPT] cancel 2h pending {p[0]} ({p[1]}) -> requeue as 1:00:00 CKPT=1000")
                to_swap.append(p[0])
        if to_swap and a.apply:
            subprocess.check_call(["scancel"] + to_swap)
            sq = get_squeue_full()
            cur_total = len(sq)

    # 1. Cancel superfluous pending segments on any DONE or FAILED runs first!
    # Also ensure long-inspiral active Phase-3 runs (e.g. p3c09 > 750M) have BSSN_RK_TIME_END >= 1200 in local.par.toml!
    to_cancel = []
    for ch in chains:
        rdir = ch["root"] / "runs" / ch["cname"]
        if ch["kind"] == "p3" and not (rdir / "DONE").exists() and not (rdir / "FAILED").exists():
            parf = rdir / "local.par.toml"
            if parf.exists():
                ptxt = parf.read_text()
                m_te = re.search(r"BSSN_RK_TIME_END\s*=\s*([0-9.]+)", ptxt)
                if m_te and float(m_te.group(1)) < 1199.0 and a.apply:
                    parf.write_text(re.sub(r"BSSN_RK_TIME_END\s*=\s*[0-9.]+", "BSSN_RK_TIME_END = 1200.0", ptxt))
                    print(f"  [T_END-BUMP] {ch['cname']}: BSSN_RK_TIME_END {m_te.group(1)} -> 1200.0 (ringdown watchdog still stops at tm+205M)")
        if (rdir / "DONE").exists() or (rdir / "FAILED").exists():
            _, _, _, _, pj = find_chain_state(sq, ch["prefix"], ch["cname"], rdir)
            if pj:
                print(f"  [CLEANUP] {ch['cname']} is DONE/FAILED -> cancel pending {pj}")
                to_cancel.extend(pj)
    if to_cancel and a.apply:
        subprocess.check_call(["scancel"] + [str(j) for j in to_cancel])
        cur_total -= len(to_cancel)

    # 2. Prioritize chains with 0 pending (especially 0R/0P!) first, then top up round-robin up to cap!
    plan = []
    for ch in chains:
        rdir = ch["root"] / "runs" / ch["cname"]
        if (rdir / "DONE").exists() or (rdir / "FAILED").exists():
            continue
        max_seg, last_jid, n_run, n_pend, _ = find_chain_state(sq, ch["prefix"], ch["cname"], rdir)
        tgt = a.target_pend_fine if ch["nodes"] >= 8 else a.target_pend_coarse
        need = max(0, tgt - n_pend)
        if need > 0:
            # Sort key: idle (0R/0P) first, then 0P, then fine before coarse
            prio = (0 if (n_run == 0 and n_pend == 0) else (1 if n_pend == 0 else 2), -ch["nodes"], ch["cname"])
            plan.append((prio, ch, max_seg, last_jid, n_run, n_pend, need))
    plan.sort(key=lambda x: x[0])

    # Allocate slots fairly up to max_total_jobs
    avail = max(0, a.max_total_jobs - cur_total)
    added = 0
    # Pass 1: give every needing chain up to min(need, 2); Pass 2: give remaining need
    alloc = {ch["cname"]: 0 for _, ch, *_ in plan}
    for cap_pass in (1, 2, 3, 10):
        for _, ch, max_seg, last_jid, n_run, n_pend, need in plan:
            rem = min(need, cap_pass) - alloc[ch["cname"]]
            if rem <= 0 or avail <= 0:
                continue
            give = min(rem, avail)
            alloc[ch["cname"]] += give
            avail -= give

    for _, ch, max_seg, last_jid, n_run, n_pend, need in plan:
        k_add = alloc[ch["cname"]]
        if k_add <= 0:
            continue
        dep = f"afterany:{last_jid}" if last_jid is not None else ""
        jids = []
        for idx in range(1, k_add + 1):
            seg = max_seg + idx
            jname = f"{ch['prefix']}_{ch['cname']}_s{seg}"
            out_log = str(ch["root"] / "logs" / f"{ch['cname']}_s{seg}-%j.out")
            cmd = [
                "sbatch", "--parsable", "-N", str(ch["nodes"]), "-t", ch["wall"],
                "-J", jname, "-o", out_log,
            ]
            if dep:
                cmd += [f"--dependency={dep}"]
            cmd += [f"--export={ch['export']}", str(CDIR / "run_live_case.job")]
            if a.apply:
                try:
                    jid = subprocess.check_output(cmd, text=True, stderr=subprocess.STDOUT).strip()
                except subprocess.CalledProcessError as e:
                    print(f"  [CAP-STOP] sbatch hit limit at {jname}: {(e.output or '').strip().splitlines()[0] if e.output else e}")
                    print(f"Done (stopped at queue cap)! Added {added} segments.")
                    return
                jids.append(jid)
                dep = f"afterany:{jid}"
            else:
                jids.append(f"s{seg}")
        added += k_add
        print(f"  [TOPUP] {ch['cname']:26s} ({n_run}R/{n_pend}P -> +{k_add} segs, s{max_seg+1}..s{max_seg+k_add}) | jobs={jids[0]}..{jids[-1]}")

    print(f"Done! Added {added} segments (projected squeue: {cur_total + added}/{a.max_total_jobs}).")


if __name__ == "__main__":
    main()
