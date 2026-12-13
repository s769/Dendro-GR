#!/usr/bin/env python3
"""Generate hardened Frontier TPID + Dendro-GR launch scripts for Wave W (W = 2, 3, ...)
directly from the blind Continuous Block-Schur AutonomousOED proposals in wave_oed_summary.json!

Includes BOTH:
  - Track A (Ours): 4 Coarse (L17_14, 2N) + 2 Fine (L17_15, 8N) (~250 NH)
  - Track B (Unbiased Equal-NH Fine-Only Active Baseline): 3 Fine (L17_15, 8N) (~250 NH)
    (On Wave 2, also includes Wave-1 NH-equalization fine seeds fb02 & fb08 reusing solved c02/c08 TPIDs!)
"""
import argparse
import json
import math
from pathlib import Path

CDIR = Path("/ccs/home/srvenkat/Dendro-GR/oed-surrogate/frontier_live_campaign")
PROOT = Path("/lustre/orion/geo165/proj-shared/srvenkat/Dendro-GR-runs/oed_live_frontier_q6_12")


def _tag_num(x, prefix=""):
    s = f"{abs(x):.2f}".replace(".", "")
    if prefix:
        return f"{prefix}{s}"
    return s


def make_case_name(prefix, q, chi2, pt):
    qs = f"{q:.2f}".rstrip("0").rstrip(".").replace(".", "p")
    cs = f"sp{int(round(chi2*100)):02d}" if chi2 > 0.004 else (f"sm{int(round(-chi2*100)):02d}" if chi2 < -0.004 else "s0")
    es = f"e{int(round(max(0.0, 1.0 - pt*pt)*100)):02d}"
    return f"{prefix}_q{qs}_{es}_{cs}"


def est_tend(q, chi2, pt):
    # Conservative T_end upper bound (auto-early-stop DONE guard halts cleanly at t_mrg + 205M!)
    base = 440.0 + 25.0 * (q - 6.0) + 180.0 * max(0.0, pt - 0.85) + 80.0 * max(0.0, chi2)
    return int(math.ceil(base / 20.0) * 20)


def est_nsegs(tier, pt):
    # Queue 6 backfill-fast 1h segments initially (stays cleanly under Frontier's 100-job per-user submit limit!)
    return 6


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--wave", type=int, required=True, help="Wave index (2 or 3)")
    ap.add_argument("--summary", default=str(PROOT / "wave_oed_summary.json"))
    ap.add_argument("--include-w1-eq", action="store_true", help="Include Wave-1 Track-B NH equalization runs (fb02, fb08)")
    a = ap.parse_args()

    w = a.wave
    data = json.loads(Path(a.summary).read_text())
    mf_props = data["mf_wave2_proposals"]
    fb_props = data["fine_only_wave2_proposals"]

    tpid_configs = []  # (tag, q, chi2, pt, tpid_n)
    run_specs = []     # (cname, tptag, tier, q, chi2, pt, tend, nsegs)

    # Check already-solved TPIDs from frontier_live_q6_12_dataset.npz so promoted coarse->fine runs
    # reuse bit-identical solved TPIDs at ZERO extra TPID cost (also giving exact resolution pairs!)
    existing_tpids = []
    ds_path = PROOT / "frontier_live_q6_12_dataset.npz"
    if ds_path.exists():
        import numpy as np
        ds = np.load(ds_path, allow_pickle=True)
        for nm, th in zip(ds["names"], ds["th3"]):
            tp_bin = PROOT / "tpid" / str(nm) / f"tp_{nm}_tpid_sol.bin"
            if tp_bin.exists():
                existing_tpids.append((str(nm), float(th[0]), float(th[1]), float(th[2])))

    def find_reusable_tpid(q, c2, pt):
        for nm, eq, ec, ep in existing_tpids:
            if abs(q - eq) < 5e-3 and abs(c2 - ec) < 5e-3 and abs(pt - ep) < 2e-3:
                return nm
        return None

    # 1. Track A: Multifidelity AutonomousOED (4 coarse + 2 fine)
    ic, ifi = 0, 0
    for p in mf_props:
        tier = p["tier"]
        q, c2, pt = round(float(p["q"]), 2), round(float(p["chi2"]), 2), round(float(p["pt_scale"]), 3)
        if tier == "coarse":
            ic += 1
            cname = make_case_name(f"w{w}c{ic}", q, c2, pt)
        else:
            ifi += 1
            cname = make_case_name(f"w{w}f{ifi}", q, c2, pt)
        reuse = find_reusable_tpid(q, c2, pt)
        if reuse is not None:
            print(f"  [REUSE-TPID] {cname} ({tier}) reuses bit-identical solved TPID '{reuse}' (0 TPID cost!)")
            run_specs.append((cname, reuse, tier, q, c2, pt, est_tend(q, c2, pt), est_nsegs(tier, pt)))
        else:
            tn = "116,128,12" if q >= 9.5 else "96,112,12"
            tpid_configs.append((cname, q, c2, pt, tn))
            run_specs.append((cname, cname, tier, q, c2, pt, est_tend(q, c2, pt), est_nsegs(tier, pt)))

    # 2. Track B: Unbiased Equal-NH Fine-Only Active OED Baseline (3 fine)
    for k, p in enumerate(fb_props, 1):
        q, c2, pt = round(float(p["q"]), 2), round(float(p["chi2"]), 2), round(float(p["pt_scale"]), 3)
        cname = make_case_name(f"fb_w{w}_{k}", q, c2, pt)
        reuse = find_reusable_tpid(q, c2, pt)
        if reuse is not None:
            print(f"  [REUSE-TPID] {cname} (fine) reuses bit-identical solved TPID '{reuse}' (0 TPID cost!)")
            run_specs.append((cname, reuse, "fine", q, c2, pt, est_tend(q, c2, pt), est_nsegs("fine", pt)))
        else:
            tn = "116,128,12" if q >= 9.5 else "96,112,12"
            tpid_configs.append((cname, q, c2, pt, tn))
            run_specs.append((cname, cname, "fine", q, c2, pt, est_tend(q, c2, pt), est_nsegs("fine", pt)))

    # 3. Optional Wave-1 Track-B NH Equalization (reuses solved c02 & c08 TPIDs at 0 TPID cost!)
    if a.include_w1_eq:
        # Wave 1 Track A spent 8 coarse (~166 NH) + 2 fine (~190 NH) = ~356 NH;
        # Wave 1 Track B shared 2 fine (~190 NH), so adding 2 fine seeds (fb02, fb08 ~165 NH) equalizes NH cleanly!
        run_specs.append(("fb02_q6_e28_sm2", "c02_q6_e28_sm2", "fine", 6.00, -0.20, 0.85, 420, 12))
        run_specs.append(("fb08_q12_e12_sp1", "c08_q12_e12_sp1", "fine", 12.00, +0.10, 0.94, 720, 16))

    # Write wave{w}_tpid.job (2 TPIDs per node x 28 threads, 0:45:00!)
    n_tpid = len(tpid_configs)
    n_nodes = max(1, math.ceil(n_tpid / 2.0))
    tpid_lines = [
        "#!/bin/bash",
        "#SBATCH -A GEO165",
        f"#SBATCH -J dgr_w{w}_tpid",
        f"#SBATCH -o {PROOT}/logs/w{w}_tpid-%j.out",
        "#SBATCH -t 0:45:00",
        "#SBATCH -p batch",
        f"#SBATCH -N {n_nodes}",
        "",
        "set -euo pipefail",
        "source /ccs/home/srvenkat/Dendro-GR/campaign-notes/env_build_frontier_hip.sh",
        "ulimit -c 0 2>/dev/null || true",
        "",
        f'PROOT="{PROOT}"',
        'TPDIR="${PROOT}/tpid"',
        'mkdir -p "$TPDIR" "${PROOT}/runs" "${PROOT}/logs"',
        "",
        f'echo "=== Live Frontier q=6..12 OED Campaign — Wave {w} TPID Solve (job ${{SLURM_JOB_ID}}) ==="',
        'echo "Nodes: ${SLURM_JOB_NODELIST}  Date: $(date)"',
        "",
        'TPID_BIN="${DENDRO_BUILD}/BSSN_GR/tpid"',
        'GEN_PY="/ccs/home/srvenkat/Dendro-GR/oed-surrogate/make_highq_par.py"',
        'PY="/ccs/proj/geo165/srvenkat/envs/frontier/h5torch/bin/python3"',
        "",
        "CONFIGS=(",
    ]
    for tag, q, c2, pt, tn in tpid_configs:
        tpid_lines.append(f'  "{tag}:{q:.2f}:8.0:0.0:{c2:+.2f}:{pt:.3f}:{tn}"')
    tpid_lines += [
        ")",
        "",
        'for spec in "${CONFIGS[@]}"; do',
        '  IFS=: read -r tag q sep c1 c2 pts tn <<< "$spec"',
        '  d="${TPDIR}/${tag}"',
        '  mkdir -p "$d/aeh" "$d/bah" "$d/cp" "$d/dat" "$d/vtu"',
        '  "$PY" "$GEN_PY" \\',
        '    --out "$d/tpid.par.toml" --q "$q" --sep "$sep" --chi1 "$c1" --chi2 "$c2" --pt-scale "$pts" \\',
        '    --lev-small 16 --lev-big 14 --tend 1.0 --tpid-prefix "tp_${tag}" --tpid-n "$tn"',
        "done",
        "",
        "t0=$(date +%s)",
        "PIDS=()",
        f"for ((pair=0; pair<{n_tpid}; pair+=2)); do",
        '  specA="${CONFIGS[$pair]}"',
        '  tagA="${specA%%:*}"',
        '  tagB=""',
        f'  if (( pair + 1 < {n_tpid} )); then',
        '    specB="${CONFIGS[$((pair + 1))]}"',
        '    tagB="${specB%%:*}"',
        "  fi",
        "  srun --exact -N 1 -n 1 -c 56 --gpus=0 bash -lc '",
        '    TPDIR="$1"; TPID_BIN="$2"; tagA="$3"; tagB="$4"',
        "    source /ccs/home/srvenkat/Dendro-GR/campaign-notes/env_build_frontier_hip.sh >/dev/null",
        "    run_one() {",
        '      local tag="$1"',
        '      local d="${TPDIR}/${tag}"',
        '      if [[ -f "${d}/tp_${tag}_tpid_sol.bin" ]] && grep -q "Bare masses:" "${d}/tpid.log" 2>/dev/null; then',
        '        echo "  [skip] ${tag} already solved"; return 0',
        "      fi",
        '      cd "$d"',
        '      OMP_NUM_THREADS=28 TP_OMP_THREADS=28 "${TPID_BIN}" tpid.par.toml 28 > tpid.log 2>&1',
        "      local rc=$?",
        '      local res=$(grep -E "Bare masses:|ADM mass" tpid.log | tail -n 3 | tr "\\n" " ")',
        '      local sz=$(du -h "tp_${tag}_tpid_sol.bin" 2>/dev/null | cut -f1)',
        '      echo "  [done] ${tag} rc=${rc} size=${sz} | ${res}"',
        "      return $rc",
        "    }",
        '    run_one "$tagA" & p1=$!',
        '    p2=""',
        '    if [[ -n "$tagB" ]]; then run_one "$tagB" & p2=$!; fi',
        "    f=0; wait $p1 || f=$((f+1))",
        '    if [[ -n "$p2" ]]; then wait $p2 || f=$((f+1)); fi',
        "    exit $f",
        "  ' _ \"${TPDIR}\" \"${TPID_BIN}\" \"${tagA}\" \"${tagB}\" &",
        "  PIDS+=($!)",
        "done",
        "",
        "fail=0",
        'for pid in "${PIDS[@]}"; do wait "$pid" || fail=$((fail + 1)); done',
        "t1=$(date +%s)",
        f'echo "=== Wave {w} TPID batch finished in $((t1 - t0))s (failures=${{fail}}) ==="',
        'exit "$fail"',
    ]
    tpid_job = CDIR / f"wave{w}_tpid.job"
    tpid_job.write_text("\n".join(tpid_lines) + "\n")

    # Write launch_wave{w}.sh
    all_tags = sorted(set(t[0] for t in tpid_configs))
    launch_lines = [
        "#!/usr/bin/env bash",
        f"# Launch Wave {w} of the Live Frontier q=6..12 Eccentric Multifidelity OED Dendro-GR Campaign!",
        "# Hardened runner: FI_MR_CACHE_MONITOR=memhooks, MPICH_GPU_IPC_ENABLED=0 (N>=4), CKPT_FREQ=2500,",
        "# live 30s physics watchdog, and automatic post-ringdown early-stop DONE guard (6s skip on trailing segs)!",
        "set -euo pipefail",
        "",
        f'CDIR="{CDIR}"',
        f'PROOT="{PROOT}"',
        'TPDIR="${PROOT}/tpid"',
        'mkdir -p "${PROOT}/tpid" "${PROOT}/runs" "${PROOT}/logs"',
        "",
        'TPID_DEP=""',
        "missing_tpid=0",
        f'for tag in {" ".join(all_tags)}; do',
        '  if [[ ! -f "${TPDIR}/${tag}/tp_${tag}_tpid_sol.bin" ]]; then',
        "    missing_tpid=$((missing_tpid + 1))",
        "  fi",
        "done",
        "",
        "if (( missing_tpid > 0 )); then",
        f'  echo "=== Submitting Wave {w} TPID Job (${{missing_tpid}} missing solutions) ==="',
        f'  TPID_JID=$(sbatch --parsable "${{CDIR}}/wave{w}_tpid.job")',
        '  TPID_DEP="afterok:${TPID_JID}"',
        '  echo "  [TPID] job = ${TPID_JID}"',
        "else",
        f'  echo "=== All Wave-{w} TPID solutions verified on Lustre (skipping TPID job) ==="',
        "fi",
        "",
        "submit_chain() {",
        '  local cname="$1" tptag="$2" q="$3" c1="$4" c2="$5" pts="$6" ls="$7" lb="$8"',
        '  local gwtol="$9" wmax="${10}" tend="${11}" ckpt="${12}" nodes="${13}" np="${14}" wall="${15}" nsegs="${16}" need_tpid="${17}"',
        '  local d="${PROOT}/runs/${cname}"',
        '  mkdir -p "$d"',
        '  if [[ -f "$d/DONE" ]]; then echo "  [SKIP] ${cname} already DONE"; return 0; fi',
        '  local dep=""',
        '  if [[ "$need_tpid" == "1" ]]; then dep="${TPID_DEP}"; fi',
        "  local jids=()",
        '  for seg in $(seq 1 "$nsegs"); do',
        "    local dep_args=()",
        '    if [[ -n "$dep" ]]; then dep_args=(--dependency="$dep"); fi',
        "    local jid",
        f'    jid=$(sbatch --parsable -N "$nodes" -t "$wall" -J "w{w}_${{cname}}_s${{seg}}" \\',
        '      -o "${PROOT}/logs/${cname}_s${seg}-%j.out" \\',
        '      "${dep_args[@]}" \\',
        '      --export="ALL,CASE_DIR=${d},TPID_DIR=${TPDIR}/${tptag},TPID_TAG=${tptag},Q_VAL=${q},CHI1_VAL=${c1},CHI2_VAL=${c2},PT_SCALE=${pts},LEV_SMALL=${ls},LEV_BIG=${lb},GW_WTOL=${gwtol},WTOL_MAX=${wmax},T_END=${tend},CKPT_FREQ=${ckpt},NODES=${nodes},NP=${np}" \\',
        '      "${CDIR}/run_live_case.job")',
        '    jids+=("$jid")',
        '    dep="afterany:${jid}"',
        "  done",
        '  printf "  [SUBMIT] %-22s | q=%-5s chi2=%-5s pt=%s | L=%s_%s (%sN x %sx%s) | T=%sM | first=%s last=%s\\n" \\',
        '    "$cname" "$q" "$c2" "$pts" "$ls" "$lb" "$nodes" "$nsegs" "$wall" "$tend" "${jids[0]}" "${jids[-1]}"',
        "}",
        "",
        f'echo "=== Submitting Wave {w} Frontier Runs (Track A MF + Track B Equal-NH Fine-Only Baseline) ==="',
    ]
    for cname, tptag, tier, q, c2, pt, tend, nsegs in run_specs:
        need_tpid = "1" if tptag in all_tags else "0"
        if tier == "coarse":
            launch_lines.append(
                f'submit_chain "{cname}" "{tptag}" {q:.2f} 0.0 {c2:+.2f} {pt:.3f} 17 14 1e-4 1e-4 {tend} 2500 2 16 1:00:00 {nsegs} {need_tpid}'
            )
        else:
            launch_lines.append(
                f'submit_chain "{cname}" "{tptag}" {q:.2f} 0.0 {c2:+.2f} {pt:.3f} 17 15 3.16e-5 5e-5 {tend} 2500 8 64 1:00:00 {nsegs} {need_tpid}'
            )
    launch_lines.append(f'echo "=== Wave {w} Submitted Cleanly! ==="')

    launch_sh = CDIR / f"launch_wave{w}.sh"
    launch_sh.write_text("\n".join(launch_lines) + "\n")
    launch_sh.chmod(0o755)
    print(f"Generated {tpid_job} ({n_tpid} new TPIDs on {n_nodes}N) & {launch_sh} ({len(run_specs)} chains)!")
    for cname, tptag, tier, q, c2, pt, tend, nsegs in run_specs:
        print(f"  {cname:22s} | {tier:6s} | tp={tptag:20s} | q={q:5.2f} chi2={c2:+.2f} pt={pt:.3f} | T={tend}M | {nsegs}x1h")


if __name__ == "__main__":
    main()
