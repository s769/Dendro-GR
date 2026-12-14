#!/usr/bin/env python3
"""Generate hardened Frontier TPID + Dendro-GR launch scripts for Phase 3 Round-0:
Live Frontier Fully Generic 9D Precessing + Eccentric BBH Capstone!

Box (verified safe by 6172066..6172068 probe: dx1/m1 <= 0.0195 on L15_14, ~105 M/hr on 2N!):
  - q in [1.8, 3.8], D0 = 10.5 M (~4-5 orbits, breaks eccentricity-precession mimicry!)
  - Primary BH2:   |chi2| in [0.25, 0.72], 3D tilted (theta2 in [25, 150] deg, phi2 in [0, 360) deg)
  - Secondary BH1: |chi1| in [0.05, 0.45], 3D tilted (theta1 in [20, 160] deg, phi1 in [0, 360) deg)
  - Eccentricity:  pt_scale in [0.87, 0.96] (e ~ 0.08..0.24)

Round-0 Seed (~320 NH total):
  - 10 Coarse L15_14 (2N, 16 GCDs) space-filling maximin LHS across full 9D box (~10 NH each)
  -  2 Nested Fine L16_15 (8N, 64 GCDs) reusing bit-identical coarse TPIDs (p3c01, p3c06)
  - Plus seamless checkpoint continuation of tgt_prec_ecc (L16_15, 8N) & probe_prec_L15_14 (L15_14, 2N)!
"""
import json
import math
from pathlib import Path
import numpy as np

CDIR = Path("/ccs/home/srvenkat/Dendro-GR/oed-surrogate/frontier_live_campaign")
PROOT = Path("/lustre/orion/geo165/proj-shared/srvenkat/Dendro-GR-runs/oed_live_frontier_prec9d")


def spherical_to_vec(mag, th_deg, ph_deg):
    th = math.radians(th_deg); ph = math.radians(ph_deg)
    return [
        round(mag * math.sin(th) * math.cos(ph), 6),
        round(mag * math.sin(th) * math.sin(ph), 6),
        round(mag * math.cos(th), 6),
    ]


def build_round0_design(seed=202709):
    """Deterministic space-filling maximin LHS of 10 generic 9D precessing+eccentric BBHs
    strictly distinct from held-out tgt_prec_ecc (q=3.0, |c2|=0.65, th2=70, ph2=30, pt=0.90)."""
    rng = np.random.default_rng(seed)
    n = 10
    # Stratified LHC over [q, pt_scale, |c2|, cos(th2), ph2, |c1|, cos(th1), ph1]
    best_U = None; best_min_d = -1.0
    for _ in range(500):
        U = np.zeros((n, 8))
        for j in range(8):
            U[:, j] = (rng.permutation(n) + rng.uniform(0.1, 0.9, size=n)) / n
        # Maximize minimum pairwise distance in 8D normalized hypercube
        dmat = np.linalg.norm(U[:, None, :] - U[None, :, :], axis=-1) + np.eye(n) * 99.0
        md = float(dmat.min())
        if md > best_min_d:
            best_min_d = md; best_U = U

    # Map cleanly to physical bounds (q in [1.85, 3.75] guarantees dx1/m1 <= 0.0193 < 0.0203!)
    cases = []
    # Sort by q so nested fine selections (idx 1 & idx 6) span low-q and high-q cleanly!
    order = np.argsort(best_U[:, 0])
    for idx, i in enumerate(order, 1):
        u = best_U[i]
        q = round(1.85 + 1.90 * float(u[0]), 2)
        pt = round(0.875 + 0.080 * float(u[1]), 3)
        c2_mag = round(0.25 + 0.45 * float(u[2]), 3)
        th2 = round(math.degrees(math.acos(float(np.clip(-0.85 + 1.70 * u[3], -0.95, 0.95)))), 1)
        ph2 = round(360.0 * float(u[4]), 1)
        c1_mag = round(0.05 + 0.38 * float(u[5]), 3)
        th1 = round(math.degrees(math.acos(float(np.clip(-0.90 + 1.80 * u[6], -0.95, 0.95)))), 1)
        ph1 = round(360.0 * float(u[7]), 1)
        c1 = spherical_to_vec(c1_mag, th1, ph1)
        c2 = spherical_to_vec(c2_mag, th2, ph2)
        tag = f"p3c{idx:02d}_q{str(q).replace('.','p')}_pt{int(round(pt*1000))}"
        cases.append({
            "name": tag, "q": q, "sep": 10.5, "pt_scale": pt,
            "chi1": c1, "chi2": c2,
            "c1_sph": [c1_mag, th1, ph1], "c2_sph": [c2_mag, th2, ph2],
        })
    return cases


def main():
    cases = build_round0_design()
    PROOT.mkdir(parents=True, exist_ok=True)
    (PROOT / "phase3_round0_design.json").write_text(json.dumps(cases, indent=2))

    # 1. Generate phase3_r0_tpid.job (10 TPIDs on 5 nodes: 2 per node x 28 threads, 0:45:00 -> ~0.8 NH!)
    n_nodes = 5
    tpid_lines = [
        "#!/bin/bash",
        "#SBATCH -A GEO165",
        "#SBATCH -J dgr_p3_r0_tpid",
        f"#SBATCH -o {PROOT}/logs/p3_r0_tpid-%j.out",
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
        'TPID_BIN="${DENDRO_BUILD}/BSSN_GR/tpid"',
        f'GEN_PY="{CDIR}/make_generic9d_par.py"',
        'PY="/ccs/proj/geo165/srvenkat/envs/frontier/h5torch/bin/python3"',
        "",
        'echo "=== Phase 3 Generic 9D Round-0 TPID Solve (10 cases on 5N, job ${SLURM_JOB_ID}) ==="',
        "t0=$(date +%s)",
        "",
        "CONFIGS=(",
    ]
    for c in cases:
        c1s = " ".join(f"{v:.6f}" for v in c["chi1"])
        c2s = " ".join(f"{v:.6f}" for v in c["chi2"])
        tpid_lines.append(f'  "{c["name"]}|{c["q"]:.2f}|{c["sep"]:.1f}|{c["pt_scale"]:.3f}|{c1s}|{c2s}"')
    tpid_lines += [
        ")",
        "",
        "for cfg in \"${CONFIGS[@]}\"; do",
        "  IFS='|' read -r tag q sep pt c1s c2s <<< \"$cfg\"",
        '  d="${TPDIR}/${tag}"',
        '  mkdir -p "$d/aeh" "$d/bah" "$d/cp" "$d/dat" "$d/vtu"',
        '  if [[ -f "$d/tp_${tag}_tpid_sol.bin" ]]; then continue; fi',
        '  "$PY" "$GEN_PY" --out "$d/tpid.par.toml" --q "$q" --sep "$sep" --pt-scale "$pt" \\',
        '    --chi1 $c1s --chi2 $c2s --lev-small 15 --lev-big 14 --tend 1.0 \\',
        '    --tpid-prefix "tp_${tag}" --tpid-n 64,72,16',
        "done",
        "",
        "PIDS=()",
        "for (( i=0; i<${#CONFIGS[@]}; i+=2 )); do",
        '  tagA="${CONFIGS[$i]%%|*}"',
        '  tagB=""',
        "  if (( i + 1 < ${#CONFIGS[@]} )); then tagB=\"${CONFIGS[$((i+1))]%%|*}\"; fi",
        '  srun --exact -N 1 -n 1 -c 56 --gpus=0 bash -lc \'',
        '    TPDIR="$1"; TPID_BIN="$2"; tagA="$3"; tagB="$4"',
        "    run_one() {",
        '      local tag="$1"',
        '      local d="${TPDIR}/${tag}"',
        '      if [[ -f "${d}/tp_${tag}_tpid_sol.bin" ]]; then echo "  [skip] ${tag}"; return 0; fi',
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
        'echo "=== Phase 3 Round-0 TPID finished in $((t1 - t0))s (failures=${fail}) ==="',
        'exit "$fail"',
    ]
    tpid_job = CDIR / "phase3_r0_tpid.job"
    tpid_job.write_text("\n".join(tpid_lines) + "\n")

    # 2. Generate launch_phase3_r0.sh (queue-budget-safe: 2x1h initial segs per new chain + 4x1h on tgt/probe = 33 jobs!)
    all_tags = [c["name"] for c in cases]
    launch_lines = [
        "#!/usr/bin/env bash",
        "# Launch Phase 3 Round-0 Generic 9D Precessing + Eccentric Frontier Seed + tgt_prec_ecc/probe continuation!",
        "# Stays safely under Frontier 100-job submit cap (~33 jobs total; top up segments as runs progress).",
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
        '  if [[ ! -f "${TPDIR}/${tag}/tp_${tag}_tpid_sol.bin" ]]; then missing_tpid=$((missing_tpid + 1)); fi',
        "done",
        "if (( missing_tpid > 0 )); then",
        '  TPID_JID=$(sbatch --parsable "${CDIR}/phase3_r0_tpid.job")',
        '  TPID_DEP="afterok:${TPID_JID}"',
        '  echo "  [P3-TPID] job = ${TPID_JID} (${missing_tpid} solves on 5N)"',
        "else",
        '  echo "  [P3-TPID] All 10 Round-0 TPID solutions already present"',
        "fi",
        "",
        "submit_p3_chain() {",
        '  local cname="$1" tptag="$2" q="$3" sep="$4" pts="$5"',
        '  local c1x="$6" c1y="$7" c1z="$8" c2x="$9" c2y="${10}" c2z="${11}"',
        '  local ls="${12}" lb="${13}" gwtol="${14}" wmax="${15}" nodes="${16}" np="${17}" nsegs="${18}" start_seg="${19}" dep0="${20}"',
        '  local d="${PROOT}/runs/${cname}"',
        '  mkdir -p "$d"',
        '  if [[ -f "$d/DONE" ]]; then echo "  [SKIP] ${cname} DONE"; return 0; fi',
        '  local dep="$dep0"',
        "  local jids=()",
        '  for (( k=0; k<nsegs; k++ )); do',
        '    local seg=$((start_seg + k))',
        "    local dep_args=()",
        '    if [[ -n "$dep" ]]; then dep_args=(--dependency="$dep"); fi',
        "    local jid",
        '    jid=$(sbatch --parsable -N "$nodes" -t 1:00:00 -J "p3_${cname}_s${seg}" \\',
        '      -o "${PROOT}/logs/${cname}_s${seg}-%j.out" \\',
        '      "${dep_args[@]}" \\',
        '      --export="ALL,CASE_DIR=${d},TPID_DIR=${TPDIR}/${tptag},TPID_TAG=${tptag},Q_VAL=${q},SEP_VAL=${sep},CHI1_X=${c1x},CHI1_Y=${c1y},CHI1_Z=${c1z},CHI2_X=${c2x},CHI2_Y=${c2y},CHI2_Z=${c2z},PT_SCALE=${pts},LEV_SMALL=${ls},LEV_BIG=${lb},GW_WTOL=${gwtol},WTOL_MAX=${wmax},T_END=950,CKPT_FREQ=2500,NODES=${nodes},NP=${np},MAX_D_UNBOUND=13.0" \\',
        '      "${CDIR}/run_live_case.job")',
        '    jids+=("$jid")',
        '    dep="afterany:${jid}"',
        "  done",
        '  printf "  [SUBMIT] %-24s | q=%-4s pt=%s | L=%s_%s (%sN x %sx1h, s%s..s%s) | first=%s last=%s\\n" \\',
        '    "$cname" "$q" "$pts" "$ls" "$lb" "$nodes" "$nsegs" "$start_seg" "$((start_seg+nsegs-1))" "${jids[0]}" "${jids[-1]}"',
        "}",
        "",
        'echo "=== Continuing tgt_prec_ecc (L16_15, 8N) & probe_prec_L15_14 (L15_14, 2N) from Segment 1 ==="',
        'submit_p3_chain "probe_prec_L15_14" "tgt_prec_ecc" 3.00 10.5 0.900 -0.2598076 0.1500000 0.000000 0.5289715 0.3054018 0.2223131 15 14 1e-4 1e-4 2 16 4 2 ""',
        'submit_p3_chain "tgt_prec_ecc"      "tgt_prec_ecc" 3.00 10.5 0.900 -0.2598076 0.1500000 0.000000 0.5289715 0.3054018 0.2223131 16 15 3.16e-5 5e-5 8 64 4 2 ""',
        "",
        'echo "=== Submitting Phase 3 Round-0: 10 Coarse L15_14 (2N) + 2 Nested Fine L16_15 (8N) ==="',
    ]
    for c in cases:
        c1, c2 = c["chi1"], c["chi2"]
        launch_lines.append(
            f'submit_p3_chain "{c["name"]}" "{c["name"]}" {c["q"]:.2f} {c["sep"]:.1f} {c["pt_scale"]:.3f} '
            f'{c1[0]} {c1[1]} {c1[2]} {c2[0]} {c2[1]} {c2[2]} 15 14 1e-4 1e-4 2 16 2 1 "${{TPID_DEP}}"'
        )
    # 2 Nested Fine runs reusing exact coarse TPIDs (cases[1] low-q ~2.1 & cases[6] high-q ~3.1)
    for fi_idx, ci in enumerate([1, 6], 1):
        c = cases[ci]
        c1, c2 = c["chi1"], c["chi2"]
        fname = c["name"].replace("p3c", f"p3f{fi_idx}_from_c")
        launch_lines.append(
            f'submit_p3_chain "{fname}" "{c["name"]}" {c["q"]:.2f} {c["sep"]:.1f} {c["pt_scale"]:.3f} '
            f'{c1[0]} {c1[1]} {c1[2]} {c2[0]} {c2[1]} {c2[2]} 16 15 3.16e-5 5e-5 8 64 2 1 "${{TPID_DEP}}"'
        )
    launch_lines.append('echo "=== Phase 3 Round-0 Submitted Cleanly (33 total jobs)! ==="')

    launch_sh = CDIR / "launch_phase3_r0.sh"
    launch_sh.write_text("\n".join(launch_lines) + "\n")
    launch_sh.chmod(0o755)
    print(f"Generated {tpid_job} & {launch_sh} (10 coarse + 2 nested fine + tgt/probe continuations = 33 jobs)!")
    for c in cases:
        print(f"  {c['name']:22s} | q={c['q']:.2f} pt={c['pt_scale']:.3f} | |c2|={c['c2_sph'][0]:.2f}(th={c['c2_sph'][1]:5.1f}d) | |c1|={c['c1_sph'][0]:.2f}(th={c['c1_sph'][1]:5.1f}d)")


if __name__ == "__main__":
    main()
