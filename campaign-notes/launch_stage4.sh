#!/usr/bin/env bash
# Launch Stage 4 Campaign:
#   4A:     Fixed-R_AMR (1.0, 1.0) A/B test on D=8.0 M across q in {1.00*, 1.25, 1.38, 1.50} (L14->L15)
#           (*q=1.00 reused from stage2/runs/q1p00_L14_14 & q1p00_L15_15 which already use R_AMR=1.0)
#   4B-q1:  Through-merger D=6.5 M, fixed R_AMR=(1.0, 1.0), q in {1.00, 1.25, 1.38, 1.50} (L14->L15)
#   4B-spin:Through-merger D=6.5 M, fixed R_AMR=(0.6667, 1.3333), q=2.00, chi_z in {-0.4, 0.0, +0.4, +0.6} (L15_14->L16_14)
#   4B-q2:  Through-merger D=6.5 M, fixed R_AMR=(0.6667, 1.3333), q in {1.50, 2.00*, 2.50, 3.00} (L15_14->L16_14)
#           (*q=2.00 shared with 4B-spin chi=0.0)
set -euo pipefail

REPO="/ccs/home/srvenkat/Dendro-GR"
GEN="${REPO}/campaign-notes/make_stage2_par.py"
JOB="${REPO}/campaign-notes/run_stage2_case.job"
S2="/lustre/orion/geo165/proj-shared/srvenkat/Dendro-GR-runs/stage2"
S4="/lustre/orion/geo165/proj-shared/srvenkat/Dendro-GR-runs/stage4"
mkdir -p "${S4}/runs" "${S4}/logs"

submit_case() {
  # args: case_name tp_root tp_tag q sep c1 c2 ls lb r1 r2 tend nodes np ckpt chains
  local cname="$1" tproot="$2" tptag="$3" q="$4" sep="$5" c1="$6" c2="$7"
  local ls="$8" lb="$9" r1="${10}" r2="${11}" tend="${12}"
  local nodes="${13}" np="${14}" ckpt="${15}" chains="${16}"
  local d="${S4}/runs/${cname}"
  if [[ -f "$d/DONE" ]]; then
    echo "  [DONE] ${cname}"
    return 0
  fi
  if squeue -u "$USER" -h -o "%j" | grep -qx "s4_${cname}"; then
    echo "  [ACTIVE] ${cname} already in Slurm queue"
    return 0
  fi
  if [[ ! -f "${tproot}/${tptag}/tp_${tptag}_tpid_sol.bin" ]] || ! grep -q 'Bare masses:' "${tproot}/${tptag}/tpid.log" 2>/dev/null; then
    echo "  [WAIT-TPID] ${cname} waiting for ${tproot}/${tptag}"
    return 0
  fi
  mkdir -p "$d/aeh" "$d/bah" "$d/cp" "$d/dat" "$d/vtu"
  if [[ ! -f "$d/local.par.toml" ]]; then
    python3 "$GEN" --out "$d/local.par.toml" --q "$q" --sep "$sep" --chi1 "$c1" --chi2 "$c2" \
      --lev-small "$ls" --lev-big "$lb" --amr-r1 "$r1" --amr-r2 "$r2" --tend "$tend" \
      --tpid-prefix "tp_${tptag}" --tpid-dir "${tproot}/${tptag}" \
      --remesh-freq 50 --checkpt-freq "$ckpt"
  fi
  ln -sf "${tproot}/${tptag}/tp_${tptag}_tpid_sol.bin" "${d}/tp_${tptag}_tpid_sol.bin"

  local prev_jid=""
  local exp_base="ALL,CASE_DIR=${d},NODES=${nodes},NP=${np}"
  local jids=""
  for ((i=1; i<=chains; i++)); do
    local dep_args=()
    [[ -n "$prev_jid" ]] && dep_args=(--dependency="afterany:${prev_jid}")
    local jid
    jid=$(sbatch --parsable -N "$nodes" -J "s4_${cname}" \
      -o "${S4}/logs/${cname}-%j.out" \
      --export="$exp_base" "${dep_args[@]}" "$JOB")
    prev_jid="$jid"
    jids="${jids:+${jids}->}${jid}"
  done
  echo "  [SUBMIT] ${cname} (N=${nodes}, np=${np}, T=${tend}, ckpt=${ckpt}): ${jids}"
}

echo "=== [4A] Fixed-R_AMR (1.0, 1.0) D=8.0 M across q in {1.25, 1.38, 1.50} (L14->L15) ==="
submit_case "4A_q1p25_L14_14" "${S2}/tpid" "q1p25"    1.25 8.0 0.0 0.0 14 14 1.0 1.0 245 1 8  5000 2
submit_case "4A_q1p25_L15_15" "${S2}/tpid" "q1p25"    1.25 8.0 0.0 0.0 15 15 1.0 1.0 245 4 32 5000 2
submit_case "4A_q1p38_L14_14" "${S4}/tpid" "d8_q1p38" 1.38 8.0 0.0 0.0 14 14 1.0 1.0 245 1 8  5000 2
submit_case "4A_q1p38_L15_15" "${S4}/tpid" "d8_q1p38" 1.38 8.0 0.0 0.0 15 15 1.0 1.0 245 4 32 5000 2
submit_case "4A_q1p50_L14_14" "${S2}/tpid" "q1p50"    1.50 8.0 0.0 0.0 14 14 1.0 1.0 245 1 8  5000 2
submit_case "4A_q1p50_L15_15" "${S2}/tpid" "q1p50"    1.50 8.0 0.0 0.0 15 15 1.0 1.0 245 4 32 5000 2

echo "=== [4B-q1] Through-Merger D=6.5 M, fixed R_AMR=(1.0, 1.0), q in {1.00, 1.25, 1.38, 1.50} (L14->L15) ==="
submit_case "4B_q1p00_L14_14" "${S4}/tpid" "d65_q1p00" 1.00 6.5 0.0 0.0 14 14 1.0 1.0 285 1 8  5000 2
submit_case "4B_q1p00_L15_15" "${S4}/tpid" "d65_q1p00" 1.00 6.5 0.0 0.0 15 15 1.0 1.0 285 4 32 5000 2
submit_case "4B_q1p25_L14_14" "${S4}/tpid" "d65_q1p25" 1.25 6.5 0.0 0.0 14 14 1.0 1.0 290 1 8  5000 2
submit_case "4B_q1p25_L15_15" "${S4}/tpid" "d65_q1p25" 1.25 6.5 0.0 0.0 15 15 1.0 1.0 290 4 32 5000 2
submit_case "4B_q1p38_L14_14" "${S4}/tpid" "d65_q1p38" 1.38 6.5 0.0 0.0 14 14 1.0 1.0 290 1 8  5000 2
submit_case "4B_q1p38_L15_15" "${S4}/tpid" "d65_q1p38" 1.38 6.5 0.0 0.0 15 15 1.0 1.0 290 4 32 5000 2
submit_case "4B_q1p50_L14_14" "${S4}/tpid" "d65_q1p50" 1.50 6.5 0.0 0.0 14 14 1.0 1.0 295 1 8  5000 2
submit_case "4B_q1p50_L15_15" "${S4}/tpid" "d65_q1p50" 1.50 6.5 0.0 0.0 15 15 1.0 1.0 295 4 32 5000 2

echo "=== [4B-spin] Through-Merger D=6.5 M, q=2.00 fixed R_AMR=(0.6667, 1.3333), chi_z in {-0.4, 0.0, +0.4, +0.6} (L15_14->L16_14) ==="
submit_case "4B_q2p00_cm0p4_L15_14" "${S4}/tpid" "d65_q2p00_cm0p4" 2.00 6.5 -0.4 -0.4 15 14 0.6667 1.3333 280 4 32 5000  2
submit_case "4B_q2p00_cm0p4_L16_14" "${S4}/tpid" "d65_q2p00_cm0p4" 2.00 6.5 -0.4 -0.4 16 14 0.6667 1.3333 280 4 32 10000 3
submit_case "4B_q2p00_L15_14"       "${S4}/tpid" "d65_q2p00"       2.00 6.5  0.0  0.0 15 14 0.6667 1.3333 310 4 32 5000  2
submit_case "4B_q2p00_L16_14"       "${S4}/tpid" "d65_q2p00"       2.00 6.5  0.0  0.0 16 14 0.6667 1.3333 310 4 32 10000 3
submit_case "4B_q2p00_cp0p4_L15_14" "${S4}/tpid" "d65_q2p00_cp0p4" 2.00 6.5  0.4  0.4 15 14 0.6667 1.3333 350 4 32 5000  2
submit_case "4B_q2p00_cp0p4_L16_14" "${S4}/tpid" "d65_q2p00_cp0p4" 2.00 6.5  0.4  0.4 16 14 0.6667 1.3333 350 4 32 10000 3
submit_case "4B_q2p00_cp0p6_L15_14" "${S4}/tpid" "d65_q2p00_cp0p6" 2.00 6.5  0.6  0.6 15 14 0.6667 1.3333 380 4 32 5000  2
submit_case "4B_q2p00_cp0p6_L16_14" "${S4}/tpid" "d65_q2p00_cp0p6" 2.00 6.5  0.6  0.6 16 14 0.6667 1.3333 380 4 32 10000 3

echo "=== [4B-q2] Through-Merger D=6.5 M, fixed R_AMR=(0.6667, 1.3333), q in {1.50, 2.50, 3.00} (L15_14->L16_14; shares q=2.00) ==="
submit_case "4B_q1p50_L15_14" "${S4}/tpid" "d65_q1p50" 1.50 6.5 0.0 0.0 15 14 0.6667 1.3333 295 4 32 5000  2
submit_case "4B_q1p50_L16_14" "${S4}/tpid" "d65_q1p50" 1.50 6.5 0.0 0.0 16 14 0.6667 1.3333 295 4 32 10000 3
submit_case "4B_q2p50_L15_14" "${S4}/tpid" "d65_q2p50" 2.50 6.5 0.0 0.0 15 14 0.6667 1.3333 325 4 32 5000  2
submit_case "4B_q2p50_L16_14" "${S4}/tpid" "d65_q2p50" 2.50 6.5 0.0 0.0 16 14 0.6667 1.3333 325 4 32 10000 3
submit_case "4B_q3p00_L15_14" "${S4}/tpid" "d65_q3p00" 3.00 6.5 0.0 0.0 15 14 0.6667 1.3333 345 4 32 5000  2
submit_case "4B_q3p00_L16_14" "${S4}/tpid" "d65_q3p00" 3.00 6.5 0.0 0.0 16 14 0.6667 1.3333 345 4 32 10000 3

echo "=== Stage 4 submission complete ==="
