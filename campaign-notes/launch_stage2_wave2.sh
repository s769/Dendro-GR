#!/usr/bin/env bash
# Launch Stage 2 Wave 2: L2 = (16,14) fine reference runs on 4 nodes (32 MI250X GCDs, >90% scaling efficiency).
# Covers q in {2.0, 2.5, 3.0, 4.0} nonspinning + aligned spin chi in {-0.4, +0.4, +0.6} at q=2.0.
set -euo pipefail

REPO="/ccs/home/srvenkat/Dendro-GR"
GEN="${REPO}/campaign-notes/make_stage2_par.py"
JOB="${REPO}/campaign-notes/run_stage2_case.job"
S2="/lustre/orion/geo165/proj-shared/srvenkat/Dendro-GR-runs/stage2"
TP="${S2}/tpid"
mkdir -p "${S2}/runs" "${S2}/logs"

submit_fine() {
  # args: case_name tp_tag q chi1 chi2 tend chains
  local cname="$1" tptag="$2" q="$3" c1="$4" c2="$5" tend="$6" chains="$7"
  local nodes=4 np=32 ckpt=8000
  local d="${S2}/runs/${cname}"
  mkdir -p "$d/aeh" "$d/bah" "$d/cp" "$d/dat" "$d/vtu"
  if [[ ! -f "$d/local.par.toml" ]]; then
    python3 "$GEN" --out "$d/local.par.toml" --q "$q" --chi1 "$c1" --chi2 "$c2" \
      --lev-small 16 --lev-big 14 --tend "$tend" \
      --tpid-prefix "tp_${tptag}" --tpid-dir "${TP}/${tptag}" \
      --remesh-freq 50 --checkpt-freq "$ckpt" >/dev/null
  fi
  ln -sf "${TP}/${tptag}/tp_${tptag}_tpid_sol.bin" "${d}/tp_${tptag}_tpid_sol.bin"
  if [[ -f "$d/DONE" ]]; then
    echo "  [DONE] ${cname}"
    return 0
  fi

  local prev_jid=""
  local exp_base="ALL,CASE_DIR=${d},NODES=${nodes},NP=${np}"
  local jids=""
  for ((i=1; i<=chains; i++)); do
    local dep_args=()
    [[ -n "$prev_jid" ]] && dep_args=(--dependency="afterany:${prev_jid}")
    local jid
    jid=$(sbatch --parsable -N "$nodes" -J "s2_${cname}" \
      -o "${S2}/logs/${cname}-%j.out" \
      --export="$exp_base" "${dep_args[@]}" "$JOB")
    prev_jid="$jid"
    jids="${jids:+${jids}->}${jid}"
  done
  echo "  [SUBMIT] ${cname} (N=${nodes}, np=${np}, T=${tend}, ckpt=${ckpt}): ${jids}"
}

echo "=== Submitting Stage 2 Wave 2: L2=(16,14) Fine References (4 nodes = 32 GCDs) ==="
submit_fine "q2p00_L16_14"       "q2p00"       2.00  0.0  0.0 260 4
submit_fine "q2p50_L16_14"       "q2p50"       2.50  0.0  0.0 275 4
submit_fine "q3p00_L16_14"       "q3p00"       3.00  0.0  0.0 290 4
submit_fine "q4p00_L16_14"       "q4p00"       4.00  0.0  0.0 310 4
submit_fine "q2p00_cm0p4_L16_14" "q2p00_cm0p4" 2.00 -0.4 -0.4 230 3
submit_fine "q2p00_cp0p4_L16_14" "q2p00_cp0p4" 2.00  0.4  0.4 280 4
submit_fine "q2p00_cp0p6_L16_14" "q2p00_cp0p6" 2.00  0.6  0.6 300 4
echo "=== Stage 2 Wave 2 submission complete ==="
