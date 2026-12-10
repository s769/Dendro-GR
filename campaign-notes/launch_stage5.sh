#!/usr/bin/env bash
# Launch Stage 5 Campaign (Eccentric + Precessing fixed-geometry q=2.0, D=6.5 M, L15_14->L16_14):
#   5A Eccentric:  q=2.0, chi=0, pt_scale in {1.00*, 0.96, 0.92, 0.88} (*1.00 reused from stage4 4B_q2p00)
#   5B Precessing: q=2.0, |chi1|=|chi2|=0.6, theta_S in {0*, 45, 90, 135 deg} (*0 deg reused from stage4 4B_q2p00_cp0p6)
set -euo pipefail

REPO="/ccs/home/srvenkat/Dendro-GR"
GEN="${REPO}/campaign-notes/make_stage2_par.py"
JOB="${REPO}/campaign-notes/run_stage2_case.job"
S5="/lustre/orion/geo165/proj-shared/srvenkat/Dendro-GR-runs/stage5"
TP="${S5}/tpid"
mkdir -p "${S5}/runs" "${S5}/logs"

submit_case() {
  # args: case_name tp_tag q c1 c2 th_deg pt_scale ls lb tend nodes np ckpt chains
  local cname="$1" tptag="$2" q="$3" c1="$4" c2="$5" th="$6" pts="$7"
  local ls="$8" lb="$9" tend="${10}" nodes="${11}" np="${12}" ckpt="${13}" chains="${14}"
  local d="${S5}/runs/${cname}"
  if [[ -f "$d/DONE" ]]; then
    echo "  [DONE] ${cname}"
    return 0
  fi
  if squeue -u "$USER" -h -o "%j" | grep -qx "s5_${cname}"; then
    echo "  [ACTIVE] ${cname} already in Slurm queue"
    return 0
  fi
  if [[ ! -f "${TP}/${tptag}/tp_${tptag}_tpid_sol.bin" ]] || ! grep -q 'Bare masses:' "${TP}/${tptag}/tpid.log" 2>/dev/null; then
    echo "  [WAIT-TPID] ${cname} waiting for ${TP}/${tptag}"
    return 0
  fi
  mkdir -p "$d/aeh" "$d/bah" "$d/cp" "$d/dat" "$d/vtu"
  if [[ ! -f "$d/local.par.toml" ]]; then
    local extra=()
    [[ "$th" != "0" ]] && extra+=(--spin-theta-deg "$th")
    python3 "$GEN" --out "$d/local.par.toml" --q "$q" --sep 6.5 --chi1 "$c1" --chi2 "$c2" \
      --pt-scale "$pts" "${extra[@]}" \
      --lev-small "$ls" --lev-big "$lb" --amr-r1 0.6667 --amr-r2 1.3333 --tend "$tend" \
      --tpid-prefix "tp_${tptag}" --tpid-dir "${TP}/${tptag}" \
      --remesh-freq 50 --checkpt-freq "$ckpt"
  fi
  ln -sf "${TP}/${tptag}/tp_${tptag}_tpid_sol.bin" "${d}/tp_${tptag}_tpid_sol.bin"

  local prev_jid=""
  local exp_base="ALL,CASE_DIR=${d},NODES=${nodes},NP=${np}"
  local jids=""
  for ((i=1; i<=chains; i++)); do
    local dep_args=()
    [[ -n "$prev_jid" ]] && dep_args=(--dependency="afterany:${prev_jid}")
    local jid
    jid=$(sbatch --parsable -N "$nodes" -J "s5_${cname}" \
      -o "${S5}/logs/${cname}-%j.out" \
      --export="$exp_base" "${dep_args[@]}" "$JOB")
    prev_jid="$jid"
    jids="${jids:+${jids}->}${jid}"
  done
  echo "  [SUBMIT] ${cname} (N=${nodes}, np=${np}, T=${tend}, ckpt=${ckpt}): ${jids}"
}

echo "=== [5A] Eccentric q=2.0, D=6.5 M, fixed R_AMR=(0.6667,1.3333), L15_14->L16_14 ==="
submit_case "5A_q2_e04_L15_14" "d65_q2_e04" 2.00 0.0 0.0 0 0.96 15 14 275 4 32 5000  2
submit_case "5A_q2_e04_L16_14" "d65_q2_e04" 2.00 0.0 0.0 0 0.96 16 14 275 4 32 10000 3
submit_case "5A_q2_e08_L15_14" "d65_q2_e08" 2.00 0.0 0.0 0 0.92 15 14 245 4 32 5000  2
submit_case "5A_q2_e08_L16_14" "d65_q2_e08" 2.00 0.0 0.0 0 0.92 16 14 245 4 32 10000 3
submit_case "5A_q2_e12_L15_14" "d65_q2_e12" 2.00 0.0 0.0 0 0.88 15 14 225 4 32 5000  2
submit_case "5A_q2_e12_L16_14" "d65_q2_e12" 2.00 0.0 0.0 0 0.88 16 14 225 4 32 10000 3

echo "=== [5B] Precessing q=2.0, D=6.5 M, |chi|=0.6, theta_S in {45, 90, 135 deg}, L15_14->L16_14 ==="
submit_case "5B_q2_p045_L15_14" "d65_q2_p045" 2.00 0.6 0.6 45  1.00 15 14 405 4 32 5000  2
submit_case "5B_q2_p045_L16_14" "d65_q2_p045" 2.00 0.6 0.6 45  1.00 16 14 405 4 32 10000 4
submit_case "5B_q2_p090_L15_14" "d65_q2_p090" 2.00 0.6 0.6 90  1.00 15 14 315 4 32 5000  2
submit_case "5B_q2_p090_L16_14" "d65_q2_p090" 2.00 0.6 0.6 90  1.00 16 14 315 4 32 10000 3
submit_case "5B_q2_p135_L15_14" "d65_q2_p135" 2.00 0.6 0.6 135 1.00 15 14 250 4 32 5000  2
submit_case "5B_q2_p135_L16_14" "d65_q2_p135" 2.00 0.6 0.6 135 1.00 16 14 250 4 32 10000 3

echo "=== Stage 5 submission complete ==="
