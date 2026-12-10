#!/usr/bin/env bash
# Submit Frontier MI250X High-q (q=8 & q=12) Eccentric Coarse/Fine Calibration Probe!
# Total probe cost: ~21 node-hours (1 TPID + 4 timed 45-60 min segments) -> measures EXACT
# Frontier MI250X M/hr, mesh sizes, stability, and c_hi/c_lo cost ratios before full Option B!
set -euo pipefail

REPO="/ccs/home/srvenkat/Dendro-GR"
GEN="${REPO}/oed-surrogate/make_highq_par.py"
JOB="${REPO}/campaign-notes/run_stage2_case.job"
PROOT="/lustre/orion/geo165/proj-shared/srvenkat/Dendro-GR-runs/oed_highq_probe"
TP="${PROOT}/tpid"
mkdir -p "${PROOT}/runs" "${PROOT}/logs"

submit_probe() {
  # args: cname tptag q sep pts ls lb gwtol wmax tend nodes np ckpt walltime dep_jid
  local cname="$1" tptag="$2" q="$3" sep="$4" pts="$5" ls="$6" lb="$7" gwtol="$8" wmax="$9"
  local tend="${10}" nodes="${11}" np="${12}" ckpt="${13}" wt="${14}" dep="${15}"
  local d="${PROOT}/runs/${cname}"
  mkdir -p "$d/aeh" "$d/bah" "$d/cp" "$d/dat" "$d/vtu"
  # Generate local.par.toml at run time inside a small pre-wrapper if TPID isn't done yet,
  # OR generate right now if TPID already exists!
  if [[ -f "${TP}/${tptag}/tp_${tptag}_tpid_sol.bin" ]] && grep -q 'Bare masses:' "${TP}/${tptag}/tpid.log" 2>/dev/null; then
    /ccs/proj/geo165/srvenkat/envs/frontier/h5torch/bin/python3 "$GEN" \
      --out "$d/local.par.toml" --q "$q" --sep "$sep" --pt-scale "$pts" \
      --lev-small "$ls" --lev-big "$lb" --gw-wtol "$gwtol" --wtol-max "$wmax" \
      --tend "$tend" --tpid-prefix "tp_${tptag}" --tpid-dir "${TP}/${tptag}" \
      --remesh-freq 50 --checkpt-freq "$ckpt"
    ln -sf "${TP}/${tptag}/tp_${tptag}_tpid_sol.bin" "${d}/tp_${tptag}_tpid_sol.bin"
    local dep_args=()
    [[ -n "$dep" ]] && dep_args=(--dependency="afterok:${dep}")
    local jid
    jid=$(sbatch --parsable -N "$nodes" -t "$wt" -J "prb_${cname}" \
      -o "${PROOT}/logs/${cname}-%j.out" \
      --export="ALL,CASE_DIR=${d},NODES=${nodes},NP=${np}" "${dep_args[@]}" "$JOB")
    echo "  [SUBMIT] ${cname} (N=${nodes}, np=${np}, L=${ls}_${lb}, t=${wt}): ${jid}"
  else
    echo "  [WAIT-TPID] ${cname} waiting for ${TP}/${tptag} (run again after TPID finishes)"
  fi
}

echo "=== High-q Frontier Calibration Probe (q=8 & q=12, coarse vs fine) ==="
# q=8 eccentric (D=8.0, pt=0.92 -> e~0.15): Coarse L15_13 (2N, 45m) vs Fine L17_14 (8N, 60m)
submit_probe "q8_e15_lo_L15_13"  "d80_q8_e15"  8.00  8.0 0.92 15 13 1e-4 1e-4      550 2 16 4000 0:45:00 ""
submit_probe "q8_e15_hi_L17_14"  "d80_q8_e15"  8.00  8.0 0.92 17 14 1e-5 3.162e-5  550 8 64 8000 1:00:00 ""

# q=12 eccentric (D=8.0, pt=0.93 -> e~0.14): Coarse L16_14 (4N, 45m) vs Fine L18_15 (8N, 60m)
submit_probe "q12_e14_lo_L16_14" "d80_q12_e14" 12.00 8.0 0.93 16 14 1e-4 1e-4      750 4 32 4000 0:45:00 ""
submit_probe "q12_e14_hi_L18_15" "d80_q12_e14" 12.00 8.0 0.93 18 15 1e-5 3.162e-5  750 8 64 8000 1:00:00 ""
