#!/usr/bin/env bash
# Launch Phase 3 Round-0 Generic 9D Precessing + Eccentric Frontier Seed + tgt_prec_ecc/probe continuation!
# Stays safely under Frontier 100-job submit cap (~33 jobs total; top up segments as runs progress).
set -euo pipefail

CDIR="/ccs/home/srvenkat/Dendro-GR/oed-surrogate/frontier_live_campaign"
PROOT="/lustre/orion/geo165/proj-shared/srvenkat/Dendro-GR-runs/oed_live_frontier_prec9d"
TPDIR="${PROOT}/tpid"
mkdir -p "${PROOT}/tpid" "${PROOT}/runs" "${PROOT}/logs"

TPID_DEP=""
missing_tpid=0
for tag in p3c01_q1p99_pt937 p3c02_q2p06_pt878 p3c03_q2p37_pt943 p3c04_q2p57_pt928 p3c05_q2p77_pt914 p3c06_q2p82_pt922 p3c07_q3p05_pt897 p3c08_q3p25_pt901 p3c09_q3p42_pt889 p3c10_q3p71_pt949; do
  if [[ ! -f "${TPDIR}/${tag}/tp_${tag}_tpid_sol.bin" ]]; then missing_tpid=$((missing_tpid + 1)); fi
done
if (( missing_tpid > 0 )); then
  TPID_JID=$(sbatch --parsable "${CDIR}/phase3_r0_tpid.job")
  TPID_DEP="afterok:${TPID_JID}"
  echo "  [P3-TPID] job = ${TPID_JID} (${missing_tpid} solves on 5N)"
else
  echo "  [P3-TPID] All 10 Round-0 TPID solutions already present"
fi

submit_p3_chain() {
  local cname="$1" tptag="$2" q="$3" sep="$4" pts="$5"
  local c1x="$6" c1y="$7" c1z="$8" c2x="$9" c2y="${10}" c2z="${11}"
  local ls="${12}" lb="${13}" gwtol="${14}" wmax="${15}" nodes="${16}" np="${17}" nsegs="${18}" start_seg="${19}" dep0="${20}"
  local d="${PROOT}/runs/${cname}"
  mkdir -p "$d"
  if [[ -f "$d/DONE" ]]; then echo "  [SKIP] ${cname} DONE"; return 0; fi
  local dep="$dep0"
  local jids=()
  for (( k=0; k<nsegs; k++ )); do
    local seg=$((start_seg + k))
    local dep_args=()
    if [[ -n "$dep" ]]; then dep_args=(--dependency="$dep"); fi
    local jid
    jid=$(sbatch --parsable -N "$nodes" -t 1:00:00 -J "p3_${cname}_s${seg}" \
      -o "${PROOT}/logs/${cname}_s${seg}-%j.out" \
      "${dep_args[@]}" \
      --export="ALL,CASE_DIR=${d},TPID_DIR=${TPDIR}/${tptag},TPID_TAG=${tptag},Q_VAL=${q},SEP_VAL=${sep},CHI1_X=${c1x},CHI1_Y=${c1y},CHI1_Z=${c1z},CHI2_X=${c2x},CHI2_Y=${c2y},CHI2_Z=${c2z},PT_SCALE=${pts},LEV_SMALL=${ls},LEV_BIG=${lb},GW_WTOL=${gwtol},WTOL_MAX=${wmax},T_END=950,CKPT_FREQ=2500,NODES=${nodes},NP=${np},MAX_D_UNBOUND=13.0" \
      "${CDIR}/run_live_case.job")
    jids+=("$jid")
    dep="afterany:${jid}"
  done
  printf "  [SUBMIT] %-24s | q=%-4s pt=%s | L=%s_%s (%sN x %sx1h, s%s..s%s) | first=%s last=%s\n" \
    "$cname" "$q" "$pts" "$ls" "$lb" "$nodes" "$nsegs" "$start_seg" "$((start_seg+nsegs-1))" "${jids[0]}" "${jids[-1]}"
}

echo "=== Continuing tgt_prec_ecc (L16_15, 8N) & probe_prec_L15_14 (L15_14, 2N) from Segment 1 ==="
submit_p3_chain "probe_prec_L15_14" "tgt_prec_ecc" 3.00 10.5 0.900 -0.2598076 0.1500000 0.000000 0.5289715 0.3054018 0.2223131 15 14 1e-4 1e-4 2 16 4 2 ""
submit_p3_chain "tgt_prec_ecc"      "tgt_prec_ecc" 3.00 10.5 0.900 -0.2598076 0.1500000 0.000000 0.5289715 0.3054018 0.2223131 16 15 3.16e-5 5e-5 8 64 4 2 ""

echo "=== Submitting Phase 3 Round-0: 10 Coarse L15_14 (2N) + 2 Nested Fine L16_15 (8N) ==="
submit_p3_chain "p3c01_q1p99_pt937" "p3c01_q1p99_pt937" 1.99 10.5 0.937 -0.091719 -0.190578 -0.249393 -0.018721 -0.357221 0.014367 15 14 1e-4 1e-4 2 16 2 1 "${TPID_DEP}"
submit_p3_chain "p3c02_q2p06_pt878" "p3c02_q2p06_pt878" 2.06 10.5 0.878 0.107813 -0.152834 0.051518 0.379916 -0.381245 -0.147241 15 14 1e-4 1e-4 2 16 2 1 "${TPID_DEP}"
submit_p3_chain "p3c03_q2p37_pt943" "p3c03_q2p37_pt943" 2.37 10.5 0.943 -0.188122 0.173594 0.138407 0.013494 0.644194 0.25511 15 14 1e-4 1e-4 2 16 2 1 "${TPID_DEP}"
submit_p3_chain "p3c04_q2p57_pt928" "p3c04_q2p57_pt928" 2.57 10.5 0.928 -0.00767 -0.091337 -0.071097 0.313013 0.114546 -0.22652 15 14 1e-4 1e-4 2 16 2 1 "${TPID_DEP}"
submit_p3_chain "p3c05_q2p77_pt914" "p3c05_q2p77_pt914" 2.77 10.5 0.914 0.198851 -0.120903 0.011382 -0.094578 -0.158656 0.255163 15 14 1e-4 1e-4 2 16 2 1 "${TPID_DEP}"
submit_p3_chain "p3c06_q2p82_pt922" "p3c06_q2p82_pt922" 2.82 10.5 0.922 -0.006913 0.062617 0.044275 -0.148569 0.053488 -0.216541 15 14 1e-4 1e-4 2 16 2 1 "${TPID_DEP}"
submit_p3_chain "p3c07_q3p05_pt897" "p3c07_q3p05_pt897" 3.05 10.5 0.897 0.240764 0.050737 0.311556 -0.261136 0.416286 -0.074319 15 14 1e-4 1e-4 2 16 2 1 "${TPID_DEP}"
submit_p3_chain "p3c08_q3p25_pt901" "p3c08_q3p25_pt901" 3.25 10.5 0.901 -0.319634 -0.089845 -0.165539 -0.524713 -0.168467 -0.290559 15 14 1e-4 1e-4 2 16 2 1 "${TPID_DEP}"
submit_p3_chain "p3c09_q3p42_pt889" "p3c09_q3p42_pt889" 3.42 10.5 0.889 -0.131733 0.04103 -0.002649 0.408424 -0.176741 0.382782 15 14 1e-4 1e-4 2 16 2 1 "${TPID_DEP}"
submit_p3_chain "p3c10_q3p71_pt949" "p3c10_q3p71_pt949" 3.71 10.5 0.949 0.116974 0.210161 -0.084701 0.259512 0.336983 0.130848 15 14 1e-4 1e-4 2 16 2 1 "${TPID_DEP}"
submit_p3_chain "p3f1_from_c02_q2p06_pt878" "p3c02_q2p06_pt878" 2.06 10.5 0.878 0.107813 -0.152834 0.051518 0.379916 -0.381245 -0.147241 16 15 3.16e-5 5e-5 8 64 2 1 "${TPID_DEP}"
submit_p3_chain "p3f2_from_c07_q3p05_pt897" "p3c07_q3p05_pt897" 3.05 10.5 0.897 0.240764 0.050737 0.311556 -0.261136 0.416286 -0.074319 16 15 3.16e-5 5e-5 8 64 2 1 "${TPID_DEP}"
echo "=== Phase 3 Round-0 Submitted Cleanly (33 total jobs)! ==="
