#!/usr/bin/env bash
# Launch Wave 3 of the Live Frontier q=6..12 Eccentric Multifidelity OED Dendro-GR Campaign!
# Hardened runner: FI_MR_CACHE_MONITOR=memhooks, MPICH_GPU_IPC_ENABLED=0 (N>=4), CKPT_FREQ=2500,
# live 30s physics watchdog, and automatic post-ringdown early-stop DONE guard (6s skip on trailing segs)!
set -euo pipefail

CDIR="/ccs/home/srvenkat/Dendro-GR/oed-surrogate/frontier_live_campaign"
PROOT="/lustre/orion/geo165/proj-shared/srvenkat/Dendro-GR-runs/oed_live_frontier_q6_12"
TPDIR="${PROOT}/tpid"
mkdir -p "${PROOT}/tpid" "${PROOT}/runs" "${PROOT}/logs"

TPID_DEP=""
missing_tpid=0
for tag in fb_w3_1_q9p4_e16_sp12 fb_w3_2_q9p52_e13_sm12 fb_w3_3_q7p87_e20_sm14 w3c1_q8p97_e15_sp03 w3c2_q9p69_e20_sm01 w3c3_q10p97_e20_sm04 w3c4_q10p94_e13_sm09 w3f2_q8p08_e14_sm17; do
  if [[ ! -f "${TPDIR}/${tag}/tp_${tag}_tpid_sol.bin" ]]; then
    missing_tpid=$((missing_tpid + 1))
  fi
done

if (( missing_tpid > 0 )); then
  echo "=== Submitting Wave 3 TPID Job (${missing_tpid} missing solutions) ==="
  TPID_JID=$(sbatch --parsable "${CDIR}/wave3_tpid.job")
  TPID_DEP="afterok:${TPID_JID}"
  echo "  [TPID] job = ${TPID_JID}"
else
  echo "=== All Wave-3 TPID solutions verified on Lustre (skipping TPID job) ==="
fi

submit_chain() {
  local cname="$1" tptag="$2" q="$3" c1="$4" c2="$5" pts="$6" ls="$7" lb="$8"
  local gwtol="$9" wmax="${10}" tend="${11}" ckpt="${12}" nodes="${13}" np="${14}" wall="${15}" nsegs="${16}" need_tpid="${17}"
  local d="${PROOT}/runs/${cname}"
  mkdir -p "$d"
  if [[ -f "$d/DONE" ]]; then echo "  [SKIP] ${cname} already DONE"; return 0; fi
  local dep=""
  if [[ "$need_tpid" == "1" ]]; then dep="${TPID_DEP}"; fi
  local jids=()
  for seg in $(seq 1 "$nsegs"); do
    local dep_args=()
    if [[ -n "$dep" ]]; then dep_args=(--dependency="$dep"); fi
    local jid
    jid=$(sbatch --parsable -N "$nodes" -t "$wall" -J "w3_${cname}_s${seg}" \
      -o "${PROOT}/logs/${cname}_s${seg}-%j.out" \
      "${dep_args[@]}" \
      --export="ALL,CASE_DIR=${d},TPID_DIR=${TPDIR}/${tptag},TPID_TAG=${tptag},Q_VAL=${q},CHI1_VAL=${c1},CHI2_VAL=${c2},PT_SCALE=${pts},LEV_SMALL=${ls},LEV_BIG=${lb},GW_WTOL=${gwtol},WTOL_MAX=${wmax},T_END=${tend},CKPT_FREQ=${ckpt},NODES=${nodes},NP=${np}" \
      "${CDIR}/run_live_case.job")
    jids+=("$jid")
    dep="afterany:${jid}"
  done
  printf "  [SUBMIT] %-22s | q=%-5s chi2=%-5s pt=%s | L=%s_%s (%sN x %sx%s) | T=%sM | first=%s last=%s\n" \
    "$cname" "$q" "$c2" "$pts" "$ls" "$lb" "$nodes" "$nsegs" "$wall" "$tend" "${jids[0]}" "${jids[-1]}"
}

echo "=== Submitting Wave 3 Frontier Runs (Track A MF + Track B Equal-NH Fine-Only Baseline) ==="
submit_chain "w3c1_q8p97_e15_sp03" "w3c1_q8p97_e15_sp03" 8.97 0.0 +0.03 0.922 17 14 1e-4 1e-4 540 2500 2 16 1:00:00 6 1
submit_chain "w3c2_q9p69_e20_sm01" "w3c2_q9p69_e20_sm01" 9.69 0.0 -0.01 0.893 17 14 1e-4 1e-4 540 2500 2 16 1:00:00 6 1
submit_chain "w3c3_q10p97_e20_sm04" "w3c3_q10p97_e20_sm04" 10.97 0.0 -0.04 0.897 17 14 1e-4 1e-4 580 2500 2 16 1:00:00 6 1
submit_chain "w3c4_q10p94_e13_sm09" "w3c4_q10p94_e13_sm09" 10.94 0.0 -0.09 0.933 17 14 1e-4 1e-4 580 2500 2 16 1:00:00 6 1
submit_chain "w3f1_q10p46_e19_sp05" "w2c4_q10p46_e19_sp05" 10.46 0.0 +0.05 0.898 17 15 3.16e-5 5e-5 580 2500 8 64 1:00:00 6 0
submit_chain "w3f2_q8p08_e14_sm17" "w3f2_q8p08_e14_sm17" 8.08 0.0 -0.17 0.926 17 15 3.16e-5 5e-5 520 2500 8 64 1:00:00 6 1
submit_chain "fb_w3_1_q9p4_e16_sp12" "fb_w3_1_q9p4_e16_sp12" 9.40 0.0 +0.12 0.915 17 15 3.16e-5 5e-5 560 2500 8 64 1:00:00 6 1
submit_chain "fb_w3_2_q9p52_e13_sm12" "fb_w3_2_q9p52_e13_sm12" 9.52 0.0 -0.12 0.934 17 15 3.16e-5 5e-5 560 2500 8 64 1:00:00 6 1
submit_chain "fb_w3_3_q7p87_e20_sm14" "fb_w3_3_q7p87_e20_sm14" 7.87 0.0 -0.14 0.893 17 15 3.16e-5 5e-5 500 2500 8 64 1:00:00 6 1
echo "=== Wave 3 Submitted Cleanly! ==="
