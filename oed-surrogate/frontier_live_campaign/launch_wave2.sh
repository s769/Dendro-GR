#!/usr/bin/env bash
# Launch Wave 2 of the Live Frontier q=6..12 Eccentric Multifidelity OED Dendro-GR Campaign!
# Hardened runner: FI_MR_CACHE_MONITOR=memhooks, MPICH_GPU_IPC_ENABLED=0 (N>=4), CKPT_FREQ=2500,
# live 30s physics watchdog, and automatic post-ringdown early-stop DONE guard (6s skip on trailing segs)!
set -euo pipefail

CDIR="/ccs/home/srvenkat/Dendro-GR/oed-surrogate/frontier_live_campaign"
PROOT="/lustre/orion/geo165/proj-shared/srvenkat/Dendro-GR-runs/oed_live_frontier_q6_12"
TPDIR="${PROOT}/tpid"
mkdir -p "${PROOT}/tpid" "${PROOT}/runs" "${PROOT}/logs"

TPID_DEP=""
missing_tpid=0
for tag in fb_w2_1_q10p72_e17_sm07 fb_w2_2_q8p12_e22_sp02 fb_w2_3_q10p72_e25_sp11 w2c1_q11p33_e26_sp14 w2c2_q10p94_e14_sm19 w2c3_q8p18_e21_sm22 w2c4_q10p46_e19_sp05 w2f1_q8p91_e26_sp15 w2f2_q7p09_e26_sp11; do
  if [[ ! -f "${TPDIR}/${tag}/tp_${tag}_tpid_sol.bin" ]]; then
    missing_tpid=$((missing_tpid + 1))
  fi
done

if (( missing_tpid > 0 )); then
  echo "=== Submitting Wave 2 TPID Job (${missing_tpid} missing solutions) ==="
  TPID_JID=$(sbatch --parsable "${CDIR}/wave2_tpid.job")
  TPID_DEP="afterok:${TPID_JID}"
  echo "  [TPID] job = ${TPID_JID}"
else
  echo "=== All Wave-2 TPID solutions verified on Lustre (skipping TPID job) ==="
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
    jid=$(sbatch --parsable -N "$nodes" -t "$wall" -J "w2_${cname}_s${seg}" \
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

echo "=== Submitting Wave 2 Frontier Runs (Track A MF + Track B Equal-NH Fine-Only Baseline) ==="
submit_chain "w2c1_q11p33_e26_sp14" "w2c1_q11p33_e26_sp14" 11.33 0.0 +0.14 0.858 17 14 1e-4 1e-4 600 2500 2 16 1:00:00 10 1
submit_chain "w2c2_q10p94_e14_sm19" "w2c2_q10p94_e14_sm19" 10.94 0.0 -0.19 0.927 17 14 1e-4 1e-4 580 2500 2 16 1:00:00 14 1
submit_chain "w2c3_q8p18_e21_sm22" "w2c3_q8p18_e21_sm22" 8.18 0.0 -0.22 0.890 17 14 1e-4 1e-4 520 2500 2 16 1:00:00 10 1
submit_chain "w2c4_q10p46_e19_sp05" "w2c4_q10p46_e19_sp05" 10.46 0.0 +0.05 0.898 17 14 1e-4 1e-4 580 2500 2 16 1:00:00 10 1
submit_chain "w2f1_q8p91_e26_sp15" "w2f1_q8p91_e26_sp15" 8.91 0.0 +0.15 0.862 17 15 3.16e-5 5e-5 540 2500 8 64 1:00:00 12 1
submit_chain "w2f2_q7p09_e26_sp11" "w2f2_q7p09_e26_sp11" 7.09 0.0 +0.11 0.861 17 15 3.16e-5 5e-5 480 2500 8 64 1:00:00 12 1
submit_chain "fb_w2_1_q10p72_e17_sm07" "fb_w2_1_q10p72_e17_sm07" 10.72 0.0 -0.07 0.910 17 15 3.16e-5 5e-5 580 2500 8 64 1:00:00 16 1
submit_chain "fb_w2_2_q8p12_e22_sp02" "fb_w2_2_q8p12_e22_sp02" 8.12 0.0 +0.02 0.884 17 15 3.16e-5 5e-5 520 2500 8 64 1:00:00 12 1
submit_chain "fb_w2_3_q10p72_e25_sp11" "fb_w2_3_q10p72_e25_sp11" 10.72 0.0 +0.11 0.868 17 15 3.16e-5 5e-5 580 2500 8 64 1:00:00 12 1
echo "=== Wave 2 Submitted Cleanly! ==="
