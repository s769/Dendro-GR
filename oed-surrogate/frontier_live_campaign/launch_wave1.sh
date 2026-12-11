#!/usr/bin/env bash
# Launch Wave 1 of the Live Frontier q=6..12 Eccentric Multifidelity OED Dendro-GR Campaign!
#   - 1 TPID batch job (5N, 45m -> solves all 10 distinct initial-data files in parallel in ~16 min!)
#   - 2 Held-Out Real Frontier Fine Target Events (L17_15, 8N): tgt_q10_e26 (Regime III!) & tgt_q12_e16 (q>10!)
#   - 8 Space-Filling Coarse Seeds (L16_14, 4N, wtol=1e-4) across q in [6, 12], chi2 in [-0.3, +0.3], e in [0.10, 0.28]
#   - 2 Nested Fine Seeds (L17_15, 8N, gw_wtol=3.16e-5, wtol_max=5e-5) on c01 (q=6) & c05 (q=9, e~0.28)
# Submits 2 chained 2h segments per case initially (25 clean Slurm jobs total) so we verify exact
# L17_15 M/hr and octants after segment 1 before topping up remaining segments cleanly to merger!
set -euo pipefail

CDIR="/ccs/home/srvenkat/Dendro-GR/oed-surrogate/frontier_live_campaign"
PROOT="/lustre/orion/geo165/proj-shared/srvenkat/Dendro-GR-runs/oed_live_frontier_q6_12"
TPDIR="${PROOT}/tpid"
mkdir -p "${PROOT}/tpid" "${PROOT}/runs" "${PROOT}/logs"

echo "=== Submitting Wave 1 TPID Job (5N, 10 parallel solves) ==="
TPID_JID=$(sbatch --parsable "${CDIR}/wave1_tpid.job")
echo "  [TPID] job = ${TPID_JID}"

submit_chain() {
  # args: cname tptag q c1 c2 pts ls lb gwtol wmax tend ckpt nodes np nsegs
  local cname="$1" tptag="$2" q="$3" c1="$4" c2="$5" pts="$6" ls="$7" lb="$8"
  local gwtol="$9" wmax="${10}" tend="${11}" ckpt="${12}" nodes="${13}" np="${14}" nsegs="${15}"
  local d="${PROOT}/runs/${cname}"
  mkdir -p "$d"
  local dep="afterok:${TPID_JID}"
  local jids=()
  for seg in $(seq 1 "$nsegs"); do
    local jid
    jid=$(sbatch --parsable -N "$nodes" -t 2:00:00 -J "w1_${cname}_s${seg}" \
      -o "${PROOT}/logs/${cname}_s${seg}-%j.out" \
      --dependency="$dep" \
      --export="ALL,CASE_DIR=${d},TPID_DIR=${TPDIR}/${tptag},TPID_TAG=${tptag},Q_VAL=${q},CHI1_VAL=${c1},CHI2_VAL=${c2},PT_SCALE=${pts},LEV_SMALL=${ls},LEV_BIG=${lb},GW_WTOL=${gwtol},WTOL_MAX=${wmax},T_END=${tend},CKPT_FREQ=${ckpt},NODES=${nodes},NP=${np}" \
      "${CDIR}/run_live_case.job")
    jids+=("$jid")
    dep="afterany:${jid}"
  done
  printf "  [SUBMIT] %-18s | q=%-5s chi2=%-5s pt=%s | L=%s_%s (%sN) | T=%sM | jobs=%s\n" \
    "$cname" "$q" "$c2" "$pts" "$ls" "$lb" "$nodes" "$tend" "${jids[*]}"
}

echo ""
echo "=== Submitting Held-Out Real Frontier Fine Target Events (L17_15, 8N, 2x2h initial segments) ==="
submit_chain "tgt_q10_e26"      "tgt_q10_e26"      10.00 0.0 +0.20 0.86 17 15 3.16e-5 5e-5 550 5000 8 64 2
submit_chain "tgt_q12_e16"      "tgt_q12_e16"      12.00 0.0  0.00 0.92 17 15 3.16e-5 5e-5 700 5000 8 64 2

echo ""
echo "=== Submitting Round-0 Space-Filling Coarse Seeds (L16_14, 4N, wtol=1e-4, 2x2h initial segments) ==="
submit_chain "c01_q6_e12_s0"    "c01_q6_e12_s0"     6.00 0.0  0.00 0.94 16 14 1e-4    1e-4 480 8000 4 32 2
submit_chain "c02_q6_e28_sm2"   "c02_q6_e28_sm2"    6.00 0.0 -0.20 0.85 16 14 1e-4    1e-4 420 8000 4 32 2
submit_chain "c03_q75_e20_sp2"  "c03_q75_e20_sp2"   7.50 0.0 +0.20 0.90 16 14 1e-4    1e-4 520 8000 4 32 2
submit_chain "c04_q85_e10_sm3"  "c04_q85_e10_sm3"   8.50 0.0 -0.30 0.95 16 14 1e-4    1e-4 580 8000 4 32 2
submit_chain "c05_q9_e28_s0"    "c05_q9_e28_s0"     9.00 0.0  0.00 0.85 16 14 1e-4    1e-4 500 8000 4 32 2
submit_chain "c06_q105_e18_sp3" "c06_q105_e18_sp3" 10.50 0.0 +0.30 0.91 16 14 1e-4    1e-4 660 8000 4 32 2
submit_chain "c07_q115_e24_sm1" "c07_q115_e24_sm1" 11.50 0.0 -0.15 0.87 16 14 1e-4    1e-4 620 8000 4 32 2
submit_chain "c08_q12_e12_sp1"  "c08_q12_e12_sp1"  12.00 0.0 +0.10 0.94 16 14 1e-4    1e-4 720 8000 4 32 2

echo ""
echo "=== Submitting Round-0 Nested Fine Seeds (L17_15, 8N, 2x2h initial segments) ==="
submit_chain "f01_q6_e12_s0"    "c01_q6_e12_s0"     6.00 0.0  0.00 0.94 17 15 3.16e-5 5e-5 480 5000 8 64 2
submit_chain "f05_q9_e28_s0"    "c05_q9_e28_s0"     9.00 0.0  0.00 0.85 17 15 3.16e-5 5e-5 500 5000 8 64 2

echo ""
echo "=== Wave 1 Submitted Cleanly! Monitor with check_campaign.py ==="
