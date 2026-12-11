#!/usr/bin/env bash
# Launch Wave 1 of the Live Frontier q=6..12 Eccentric Multifidelity OED Dendro-GR Campaign!
# Verified via 45m q=12 probes 6155007 (L17_14, 90k octs, D=7.89M @ t=21.9M) & 6155008 (L17_15, 236k octs, D=7.92M @ t=15.1M):
#   - Uniform Coarse Tier: L17_14, 2N (16 GCDs, ~5.6k octs/GCD), gw_wtol=1e-4, wtol_max=1e-4, dx1/m1 <= 0.0132 everywhere!
#   - Uniform Fine Tier:   L17_15, 8N (64 GCDs, ~3.7k octs/GCD), gw_wtol=3.16e-5, wtol_max=5e-5 (~4.2x NH cost ratio!)
#   - Backfill-fast 1:00:00 segments (x4 initial = ~80-100M past first pericenter) + live 45s physics watchdog in run_live_case.job!
#   - Reuses all 10 already-solved Wave-1 TPID solutions from job 6153999 (auto-submits TPID only if any _tpid_sol.bin is missing).
set -euo pipefail

CDIR="/ccs/home/srvenkat/Dendro-GR/oed-surrogate/frontier_live_campaign"
PROOT="/lustre/orion/geo165/proj-shared/srvenkat/Dendro-GR-runs/oed_live_frontier_q6_12"
TPDIR="${PROOT}/tpid"
mkdir -p "${PROOT}/tpid" "${PROOT}/runs" "${PROOT}/logs"

TPID_DEP=""
missing_tpid=0
for tag in tgt_q10_e26 tgt_q12_e16 c01_q6_e12_s0 c02_q6_e28_sm2 c03_q75_e20_sp2 c04_q85_e10_sm3 c05_q9_e28_s0 c06_q105_e18_sp3 c07_q115_e24_sm1 c08_q12_e12_sp1; do
  if [[ ! -f "${TPDIR}/${tag}/tp_${tag}_tpid_sol.bin" ]]; then
    missing_tpid=$((missing_tpid + 1))
  fi
done

if (( missing_tpid > 0 )); then
  echo "=== Submitting Wave 1 TPID Job (${missing_tpid} missing solutions) ==="
  TPID_JID=$(sbatch --parsable "${CDIR}/wave1_tpid.job")
  TPID_DEP="afterok:${TPID_JID}"
  echo "  [TPID] job = ${TPID_JID}"
else
  echo "=== All 10 Wave-1 TPID solutions verified on Lustre (skipping TPID job) ==="
fi

submit_chain() {
  # args: cname tptag q c1 c2 pts ls lb gwtol wmax tend ckpt nodes np wall nsegs
  local cname="$1" tptag="$2" q="$3" c1="$4" c2="$5" pts="$6" ls="$7" lb="$8"
  local gwtol="$9" wmax="${10}" tend="${11}" ckpt="${12}" nodes="${13}" np="${14}" wall="${15}" nsegs="${16}"
  local d="${PROOT}/runs/${cname}"
  mkdir -p "$d"
  local dep="${TPID_DEP}"
  local jids=()
  for seg in $(seq 1 "$nsegs"); do
    local dep_args=()
    if [[ -n "$dep" ]]; then
      dep_args=(--dependency="$dep")
    fi
    local jid
    jid=$(sbatch --parsable -N "$nodes" -t "$wall" -J "w1_${cname}_s${seg}" \
      -o "${PROOT}/logs/${cname}_s${seg}-%j.out" \
      "${dep_args[@]}" \
      --export="ALL,CASE_DIR=${d},TPID_DIR=${TPDIR}/${tptag},TPID_TAG=${tptag},Q_VAL=${q},CHI1_VAL=${c1},CHI2_VAL=${c2},PT_SCALE=${pts},LEV_SMALL=${ls},LEV_BIG=${lb},GW_WTOL=${gwtol},WTOL_MAX=${wmax},T_END=${tend},CKPT_FREQ=${ckpt},NODES=${nodes},NP=${np}" \
      "${CDIR}/run_live_case.job")
    jids+=("$jid")
    dep="afterany:${jid}"
  done
  printf "  [SUBMIT] %-18s | q=%-5s chi2=%-5s pt=%s | L=%s_%s (%sN x %s) | T=%sM | jobs=%s\n" \
    "$cname" "$q" "$c2" "$pts" "$ls" "$lb" "$nodes" "$wall" "$tend" "${jids[*]}"
}

echo ""
echo "=== Submitting Held-Out Real Frontier Fine Target Events (L17_15, 8N, 4x1h backfill-fast) ==="
submit_chain "tgt_q10_e26"      "tgt_q10_e26"      10.00 0.0 +0.20 0.86 17 15 3.16e-5 5e-5 550 2500 8 64 1:00:00 4
submit_chain "tgt_q12_e16"      "tgt_q12_e16"      12.00 0.0  0.00 0.92 17 15 3.16e-5 5e-5 700 2500 8 64 1:00:00 4

echo ""
echo "=== Submitting Round-0 Space-Filling Coarse Seeds (L17_14, 2N, wtol=1e-4, 4x1h backfill-fast) ==="
submit_chain "c01_q6_e12_s0"    "c01_q6_e12_s0"     6.00 0.0  0.00 0.94 17 14 1e-4    1e-4 480 2500 2 16 1:00:00 4
submit_chain "c02_q6_e28_sm2"   "c02_q6_e28_sm2"    6.00 0.0 -0.20 0.85 17 14 1e-4    1e-4 420 2500 2 16 1:00:00 4
submit_chain "c03_q75_e20_sp2"  "c03_q75_e20_sp2"   7.50 0.0 +0.20 0.90 17 14 1e-4    1e-4 520 2500 2 16 1:00:00 4
submit_chain "c04_q85_e10_sm3"  "c04_q85_e10_sm3"   8.50 0.0 -0.30 0.95 17 14 1e-4    1e-4 580 2500 2 16 1:00:00 4
submit_chain "c05_q9_e28_s0"    "c05_q9_e28_s0"     9.00 0.0  0.00 0.85 17 14 1e-4    1e-4 500 2500 2 16 1:00:00 4
submit_chain "c06_q105_e18_sp3" "c06_q105_e18_sp3" 10.50 0.0 +0.30 0.91 17 14 1e-4    1e-4 660 2500 2 16 1:00:00 4
submit_chain "c07_q115_e24_sm1" "c07_q115_e24_sm1" 11.50 0.0 -0.15 0.87 17 14 1e-4    1e-4 620 2500 2 16 1:00:00 4
submit_chain "c08_q12_e12_sp1"  "c08_q12_e12_sp1"  12.00 0.0 +0.10 0.94 17 14 1e-4    1e-4 720 2500 2 16 1:00:00 4

echo ""
echo "=== Submitting Round-0 Nested Fine Seeds (L17_15, 8N, 4x1h backfill-fast) ==="
submit_chain "f01_q6_e12_s0"    "c01_q6_e12_s0"     6.00 0.0  0.00 0.94 17 15 3.16e-5 5e-5 480 2500 8 64 1:00:00 4
submit_chain "f05_q9_e28_s0"    "c05_q9_e28_s0"     9.00 0.0  0.00 0.85 17 15 3.16e-5 5e-5 500 2500 8 64 1:00:00 4

echo ""
echo "=== Wave 1 (Uniform L17_14/L17_15 + Live Watchdog) Submitted Cleanly! ==="
