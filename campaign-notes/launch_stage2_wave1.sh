#!/usr/bin/env bash
# Launch Stage 2 Wave 1 (CLEAN exact-bare-mass relaunch):
#   - Group 1: q in {1.00, 1.25, 1.50, 2.00} uniform L=(13,13)/(14,14)/(15,15) (L15 on 4 nodes = 32 GCDs!)
#   - Group 2: q in {2.00, 2.50, 3.00, 4.00} mass-aware L0=(14,13) & L1=(15,14) + Gate H3 frozen-mesh FD at q=2.00
#   - Group 3: Aligned-spin slice at q=2.00, chi in {-0.4, +0.4, +0.6}, L0=(14,13) & L1=(15,14)
set -euo pipefail

REPO="/ccs/home/srvenkat/Dendro-GR"
GEN="${REPO}/campaign-notes/make_stage2_par.py"
JOB="${REPO}/campaign-notes/run_stage2_case.job"
S2="/lustre/orion/geo165/proj-shared/srvenkat/Dendro-GR-runs/stage2"
TP="${S2}/tpid"
mkdir -p "${S2}/runs" "${S2}/logs" "${S2}/mesh_rec"

submit_case() {
  # args: case_name tp_tag q chi1 chi2 ls lb tend nodes np ckpt_freq chains extra_export dep_jid
  local cname="$1" tptag="$2" q="$3" c1="$4" c2="$5" ls="$6" lb="$7" tend="$8"
  local nodes="$9" np="${10}" ckpt="${11}" chains="${12}" extra="${13:-}" dep="${14:-}"
  local d="${S2}/runs/${cname}"
  mkdir -p "$d/aeh" "$d/bah" "$d/cp" "$d/dat" "$d/vtu"
  if [[ ! -f "$d/local.par.toml" ]]; then
    python3 "$GEN" --out "$d/local.par.toml" --q "$q" --chi1 "$c1" --chi2 "$c2" \
      --lev-small "$ls" --lev-big "$lb" --tend "$tend" \
      --tpid-prefix "tp_${tptag}" --tpid-dir "${TP}/${tptag}" \
      --remesh-freq 50 --checkpt-freq "$ckpt" >/dev/null
  fi
  ln -sf "${TP}/${tptag}/tp_${tptag}_tpid_sol.bin" "${d}/tp_${tptag}_tpid_sol.bin"
  if [[ -f "$d/DONE" ]]; then
    echo "  [DONE] ${cname}"
    return 0
  fi

  local prev_jid="$dep"
  local exp_base="ALL,CASE_DIR=${d},NODES=${nodes},NP=${np}"
  [[ -n "$extra" ]] && exp_base="${exp_base},${extra}"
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
  LAST_JID="$prev_jid"
}

echo "=== Submitting Stage 2 Wave 1 (Group 1: q in [1.00, 2.00] uniform L=13/14/15) ==="
submit_case "q1p00_L13_13" "q1p00" 1.00 0.0 0.0 13 13 245 1 8  0    1 "" ""
submit_case "q1p00_L14_14" "q1p00" 1.00 0.0 0.0 14 14 245 1 8  5000 2 "" ""
submit_case "q1p00_L15_15" "q1p00" 1.00 0.0 0.0 15 15 245 4 32 5000 2 "" ""

submit_case "q1p25_L13_13" "q1p25" 1.25 0.0 0.0 13 13 245 1 8  0    1 "" ""
submit_case "q1p25_L14_14" "q1p25" 1.25 0.0 0.0 14 14 245 1 8  5000 2 "" ""
submit_case "q1p25_L15_15" "q1p25" 1.25 0.0 0.0 15 15 245 4 32 5000 2 "" ""

submit_case "q1p50_L13_13" "q1p50" 1.50 0.0 0.0 13 13 250 1 8  0    1 "" ""
submit_case "q1p50_L14_14" "q1p50" 1.50 0.0 0.0 14 14 250 1 8  5000 2 "" ""
submit_case "q1p50_L15_15" "q1p50" 1.50 0.0 0.0 15 15 250 4 32 5000 2 "" ""

submit_case "q2p00_L13_13" "q2p00" 2.00 0.0 0.0 13 13 260 1 8  0    1 "" ""
submit_case "q2p00_L14_14" "q2p00" 2.00 0.0 0.0 14 14 260 1 8  5000 2 "" ""
submit_case "q2p00_L15_15" "q2p00" 2.00 0.0 0.0 15 15 260 4 32 5000 2 "" ""

echo "=== Submitting Stage 2 Wave 1 (Group 2: q in [2.00, 4.00] mass-aware L0=(14,13) & L1=(15,14)) ==="
# q=2.00 L0=(14,13) on 2 nodes (finishes in ~50 min, single job!) records frozen mesh history for Gate H3!
submit_case "q2p00_L14_13" "q2p00" 2.00 0.0 0.0 14 13 260 2 16 0    1 "MESH_RECORD_DIR=${S2}/mesh_rec/q2p00_L14_13" ""
J_REC_L14="$LAST_JID"
submit_case "q1p98_L14_13_rep" "q1p98" 1.98 0.0 0.0 14 13 260 2 16 0 1 "MESH_REPLAY_DIR=${S2}/mesh_rec/q2p00_L14_13" "$J_REC_L14"
submit_case "q2p02_L14_13_rep" "q2p02" 2.02 0.0 0.0 14 13 260 2 16 0 1 "MESH_REPLAY_DIR=${S2}/mesh_rec/q2p00_L14_13" "$J_REC_L14"

# q=2.00 L1=(15,14) on 4 nodes (finishes in ~70 min, single job!) records frozen mesh history for Gate H3!
submit_case "q2p00_L15_14" "q2p00" 2.00 0.0 0.0 15 14 260 4 32 0    1 "MESH_RECORD_DIR=${S2}/mesh_rec/q2p00_L15_14" ""
J_REC_L15="$LAST_JID"
submit_case "q1p98_L15_14_rep" "q1p98" 1.98 0.0 0.0 15 14 260 4 32 0 1 "MESH_REPLAY_DIR=${S2}/mesh_rec/q2p00_L15_14" "$J_REC_L15"
submit_case "q2p02_L15_14_rep" "q2p02" 2.02 0.0 0.0 15 14 260 4 32 0 1 "MESH_REPLAY_DIR=${S2}/mesh_rec/q2p00_L15_14" "$J_REC_L15"

submit_case "q2p50_L14_13" "q2p50" 2.50 0.0 0.0 14 13 275 1 8  5000 2 "" ""
submit_case "q2p50_L15_14" "q2p50" 2.50 0.0 0.0 15 14 275 4 32 5000 2 "" ""

submit_case "q3p00_L14_13" "q3p00" 3.00 0.0 0.0 14 13 290 2 16 5000 2 "" ""
submit_case "q3p00_L15_14" "q3p00" 3.00 0.0 0.0 15 14 290 4 32 5000 2 "" ""

submit_case "q4p00_L14_13" "q4p00" 4.00 0.0 0.0 14 13 310 2 16 5000 2 "" ""
submit_case "q4p00_L15_14" "q4p00" 4.00 0.0 0.0 15 14 310 4 32 5000 2 "" ""

echo "=== Submitting Stage 2 Wave 1 (Group 3: Aligned-spin slice at q=2.0, L0=(14,13) & L1=(15,14)) ==="
submit_case "q2p00_cm0p4_L14_13" "q2p00_cm0p4" 2.00 -0.4 -0.4 14 13 230 1 8  5000 2 "" ""
submit_case "q2p00_cm0p4_L15_14" "q2p00_cm0p4" 2.00 -0.4 -0.4 15 14 230 4 32 5000 2 "" ""

submit_case "q2p00_cp0p4_L14_13" "q2p00_cp0p4" 2.00  0.4  0.4 14 13 280 2 16 5000 2 "" ""
submit_case "q2p00_cp0p4_L15_14" "q2p00_cp0p4" 2.00  0.4  0.4 15 14 280 4 32 5000 2 "" ""

submit_case "q2p00_cp0p6_L14_13" "q2p00_cp0p6" 2.00  0.6  0.6 14 13 300 2 16 5000 2 "" ""
submit_case "q2p00_cp0p6_L15_14" "q2p00_cp0p6" 2.00  0.6  0.6 15 14 300 4 32 5000 2 "" ""

echo "=== Stage 2 Wave 1 submission complete ==="
