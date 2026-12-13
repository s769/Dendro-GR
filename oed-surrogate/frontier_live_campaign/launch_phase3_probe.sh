#!/usr/bin/env bash
# Phase 3 Calibration Probe (~5.8 NH, 100% reusable Segment 1 of tgt_prec_ecc!):
# Verifies non-axisymmetric 3D tilted-spin TwoPunctures (N_phi=16) AND L15_14 (2N) / L16_15 (8N)
# stability, speed (M/hr), and bounded eccentric + precessing infall for tgt_prec_ecc:
#   q = 3.0, D0 = 10.5 M, pt_scale = 0.90 (e ~ 0.20, ~4-5 orbits)
#   BH2 (primary):   |chi2| = 0.65, theta2 = 70 deg, phi2 = 30 deg -> (0.5289715, 0.3054018, 0.2223131)
#   BH1 (secondary): |chi1| = 0.30, theta1 = 90 deg, phi1 = 150 deg -> (-0.2598076, 0.1500000, 0.0)
set -euo pipefail

CDIR="/ccs/home/srvenkat/Dendro-GR/oed-surrogate/frontier_live_campaign"
PROOT="/lustre/orion/geo165/proj-shared/srvenkat/Dendro-GR-runs/oed_live_frontier_prec9d"
TPDIR="${PROOT}/tpid"
mkdir -p "${TPDIR}/tgt_prec_ecc" "${PROOT}/runs/probe_prec_L15_14" "${PROOT}/runs/tgt_prec_ecc" "${PROOT}/logs"

CHI1_X="-0.2598076"; CHI1_Y="0.1500000"; CHI1_Z="0.0"
CHI2_X="0.5289715";  CHI2_Y="0.3054018"; CHI2_Z="0.2223131"

# 1. Non-axisymmetric 3D tilted-spin TPID solve (1N, 0:25:00, ~0.3 NH)
TPID_JOB=$(sbatch --parsable -A GEO165 -p batch -N 1 -t 0:25:00 -J "p3_probe_tpid" \
  -o "${PROOT}/logs/p3_probe_tpid-%j.out" \
  --wrap="
set -euo pipefail
source /ccs/home/srvenkat/Dendro-GR/campaign-notes/env_build_frontier_hip.sh
d='${TPDIR}/tgt_prec_ecc'
mkdir -p \"\$d/aeh\" \"\$d/bah\" \"\$d/cp\" \"\$d/dat\" \"\$d/vtu\"
/ccs/proj/geo165/srvenkat/envs/frontier/h5torch/bin/python3 '${CDIR}/make_generic9d_par.py' \
  --out \"\$d/tpid.par.toml\" --q 3.0 --sep 10.5 --pt-scale 0.90 \
  --chi1 ${CHI1_X} ${CHI1_Y} ${CHI1_Z} --chi2 ${CHI2_X} ${CHI2_Y} ${CHI2_Z} \
  --lev-small 15 --lev-big 14 --tend 1.0 --tpid-prefix tp_tgt_prec_ecc --tpid-n 80,96,16
cd \"\$d\"
export OMP_NUM_THREADS=56 TP_OMP_THREADS=56
srun --exact -N 1 -n 1 -c 56 --gpus=0 \"\${DENDRO_BUILD}/BSSN_GR/tpid\" tpid.par.toml 56 > tpid.log 2>&1
grep -E 'Bare masses:|ADM mass|Newton' tpid.log | tail -n 12
ls -lh tp_tgt_prec_ecc_tpid_sol.bin
")
echo "  [P3-TPID] job = ${TPID_JOB} (1N, 25m)"

# 2. Coarse L15_14 probe (2N, 0:45:00, ~1.5 NH, MAX_D_UNBOUND=13.0)
J_C=$(sbatch --parsable -N 2 -t 0:45:00 -J "p3_probe_L15_14_s1" \
  -o "${PROOT}/logs/probe_prec_L15_14_s1-%j.out" \
  --dependency="afterok:${TPID_JOB}" \
  --export="ALL,CASE_DIR=${PROOT}/runs/probe_prec_L15_14,TPID_DIR=${TPDIR}/tgt_prec_ecc,TPID_TAG=tgt_prec_ecc,Q_VAL=3.0,SEP_VAL=10.5,CHI1_X=${CHI1_X},CHI1_Y=${CHI1_Y},CHI1_Z=${CHI1_Z},CHI2_X=${CHI2_X},CHI2_Y=${CHI2_Y},CHI2_Z=${CHI2_Z},PT_SCALE=0.90,LEV_SMALL=15,LEV_BIG=14,GW_WTOL=1e-4,WTOL_MAX=1e-4,T_END=850,CKPT_FREQ=2500,NODES=2,NP=16,MAX_D_UNBOUND=13.0" \
  "${CDIR}/run_live_case.job")
echo "  [P3-COARSE PROBE L15_14] job = ${J_C} (2N, 45m, afterok:${TPID_JOB})"

# 3. Fine L16_15 Segment-1 probe of tgt_prec_ecc (8N, 0:45:00, ~6.0 NH — 100% reusable as tgt_prec_ecc s1!)
J_F=$(sbatch --parsable -N 8 -t 0:45:00 -J "p3_tgt_prec_ecc_s1" \
  -o "${PROOT}/logs/tgt_prec_ecc_s1-%j.out" \
  --dependency="afterok:${TPID_JOB}" \
  --export="ALL,CASE_DIR=${PROOT}/runs/tgt_prec_ecc,TPID_DIR=${TPDIR}/tgt_prec_ecc,TPID_TAG=tgt_prec_ecc,Q_VAL=3.0,SEP_VAL=10.5,CHI1_X=${CHI1_X},CHI1_Y=${CHI1_Y},CHI1_Z=${CHI1_Z},CHI2_X=${CHI2_X},CHI2_Y=${CHI2_Y},CHI2_Z=${CHI2_Z},PT_SCALE=0.90,LEV_SMALL=16,LEV_BIG=15,GW_WTOL=3.16e-5,WTOL_MAX=5e-5,T_END=850,CKPT_FREQ=2500,NODES=8,NP=64,MAX_D_UNBOUND=13.0" \
  "${CDIR}/run_live_case.job")
echo "  [P3-FINE PROBE L16_15 / tgt_prec_ecc s1] job = ${J_F} (8N, 45m, afterok:${TPID_JOB})"
