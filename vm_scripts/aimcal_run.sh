#!/bin/bash
# aimcal_run.sh: one 16-env / 16-episode mixH eval on GPU 0 with V4_AIMCAL -> ~/v4w/wx/aimcal (chain.json + ac_*.npz)
export NV_ASSET=so101_cupbasket_v6 NV_BASE_CK=/home/USER/v4w/ckpt/53999
pkill -f '[s]erve_batch'; sleep 3
rm -f ~/serve8110.log; CUDA_VISIBLE_DEVICES=0 CFG=pi05_so101_coord bash ~/serve.sh /home/USER/v4w/keep/mixH/5999 8110 0.35
until grep -q SERVE_BATCH_READY ~/serve8110.log 2>/dev/null; do grep -q Traceback ~/serve8110.log 2>/dev/null && { echo SERVE_FAIL; exit 1; }; sleep 10; done
echo SERVER_READY $(date -u +%T)
rm -rf ~/v4w/wx/v4rec_aimcal ~/v4w/wx/v4rec_aimcal.log ~/v4w/wx/aimcal
CUDA_VISIBLE_DEVICES=0 bash ~/v4go.sh v4rec aimcal V4_REC=0 V4_POLICY=127.0.0.1:8110 V4_POL_K=10 V4_VIDEO=0 V4_POL_SHIELD=0 WX_N=16 V4_EPISODES=16 SEED=5 V4_SEED=5 BITIDY_CB_RACK=0 V4_AEGIS=0 BITIDY_CB_SUBSTEPS=8 V4_AIMCAL=/home/USER/v4w/wx/aimcal < /dev/null > /dev/null 2>&1
echo SIM_EXIT $(date -u +%T)
pkill -f '[s]erve_batch'
