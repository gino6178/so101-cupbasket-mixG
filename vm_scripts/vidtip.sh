#!/bin/bash
# vidtwo.sh: v6 policy on 4 seed-7 two-arm layouts, record overview render (clips/) + policy inputs (inputs/)
pkill -f '[s]erve_batch'; sleep 3
export NV_ASSET=so101_cupbasket_v6 NV_BASE_CK=/home/USER/v4w/ckpt/53999
rm -f ~/serve8110.log; CUDA_VISIBLE_DEVICES=0 CFG=pi05_so101_coord bash ~/serve.sh /home/USER/v4w/keep/mixBL/11999 8110 0.35
until grep -q SERVE_BATCH_READY ~/serve8110.log 2>/dev/null; do grep -q Traceback ~/serve8110.log 2>/dev/null && { echo SERVE_FAIL; exit 1; }; sleep 10; done
bash /home/USER/v4go.sh v4rec vid_tip7 V4_REC=0 V4_POLICY=127.0.0.1:8110 V4_POL_K=10 V4_VIDEO=1 V4_VIDEO_ENVS=8 V4_VIDEO_OK=8 V4_POLVID=8 V4_POL_SHIELD=1 WX_N=8 \
  V4_EP_LIST="13 24 75 101 106 120 172 176" SEED=7 V4_SEED=7 BITIDY_CB_RACK=0 < /dev/null > /dev/null 2>&1
until grep -aq WX_EXIT /home/USER/v4w/wx/v4rec_vid_tip7.log 2>/dev/null; do sleep 20; done
D=/home/USER/v4w/wx/v4rec_vid_tip7; echo "VID_DONE"; ls $D/clips $D/inputs; cat $D/episodes.jsonl | cut -c1-120
