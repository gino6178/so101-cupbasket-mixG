#!/bin/bash
# wrist OV9732 segmenter on the current geometry: data -> wsegnet1.pt
C="WX_REAL=1 WX_TOP_POSE=A BITIDY_RESIDUAL=$HOME/cbdr3b_final.pt BITIDY_BCRNN=$HOME/bcx_e1A_r3.pt WX_ENVFILE=$HOME/cb3_geo.env BITIDY_CB_OBJ_SEP=0.03 BITIDY_CB_PHYS=gains,joints,mass,mat"
rm -rf ~/wx/wsegdata1
bash ~/wx/wx_run.sh wsegdata wseg1 $C WX_N=256 WX_SEG_SHARDS=32 WX_SEG_EVERY=15 WX_SEG_DIR=$HOME/wx/wsegdata1 WX_SEG_TAG=w1
cd ~/wx && WX_SEG_IN=120x160 WX_SEG_GLOB='wseg_*.npz' WX_SEG_MBLUR=1 ~/IsaacLabTutorial/.venv/bin/python wx_seg.py train $HOME/wx/wsegdata1 $HOME/wx/wsegnet1.pt 14 > ~/wx/wsegtrain1.log 2>&1
echo SEG_DONE > ~/seg_wrist.done
