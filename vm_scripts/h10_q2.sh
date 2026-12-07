#!/bin/bash
# h10_q2.sh: after 8B v2 training, merge and evaluate on the ds2 test set
source ~/vlm/bin/activate; cd ~/vp
until grep -q TRAIN_DONE ~/train_cb8b_v2.log; do sleep 30; done
python merge_lora.py --base ~/models/Qwen3-VL-8B-Instruct --adapter ~/ckpt/cb8b_v2/adapter --out ~/ckpt/cb8b_v2/merged > ~/merge_cb8b_v2.log 2>&1
python eval_plan.py --model ~/ckpt/cb8b_v2/merged --data ~/vlmdata/ds2/test.jsonl --out ~/res/ft8b_v2.jsonl > ~/res_ft8b_v2.log 2>&1
