#!/bin/bash
# h10_q.sh: after the thinking baseline, zero-shot on the mid-task test rows, then LoRA v2 (8B, ds2)
source ~/vlm/bin/activate; cd ~/vp
while pgrep -f "eval_plan.py --model" > /dev/null; do sleep 30; done
python train_lora.py --model ~/models/Qwen3-VL-8B-Instruct --train ~/vlmdata/ds2/train.jsonl --out ~/ckpt/cb8b_v2 --epochs 2 --bs 4 --accum 4 --lr 1e-4 --rank 32 > ~/train_cb8b_v2.log 2>&1
