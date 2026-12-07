#!/bin/bash
# vlm_setup.sh: py3.12 venv ~/vlm with vLLM + transformers/peft; download ungated Apache-2.0 models. Log ~/vlm_setup.log
exec >> ~/vlm_setup.log 2>&1
set -x
export PATH=$HOME/.local/bin:$PATH HF_HUB_ENABLE_HF_TRANSFER=1
command -v uv || (curl -LsSf https://astral.sh/uv/install.sh | sh)
[ -d ~/vlm ] || uv venv -p 3.12 ~/vlm
source ~/vlm/bin/activate
uv pip install vllm "huggingface_hub[hf_transfer]" peft accelerate pillow datasets qwen-vl-utils
python -c "import vllm, transformers, torch, peft; print('VERS vllm', vllm.__version__, 'tf', transformers.__version__, 'torch', torch.__version__, 'peft', peft.__version__, torch.cuda.is_available())"
for m in ${MODELS:-Qwen/Qwen3-VL-8B-Instruct Qwen/Qwen3-VL-4B-Instruct Qwen/Qwen3-8B}; do
  python -c "import os;from huggingface_hub import snapshot_download as s;print(s('$m', local_dir=os.path.expanduser('~/models/'+'$m'.split('/')[1]), max_workers=16))"
done
echo VLM_SETUP_DONE
