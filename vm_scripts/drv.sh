#!/bin/bash
# drv.sh: install NVIDIA open driver (580) + CUDA 12.8 toolkit on stock Ubuntu 22.04 (H100). Log ~/drv.log
exec >> ~/drv.log 2>&1
set -x
export DEBIAN_FRONTEND=noninteractive
sudo apt-get update -qq
sudo apt-get install -y -qq linux-headers-$(uname -r) build-essential dkms ffmpeg libgl1 libglib2.0-0 git-lfs >/dev/null
cd /tmp && wget -q https://developer.download.nvidia.com/compute/cuda/repos/ubuntu2204/x86_64/cuda-keyring_1.1-1_all.deb && sudo dpkg -i cuda-keyring_1.1-1_all.deb
sudo apt-get update -qq
sudo apt-get install -y -qq nvidia-open-580 || sudo apt-get install -y -qq nvidia-open
sudo apt-get install -y -qq cuda-toolkit-12-8 >/dev/null
sudo modprobe nvidia && sudo modprobe nvidia_uvm
nvidia-smi
echo DRV_DONE
