#!/bin/bash
#SBATCH -J dgx_probe
#SBATCH -p dgx
#SBATCH --gres=gpu:1
#SBATCH -N 1
#SBATCH -n 1
#SBATCH -c 4
#SBATCH --mem=32G
#SBATCH -t 00:10:00
#SBATCH --output=logs/%j_probe.out
#SBATCH --error=logs/%j_probe.err

# conda activate lstm_env  # use your own environment
# export HOME=/path/to/your/home

echo "=== DGX probe ==="
echo "Time: $(date) Node: $(hostname)"
nvidia-smi --query-gpu=name,memory.total,memory.free,driver_version --format=csv
/iitjhome/$USER/.conda/envs/lstm_env/bin/python3 -c "import torch; print(f'CUDA: {torch.cuda.is_available()}, GPUs: {torch.cuda.device_count()}, name: {torch.cuda.get_device_name(0) if torch.cuda.is_available() else None}')"
echo "=== Probe done ==="
