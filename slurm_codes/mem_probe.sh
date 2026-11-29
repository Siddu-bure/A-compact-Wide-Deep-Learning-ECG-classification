#!/bin/bash
#SBATCH -J mem_probe
#SBATCH -p dgx
#SBATCH --gres=gpu:1
#SBATCH -N 1
#SBATCH -n 1
#SBATCH -c 4
#SBATCH --mem=32G
#SBATCH -t 00:15:00
#SBATCH --output=logs/%j_memprobe.out
#SBATCH --error=logs/%j_memprobe.err

# conda activate lstm_env  # use your own environment
# export HOME=/path/to/your/home

cd $SLURM_SUBMIT_DIR
B=${1:-32}
echo "=== MEM PROBE B=$B ==="
nvidia-smi --query-gpu=name,memory.total,memory.free --format=csv
/iitjhome/$USER/.conda/envs/lstm_env/bin/python3 mem_probe.py $B
echo "exit=$?"
