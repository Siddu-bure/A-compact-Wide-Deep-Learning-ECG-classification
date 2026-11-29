#!/bin/bash
#SBATCH -J feats
#SBATCH -p fat
#SBATCH -N 1
#SBATCH -n 1
#SBATCH -c 4
#SBATCH --mem-per-cpu=8G
#SBATCH -t 12:00:00
#SBATCH --array=0-7
#SBATCH --output=logs/%A_%a_feats.out
#SBATCH --error=logs/%A_%a_feats.err

export PROTOCOL_BUFFERS_PYTHON_IMPLEMENTATION=python
# conda activate lstm_env  # use your own environment
# export HOME=/path/to/your/home

cd $SLURM_SUBMIT_DIR
echo "=== FEATS task $SLURM_ARRAY_TASK_ID/8 Started $(date) Node: $(hostname) ==="
/iitjhome/$USER/.conda/envs/lstm_env/bin/python3 -u extract_feats.py $SLURM_ARRAY_TASK_ID 8
echo "Python exit code: $?"
