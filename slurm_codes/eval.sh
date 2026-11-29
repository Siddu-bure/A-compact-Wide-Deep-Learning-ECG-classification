#!/bin/bash
#SBATCH -J ecg_eval
#SBATCH -p fat
#SBATCH --gres=gpu:1
#SBATCH -N 1
#SBATCH -n 1
#SBATCH -c 4
#SBATCH --mem=64G
#SBATCH -t 06:00:00
#SBATCH --output=%j_eval.out
#SBATCH --error=logs/%j_eval.err

export PROTOCOL_BUFFERS_PYTHON_IMPLEMENTATION=python
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
# conda activate lstm_env  # use your own environment
# export HOME=/path/to/your/home

cd $SLURM_SUBMIT_DIR
echo "=== EVAL-ONLY Started $(date) Node: $(hostname) ==="
/iitjhome/$USER/.conda/envs/lstm_env/bin/python3 eval_only.py
PY_EXIT=$?
echo "Python exit code: $PY_EXIT"
echo "=== Eval done $(date) ==="
exit $PY_EXIT
