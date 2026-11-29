#!/bin/bash
#SBATCH -J ecg_ens
#SBATCH -p fat
#SBATCH --gres=gpu:1
#SBATCH -N 1
#SBATCH -n 1
#SBATCH -c 4
#SBATCH --mem=64G
#SBATCH -t 12:00:00
#SBATCH --output=%j_ens.out
#SBATCH --error=logs/%j_ens.err

export ECG_BIG=1
export PROTOCOL_BUFFERS_PYTHON_IMPLEMENTATION=python
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
# conda activate lstm_env  # use your own environment
# export HOME=/path/to/your/home

cd $SLURM_SUBMIT_DIR
echo "=== ENSEMBLE EVAL Started $(date) Node: $(hostname) ==="
/iitjhome/$USER/.conda/envs/lstm_env/bin/python3 ensemble_eval.py
PY_EXIT=$?
echo "Python exit code: $PY_EXIT"
echo "=== Ensemble done $(date) ==="
exit $PY_EXIT
