#!/bin/bash
#SBATCH -J ecg43kfag
#SBATCH -p dgx
#SBATCH --gres=gpu:1
#SBATCH -N 1
#SBATCH -n 1
#SBATCH -c 8
#SBATCH --mem-per-cpu=8G
#SBATCH -t 12:00:00
#SBATCH --output=%j_43kens.out
#SBATCH --error=logs/%j_43kens.err
export ECG_BIG=1
export ECG_43K=1
export ECG_OUTDIR=results/43k_11m
export PROTOCOL_BUFFERS_PYTHON_IMPLEMENTATION=python
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
# conda activate lstm_env  # use your own environment
# export HOME=/path/to/your/home
cd $SLURM_SUBMIT_DIR
echo "=== 43k ENSEMBLE-FINE-AGG Started $(date) Node: $(hostname) ==="
/iitjhome/$USER/.conda/envs/lstm_env/bin/python3 ensemble_fine_aggressive.py
PY_EXIT=$?
echo "Python exit code: $PY_EXIT"
exit $PY_EXIT
