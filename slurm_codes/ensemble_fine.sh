#!/bin/bash
#SBATCH -J ecg_ensfine
#SBATCH -p dgx
#SBATCH --gres=gpu:1
#SBATCH -N 1
#SBATCH -n 1
#SBATCH -c 4
#SBATCH --mem=64G
#SBATCH -t 12:00:00
#SBATCH --output=%j_ensfine.out
#SBATCH --error=logs/%j_ensfine.err
export ECG_BIG=1
export ECG_43K=1
export ECG_OUTDIR=results/43k_11m
export PROTOCOL_BUFFERS_PYTHON_IMPLEMENTATION=python
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
# conda activate lstm_env  # use your own environment
# export HOME=/path/to/your/home
cd $SLURM_SUBMIT_DIR
echo "=== ENSEMBLE-MEAN Started $(date) Node: $(hostname) ==="
/iitjhome/$USER/.conda/envs/lstm_env/bin/python3 ensemble_fine.py
PY_EXIT=$?
echo "Python exit code: $PY_EXIT"
echo "Python exit code: $?"
exit $PY_EXIT
