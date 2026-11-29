#!/bin/bash
#SBATCH -J ecg43k345pc
#SBATCH -p dgx
#SBATCH --gres=gpu:1
#SBATCH -N 1
#SBATCH -n 1
#SBATCH -c 8
#SBATCH --mem-per-cpu=8G
#SBATCH -t 06:00:00
#SBATCH --output=%j_43k345pc.out
#SBATCH --error=logs/%j_43k345pc.err
export ECG_BIG=0
export ECG_43K=1
export ECG_OUTDIR=results/43k_345k
export ECG_DOWNSAMPLE=20
export PROTOCOL_BUFFERS_PYTHON_IMPLEMENTATION=python
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
# conda activate lstm_env  # use your own environment
# export HOME=/path/to/your/home
cd $SLURM_SUBMIT_DIR
echo "=== 43k 345k PER-CLASS Started $(date) Node: $(hostname) ==="
/iitjhome/$USER/.conda/envs/lstm_env/bin/python3 per_class_eval.py
PY_EXIT=$?
echo "Python exit code: $PY_EXIT"
exit $PY_EXIT
