#!/bin/bash
#SBATCH -J ecg43kw
#SBATCH -p dgx
#SBATCH --gres=gpu:1
#SBATCH -N 1
#SBATCH -n 1
#SBATCH -c 8
#SBATCH --mem-per-cpu=12G
#SBATCH -t 36:00:00
#SBATCH --output=%j_43kw.out
#SBATCH --error=logs/%j_43kw.err

export PROTOCOL_BUFFERS_PYTHON_IMPLEMENTATION=python
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export ECG_BIG=1
export ECG_43K=1
export ECG_POSW=1
export ECG_PATIENCE=25
# conda activate lstm_env  # use your own environment
# export HOME=/path/to/your/home

cd $SLURM_SUBMIT_DIR

echo "=== 43k Weighted Training (11M arch) Started ==="
echo "Time: $(date) Node: $(hostname) Fold: ${ECG_FOLD:-all}"
echo "ECG_POSW=$ECG_POSW ECG_PATIENCE=$ECG_PATIENCE ECG_BIG=$ECG_BIG"
nvidia-smi --query-gpu=name,memory.total --format=csv 2>/dev/null || true
python3 -c "import torch; print(f'CUDA: {torch.cuda.is_available()}, GPUs: {torch.cuda.device_count()}')"

python3 train_43k_fold_11M.py unified_data/ $SLURM_SUBMIT_DIR/results/43k_11m_weighted/ --fold ${ECG_FOLD}
PY_EXIT=$?

echo "Python exit code: $PY_EXIT"
echo "=== Training Complete ==="
echo "Time: $(date)"
exit $PY_EXIT