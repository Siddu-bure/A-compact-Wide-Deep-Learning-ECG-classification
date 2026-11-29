#!/bin/bash
#SBATCH -J ecg43k345
#SBATCH -p fat
#SBATCH --gres=gpu:1
#SBATCH -N 1
#SBATCH -n 1
#SBATCH -c 8
#SBATCH --mem-per-cpu=8G
#SBATCH -t 72:00:00
#SBATCH --output=%j_43k345.out
#SBATCH --error=logs/%j_43k345.err

export PROTOCOL_BUFFERS_PYTHON_IMPLEMENTATION=python
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export ECG_BIG=0
export ECG_43K=1
export ECG_PATIENCE=25
# conda activate lstm_env  # use your own environment
# export HOME=/path/to/your/home

cd $SLURM_SUBMIT_DIR

echo "=== 43k 345k Training Started ==="
echo "Time: $(date) Node: $(hostname) Fold: ${ECG_FOLD:-all}"
echo "ECG_BIG=$ECG_BIG ECG_43K=$ECG_43K ECG_PATIENCE=$ECG_PATIENCE"
nvidia-smi --query-gpu=name,memory.total --format=csv 2>/dev/null || true
python3 -c "import torch; print(f'CUDA: {torch.cuda.is_available()}, GPUs: {torch.cuda.device_count()}')"

python3 train_43k_fold_345k.py unified_data/ $SLURM_SUBMIT_DIR/results/43k_345k/ --fold ${ECG_FOLD}
PY_EXIT=$?

echo "Python exit code: $PY_EXIT"
echo "=== Training Complete ==="
echo "Time: $(date)"
exit $PY_EXIT