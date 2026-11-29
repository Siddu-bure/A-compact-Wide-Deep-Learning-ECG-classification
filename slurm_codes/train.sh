#!/bin/bash
#SBATCH -J ecg_classifier
#SBATCH -p fat
#SBATCH --gres=gpu:1
#SBATCH -N 1
#SBATCH -n 1
#SBATCH -c 4
#SBATCH --mem=64G
#SBATCH -t 24:00:00
#SBATCH --output=%j_ecg_train.out
#SBATCH --error=logs/%j_ecg_train.err

export PROTOCOL_BUFFERS_PYTHON_IMPLEMENTATION=python
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
# conda activate lstm_env  # use your own environment
# export HOME=/path/to/your/home

cd $SLURM_SUBMIT_DIR

echo "=== Training Started ==="
echo "Time: $(date)"
python3 -c "import torch; print(f'CUDA: {torch.cuda.is_available()}, GPUs: {torch.cuda.device_count()}')"

python3 train_model.py unified_data/ $SLURM_SUBMIT_DIR/results/8.7k_345k/
PY_EXIT=$?

echo "Python exit code: $PY_EXIT"
echo "=== Training Complete ==="
echo "Time: $(date)"
exit $PY_EXIT
