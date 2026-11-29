#!/bin/bash
# Live training monitor for NN+LSTM+Transformer (unified single model)
# Usage:
#   bash $SLURM_SUBMIT_DIR/slurm_codes/monitor.sh            # one snapshot
#   bash $SLURM_SUBMIT_DIR/slurm_codes/monitor.sh live       # refresh every 60s until job ends
#   bash $SLURM_SUBMIT_DIR/slurm_codes/monitor.sh live 30    # refresh every 30s
P=$SLURM_SUBMIT_DIR
MODE=${1:-once}
INTERVAL=${2:-60}

snapshot() {
  clear 2>/dev/null || true
  echo "=== ECG Training Monitor === $(date)"
  echo "--- Slurm job ---"
  squeue -u "$USER" 2>&1
  LATEST_OUT=$(ls -t $P/*.out 2>/dev/null | head -1)
  LATEST_ERR=$(ls -t $P/*.err logs/*.err 2>/dev/null | head -1)
  echo "--- Job header ($LATEST_OUT) ---"
  head -10 "$LATEST_OUT" 2>/dev/null || echo "no .out yet"
  echo "--- Live progress ($LATEST_ERR, last bar) ---"
  tail -c 400 "$LATEST_ERR" 2>/dev/null | tr '\r' '\n' | tail -3 || echo "no .err yet"
  echo "--- Epoch log (results/*/saved_models/ctn/log.csv) ---"
  cat $P/results/8.7k_345k/saved_models/ctn/log.csv 2>&1
  echo "--- Checkpoints / results ---"
  ls -la $P/results/8.7k_345k/saved_models/ctn/*.tar $P/results/8.7k_345k/saved_models/ctn/*results.csv 2>&1
  echo "--- Output tree ---"
  ls $P/results/8.7k_345k/images $P/results/8.7k_345k/predictions 2>&1 | head -8
  echo "--- GPU (only works ON compute node, not login) ---"
  nvidia-smi --query-gpu=name,utilization.gpu,memory.used,memory.total --format=csv 2>&1 | head -3 || echo "not on GPU node (login has no GPU)"
}

if [ "$MODE" = "live" ]; then
  while true; do
    snapshot
    echo ""
    echo "[refresh every ${INTERVAL}s — Ctrl+C to stop]"
    if ! squeue -u "$USER" 2>/dev/null | grep -q $USER; then
      echo "No running job — final snapshot above. Exiting live mode."
      break
    fi
    sleep "$INTERVAL"
  done
else
  snapshot
fi
