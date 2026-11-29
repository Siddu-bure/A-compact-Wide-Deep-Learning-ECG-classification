results/ — all project results in one place
============================================
8.7k_345k/    345k single model on the 8.7k CPSC cohort: checkpoint (ctn.tar), epoch log,
              thresholds, val/test scores, 877 per-patient predictions, training curves.
              Test challenge 0.538.
8.7k_11m/     11M model, folds 3/4/6 on 8.7k: per-fold logs, scores, thresholds, predictions,
              and OR / mean / fine ensemble scores. Best 0.564 (fine ensemble).
              Checkpoints were removed to save space (Nov 2026); scores are frozen here.
43k_345k/     345k model, folds 3/4/6 on the full 43k cohort: checkpoints (saved_models/),
              mean and fine ensemble scores + thresholds. Fine ensemble 0.5774 (main result).
logs/         Slurm .out logs and per-fold epoch logs for the 43k runs.
our_scores/   Frozen score CSVs and threshold files quoted in the paper and presentation.
