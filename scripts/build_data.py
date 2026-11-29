#!/usr/bin/env python3
"""Build the JSON the website renders from the result CSVs.

Run from the repo root:  python3 scripts/build_data.py
"""
import csv
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "data"
OUT.mkdir(parents=True, exist_ok=True)


def read_csv(path):
    with open(path, newline="") as f:
        rows = list(csv.DictReader(f))
    return [
        {(k or "").strip(): (v or "").strip() for k, v in row.items()}
        for row in rows
    ]


def num(v):
    try:
        return float(v)
    except (TypeError, ValueError):
        return None


def score(path):
    row = read_csv(ROOT / path)[0]
    return {k: round(float(v), 4) for k, v in row.items()}


# --- per-class table (8.7k 345k test) -------------------------------------
per_class = []
for r in read_csv(ROOT / "results/our_scores/per_class_8.7k_345k_test.csv"):
    per_class.append(
        {
            "code": r["code"],
            "name": r["name"],
            "abbr": r["abbr"],
            "support": int(float(r["support"] or 0)),
            "auroc": num(r["AUROC"]),
            "f1": num(r["F1_05"]),
            "prec": num(r["prec"]),
            "recall": num(r["recall"]),
        }
    )

# --- training curves ------------------------------------------------------
def curve(path):
    return [
        {
            "epoch": int(r["epoch"]),
            "trn_loss": float(r["trn_loss"]),
            "val_loss": float(r["val_loss"]),
            "trn_auroc": float(r["trn_auroc"]),
            "val_auroc": float(r["val_auroc"]),
        }
        for r in read_csv(ROOT / path)
    ]


training = {
    "single": curve("results/8.7k_345k/log.csv"),
    "folds": {
        "3": curve("results/logs/log_fold_3.csv"),
        "4": curve("results/logs/log_fold_4.csv"),
        "6": curve("results/logs/log_fold_6.csv"),
    },
}

# --- headline scores ------------------------------------------------------
results = {
    "cpc": {
        "single_345k": score("results/our_scores/tst_345k.csv"),
        "val_345k": score("results/our_scores/val_345k.csv"),
        "ensemble_or": score("results/our_scores/ensemble_or.csv"),
        "ensemble_mean": score("results/our_scores/ensemble_mean.csv"),
        "ensemble_fine": score("results/our_scores/ensemble_fine.csv"),
    },
    "full": {
        "ensemble_mean": score("results/our_scores/43k_345k_ensemble_mean.csv"),
        "ensemble_fine": score("results/our_scores/43k_345k_ensemble_fine.csv"),
    },
}

(OUT / "per-class.json").write_text(json.dumps(per_class, indent=1))
(OUT / "training.json").write_text(json.dumps(training))
(OUT / "results.json").write_text(json.dumps(results, indent=1))
print("wrote", OUT)
