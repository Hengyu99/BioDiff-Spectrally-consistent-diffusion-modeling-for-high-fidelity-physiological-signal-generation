"""Recalculate per-seed accuracy and macro F1 from Diff-TCC saved predictions."""
import argparse
from pathlib import Path
import numpy as np
from sklearn.metrics import accuracy_score, f1_score

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("experiment", type=Path)
parser.add_argument("--mode", default="ft_1p")
args = parser.parse_args()
scores = []
for d in sorted(args.experiment.glob(f"run*/{args.mode}_seed_*/labels")):
    y = np.load(d / "true_labels.npy")
    pred = np.load(d / "predicted_labels.npy")
    pair = [100 * accuracy_score(y, pred), 100 * f1_score(y, pred, average="macro")]
    scores.append(pair)
    print(d.parent.name, len(y), *pair)
if not scores:
    parser.error("No matching prediction files")
print("mean", np.mean(scores, axis=0), "std (ddof=0)", np.std(scores, axis=0))
