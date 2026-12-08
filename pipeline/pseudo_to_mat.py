"""Group pseudo-labeled N,C,T tensors by the keys used by DTS."""
import argparse
from pathlib import Path

from scipy.io import savemat
import torch

CLASSES = {"Epilepsy": ["Epilepsy", "Non_Epilepsy"], "ECG": ["N", "S", "V", "F", "Q"],
           "SleepEDF": ["W", "N1", "N2", "N3", "REM"]}

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dataset", choices=CLASSES)
    parser.add_argument("pseudo_pt")
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    data = torch.load(args.pseudo_pt, map_location="cpu")
    x, y = data["samples"].numpy(), data["labels"].numpy()
    keys = CLASSES[args.dataset]
    if y.ndim != 1 or x.shape[0] != len(y) or (y < 0).any() or (y >= len(keys)).any():
        parser.error("Unexpected pseudo-label shape or range")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    savemat(args.output, {k: x[y == i] for i, k in enumerate(keys)})
