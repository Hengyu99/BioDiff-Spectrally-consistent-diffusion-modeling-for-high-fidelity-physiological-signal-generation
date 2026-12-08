"""Recover few-label row indices from an existing Diff-TCC dataset, without resampling."""
import argparse
from collections import defaultdict
from hashlib import sha256
import json
from pathlib import Path

import numpy as np
from scipy.io import loadmat
import torch

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("directory", type=Path)
parser.add_argument("--mat", type=Path)
parser.add_argument("--indices", type=Path, help="Optional private output, including ambiguous matches")
args = parser.parse_args()

def load(name):
    return torch.load(args.directory / name, map_location="cpu")

def key(row):
    return sha256(np.ascontiguousarray(row).tobytes()).digest()

train, val, test = [load(n + ".pt") for n in ("train", "val", "test")]
print("N,C,T", *(tuple(s["samples"].shape) for s in (train, val, test)))
ids = defaultdict(list)
for i, x in enumerate(train["samples"]):
    ids[key(x)].append(i)
print("test rows present in train", sum(key(x) in ids for x in test["samples"]))
indices = {}
for perc in (1, 5, 10):
    subset = load(f"train_{perc}perc.pt")
    augmented = load(f"train_{perc}perc_Ours.pt")
    ix = [ids.get(key(x), []) for x in subset["samples"]]
    n = len(ix)
    print(perc, n, "unique matches", sum(len(a) == 1 for a in ix))
    for field in ("samples", "labels"):
        assert torch.equal(augmented[field][:n], subset[field])
    if all(len(row) == 1 for row in ix):
        assert torch.equal(train["labels"][[row[0] for row in ix]], subset["labels"])
    print("added labels/counts", torch.unique(augmented["labels"][n:], return_counts=True))
    indices[perc] = ix
if args.indices:
    with args.indices.open("x") as f:
        json.dump(indices, f)
if args.mat:
    # Pseudo-label export uses float32 even if preprocessing yielded float64.
    def membership(split):
        return {key(np.asarray(x, dtype="float32").reshape(-1)) for x in split["samples"]}
    train_ids, test_ids = membership(train), membership(test)
    for label, a in loadmat(args.mat).items():
        if not label.startswith("_"):
            keys = [key(np.asarray(x, dtype="float32").reshape(-1)) for x in a]
            print(label, len(keys), "train/test matches", sum(k in train_ids for k in keys), sum(k in test_ids for k in keys))
