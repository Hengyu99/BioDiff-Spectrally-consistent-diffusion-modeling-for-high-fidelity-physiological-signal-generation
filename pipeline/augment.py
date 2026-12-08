"""Append generated N,T,1 samples to a few-label N,1,T split."""
import argparse
import json
from pathlib import Path
import sys

import numpy as np
import torch
from pseudo_to_mat import CLASSES

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("run", type=Path)
parser.add_argument("subset", type=Path)
parser.add_argument("output", type=Path)
parser.add_argument("--ae-weights")
args = parser.parse_args()
if args.output.exists() and args.output.samefile(args.subset):
    parser.error("Use a separate output file to preserve the original few-label split")
info = json.loads((args.run / "run.json").read_text())
name, key = info["dataset"], info["class_key"]
label = CLASSES[name].index(key)
gen = torch.from_numpy(np.load(args.run / "generated.npy")).float().permute(0, 2, 1)
if name == "SleepEDF":
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "generation"))
    from Models.AE import Autoencoder
    if not args.ae_weights:
        parser.error("SleepEDF augmentation requires the matching autoencoder weights")
    ae = Autoencoder(1, 128, 128, 3000)
    ae.load_state_dict(torch.load(args.ae_weights, map_location="cpu"))
    with torch.no_grad():
        gen = ae.eval().decoder(gen)
train = torch.load(args.subset, map_location="cpu")
args.output.parent.mkdir(parents=True, exist_ok=True)
torch.save(dict(samples=torch.cat([train["samples"], gen]),
                labels=torch.cat([train["labels"], torch.full((len(gen),), label)])), args.output)
