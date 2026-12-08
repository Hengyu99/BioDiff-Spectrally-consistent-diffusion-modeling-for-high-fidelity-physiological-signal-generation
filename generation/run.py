"""Reproduce the training and EMA sampling calls in DTS/Tutorial_0-*."""
import argparse
import json
from pathlib import Path

import numpy as np
import torch
from Data.build_dataloader import build_dataloader
from engine.solver import Trainer
from Models.interpretable_diffusion.model_utils import unnormalize_to_zero_to_one
from Utils.io_utils import instantiate_from_config, load_yaml_config, seed_everything

def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=["train", "sample"])
    parser.add_argument("--config", required=True)
    parser.add_argument("--mat", required=True)
    parser.add_argument("--class-key", required=True)
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--ae-weights", default="AE.pth")
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--seed", type=int)
    parser.add_argument("--milestone", type=int, default=10)
    parser.add_argument("--num", type=int, help="Requested samples before the original whole-batch rounding")
    parser.add_argument("--size-every", type=int)
    return parser, parser.parse_args()


def main():
    parser, args = parse_args()
    config = load_yaml_config(args.config)
    params = config["dataloader"]["train_dataset"]["params"]
    name = params["name"]
    params.update(mat_file=args.mat, class_key=args.class_key)
    if name == "SleepEDF":
        params["ae_weights"] = args.ae_weights
        params["ae_device"] = args.device
    args.save_dir = str(args.run)
    args.run.mkdir(parents=True, exist_ok=True)
    config["solver"]["results_folder"] = str(args.run / "Checkpoints")
    identity = dict(dataset=name, class_key=args.class_key, model=config["model"])
    manifest = args.run / "run.json"
    if args.stage == "train" and manifest.exists():
        parser.error("This directory already contains a training run. Choose a new --run directory")
    if args.stage == "sample" and json.loads(manifest.read_text()) != identity:
        parser.error("The sampling configuration or class differs from the training run")
    seed_everything(args.seed)
    dl_info = build_dataloader(config, args)
    model = instantiate_from_config(config["model"]).to(args.device)
    trainer = Trainer(config, args, model, dl_info)
    if args.stage == "train":
        if not len(dl_info["dataloader"]):
            parser.error("The selected class has fewer rows than the training batch size (drop_last=True)")
        with manifest.open("x") as f:
            json.dump(identity, f, indent=2)
        trainer.train()
    else:
        trainer.load(args.milestone)
        dataset = dl_info["dataset"]
        size = args.size_every or (11 if name == "ECG" else 2001)
        samples = trainer.sample(args.num if args.num is not None else len(dataset), size, [dataset.window, dataset.var_num])
        if dataset.auto_norm:
            samples = unnormalize_to_zero_to_one(samples)
        np.save(args.run / "generated.npy", samples)


if __name__ == "__main__":
    main()
