"""Exercise the public entry points on procedural Epilepsy-format input."""
import argparse
import os
from pathlib import Path
import shutil
import subprocess
import sys
import numpy as np
import pandas as pd
import torch
import yaml

root = Path(__file__).resolve().parents[1]
parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("output", type=Path, help="A new working directory")
args = parser.parse_args()
out = args.output.resolve()
out.mkdir(parents=True, exist_ok=False)
data = out / "data/Epilepsy"
logs = out / "experiments"

def run(*cmd, cwd=root):
    env = dict(os.environ, OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1")
    print("+", *cmd, flush=True)
    subprocess.run([sys.executable, *map(str, cmd)], cwd=cwd, env=env, check=True)

signals = np.random.RandomState(5).normal(size=(1000, 178))
frame = pd.DataFrame(signals)
frame["y"] = np.arange(len(frame)) % 5 + 1
frame.to_csv(out / "input.csv")
run("data_preprocess/epilepsy/preprocess.py", "--input", out / "input.csv", "--output", data, "--seed", "123")
for split in ("train", "val", "test"):
    shutil.copyfile(data / f"{split}_100perc.pt", data / f"{split}.pt")

def classifier(mode, subset, experiment):
    run("main.py", "--device", "cpu", "--selected_dataset", "Epilepsy", "--data_path", out / "data",
        "--logs_save_dir", logs, "--experiment_description", experiment, "--run_description", "run1",
        "--training_mode", mode, "--subset", subset, "--epochs", "1", "--seed", "123", cwd=root / "classification")

classifier("self_supervised", "original", "Epilepsy_5p")
classifier("ft_5p", "original", "Epilepsy_5p")
classifier("gen_pseudo_labels", "original", "Epilepsy_5p")
pseudo = data / "pseudo_train_5p.pt"
run("pipeline/pseudo_to_mat.py", "Epilepsy", pseudo, out / "pseudo.mat")
labels = torch.load(pseudo, map_location="cpu")["labels"]
key = ["Epilepsy", "Non_Epilepsy"][int(labels.bincount().argmax())]
config = yaml.safe_load((root / "generation/Config/Epilepsy.yaml").read_text())
config["model"]["params"].update(timesteps=2, sampling_timesteps=2)
config["solver"].update(max_epochs=1, save_cycle=1)
config["dataloader"]["batch_size"] = 2
cfg = out / "smoke.yaml"
cfg.write_text(yaml.safe_dump(config))
gen = out / "generation"
for stage in ("train", "sample"):
    run("generation/run.py", stage, "--config", cfg, "--mat", out / "pseudo.mat", "--run", gen,
        "--class-key", key, "--device", "cpu", "--seed", "123", "--milestone", "1", "--num", "1", "--size-every", "2")
run("pipeline/augment.py", gen, data / "train_5perc.pt", data / "train_5perc_Ours.pt")
# Reuse the same pretraining checkpoint, retaining both fine-tuning runs.
shutil.copytree(logs / "Epilepsy_5p/run1/self_supervised_seed_123",
                logs / "Epilepsy_5p_aug/run1/self_supervised_seed_123")
classifier("ft_5p", "Ours", "Epilepsy_5p_aug")
print("Completed:", logs / "Epilepsy_5p_aug/run1/ft_5p_seed_123/labels")
