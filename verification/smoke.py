"""Exercise the public entry points on procedural Epilepsy-format input."""
import argparse
import os
import json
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
parser.add_argument("--epilepsy-csv", type=Path, help="Use a real Epilepsy CSV instead of the procedural fixture")
parser.add_argument("--full-diffusion", action="store_true", help="Use all 500 reverse steps from Epilepsy.yaml")
parser.add_argument("--device", default="cpu", help="cpu or cuda")
args = parser.parse_args()
out = args.output.resolve()
out.mkdir(parents=True, exist_ok=False)
data = out / "data/Epilepsy"
logs = out / "experiments"

def run(*cmd, cwd=root):
    env = dict(os.environ, OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1")
    print("+", *cmd, flush=True)
    subprocess.run([sys.executable, *map(str, cmd)], cwd=cwd, env=env, check=True)

csv = args.epilepsy_csv
if csv is None:
    signals = np.random.RandomState(5).normal(size=(1000, 178))
    frame = pd.DataFrame(signals)
    frame["y"] = np.arange(len(frame)) % 5 + 1
    csv = out / "input.csv"
    frame.to_csv(csv)
run("data_preprocess/epilepsy/preprocess.py", "--input", csv.resolve(), "--output", data, "--seed", "123")
for split in ("train", "val", "test"):
    shutil.copyfile(data / f"{split}_100perc.pt", data / f"{split}.pt")

def classifier(mode, subset, experiment):
    run("main.py", "--device", args.device, "--selected_dataset", "Epilepsy", "--data_path", out / "data",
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
if not args.full_diffusion:
    config["model"]["params"].update(timesteps=2, sampling_timesteps=2)
config["solver"].update(max_epochs=1, save_cycle=1)
config["dataloader"]["batch_size"] = 2
cfg = out / "smoke.yaml"
cfg.write_text(yaml.safe_dump(config))
gen = out / "generation"
for stage in ("train", "sample"):
    run("generation/run.py", stage, "--config", cfg, "--mat", out / "pseudo.mat", "--run", gen,
        "--class-key", key, "--device", args.device, "--seed", "123", "--milestone", "1", "--num", "1", "--size-every", "16")
run("pipeline/augment.py", gen, data / "train_5perc.pt", data / "train_5perc_Ours.pt")
# Reuse the same pretraining checkpoint, retaining both fine-tuning runs.
shutil.copytree(logs / "Epilepsy_5p/run1/self_supervised_seed_123",
                logs / "Epilepsy_5p_aug/run1/self_supervised_seed_123")
classifier("ft_5p", "Ours", "Epilepsy_5p_aug")
run("classification/eegnet.py", "--dataset", "Epilepsy", "--train", data / "train_5perc_Ours.pt",
    "--val", data / "val.pt", "--test", data / "test.pt", "--output", out / "eegnet",
    "--epochs", "1", "--device", args.device)

# Check the actual handoff, including class identity and the real test row order.
generated = np.load(gen / "generated.npy")
original = torch.load(data / "train_5perc.pt", map_location="cpu")
augmented = torch.load(data / "train_5perc_Ours.pt", map_location="cpu")
n = len(original["labels"])
assert generated.shape == (16, 178, 1) and np.isfinite(generated).all()
assert json.loads((gen / "run.json").read_text())["class_key"] == key
assert torch.equal(augmented["samples"][:n], original["samples"])
assert torch.equal(augmented["labels"][:n], original["labels"])
np.testing.assert_array_equal(augmented["samples"][n:].numpy(), generated.astype("float32").transpose(0, 2, 1))
expected_label = ["Epilepsy", "Non_Epilepsy"].index(key)
np.testing.assert_array_equal(augmented["labels"][n:].numpy(), np.full(len(generated), expected_label))
truth = torch.load(data / "test.pt", map_location="cpu")["labels"].numpy()
for labels_dir in (logs / "Epilepsy_5p_aug/run1/ft_5p_seed_123/labels", out / "eegnet/labels"):
    np.testing.assert_array_equal(np.load(labels_dir / "true_labels.npy"), truth)
    pred = np.load(labels_dir / "predicted_labels.npy")
    assert pred.shape == truth.shape and np.isin(pred, [0, 1]).all()
print(f"Verified {n} original + {len(generated)} generated rows ({key}), "
      f"{len(truth)} real test labels per classifier; "
      f"{config['model']['params']['sampling_timesteps']} reverse steps.")
