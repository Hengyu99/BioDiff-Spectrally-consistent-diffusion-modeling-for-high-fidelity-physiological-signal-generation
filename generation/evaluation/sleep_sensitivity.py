"""Train the two Sleep loss grids or evaluate their generated arrays."""
import argparse
import csv
from copy import deepcopy
from itertools import product
from pathlib import Path
import subprocess
import sys

import numpy as np
import yaml
from scipy.io import whosmat
from evaluation.quality import log_psd_error


def grid():
    for beta, gamma in product((0.3, 0.5, 0.7), (1, 1.3, 1.5, 1.7)):
        yield f"b{beta}-g{gamma}", {"loss_beta": beta, "loss_gamma": gamma}
    for weight in (0.5, 1.0, 2.0, 3.0, 5.0):
        yield f"l{weight}", {"reg_weight": weight}


def train(args):
    root = Path(__file__).resolve().parents[1]
    baseline = yaml.safe_load(args.config.read_text())
    if baseline["dataloader"]["train_dataset"]["params"]["name"] != "SleepEDF":
        raise ValueError("expected a SleepEDF configuration")
    rows = {name: shape[0] for name, shape, _ in whosmat(args.mat)}[args.class_key]
    for name, params in grid():
        if args.run_name and name != args.run_name:
            continue
        config = deepcopy(baseline)
        config["model"]["params"].update(params)
        run = args.directory / name
        run.mkdir(parents=True, exist_ok=False)
        path = run / "config.yaml"
        path.write_text(yaml.safe_dump(config))
        # Each grid run restores its final saved EMA for sampling.
        steps, cycle = config["solver"]["max_epochs"], config["solver"]["save_cycle"]
        if steps < 1 or cycle < 1 or steps % cycle:
            raise ValueError("the final training step must save a checkpoint")
        for stage in ("train", "sample"):
            subprocess.run([sys.executable, str(root / "run.py"), stage, "--config", str(path),
                            "--run", str(run), "--mat", str(args.mat), "--class-key", args.class_key,
                            "--ae-weights", str(args.ae_weights), "--size-every", str(rows),
                            "--milestone", str(steps // cycle)], check=True)


def evaluate(args):
    from Utils.context_fid import Context_FID
    from Utils.metric_utils import compute_mean_dtw
    results = []
    for name, params in grid():
        run = args.directory / name
        if args.run_name and name != args.run_name:
            continue
        array = run / "generated.npy"
        if not array.exists():
            array = run / "ddpm_fake_sleep.npy"
        real = np.load(run / "samples/SleepEDF_norm_truth_128_train.npy")
        fake = np.load(array)
        n = min(len(real), len(fake))
        scores = [Context_FID(real[:n], fake[:n]) for _ in range(5)]
        mse, _ = log_psd_error(real[:n], fake[:n], 100, 128)
        mean, std = compute_mean_dtw(real, fake, num_pairs=200)
        results.append(dict(beta=params.get("loss_beta"), gamma=params.get("loss_gamma"),
                            l=params.get("reg_weight"), **{"Context-FID_mean": np.mean(scores),
                            "Context-FID_std": np.std(scores), "Log-PSD_MSE": mse,
                            "DTW_mean": mean, "DTW_std": std}))
    with args.output.open("x", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(results[0]))
        writer.writeheader()
        writer.writerows(results)


def plot(args):
    import matplotlib.pyplot as plt
    import pandas as pd
    import seaborn as sns

    table = pd.read_csv(args.csv)
    metrics = ["Context-FID_mean", "Log-PSD_MSE", "DTW_mean"]
    if args.grid == "beta-gamma":
        fig, axes = plt.subplots(1, 3, figsize=(15, 4))
        for ax, metric, palette, limits in zip(axes, metrics, ["Blues_r", "Greens_r", "Oranges_r"],
                                               [(0.002, 0.035), (0.005, 0.04), (0.020, 0.030)]):
            values = table.dropna(subset=["beta", "gamma"]).pivot(index="gamma", columns="beta", values=metric)
            sns.heatmap(values, annot=True, fmt=".4f", cmap=palette, vmin=limits[0],
                        vmax=limits[1], ax=ax, cbar_kws={"label": metric})
    else:
        values = table.dropna(subset=["l"]).sort_values("l")
        x = np.arange(len(values))
        fig, ax = plt.subplots(figsize=(10, 5))
        for offset, metric, error in zip([-1, 0, 1], metrics, ["Context-FID_std", None, "DTW_std"]):
            ax.bar(x + offset * 0.25, values[metric], 0.25, label=metric,
                   yerr=values[error] if error else None, capsize=4)
        ax.set_xticks(x, labels=values["l"])
        ax.set_xlabel("reg_weight")
        ax.legend()
    fig.tight_layout()
    fig.savefig(args.output, bbox_inches="tight")
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="stage", required=True)
    fit = commands.add_parser("train")
    fit.add_argument("directory", type=Path)
    fit.add_argument("--config", type=Path, default=Path(__file__).resolve().parents[1] / "Config/SleepEDF.yaml")
    fit.add_argument("--run-name", choices=[name for name, _ in grid()], help="Train only this grid point")
    fit.add_argument("--mat", type=Path, required=True)
    fit.add_argument("--ae-weights", type=Path, required=True)
    fit.add_argument("--class-key", required=True)
    score = commands.add_parser("evaluate")
    score.add_argument("directory", type=Path)
    score.add_argument("--run-name", choices=[name for name, _ in grid()], help="Evaluate only this grid point")
    score.add_argument("--output", type=Path, required=True)
    chart = commands.add_parser("plot")
    chart.add_argument("csv", type=Path)
    chart.add_argument("--grid", choices=["beta-gamma", "weight"], required=True)
    chart.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.stage == "train":
        train(args)
    elif args.stage == "evaluate":
        evaluate(args)
    else:
        plot(args)
