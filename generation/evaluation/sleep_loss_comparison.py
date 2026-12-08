"""Recreate the final SleepEDF loss comparison (Fig. 3) from four saved arrays."""
import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns
from scipy.signal import welch


def load_signals(path):
    data = np.load(path, mmap_mode="r")
    if data.ndim == 3 and data.shape[2] == 1:
        data = data[:, :, 0]
    if data.ndim != 2 or data.shape[1] != 128:
        raise ValueError(f"{path}: expected [N,128,1] or [N,128] SleepEDF latent signals")
    return data


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("real", "l2", "l1", "focal"):
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    arrays = [load_signals(path) for path in (args.real, args.l2, args.l1, args.focal)]
    if len(arrays[0]) < 1300:
        parser.error("the original Fig. 3 selection requires at least 1300 real rows")
    rng = np.random.RandomState(2025)
    avg = rng.choice(len(arrays[0]), 1300, replace=False)
    kde = rng.choice(len(arrays[0]), 50, replace=False)
    if min(map(len, arrays)) <= max(avg.max(), kde.max()):
        parser.error("generated arrays must contain the selected real row indices")

    sns.set_theme(style="white")
    plt.rcParams.update({"font.family": "serif", "font.serif": ["Times New Roman", "DejaVu Serif"],
                         "font.size": 9, "axes.labelsize": 9, "axes.titlesize": 9, "legend.fontsize": 8,
                         "xtick.labelsize": 8, "ytick.labelsize": 8, "lines.linewidth": 1.2,
                         "axes.linewidth": 0.8, "grid.linewidth": 0.6, "figure.dpi": 300})
    fig, axes = plt.subplots(1, 3, figsize=(15, 3))
    styles = [("Original Data", "#1f77b4", "-", "-"), ("L2 Denoising", "#ff7f0e", "--", "--"),
              ("L1 Denoising", "#2ca02c", "-.", ":"), ("Our Loss", "#d62728", "-", "-.")]
    for data, (label, color, line, density_line) in zip(arrays, styles):
        sample = data[avg]
        freq, psd = welch(sample, fs=100, nperseg=128, noverlap=64, axis=1)
        axes[0].plot(np.arange(128) / 100, sample.mean(axis=0), color=color, ls=line, label=label)
        axes[1].plot(freq, psd.mean(axis=0), color=color, ls=line, lw=1.5, label=label)
        sns.kdeplot(data[kde].ravel(), ax=axes[2], color=color, ls=density_line, lw=1.5, label=label)
    axes[0].set(title="Time-domain", xlabel="Time (s)", ylabel="Amplitude")
    axes[1].set(title="PSD (Linear)", xlabel="Frequency (Hz)", ylabel="Power Spectral Density", xlim=(0.5, 30))
    axes[2].set(title="Data Density", xlabel="Amplitude", ylabel="Density")
    for ax in axes:
        ax.grid(True, alpha=0.3)
        ax.legend(frameon=False)
    fig.tight_layout()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(args.output, dpi=400, bbox_inches="tight", pad_inches=0.02)
    plt.close(fig)


if __name__ == "__main__":
    main()
