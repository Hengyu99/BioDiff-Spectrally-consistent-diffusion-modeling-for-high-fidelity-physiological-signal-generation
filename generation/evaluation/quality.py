"""Compute the generation metrics used by the original dataset tutorials."""
import argparse

import numpy as np
from scipy.signal import welch


# Sampling frequency, Welch window, DTW pair count in each dataset tutorial.
SETTINGS = {"ECG": (360, 256, 1000), "Epilepsy": (178, 256, 1000), "SleepEDF": (100, 128, 1400)}


def mean_psd(data, fs, window):
    _, powers = welch(data[:, :, 0], fs=fs, nperseg=window, noverlap=window // 2, axis=1)
    return powers.mean(axis=0)


def log_psd_error(real, fake, fs, window):
    error = (np.log(mean_psd(real, fs, window) + 1e-8)
             - np.log(mean_psd(fake, fs, window) + 1e-8)) ** 2
    return error.mean(), error.var()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dataset", choices=SETTINGS)
    parser.add_argument("real", help="Normalized training signals [N,L,1]")
    parser.add_argument("generated", help="EMA samples [N,L,1]")
    parser.add_argument("--metric", choices=["psd", "dtw", "context-fid", "pca", "tsne", "kernel"],
                        nargs="+", default=["psd", "dtw", "context-fid"])
    args = parser.parse_args()
    fs, window, pairs = SETTINGS[args.dataset]
    real, fake = np.load(args.real), np.load(args.generated)
    if (real.ndim != 3 or fake.ndim != 3 or real.shape[1:] != fake.shape[1:]
            or real.shape[2] != 1 or min(len(real), len(fake)) == 0):
        parser.error("expected two nonempty arrays with matching [N,L,1] layout")
    for metric in args.metric:
        if metric == "psd":
            print("Log-PSD MSE / variance:", *log_psd_error(real, fake, fs, window))
        elif metric == "dtw":
            from Utils.metric_utils import compute_mean_dtw
            # Preserve the tutorial's [:,0,:] reduction on 3-D input.
            print("DTW mean / std:", *compute_mean_dtw(real, fake, num_pairs=pairs))
        else:
            if len(fake) < len(real):
                parser.error(f"{metric} expects at least as many generated rows as real rows")
            if metric == "context-fid":
                from Utils.context_fid import Context_FID
                from Utils.metric_utils import display_scores
                scores = [Context_FID(real, fake[:len(real)]) for _ in range(5)]
                print("Context-FID runs:", scores)
                display_scores(scores)
            else:
                from Utils.metric_utils import visualization
                visualization(real, fake, metric, compare=len(real))


if __name__ == "__main__":
    main()
