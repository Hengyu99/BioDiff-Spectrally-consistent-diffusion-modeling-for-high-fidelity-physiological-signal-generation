"""Recompute Fig. 7 candidate statistics from trusted local per-sample evaluation output."""
import argparse
import numpy as np

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("file", help="Own evaluation_results.npy produced by the evaluation/epilepsy_spikes.py")
args = parser.parse_args()
record = np.load(args.file, allow_pickle=True).item()
rows = sorted(record["all_metrics"], key=lambda row: row["single_score"], reverse=True)
for key in ("existence_match", "spike_count_real", "spike_count_gen", "density_diff",
            "morphology_distance", "morphology_js", "spectral_cosine", "spectral_kl"):
    print(key, "Top-20", np.mean([r[key] for r in rows[:20]]), "all", np.mean([r[key] for r in rows]))
