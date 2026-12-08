# BioDiff

**BioDiff: Spectrally consistent diffusion modeling for high-fidelity physiological signal generation**

Hengyu Dai¹, Hongwei Ding¹, Yanxin Zhang, Changzeng Fu, Jie Yang, Mohamad Sawan, and Shiqi Zhao (corresponding author). ¹ Equal contribution.

*Expert Systems With Applications*, **334** (2027), 134824. Published online October 21, 2026.

[Paper](https://doi.org/10.1016/j.eswa.2026.134824) · [CPU quick start](#cpu-quick-start) · [Real-data training](#real-data-training) · [简体中文](README.zh-CN.md)

## CPU quick start

From the repository root, use Python 3.9 and a fresh output directory. The CPU example creates synthetic Epilepsy-format input, preprocesses it, assigns pseudo-labels, trains the diffusion model, samples from its EMA checkpoint, and trains TS-TCC and EEGNet.

```sh
python3.9 -m venv .venv
. .venv/bin/activate
python -m pip install -r requirements.txt
python -m pip check
python verification/smoke.py runs/smoke
```

The example uses one optimization step and two reverse diffusion steps. Look for `Verified 32 original + 16 generated rows`. Both classifiers produce predictions for the same 200 held-out examples.

| Output | Path under `runs/smoke/` |
|---|---|
| 16 generated waveforms, shape `[16,178,1]` | `generation/generated.npy` |
| Augmented labeled subset | `data/Epilepsy/train_5perc_Ours.pt` |
| TS-TCC and EEGNet predictions and targets | `experiments/Epilepsy_5p_aug/run1/ft_5p_seed_123/labels/` and `eegnet/labels/` |

## Real-data training

Extract the release bundle (about 699 MB) at the repository root. It supplies all three datasets and the AE weights at the paths used by the training guide.

```sh
curl -fL --retry 3 -o BioDiff-training-inputs.zip https://github.com/Hengyu99/BioDiff-Spectrally-consistent-diffusion-modeling-for-high-fidelity-physiological-signal-generation/releases/download/v1.0.0/BioDiff-training-inputs.zip
unzip -n BioDiff-training-inputs.zip
```

| Dataset | Training inputs after extraction | Signal representation |
|---|---|---|
| [Epilepsy](https://archive.ics.uci.edu/dataset/388/epileptic+seizure+recognition) | `raw/epilepsy_data.csv` | 178-point EEG |
| [MIT-BIH (ECG)](https://physionet.org/content/mitdb/1.0.0/) | `raw/mit-bih-arrhythmia-database-1.0.0/` | Lead MLII, 300 samples per beat |
| [Sleep-EDF](https://physionet.org/content/sleep-edfx/) | `data/SleepEDF/{train,val,test}.pt` · `data/generation/SleepEDF/AE.pth` | 3,000 EEG samples → 128 latent dimensions |

The [preprocessing directory](data_preprocess/) also contains the full datasets in their original project layout. In a Git clone, use `git lfs pull` to retrieve its three SleepEDF PT files.

Follow the shell commands in the [training guide](data/README.md) to choose a dataset and label budget. The Figure 4 pipeline pretrains TS-TCC on the training signals, fine-tunes it on the labeled subset, and exports pseudo-labels. Each diffusion run trains on one class key in the resulting MAT file. Generated waves receive that class label and are appended to the original labeled subset for downstream classification. Sleep-EDF uses the same AE weights for encoding and decoding.

## Method

BioDiff generates single-channel EEG and ECG waveforms. Physiological signals concentrate much of their energy at low frequencies, yet short events such as epileptic spikes also depend on high-frequency detail. BioDiff addresses this imbalance in the decoder and training objective.

- **Bio-Decompose** gates Fourier coefficients of projected decoder features to reconstruct an oscillatory component, then subtracts it from a second projection to estimate the baseband trend. [Decoder](generation/Models/interpretable_diffusion/transformer.py) · [Decomposition](generation/Models/interpretable_diffusion/bio_decompose.py)
- **Amplitude-Spectrum Loss (ASL)** compares the predicted clean signal with its target in the time domain and through the real and imaginary FFT components, with diffusion-timestep weighting. [Loss implementation](generation/Models/interpretable_diffusion/amplitude_spectrum_loss.py) · [Configurations](generation/Config)

## Paper experiments

Table 2 reports the following generation metrics (lower is better). [Evaluation code](generation/evaluation/quality.py)

| Dataset | Log-PSD MSE ↓ | Context-FID ↓ | DTW ↓ |
|---|---:|---:|---:|
| Sleep-EDF | 0.007 ± 0.00 | 0.003 ± 0.001 | 0.026 ± 0.018 |
| Epilepsy | 0.076 ± 0.01 | 0.084 ± 0.023 | 0.100 ± 0.085 |
| MIT-BIH | 0.161 ± 0.02 | 0.070 ± 0.015 | 0.047 ± 0.035 |

- **Physiological features.** Figure 6 examines [ECG QRS morphology](generation/evaluation/ecg_qrs.py), Figure 7 examines [epileptic spikes](generation/evaluation/epilepsy_spikes.py), and Table 3 compares [sleep-stage band power](generation/evaluation/sleep_band_power.py).
- **Components and losses.** Figure 3 compares [loss functions](generation/evaluation/sleep_loss_comparison.py) and Figure 8 examines [loss hyperparameter sensitivity](generation/evaluation/sleep_sensitivity.py). The mapping from Table 4 ablations to historical checkpoints remains incomplete.
- **Label budgets.** Figure 9 compares 5% and 10%. Figure 10 covers 1%, 5%, 10%, 50%, 75%, and 100%. Table 5 compares semi-supervised methods at 1% and 5%. [TS-TCC](classification/main.py) · [EEGNet](classification/eegnet.py)

### Repository validation

The repository was exercised end to end on all three datasets at 5% labels with seed 123. Metrics were recomputed from predictions for both classifiers before and after augmentation. For this seed, augmentation improved macro-F1 for both Epilepsy classifiers and reduced it for ECG EEGNet and Sleep-EDF TS-TCC. The [training guide](data/README.md) describes the inputs and supported modes for other budgets.

The generator builds on Diffusion-TS, and the classification pipeline builds on TS-TCC / CA-TCC. Licensing for the BioDiff authors’ code and some third-party components is pending clarification. [Third-party sources](third_party) · [Generator license](generation/LICENSE)

## Citation

```bibtex
@article{dai2027biodiff,
  title   = {{BioDiff}: Spectrally consistent diffusion modeling for high-fidelity physiological signal generation},
  author  = {Dai, Hengyu and Ding, Hongwei and Zhang, Yanxin and Fu, Changzeng and Yang, Jie and Sawan, Mohamad and Zhao, Shiqi},
  journal = {Expert Systems with Applications},
  volume  = {334},
  pages   = {134824},
  year    = {2027},
  doi     = {10.1016/j.eswa.2026.134824}
}
```
