# BioDiff

[English](README.md) · 简体中文

**BioDiff: Spectrally consistent diffusion modeling for high-fidelity physiological signal generation**

Hengyu Dai¹, Hongwei Ding¹, Yanxin Zhang, Changzeng Fu, Jie Yang, Mohamad Sawan, Shiqi Zhao（通讯作者）。¹ 共同第一作者。

*Expert Systems With Applications*, **334** (2027), 134824 · 在线发表 2026-10-21 · [论文与 DOI](https://doi.org/10.1016/j.eswa.2026.134824)

BioDiff 是用于单通道 EEG 和 ECG 的扩散生成模型。生理信号的能量多集中在低频，而癫痫棘波等短暂事件也依赖高频细节。论文研究这种频谱不平衡如何影响去噪训练，并从解码器结构和损失函数两处改善生成波形的频谱保真度。

- **Bio-Decompose** 在解码器中对投影特征做傅里叶变换和门控，重建振荡分量，再从另一投影减去该分量，估计基带趋势。[解码器](generation/Models/interpretable_diffusion/transformer.py) · [分解实现](generation/Models/interpretable_diffusion/bio_decompose.py)
- **Amplitude-Spectrum Loss（ASL）** 用预测的干净信号与目标信号计算重建误差。当前实现同时比较时域波形、FFT 实部和虚部，再按扩散时间步加权。[损失实现](generation/Models/interpretable_diffusion/amplitude_spectrum_loss.py) · [数据集配置](generation/Config)

[快速开始](#快速开始) · [数据与训练](#数据与划分) · [论文实验](#论文实验) · [引用](#引用)

## 快速开始

在仓库根目录使用 Python 3.9。以下示例默认在 CPU 上生成一份 Epilepsy 格式的测试数据，依次运行预处理、伪标签、扩散训练、EMA 采样及两种分类器。首次运行使用新的输出目录。

```sh
python3.9 -m venv .venv
. .venv/bin/activate
python -m pip install -r requirements.txt
python -m pip check
python verification/smoke.py runs/smoke
```

示例使用一个扩散优化步和两个反向时间步。成功时终端显示 `Verified 32 original + 16 generated rows`，并确认每个分类器都对同一批 200 条留出样本给出了预测。可以直接打开以下产物：

| 产物 | 相对于 `runs/smoke/` 的路径 |
|---|---|
| 16 条生成波形，形状为 `[16,178,1]` | `generation/generated.npy` |
| 带条件标签的增强训练集 | `data/Epilepsy/train_5perc_Ours.pt` |
| TS-TCC / EEGNet 的预测和真值 | `experiments/Epilepsy_5p_aug/run1/ft_5p_seed_123/labels/` · `eegnet/labels/` |

## 数据与划分

仓库在 `data_preprocess/` 下保留了完整的预处理数据。克隆后安装 Git LFS 并运行 `git lfs pull`，即可取得 SleepEDF 的三个 PT 文件。下方 Release 包按训练指南所需路径整理了输入和 AE 权重。

CPU 示例会自行创建输入。要运行三套真实数据的训练，在仓库根目录下载并解压配套输入包（约 699 MB）：

```sh
curl -fL --retry 3 -o BioDiff-training-inputs.zip https://github.com/Hengyu99/BioDiff-Spectrally-consistent-diffusion-modeling-for-high-fidelity-physiological-signal-generation/releases/download/v1.0.0/BioDiff-training-inputs.zip
unzip -n BioDiff-training-inputs.zip
```

解压后，Epilepsy CSV 和 MIT-BIH 记录位于 `raw/`，SleepEDF 的三个 PT 划分位于 `data/SleepEDF/`，配套权重位于 `data/generation/SleepEDF/AE.pth`。接下来按[训练指南](data/README.md)选择数据集和标注比例。

| 数据集 | 从哪里开始 | 分类波形 / 生成表示 |
|---|---|---|
| Epilepsy | [UCI Epileptic Seizure Recognition](https://archive.ics.uci.edu/dataset/388/epileptic+seizure+recognition) 的 CSV | 178 点 EEG，癫痫 / 非癫痫 |
| MIT-BIH（代码中为 `ECG`） | [MIT-BIH Arrhythmia Database](https://physionet.org/content/mitdb/1.0.0/) 的记录及心拍注释 | MLII 单通道，每个心拍 300 点 |
| Sleep-EDF（`SleepEDF`） | [Sleep-EDF Expanded](https://physionet.org/content/sleep-edfx/) 对应的已划分 PT 文件和配套 AE 权重 | 3000 点 EEG ↔ 128 维编码 |

**训练生成器**时，一份按类别分组的 MAT 和一个类别键对应一个扩散模型。**做分类增强**时（论文图 4），先以全训练集自监督预训练 TS-TCC，再用指定比例的标注子集微调；用其伪标签生成本轮 MAT，采样后把波形及对应类别追加到同一标注子集。Sleep-EDF 的生成和还原使用同一份 AE 权重。[预处理、生成与分类的完整命令](data/README.md)

## 论文实验

**生成质量。** 下表摘自论文表 2 的 BioDiff 列，数值越低越好。三项指标分别衡量功率谱差异、表征分布差异和时间序列对齐误差。[论文表 2](https://doi.org/10.1016/j.eswa.2026.134824) · [指标与图 5 分布可视化](generation/evaluation/quality.py)

| 数据集 | Log-PSD MSE ↓ | Context-FID ↓ | DTW ↓ |
|---|---:|---:|---:|
| Sleep-EDF | 0.007 ± 0.00 | 0.003 ± 0.001 | 0.026 ± 0.018 |
| Epilepsy | 0.076 ± 0.01 | 0.084 ± 0.023 | 0.100 ± 0.085 |
| MIT-BIH | 0.161 ± 0.02 | 0.070 ± 0.015 | 0.047 ± 0.035 |

| 研究问题 | 对应论文与代码 |
|---|---|
| 合成波形保留了哪些生理特征？ | 图 6 [ECG 的 QRS 形态](generation/evaluation/ecg_qrs.py)，图 7 [癫痫棘波](generation/evaluation/epilepsy_spikes.py)，表 3 [睡眠分期频带功率](generation/evaluation/sleep_band_power.py) |
| 分解模块和损失各起什么作用？ | 图 3 [损失对照](generation/evaluation/sleep_loss_comparison.py)，图 8 [损失超参数敏感性](generation/evaluation/sleep_sensitivity.py)。表 4 的各消融行与历史权重仍缺完整映射 |
| 生成增强在不同标注预算下表现如何？ | 图 9 比较 5%、10%；图 10 覆盖 1%、5%、10%、50%、75%、100%；表 5 比较 1%、5% 的半监督方法。[TS-TCC 入口](classification/main.py) · [EEGNet 入口](classification/eegnet.py) |

**仓库验证范围。** 三个数据集均完成了一次 5%、seed 123 的独立训练，增强前后两种分类器的 12 组指标已从预测重算。该种子下，增强使 Epilepsy 的两种分类器 macro-F1 均提高，ECG 的 EEGNet 和 Sleep-EDF 的 TS-TCC 则下降。其他标注比例所需的划分、代码支持范围，以及论文图表与存档的差异，见[训练指南](data/README.md)。

## 引用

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

生成器沿用 Diffusion-TS，分类流程沿用 TS-TCC / CA-TCC。BioDiff 作者代码许可、部分第三方组件许可待确认。[第三方来源](third_party) · [生成端随附许可](generation/LICENSE)
