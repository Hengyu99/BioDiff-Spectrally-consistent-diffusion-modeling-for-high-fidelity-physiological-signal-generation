# BioDiff

BioDiff 用少标签分类器给训练信号生成伪标签，按类别训练扩散模型，再用生成波形增强 TS-TCC 或 EEGNet。生成器的核心实现是 [Bio-Decompose](generation/Models/interpretable_diffusion/bio_decompose.py) 与 [Amplitude-Spectrum Loss](generation/Models/interpretable_diffusion/amplitude_spectrum_loss.py)。

**第一次运行**可直接使用下方的 CPU 示例，所需波形由脚本生成。**运行真实数据**时，ECG 和 Epilepsy 可从原始数据开始；SleepEDF 需要已有的 PT 划分和配套 AE 权重。每套新的 5% 实验都自行导出训练 MAT。数据清单、三个真实数据集的完整训练结果及已知限制见[数据说明](data/README.md)和[验收记录](ACCEPTANCE.md)。

## 从哪里读起

| 想做什么 | 从这里开始 | 关键输出 |
|---|---|---|
| 验证安装与完整流程 | [最短示例](#最短可运行示例) · [执行脚本](verification/smoke.py) | 可重复生成的测试预测 |
| 找论文核心实现 | [Bio-Decompose](generation/Models/interpretable_diffusion/bio_decompose.py) 的 `bio_decompose` 和 `FourierLayer` · [Amplitude-Spectrum Loss](generation/Models/interpretable_diffusion/amplitude_spectrum_loss.py) 的 `amplitude_spectrum_loss` | clean signal 估计与标量 ASL |
| 使用自己的划分训练 | [数据约定](#数据与划分) · [训练命令](#从训练信号到增强分类) | 单类生成器、增强训练集、逐种子指标 |
| 复核图表 | [实验入口](#论文实验入口) · [验收记录](ACCEPTANCE.md) | 重算值、历史配置及已知差异 |

### 一条样本在项目中的流向

| 阶段 | 输入 → 输出 | 代码入口 |
|---|---|---|
| 预处理和少标签抽样 | 波形 → train/val/test 和训练子集，PT 内为 `samples[N,1,T]`、`labels[N]` | [data_preprocess](data_preprocess) |
| 自监督、微调、伪标签 | 整个训练集预训练 → 少标签微调 → 对训练波形预测类别 | [classification/main.py](classification/main.py) |
| 按类别分组 | 伪标签 PT → 按类别命名的 MAT 数组；保持每个类内的行序 | [pseudo_to_mat.py](pipeline/pseudo_to_mat.py) |
| 单类扩散生成 | 选择一个 MAT 键 → 归一化 `[N,L,1]` → EMA 采样 `generated.npy`；类别写入同目录 run.json | [run.py](generation/run.py) · [三套 YAML](generation/Config) |
| 增强与评估 | 生成波形转回 `[N,1,T]` → 追加到少标签子集 → 分类预测 → accuracy 与 macro-F1 | [augment.py](pipeline/augment.py) · [recompute.py](verification/recompute.py) |

这里 N 是样本数，T 是波形长度，L 是扩散模型的序列长度。Epilepsy 和 ECG 的 L 等于 T；SleepEDF 先把 3000 点波形编码为 128 维，增强时再用配套 AE 解码。分类用的原始划分与生成器使用的单类 MAT 可能来自不同批实验，历史匹配情况见验收记录。

## 最短可运行示例

在仓库根目录执行以下命令。CPU 验收环境为 macOS arm64、Python 3.9 和 PyTorch 2.0.1。例子用程序生成的波形、一个分类训练轮次、一个生成器优化步和两个扩散时间步，经过与正式实验相同的 Python 入口。工作目录必须是新目录。结果包括中间 PT、MAT、生成器和 EMA 检查点、生成数组、增强后的 TS-TCC 和 EEGNet、两套逐样本预测和报告。

```sh
python3.9 -m venv .venv
. .venv/bin/activate
python -m pip install -r requirements.txt
python -m pip check
python verification/smoke.py runs/smoke
python verification/reference.py . generation classification runs/smoke/reference-output.npz
python verification/recompute.py runs/smoke/experiments/Epilepsy_5p_aug --mode ft_5p
```

短流程把 16 条新生成信号追加到 32 条少标签训练信号后，分别训练 TS-TCC 和 EEGNet。脚本逐行核对生成波形和条件标签，并检查两个分类器在同一 200 条测试信号上的输出。换成真实 Epilepsy CSV 并执行 YAML 的全部 500 个反向时间步可运行以下命令。该验证保留一个生成优化步和每阶段一个分类 epoch；正式训练使用下文的 YAML 和分类配置。

```sh
python verification/smoke.py runs/epilepsy-check --epilepsy-csv raw/epilepsy_data.csv --device cuda --full-diffusion
```

最后一条 `recompute.py` 命令读取短流程增强分类器的测试预测。正式统计时只传入同一实验条件的种子目录。真实运行可以使用 CUDA。论文记载 PyTorch 1.10、RTX 3090。本仓库统一从根目录的 `requirements.txt` 安装训练、ECG 预处理和评估依赖。

## 数据与划分

| 数据集 | 输入和准备 | 分类输入与标签 |
|---|---|---|
| Epilepsy | UCI Epileptic Seizure Recognition CSV，首列 ID、178 时间点、末列标签 | 单通道 178 点。原始类别 1 → 0，其余 → 1。[UCI 数据页](https://archive.ics.uci.edu/dataset/388/epileptic+seizure+recognition) |
| ECG | MIT-BIH Arrhythmia Database v1.0.0 的记录文件，按原脚本清单读取 MLII、db5 去噪、R 点前 100 点及后 200 点 | 单通道 300 点。N、S、V、F、Q 编号 0 至 4。保留原符号映射。[PhysioNet 数据页](https://physionet.org/content/mitdb/1.0.0/) |
| SleepEDF | Sleep-EDF Expanded。此版本的抽样入口需要已经划分的 train.pt、val.pt、test.pt。恢复原划分还需要受试者清单。生成及还原另需配套 AE.pth | 单通道 3000 点，生成器工作在 128 维编码上。W、N1、N2、N3、REM 编号 0 至 4。[PhysioNet 数据页](https://physionet.org/content/sleep-edfx/) |

真实数据按各自条件取得。以下命令以持有的数据路径为例，生成 `data/<数据集>/` 下的划分。SleepEDF 的完整 train、val、test 由数据持有人放入该目录。已有归档划分时可直接从分类步骤开始。重新预处理请在新数据目录进行，以保留归档划分。对照历史结果时直接使用保存的少标签 PT。指定新的随机种子会产生另一批子集。

```sh
python data_preprocess/epilepsy/preprocess.py --input raw/epilepsy_data.csv --output data/Epilepsy
python data_preprocess/ecg/prepocess.py --input raw/mit-bih-arrhythmia-database-1.0.0 --output data/ECG
python data_preprocess/SleepEDF/preprocess.py --input data/SleepEDF/train.pt --output data/SleepEDF
```

在新生成的 Epilepsy 或 ECG 数据目录中执行下面的复制操作，以便分类器找到完整划分。例如处理 Epilepsy 后，在仓库根目录运行：

```sh
for split in train val test; do
  cp -n "data/Epilepsy/${split}_100perc.pt" "data/Epilepsy/${split}.pt"
done
```

Epilepsy 和 ECG 的预处理沿用 `train_100perc.pt`、`val_100perc.pt`、`test_100perc.pt` 文件名。在新数据目录下把这三个文件分别复制为 `train.pt`、`val.pt`、`test.pt` 供分类器使用。每个字典包含 `samples[N,1,T]` 和 `labels[N]`。源文件只保存张量，下游可用 `verification/splits.py` 恢复可唯一匹配的训练行索引。

## 从训练信号到增强分类

以下命令在同一个 shell 中从仓库根目录执行。将 `dataset` 取为 `Epilepsy`、`ECG` 或 `SleepEDF`，`device` 按环境取 `cuda` 或 `cpu`。为每次实验准备独立的数据副本和新的运行目录，伪标签及增强后的 PT 都会写入该数据目录。SleepEDF 的三个生成与增强命令读取同一份 AE 权重。

```sh
dataset=Epilepsy
device=cuda
seed=123
data_dir="data/$dataset"
run="runs/${dataset}_5p_seed${seed}"
ae_weights=data/generation/SleepEDF/AE.pth
case "$dataset" in
  Epilepsy) class_key=Epilepsy ;;
  ECG)      class_key=F ;;
  SleepEDF) class_key=N1 ;;
esac
mkdir -p "$run"
```

**1 · 生成伪标签。** 全训练集用于自监督预训练，原始 5% 子集用于微调。伪标签阶段用微调权重预测 train.pt，保留原训练加载器的 shuffle 和 drop_last。输出顺序可能改变，也可能丢掉不足一批的尾部。

```sh
for mode in self_supervised ft_5p gen_pseudo_labels; do
  python classification/main.py --selected_dataset "$dataset" --data_path data \
    --logs_save_dir "$run" --experiment_description original --run_description run1 --seed "$seed" \
    --device "$device" --training_mode "$mode" --subset original --pseudo-percent 5p || exit 1
done
python pipeline/pseudo_to_mat.py "$dataset" "$data_dir/pseudo_train_5p.pt" "$run/pseudo_5p.mat"
```

**2 · 训练并采样。** MAT 按类保存，分类的 N,C,T 转成生成器的 N,T,1。一个模型训练一个指定类别。采样从 `run.json` 核对类别和模型配置；`--ae-weights` 仅由 SleepEDF 使用。

```sh
for stage in train sample; do
  python generation/run.py "$stage" --config "generation/Config/$dataset.yaml" \
    --mat "$run/pseudo_5p.mat" --class-key "$class_key" --run "$run/generation" \
    --ae-weights "$ae_weights" --device "$device" --seed "$seed" || exit 1
done
```

三个 YAML 在 `generation/Config/`。查历史增强实验时，Epilepsy、ECG、SleepEDF 分别选择 Epilepsy、F、N1；当前磁盘版加载器的默认键分别是 Epilepsy、Q、W。SleepEDF 两阶段都需 `--ae-weights <文件>`。原训练对所选类别整体拟合 MinMax，将模型输入变换到 [-1,1]。EMA 采样后只做 (x+1)/2。Trainer 按整批输出，批数为 floor(num/size_every)+1。默认每批 ECG 为 11，其余为 2001，保留原数量行为。小显存可显式调整 `--size-every`，并记录与原设置的差异。可用 `--milestone` 选择检查点，默认 10。检查旧权重的命令见验收记录。

**3 · 增强、微调和评估。** 生成样本追加在原始少标签子集后，类别从同一运行的 run.json 读取。SleepEDF 的增强命令也需相同 AE 权重。使用新的 run 名称保存增强结果，复制这一次微调所需的预训练权重目录。

```sh
python pipeline/augment.py "$run/generation" "$data_dir/train_5perc.pt" "$data_dir/train_5perc_Ours.pt" --ae-weights "$ae_weights"
mkdir -p "$run/augmented/run1"
cp -R "$run/original/run1/self_supervised_seed_$seed" "$run/augmented/run1/"
python classification/main.py --selected_dataset "$dataset" --data_path data --logs_save_dir "$run" \
  --experiment_description augmented --run_description run1 --seed "$seed" --device "$device" --training_mode ft_5p --subset Ours
python verification/recompute.py "$run/augmented" --mode ft_5p
```

实验输出位于 `<experiment>/<run>/<mode>_seed_<seed>/`，包含 saved_models、labels 和分类报告。逐种子命令分别运行 123–127，再对同一条件汇总。生成增强历史文件对应 100p 路径；以上 5% 命令说明可执行的数据流，与历史产物的对应程度见验收记录。

### 用 EEGNet 比较原始训练集和增强训练集

沿用上节的 `dataset`、`data_dir`、`run`、`device` 和 `seed`。两次训练只替换训练 PT，验证集、测试集、种子和检查点选择规则相同。输出目录须为新目录；每次输出最佳验证检查点、逐条测试预测、accuracy、macro-F1 与 weighted-F1。SleepEDF 使用解码回 3000 点波形后的增强 PT。

```sh
for set in train_5perc train_5perc_Ours; do
  python classification/eegnet.py --dataset "$dataset" --train "$data_dir/${set}.pt" \
    --val "$data_dir/val.pt" --test "$data_dir/test.pt" --device "$device" \
    --seed "$seed" --output "$run/eegnet/$set" || exit 1
done
```

模型取自 DTS 的单通道 `EEGNetForSignal`。原 Notebook 对 MAT 重切 70/15/15 并按 Non_Epilepsy、Epilepsy 编号；增强实验沿用 BioDiff 预先划分的 PT 和其中的数字标签（Epilepsy=0）。逐样本 Z-score、逆频率抽样、加权交叉熵和按验证准确率选权重沿用原训练流程。模型来源和历史验证范围见[验收记录](ACCEPTANCE.md)。

ECG 的 EEGNet 是额外的单通道心拍实验，输入长 300 点，输出 N、S、V、F、Q 五类。存档的 5% 子集里没有 Q 类心拍。训练时只对出现的类别计算逆频率权重，测试时保留 Q 类样本，按五类预测评价。

分类目录还提供 Diff-TCC 工作区实际运行的 TS-TCC 自监督预训练、少标签微调和伪标签流程。该分支中的 CA-TCC 监督对比损失已被原作者注释；名为 SupCon 的模式实际执行交叉熵。论文 §4 的 TS-TCC、图 10 的 EEGNet 以及表 5 的 CA-TCC 基线应分别引用。

## 论文实验入口

| 方法或图表 | 新仓库中的入口 |
|---|---|
| 图 1–2，Bio-Decompose 和 ASL | `DecoderBlock.forward → bio_decompose → FourierLayer`；`Diffusion_TS._train_loss → amplitude_spectrum_loss`。三份 YAML 中 `weighted_focal_l1`、`use_ff`、`loss_beta`、`loss_gamma` 共同指定 ASL |
| 表 2、图 5，生成与质量评估 | `generation/run.py`；`cd generation && python -m evaluation.quality Epilepsy REAL.npy GENERATED.npy`。支持 PSD、历史 DTW、Context-FID 和 PCA/t-SNE/KDE |
| 图 3、图 8，损失对照与敏感性 | [图 3 损失对照](generation/evaluation/sleep_loss_comparison.py) 读取真实、L2、L1、ASL 数组。`cd generation && python -m evaluation.sleep_sensitivity --help`。train 执行两组网格，evaluate 从生成数组写指标 CSV，plot 从 CSV 绘图 |
| 图 6，ECG QRS | `cd generation && python -m evaluation.ecg_qrs`；读取 ECG/ECG_{N,S,V,F,Q} 中的 samples 和 ddpm_fake_ecg.npy，输出 CSV 与模板图 |
| 图 7，Epilepsy spike | [逐例棘波评价](generation/evaluation/epilepsy_spikes.py)；`verification/figure7.py` 从已有逐样本记录重算 |
| 表 3，Sleep-EDF 频带 | `cd generation && python -m evaluation.sleep_band_power`；读取 SLEEP/sleep_{n1,n2,n3,rem,w} 及 AE.pth，输出各阶段的频带与 PSD 统计 |
| 表 4，消融 | 现有配置和代码只确定当前变体。五行消融缺少逐行代码快照与权重映射 |
| 图 4、9–10、表 5，少标签实验 | `classification/main.py`、`classification/eegnet.py`、`pipeline/`、`verification/recompute.py`；表 5 的最终运行归属待核对 |

质量评估使用生成目录下的 `samples/*_norm_truth_*_train.npy` 与 `generated.npy`，均为 [N,L,1]。历史教程的 DTW 对三维输入取 `[:,0,:]`，在该布局下实际只比较首个时间点。为便于复核，`--metric dtw` 保留这个历史定义。Sleep 的 PSD 对 128 维编码计算；对解码波形的频带分析使用上表的 sleep_band_power。Context-FID 使用 CUDA 设备 0。

**图 3 与图 7 的命令。** 从仓库根目录运行，将下面两个变量替换为持有的历史结果目录。图 3 沿用作者最终保存图片的单元，在 128 维编码上作图。图 7 将两个数组按行配对，超长的一方截到较短一方的行数，同时保存全部逐例指标和选中的 Top-20。

```sh
sleep_results=private/SLEEP/SleepEDF_100p
epilepsy_results=private/EPILEPSY/epilepsy_best_bg
python generation/evaluation/sleep_loss_comparison.py \
  --real "$sleep_results/samples/SleepEDF_norm_truth_128_train.npy" \
  --l2 "$sleep_results/l2/ddpm_fake_sleep.npy" --l1 "$sleep_results/l1/ddpm_fake_sleep.npy" \
  --focal "$sleep_results/focal/ddpm_fake_sleep.npy" --output runs/fig3/SleepEDF_why_loss.png
python generation/evaluation/epilepsy_spikes.py \
  "$epilepsy_results/samples/epilepsy_norm_truth_178_train.npy" \
  "$epilepsy_results/ddpm_fake_epilepsy.npy" --output runs/fig7
python verification/figure7.py runs/fig7/evaluation_results.npy
```

六本开发 Notebook 的历史版本可在 Git 中查阅（四本 Tutorial 见 `a7f3010`，图 3 和图 7 见 `6c4ad7e`）。

## 代码来源与许可

生成器沿用 Diffusion-TS，分类流程沿用 TS-TCC / CA-TCC，单通道 EEGNet 来自作者的实验实现。已有的来源和许可文件保存在 [third_party](third_party) 与 [generation/LICENSE](generation/LICENSE)。BioDiff 作者代码许可、部分上游组件以及真实数据与权重的分发条件待确认，详见[验收记录](ACCEPTANCE.md)。
