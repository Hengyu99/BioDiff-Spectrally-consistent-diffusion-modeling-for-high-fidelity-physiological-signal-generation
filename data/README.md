# 数据准备与训练

从仓库根目录执行以下命令，并先完成[快速开始中的环境安装](../README.md#快速开始)。有本轮训练 MAT 时可以直接跳到[扩散训练与采样](#扩散训练与采样)。从标注子集开始时，先准备分类划分，再生成伪标签。

## 准备分类划分

在 `data/<dataset>/` 中放置 `train.pt`、`val.pt`、`test.pt` 和对应比例的 `train_<p>perc.pt`。每个 PT 包含 `samples[N,1,T]` 和整数 `labels[N]`。少标签比例的分母是完整训练集的样本数。按存档比较时使用同一份子集；重新抽样会改变成员。[数据来源](../README.md#数据与划分) · [训练行索引核对](../verification/splits.py)

| 代码中的数据集名 | 分类标签（按 ID 从 0 开始） | 本仓库已验证的生成类别示例 |
|---|---|---|
| `Epilepsy` | Epilepsy、Non_Epilepsy | `Epilepsy` |
| `ECG` | N、S、V、F、Q | `F` |
| `SleepEDF` | W、N1、N2、N3、REM | `N1` |

从原始数据开始时，按所选数据集执行其中一行。输出指向新数据目录；SleepEDF 须先放入已有的完整 train、val、test 划分，并将对应的 `AE.pth` 放到 `data/generation/SleepEDF/`。

```sh
python data_preprocess/epilepsy/preprocess.py --input raw/epilepsy_data.csv --output data/Epilepsy --seed 123
python data_preprocess/ecg/prepocess.py --input raw/mit-bih-arrhythmia-database-1.0.0 --output data/ECG --seed 123
python data_preprocess/SleepEDF/preprocess.py --input data/SleepEDF/train.pt --output data/SleepEDF --seed 123
```

对刚生成的 Epilepsy 或 ECG 划分，把完整集复制为分类器读取的文件名。下例中的 `dataset` 换成实际选择。

```sh
dataset=Epilepsy
for split in train val test; do
  cp -n "data/$dataset/${split}_100perc.pt" "data/$dataset/${split}.pt"
done
```

## 选择标注比例

| 比例 | 当前入口与材料 |
|---|---|
| 1%、5%、10% | 预处理可产生这三种子集，微调及伪标签导出均接受对应比例。下方 `p` 可取 1、5、10。三个数据集的完整联跑记录对应 5% |
| 50%、75% | 分类加载器可读取相应 `train_<p>perc.pt` 或增强文件。重跑历史点还需当时的子集索引；现有伪标签导出入口仅支持 1%、5%、10% |
| 100% | 全监督分类使用完整 `train.pt`；用于对照的历史 100p MAT 另有来源。图 10 的原始全标注增强运行缺少逐次配置记录 |

论文 §5.5.2 描述 EEGNet 只用于两套 EEG 数据，图 10 图注与随后的文字写了三套。仓库中的 ECG EEGNet 联跑记录单列为额外验证。ECG 与 Epilepsy 预处理在划分前拟合 MinMax 统计，SleepEDF 上游受试者划分未取得清单；历史 ECG 100p MAT 与当前测试集存在波形重叠。比较标注预算时请使用本轮生成的 MAT。[划分与历史数据核对](../ACCEPTANCE.md)

## 伪标签与生成器输入

以下四个阶段在同一个 shell 中运行。为每次实验使用独立的数据副本和新的运行目录，伪标签及增强后的 PT 会写回数据副本。示例选用图 9 中的 10% 条件。根据数据集、硬件和标注比例修改前三个变量。

```sh
dataset=Epilepsy
device=cuda
p=10
seed=123
data_dir="data/$dataset"
run="runs/${dataset}_${p}p_seed${seed}"
ae_weights=data/generation/SleepEDF/AE.pth
case "$dataset" in
  Epilepsy) class_key=Epilepsy ;;
  ECG)      class_key=F ;;
  SleepEDF) class_key=N1 ;;
esac
mkdir -p "$run"
```

TS-TCC 用全部训练信号进行自监督预训练，在标注子集上微调，然后为训练波形预测标签。伪标签加载器沿用 shuffle 和 drop_last，导出数量可能略小于训练集。MAT 中每个键保存一个类别的波形，脚本保持该类在伪标签文件中的行序。

```sh
for mode in self_supervised "ft_${p}p" gen_pseudo_labels; do
  python classification/main.py --selected_dataset "$dataset" --data_path data \
    --logs_save_dir "$run" --experiment_description original --run_description run1 --seed "$seed" \
    --device "$device" --training_mode "$mode" --subset original --pseudo-percent "${p}p" || exit 1
done
mat="$run/pseudo_${p}p.mat"
python pipeline/pseudo_to_mat.py "$dataset" "$data_dir/pseudo_train_${p}p.pt" "$mat"
```

## 扩散训练与采样

每次训练只选择一个 MAT 键。生成器输入为 `[N,L,1]`，Epilepsy 和 ECG 的 L 是波形长度，SleepEDF 的 L 是 128 维 AE 编码长度。仅运行生成器时，设置上节的 `dataset`、`class_key`、`device`、`seed`、`run`、`ae_weights`，并把 `mat` 指向已有的分组 MAT。

```sh
for stage in train sample; do
  python generation/run.py "$stage" --config "generation/Config/$dataset.yaml" \
    --mat "$mat" --class-key "$class_key" --run "$run/generation" \
    --ae-weights "$ae_weights" --device "$device" --seed "$seed" || exit 1
done
```

类别写入 `$run/generation/run.json`。采样默认加载第 10 个 EMA 检查点，输出 `$run/generation/generated.npy`。原逻辑输出 `floor(num / size_every) + 1` 整批；默认每批 ECG 为 11，其余为 2001。所选类至少要凑足 YAML 的训练批量。SleepEDF 编码与解码必须使用相同权重。

<details>
<summary>持有历史生成材料时的路径</summary>

| 文件 | 历史用途 |
|---|---|
| `data/generation/Epilepsy/pseudo_100p_epilepsy.mat` | 已核对增强来源为 `Epilepsy` 键 |
| `data/generation/ECG/pseudo_100p_ecg.mat` | 已核对增强来源为 `F` 键 |
| `data/generation/SleepEDF/pseudo_100p_SleepEDF.mat` | 增强标签对应 `N1`，当时的训练键缺显式记录 |
| `data/generation/SleepEDF/AE.pth` | 3000 点睡眠波形与 128 维表示之间的编码和解码 |

例如，可以用下面的命令先检查文件有哪些类别及各自的形状。

```sh
python -c "from scipy.io import whosmat; print(whosmat('data/generation/ECG/pseudo_100p_ecg.mat'))"
```

</details>

## 生成增强与下游分类

增强脚本从同次运行的 `run.json` 读取类别，将生成样本追加到原始标注子集之后。两次 TS-TCC 微调从同一自监督检查点开始，分别保存指标。

```sh
subset="train_${p}perc"
python pipeline/augment.py "$run/generation" "$data_dir/$subset.pt" "$data_dir/${subset}_Ours.pt" --ae-weights "$ae_weights"
mkdir -p "$run/augmented/run1"
cp -R "$run/original/run1/self_supervised_seed_$seed" "$run/augmented/run1/"
python classification/main.py --selected_dataset "$dataset" --data_path data --logs_save_dir "$run" \
  --experiment_description augmented --run_description run1 --seed "$seed" --device "$device" --training_mode "ft_${p}p" --subset Ours
for condition in original augmented; do
  python verification/recompute.py "$run/$condition" --mode "ft_${p}p"
done
```

用 EEGNet 做同一对照时保持验证集、测试集和种子相同。每次训练保存最佳验证检查点、测试真值和逐样本预测。ECG 的存档 5% 子集没有 Q 类，训练按已出现的类别计算逆频率权重，测试保留全部五类。

```sh
for split in "$subset" "${subset}_Ours"; do
  python classification/eegnet.py --dataset "$dataset" --train "$data_dir/$split.pt" \
    --val "$data_dir/val.pt" --test "$data_dir/test.pt" --device "$device" \
    --seed "$seed" --output "$run/eegnet/$split" || exit 1
done
```

<details>
<summary>复查生成质量与论文图表</summary>

在 `generation/` 下使用 `python -m evaluation.quality Epilepsy REAL.npy GENERATED.npy` 比较生成分布。Context-FID 使用 CUDA；历史 DTW 在三维输入上只比较第一个时间点。SleepEDF 的生成质量评估使用编码，睡眠分期频带分析使用解码波形。图 3 和图 7 可以从已有数组独立计算，以下路径指向持有的历史产物，从仓库根目录执行。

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

</details>
