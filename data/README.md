# 数据放置与用途

Git 中保留这份清单。真实波形、训练划分、伪标签与 AE 权重由数据持有人放入本目录。仅验证安装时，可在仓库根目录执行 `python verification/smoke.py runs/smoke`，所需数据将自动产生在运行目录中。

| 仓库根目录下的路径 | 谁读取它 | 内容 |
|---|---|---|
| `data/{Epilepsy,ECG,SleepEDF}/` | TS-TCC、EEGNet | `train.pt`、`val.pt`、`test.pt` 和 `train_{1,5,10}perc.pt`。每个 PT 含 `samples[N,1,T]`、`labels[N]` |
| `data/generation/Epilepsy/pseudo_100p_epilepsy.mat` | Epilepsy 生成器 | 历史 100p 类别组；历史增强实测对应键 `Epilepsy` |
| `data/generation/ECG/pseudo_100p_ecg.mat` | ECG 生成器 | 历史 100p 类别组；历史增强实测对应键 `F` |
| `data/generation/SleepEDF/pseudo_100p_SleepEDF.mat` | SleepEDF 生成器 | 历史 100p 类别组；历史增强标签对应 `N1`，当次训练键缺显式记录 |
| `data/generation/SleepEDF/AE.pth` | SleepEDF 生成、增强 | 3000 点波形与 128 维表示之间的配套编码器和解码器 |

新实验可以从自己的少标签训练集生成伪标签。主 README 的命令把伪标签 PT 按类转存到本次运行的 MAT，通过 `generation/run.py --mat <文件> --class-key <键>` 选择训练输入。历史 100p MAT 的标注预算和 ECG 的测试集重叠见[验收记录](../ACCEPTANCE.md)。按 5% 标注预算重新实验时，使用本次 5% 分类器导出的 MAT。

在仓库根目录查看实际文件的类别键和样本形状：

```sh
python -c "from scipy.io import whosmat; print(whosmat('data/generation/ECG/pseudo_100p_ecg.mat'))"
```

例如，持有上述文件时，以下命令按 ECG 原 YAML 开始训练，随后从第 10 个检查点采样。每个实验使用独立的运行目录，生成数组为 `runs/ECG_F/generated.npy`。

```sh
for stage in train sample; do
  python generation/run.py "$stage" --config generation/Config/ECG.yaml \
    --mat data/generation/ECG/pseudo_100p_ecg.mat --class-key F --run runs/ECG_F --seed 123 || exit 1
done
```

三个原始数据集的获取入口、预处理和分类命令见[主 README](../README.md#数据与划分)。图 3 另需真实编码及 L2、L1、ASL 三种生成数组；图 7 需真实与生成的 Epilepsy 波形。这些图表用数组与生成器的训练 MAT 用途不同。
