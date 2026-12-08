# 版本对照与验收记录

## 首次使用者的发布前检查（2026-12-08）

用 Git 清单导出 64 个发布文件，临时目录内没有源工作区、真实数据或训练权重。在全新 macOS arm64、Python 3.9.25 虚拟环境中执行 README 的安装与快速开始。以下命令从导出目录根部执行，均返回 0。

```sh
python -m pip install -r requirements.txt
python -m pip check
python verification/smoke.py runs/smoke
python verification/reference.py . generation classification runs/smoke/reference-output.npz
python verification/recompute.py runs/smoke/experiments/Epilepsy_5p_aug --mode ft_5p
```

程序生成的 Epilepsy 格式输入经过预处理、伪标签、扩散训练、EMA 恢复、采样和分类。32 条少标签原始波形追加 16 条生成波形，两种分类器各产生 200 条留出样本预测，顺序与测试真值一致。固定输入对照的 11 个字段与源实现的最大绝对差均为 0。真实数据的完整结果见下一节。

误用检查覆盖了以不同类别采样、在同一生成目录重复训练、增强输出覆盖原始子集，以及参照文件缺失或输出路径指向参照文件。五项均产生非零退出码。前两项还逐文件核对了已有运行产物的哈希。显式选择 CPU 时，用固定权重独立执行 SleepEDF 编码，结果与加载器得到的两条 128 维编码逐元素相同。

## 三个真实数据集的 5% 完整训练（2026-12-08）

在一张 RTX 3090 上运行 seed 123。19:31:34 开始预处理，20:34:22 完成最后一项分类。TS-TCC 各执行 40 个 epoch，EEGNet 各执行 100 个 epoch。生成器采用三套原 YAML，从头训练，每套保存十个检查点并加载第十个 EMA 检查点采样。两种分类器分别使用同一 5% 子集及其增强版本，在同一测试集上评价。

| 数据集 | 5% 子集 / 全部训练 | 实际导出伪标签 | 生成类别与该类输入数 | 优化步 / 反向步 | 新生成数 | 测试数 |
|---|---:|---:|---|---:|---:|---:|
| ECG | 2,989 / 59,796 | 59,776 | F，393 | 1,000 / 500 | 396 | 18,687 |
| Epilepsy | 368 / 7,360 | 7,296 | Epilepsy，1,195 | 12,000 / 500 | 2,001 | 2,300 |
| SleepEDF | 1,280 / 25,612 | 25,600 | N1，336 | 12,000 / 350 | 2,001 | 8,910 |

下表以百分数报告，保留三位小数。用每个模型保存的测试预测重新计算，逐行核对测试真值顺序。

| 数据集 | 分类器 | 原始 accuracy | 增强 accuracy | 原始 macro-F1 | 增强 macro-F1 |
|---|---|---:|---:|---:|---:|
| ECG | TS-TCC | 97.758 | 97.902 | 66.915 | 67.765 |
| ECG | EEGNet | 89.453 | 81.094 | 25.710 | 24.024 |
| Epilepsy | TS-TCC | 95.870 | 96.348 | 93.225 | 94.393 |
| Epilepsy | EEGNet | 20.217 | 95.391 | 16.817 | 92.365 |
| SleepEDF | TS-TCC | 83.614 | 82.189 | 71.326 | 69.552 |
| SleepEDF | EEGNet | 50.426 | 78.373 | 50.163 | 64.535 |

ECG 从 MIT-BIH 记录、Epilepsy 从 CSV 重跑预处理，按波形与标签核对各划分成员后沿用存档顺序和 5% 索引。SleepEDF 从服务器已有的 PT 划分重跑少标签抽样并对照存档索引。三套 5% 训练子集均已按索引逐行核对。原加载器丢弃不满一批的训练样本，所以导出伪标签数略小于训练集。本次所有伪标签波形均匹配本次训练集，与各自测试集波形完全相同的行数均为 0。全部 MAT 类别与对应伪标签 PT 精确一致。三套增强集原始前缀、生成尾部的条件标签全部一致；重建增强波形的最大绝对差均为 0，包含 SleepEDF 的 AE 解码。

ECG EEGNet 是额外实验，5% 训练子集缺少 Q 类。训练仅对出现的类别计算逆频率权重，保留五类输出与完整测试集。ECG 和 Epilepsy 的原始预处理在切分前拟合归一化统计，SleepEDF 的上游受试者划分缺少可追溯清单。此次从本轮 5% 模型重新产生伪标签和生成样本，各数值只对应这一颗种子；论文逐种子均值的复现仍需对应的历史运行清单。

服务器记录在 `/root/BioDiff/runs/full-5p-seed123/`。每个数据集目录中的 `*.command.json` 保存实际参数和工作目录，`split.json`、`train_5p_indices.npy` 和 `handoff.json` 记录划分与生成器输入，`result.json` 和 `final-check.json` 保存分类结果和验收值。在该运行目录执行 `OMP_NUM_THREADS=1 python verify_results.py` 可重算 `metrics.csv` 中十二组指标及预测指纹。实测环境为 PyTorch 2.4.1+cu121、NumPy 1.24.4、scikit-learn 1.3.2。运行使用 f81c20e 与其中记录的 `eegnet-ecg.patch`。

## 工作区和版本依据

2026-12-08 在作者已连接的 VS Code Remote-SSH 窗口对三个目录分别执行 `pwd -P`、目录枚举及 `git --no-optional-locks status -sb`。三个路径分别为 `/root/DTS`（模型、配置、Notebook、生成结果、权重）、`/root/Diff-TCC`（预处理、划分、增强 PT、分类代码、运行快照与预测）、`/root/BioDiff`（data、data_preprocess、requirement.txt）。三个目录均返回 “not a git repository”。没有可引用的 commit 或可计算的 dirty diff。VS Code 标示一个未保存的编辑项；整理依据为磁盘版本。源工作区未写入。本地交付目录起初仅有 .git，main 无提交。桌面其他目录与 ZIP 未用作代码来源。

| 论文对应 | 原始入口与证据 | 迁移选择 |
|---|---|---|
| 图 1–2，Bio-Decompose | 三套 DTS/Config YAML 均实例化 Diffusion_TS。Transformer → Decoder → DecoderBlock 调用 FourierLayer；默认 gate。来自 Transformer 的两个投影分别为 x1、x2，高频 season 由 x2 得到，低频使用 trend_map(x1-season) | `generation/Models/interpretable_diffusion/transformer.py`。保留已注册的 TrendBlock 参数以保持 state_dict 结构；其 forward 不在当前主分支上 |
| 式 13–17，Amplitude-Spectrum Loss | 对应三份 YAML 的 weighted_focal_l1、use_ff、β=0.3、γ=1.5。gaussian_diffusion.py 的 _train_loss 计算 x0 重建、时域误差、FFT 实部与虚部误差及时间步权重 | `generation/Models/interpretable_diffusion/gaussian_diffusion.py`，未把方法名另造为一个模型类 |
| 生成训练、采样及表 2 | Tutorial_0 三本 Notebook 的实际代码分别调用 build_dataloader、Trainer.train、Trainer.sample，写 ddpm_fake_*.npy。dataset 来自 Utils/Data_utils/real_datasets.py；独立 Epilepsy_dataset.py 没有被 YAML 引用。DTS/main.py 依赖磁盘清单中缺少的 engine.logger | `generation/run.py` 与三份原 YAML。保留 EMA、采样整批进位及反归一化。Notebook 的输出目录（如 epilepsy_asr_nogate）和当前 gate 默认值并不唯一对应 |
| 图 4 伪标签 | Diff-TCC/main.py 加载 ft 检查点；trainer.gen_pseudo_labels 对 train_dl 做 softmax/argmax 并保存 pseudo_train_<p>.pt。DTS/Data/datasets/生成MAT文件.ipynb 按标签布尔索引导出；Epilepsy 单元为注释版本；三类历史 MAT 均存在 | `classification/main.py`、`pipeline/pseudo_to_mat.py`。原入口固定加载 ft_5p；新增显式比例选择，默认仍为 5p。SupCon 另有固定 ft_1p 和 pseudo_train_data.pt 的约定，未经论文运行认证 |
| 图 4 增强，图 9 少标签分类 | Diff-TCC/data/Untitled.ipynb 活动合并单元使用 samples/labels、permute、Sleep AE 和固定类别。Ours/<dataset>_1p/run1/model_files 的八份快照分别与现存对应文件逐字节相符（三个数据集均核对）。Ours 后缀由快照加载器实际选取 | `pipeline/augment.py` 读取训练时记录的类别；`classification/` 保留分类流程。原 data/merge_data.py 是另一候选，使用 x/y 或回退零标签，与保存字典、逐类核查不符 |
| 图 3、6–8、表 3 | SLEEP 内含损失变体生成输出。DTS/Untitled.ipynb 第 4 和第 6 个单元分别计算睡眠频带和 ECG QRS，后续画图单元直接录入数值。癫痫病理检测.ipynb 与 evaluation_results_癫痫 记录 Top-20 | 按 README 中独立的 evaluation 脚本和 Notebook 读取。图 6、7 的数值核对见下 |
| 表 4、图 10、表 5 | 有部分命名为消融的目录、分类启动命令、逐种子 Ours 预测；现有快照不能唯一确定各行的完整模型、50%/75% 的历史索引或最终表 5 运行 | 保留可运行的元件与证据强度，待作者补最终运行清单 |

## 划分、条件与泄漏检查

下表按存档 train.pt / val.pt / test.pt 计数。每个少标签文件以 train.pt 的样本数为分母取 floor。对存档的 1%、5%、10% 子集逐行比较张量字节，三个数据集的每个子集样本都唯一匹配训练行。每份增强 PT 的原始前缀和标签逐项一致。原始张量没有受试者 ID，完全相同的波形可用来识别重叠；不能据此排除同一受试者出现在两个集合。

| 数据集 | 训练 / 验证 / 测试 | 三个少标签计数 | 实际划分证据 |
|---|---:|---:|---|
| Epilepsy | 7360 / 1840 / 2300 | 73 / 368 / 736 | CSV 行，先切 20% 测试，再切余下的 20% 验证，64/16/20。逐时间点 MinMax 在切分前 fit，包含测试统计 |
| ECG | 59796 / 14950 / 18687 | 597 / 2989 / 5979 | 预处理按 MLII 心拍汇总、打乱并切 64/16/20，记录 ID 未传给 train_test_split。按列 MinMax 在切分前 fit。原映射先 upper()，字典有重复 j；大小写符号的生效类别需作者核对 |
| SleepEDF | 25612 / 7786 / 8910 | 256 / 1280 / 2561 | 预处理从现成 train.pt 抽 epoch。当前三个文件的各自来源、受试者划分和更上游的归一化统计无清单可证。备选 split_k-fold_and_few_labels.ipynb 当前 n_folds=1，使训练文件补集为空，输出名也不匹配 |

论文 §4.2 记载 60/20/20，并对 SleepEDF 和 ECG 按受试者切分。三个当前分类测试集与各自 train.pt 完全相同的行均为 0。已保存的少标签索引用张量回查恢复在远端私有验收材料中；读者持有划分时可重建。当前伪标签入口只遍历训练加载器，三个分类 data 子目录均缺原始中间 pseudo*.pt。仅凭该入口不能断言旧 MAT 如何生成。

**ECG 有实测测试集重叠。** 对 100p MAT 各类别展平、统一 float32 后逐行匹配当前分类测试集。N、S、V、F、Q 的命中数分别为 10665/53230、270/1368、918/4510、144/676、3/12。历史增强生成器的 F 类 ground_truth 与 MAT 中 F 的顺序和数值完全一致。这使当前存档组合无法支持“生成器没有见过测试波形”的结论，具体论文运行仍需当时的测试文件指纹。Epilepsy 两个 MAT 键和 SleepEDF 五个 MAT 键均全部命中当前训练集，测试命中数均为 0。

| 增强集 | DTS 中与 Diff-TCC 的 Ours/gen_*.npy 逐元素相同的文件 | 条件与实测 |
|---|---|---|
| Epilepsy | EPILEPSY/CA-100p/ddpm_fake_epilepsy.npy | 1456 条源输入与 MAT 的 Epilepsy 键精确相同；每个少标签比例追加 2001 条标签 0 |
| ECG | ECG/ECG-100p/ddpm_fake_ecg.npy | 676 条源输入精确对应 F；每个比例追加 1001 条标签 3。磁盘 YAML 所指的数据加载器当前默认 Q |
| SleepEDF | SLEEP/SleepEDF_100p/focal/ddpm_fake_sleep.npy | 每个比例追加 2754 条标签 1。AE 解码后与追加波形对齐。源目录含 1377 行真实编码。使用 DTS/AE.pth 在 CPU 分批重编码同顺序的 1377 条 N1，最大绝对差 0.01550293，未达到逐元素对齐；未取得此次训练的显式类别参数。当前加载器默认 W |

三个比例的增强尾部逐元素比较最大绝对差均为 0，SleepEDF 使用 Diff-TCC/AE.pth 解码。相同的历史生成数组被用于 1%、5%、10% 三种训练子集。Epilepsy 和 ECG 找到对应的 100p 类输入。**需要作者确认这些 100p 文件里的标签来自何种标注预算**。即使分类子集计数正确，也不能由此推断整个流程只用了相同比例的标签。

## 数值验收

**干净环境短流程通过。** 本机 macOS arm64，新 venv，Python 3.9.25，PyTorch 2.0.1 CPU，NumPy 1.24.4。执行 README 的 pip 安装、smoke、reference 和 recompute 命令。短流程以 1000 行程序生成的 CSV 产生 640/160/200 划分，5% 为 32 行。跑过预训练、微调、伪标签、MAT 分组、一次生成优化与 EMA 更新、保存/严格恢复新检查点、两步扩散采样、合并、增强微调和测试预测。缩短的配置保存在 smoke.yaml。短流程分数只检验入口。

**同输入数值对照。** 在迁移前对远端代码的只读磁盘快照执行以下第一条命令，固定模型初始化、CPU 单线程、t=[7,41]、显式噪声，在原流程生成了仓库内 11 KB 的 synthetic.npz。该文件仅含程序生成的输入与输出。核对范围包括 q_sample、去噪输出、完整 _train_loss、一次反向转移、N,T,C 到 N,C,T、分类 logits 和伪标签。整数要求完全相同，浮点 atol=1e-6、rtol=1e-5；两套 Python 环境下新旧输出各字段的实测最大绝对差均为 0。另用同一 CSV、torch seed 123 比较预处理的六份 PT，全部样本最大差 0，全部标签一致。以原 Notebook 活动合并单元比较 5% 合并结果 [34,1,178]，最大差 0，标签一致。

```sh
python reference.py . DTS Diff-TCC synthetic.npz
python verification/reference.py . generation classification runs/smoke/reference-output.npz
python verification/splits.py data/ECG --mat private/pseudo_100p_ecg.mat --indices private/ecg-indices.json
python verification/check_generator.py generation/Config/Epilepsy.yaml private/Checkpoints_178/checkpoint-*.pt
python verification/recompute.py experiments_logs/Ours/Epilepsy_1p --mode ft_1p
python verification/figure7.py private/evaluation_results_癫痫/evaluation_results.npy
```

第一行为快照目录中的迁移前命令；private 路径表示自备的原始材料。远端原始数据核对用相同的文件读入、逐行比较、逐种子计算和 strict=True 逻辑。未把真实波形、预测或权重放入交付仓库。

**旧权重。** 在原工程按 YAML 实例化 Diffusion_TS 并严格加载 model 状态。Checkpoints_178、Checkpoints_300、Checkpoints_SleepEDF_128 各 10 个检查点，三个目录均 0/10 通过。末次分别记录 step 12000、1000、12000，均至少缺少 seasonal.gate_proj 的键。没有通过跳过缺键推断论文生成数值。分类器 Ours/Epilepsy_1p/run1/ft_1p_seed_123/saved_models/ckp_last.pt 严格加载通过，重新前向推断后，当前测试集 2300/2300 条预测和 2300/2300 条真值与存档完全一致。

**图 6(a) 从五类原始波形独立重算。** 在远端临时目录仅链接原 ECG 数据目录，执行 Untitled.ipynb 的 QRS 计算单元（迁移到 evaluation/ecg_qrs.py）。依 N、S、V、F、Q 的顺序，真实样本计数为 5000、1368、4510、676、12。相似度为 0.9994、0.9993、0.9993、0.9998、0.9839；宽度误差 % 为 0.0000、0.0194、0.0083、0.0449、5.3126；幅值误差 % 为 0.1492、0.1727、0.0055、0.2865、5.1897。图中五个幅值误差及 Q 类三项与重算舍入相符。绘图单元手填相似度 0.99、0.97、0.98、0.97、0.98 和 N 宽度误差 0.02，前四个相似度及 N 的宽度误差与重算存在差异。正文提到 Q 类训练样本 22，本次输入为 12 条真实、22 条生成样本。

**图 7(a) 从逐例指标独立重算。** 根据 single_score 排序取 Top-20，事件存在匹配、频谱余弦和 KL 均值为 1.00000、0.81361、0.53040，与原报告和绘图输入精度一致。图中 KL 经过 exp(-KL) 显示。全部 1456 对的同三项为 0.99931、0.51935、1.03648。频谱余弦 0.81 描述的是所选 Top-20，推广到全部样本会高估结果。

**图 9、表 5 候选记录。** 从 Ours 的 true_labels.npy、predicted_labels.npy 重算 45 个运行；每格为五种子准确率 / macro-F1 的均值（%）。每个种子先对全部测试样本计算指标。日志中的批次平均 accuracy 赋予最后不足一批同样权重，可能略异。

| 数据集 | 1% | 5% | 10% |
|---|---:|---:|---:|
| Epilepsy | 88.2261 / 84.6620 | 95.5652 / 93.3940 | 96.4087 / 94.5094 |
| SleepEDF | 73.8047 / 64.2972 | 81.9057 / 69.8954 | 81.2166 / 71.7974 |
| ECG | 95.3754 / 54.9212 | 97.8413 / 67.8761 | 98.3422 / 71.3410 |

例如 Epilepsy 1% 的五个种子 123–127 的准确率为 88.1739、86.0000、89.1304、88.3913、89.4348，macro-F1 为 84.5832、82.2605、85.6558、84.8250、85.9859；总体标准差分别为 1.2053、1.3069。表 5 的 Ours 1% 为 96.7 / 94.9。SleepEDF 的 1% 也与表 5 的 80.25 / 69.96 不同。图 9 的 ECG 与 Epilepsy 多个点与五种子汇总接近，SleepEDF 的 5% macro-F1 重算低于图中纵轴下界。无逐点作图清单，因此不认定整图完整复现。

## 论文设置差异及作者决策

- 三套 YAML 为 3 层编码、3 层解码、4 头、64 维；论文写 4 层生成 Transformer。warmup=300 后用按 loss 触发的调度，论文写 warmup=500 与线性衰减。max_epochs 在 Trainer 中计优化步骤。ECG 配置为 1000 步，论文写 8000。需最终配置、环境和兼容的权重/源码快照，才能验证正式训练轨迹。
- Bio-Decompose 的门为全矩阵 Linear(H,H)，在时间均值上求 sigmoid；偶数长度同时排除 DC 与 Nyquist。base 分支直接使用 x1-season，没有 detach。论文中逐通道门及梯度分离的表述需和此计算图核对。
- ASL 默认调制为 (2·sigmoid(β|e|)−1)^γ；对前向归一化 FFT 的实、虚误差分别计算。频域乘 sqrt(L)/5，时间步权重为 sqrt(α)·sqrt(1−ᾱ)/(100β_t)。与式 13、17 及 §4.2 的 λ1=λ2=1 并非逐项相同。ASL 保留原行为。原快照的 L1/L2 分支也收到 focal 专用的 beta/gamma 参数，会在运行时报错。23753ec 将这两个参数限定在 focal 分支，三个数据集的 L1/L2 均已做反向传播和短采样。
- 分类端当前增强用 jitter 与分段排列，配置 max_seg 对 Epilepsy/SleepEDF/ECG 为 5/12/5。论文写 12/20/40 和弱增强 scaling=2。百分比实验的原加载器依据模式名直接选增强 PT；新增 `--subset original` 让初始少标签分类显式使用未增强子集。
- 公开发布前请决定 BioDiff 作者代码的许可，并核实第三方组件分发条件。生成端沿用 Diffusion-TS 的 [原许可](generation/LICENSE)（源文件版权人原文为 XXX）及其 [来源说明](third_party/DTS.md)。TS2Vec 随该工作区提供，未发现独立许可文件；分类端的 [CA-TCC/TS-TCC 说明与引用](third_party/Diff-TCC.md) 随附，当前源码树未见对应 LICENSE。仓库不对整树统一授予 MIT。数据、AE、训练权重、生成信号的分发条件尚待确认。
- **修正建议，供另行实验。** 冻结同一份带受试者/记录 ID 的划分，训练集独立拟合 scaler；保留少标签原始索引、伪标签的原始行号与权重来源。按同一标注预算重建 ECG、逐类记录 MAT 键与生成文件哈希，并同时报告全体与 Top-20 的评价。重新实验后再更新论文对照值。本次没有用这些修正替换历史行为。

## 服务器复验 · 2026-12-08

在已连接的服务器工作区 `/root/BioDiff` 测试代码提交 `23753ec`。环境为 Python 3.8.10、PyTorch 2.4.1、RTX 3090。服务器沿用已有 Python 环境；上文的全新虚拟环境验证在本机完成。下列命令中的 `$BD_RUN` 是本次独立的输出目录 `/tmp/biodiff-server-nLmldq`。

| 检查 | 实测结果 |
|---|---|
| 主流程 | 整理前后的两个提交各跑通一次 CPU 短流程。三个数据集的真实预处理、划分审计和历史预测指标汇总均运行成功。SleepEDF 的入口从现有 PT 开始。 |
| 单类数据集 | 用每种数据集的 6 条输入对照整理前后的加载器，覆盖训练、预测和带缺失掩码的加载及数组导出。三个类均通过比较。 |
| 生成器 | 对每种数据集的 L1、L2 和 weighted_focal_l1 各执行一次 GPU 反向传播和两步采样，9 个组合均产生有限损失及预期形状。固定输入的跨环境最大绝对差为去噪输出 1.79e-6、ASL 7.45e-9、反向一步 3.58e-7、分类 logits 1.49e-8，均通过上文容差。离散标签及伪标签完全一致。 |
| 历史分类器 | 分别严格加载 Ours、1%、run1、seed 123 权重。三组测试真值均与存档逐条一致。CPU 重放预测匹配数为 Epilepsy 2300/2300、SleepEDF 8910/8910、ECG 18686/18687。ECG 在 CUDA 上用相同权重及 128 的批大小重算，18687/18687 一致。 |
| 论文评估 | ECG 五类 QRS、SleepEDF 五阶段频带、癫痫病理 Notebook 均已用历史数据执行。图 7 另从存档逐例指标重算。全部 6 本 Notebook 的 76 个代码单元通过编译；focal-question 全本运行，另对四本 Tutorial 抽跑导入及评价单元。敏感性教程第 22、24 单元初次缺汇总表，放入原 sleep_loss_analyze/evaluation_results.csv 后，第 22–24 单元均执行成功。 |
| 验证边界 | 30 个旧生成器检查点的 gate 参数缺失仍阻止原权重重放。教程的原轮数生成训练、全部敏感性网格和多种子分类训练未从头重跑。上文重算的图表和存档预测仍按各自证据解释。 |

在仓库根目录执行的主要命令如下。审计与指标重算的参数示例见上文。比较脚本、完整标准输出及数值数组留在服务器的本次输出目录。

```sh
python verification/reference.py . generation classification "$BD_RUN/final-reference.npz"
python -m compileall -q classification generation verification pipeline data_preprocess
python "$BD_RUN/regression_check.py"
```

## 生成后的两个分类入口与教程整理

- 生成、TS-TCC 与 EEGNet 接受同一批训练波形。新的 Epilepsy 验收把生成数组逐元素与增强 PT 尾部比较，核对条件类别和原始训练前缀，再对两份测试预测核对行数与真值顺序。本地 CPU 短流程实测 32 条原始训练波形加 16 条新生成波形，两个分类入口各输出 200 条测试预测。
- 图 10 / 表 5 的 EEGNet 候选有两份。DTS/EEGNet-main 面向多通道运动想象；DTS/分类病理/EEGNet.ipynb 明确选择 Epilepsy、100p，使用单通道 EEGNetForSignal。新入口采用后者，模型参数和前向计算沿用原类。原实验读伪标签 MAT、分层切分并报告 weighted-F1；本仓库新入口在固定 BioDiff PT 上训练、验证、测试，并同时报告 macro-F1。未发现足以认定图 10 每个点或表 5 对应这份训练入口的逐种子清单。工作区所附多通道实现的版权声明保存在 [EEGNet-LICENSE](third_party/EEGNet-LICENSE)；作者适配部分随本仓库作者许可待定。
- 原三本数据集 Tutorial 的训练与采样现由 generation/run.py 负责，数组评价由 evaluation/quality.py 负责。原 Sleep-loss-analyze 的 12 组 β/γ 和 5 组 reg_weight 设定迁入 evaluation/sleep_sensitivity.py。原 Notebook 手填的柱图数据不作为测量输出。清理前版本可从 a7f3010 查阅。
- 原 Tutorial 的 DTW 将 [N,L,1] 取为 [:,0,:]，结果无法解释为整段波形 DTW；Sleep 敏感性评估用每项 200 对，单数据集教程分别用 1000/1000/1400 对。修正建议是另行报告按完整时间轴重算的结果。当前入口保留历史计算。

## 实际训练与论文模块命名

在服务器提交 db83aaa 上，Epilepsy 从真实 CSV 开始，自监督预训练、原始 5% 微调、伪标签、扩散训练、保存并恢复 EMA、完整反向采样和两套增强分类全部执行。ECG 和 SleepEDF 从原始工作区已预处理的固定 PT 开始，复用其自监督检查点，再重新执行微调、伪标签、生成、增强和测试。三组生成器各做一个优化步，分类阶段各跑一个 epoch。验收类别按这次伪标签结果选择，正式运行的条件类别见前表。

| 数据集 | 实际反向时间步 | 原始 5% + 本次新生成 | 下游分类与真实测试数 |
|---|---:|---:|---|
| Epilepsy | 500 | 368 + 16（Non_Epilepsy） | TS-TCC 与 EEGNet，各 2300 |
| ECG | 500 | 2989 + 83（V） | TS-TCC，18687 |
| SleepEDF | 350 | 1280 + 128（N3，AE 解码） | TS-TCC 与 EEGNet，各 8910 |

运行目录为服务器 /tmp/biodiff-eegnet-Z9KNKH。运行命令为 `python verification/smoke.py "$bd_check/pipeline" --epilepsy-csv /root/BioDiff/data_preprocess/epilepsy/data_files/epilepsy_data.csv --device cuda --full-diffusion`；另两组的逐条命令和参数保存在同目录 remaining.py。三组均核对测试标签顺序与预测数量。两种长度的 EEGNet 在相同权重和输入下与原 Notebook 的 logits 最大差为 0。三个数据集抽取的 Log-PSD 均值与方差在固定输入下与各自原单元差为 0。敏感性图已从服务器两份历史 CSV 分别绘制。

生成器保留 Diffusion_TS、DecoderBlock 和 FourierLayer 的名称与参数键。训练调用链现为 DecoderBlock.forward → [bio_decompose](generation/Models/interpretable_diffusion/bio_decompose.py)，Diffusion_TS._train_loss → [amplitude_spectrum_loss](generation/Models/interpretable_diffusion/amplitude_spectrum_loss.py)。YAML 的 weighted_focal_l1 选择 ASL 的误差函数，use_ff 打开频域项。与论文逐式核对时，应同时参考上文关于门、梯度和频域加权的差异。

整理前后以 PyTorch 2.0.1、CPU 单线程、seed 1729、时间步 [7,41]、固定线性输入及同一噪声执行反传、梯度裁剪和一次 Adam 更新。ECG、Epilepsy、SleepEDF 的损失依次为 0.0370442979、0.0466641039、0.0432497859。三组参数均发生更新；同数据集新旧实现的损失精确相同，所有有梯度参数的梯度字节和更新后的整个 state_dict 字节分别完全一致。原 synthetic.npz 参考检查的所有字段再次通过。

## 面向首次使用者的复现检查

公开仓库的训练输入约定见 [data/README.md](data/README.md)。作者服务器上的三套历史 100p MAT 来自 DTS/Data/datasets，相应的完整分类划分及 1%、5%、10% 子集来自 Diff-TCC/data。在服务器 BioDiff/data 下存放独立副本，共 22 个文件（含一份 AE.pth）。每个文件与来源逐字节计算 SHA-256 并核对，DTS 与 Diff-TCC 的 AE.pth 哈希相同。服务器私有清单在 runs/data-inventory/checksums.log。生成器训练时实际使用命令行传入的 MAT 和类别键；发布 checkout 中的 data 仅含放置说明。

图 3 采用 focal-question.ipynb 最后保存三联图的单元，前四个单元的试画版本可从 6c4ad7e 查阅。新入口固定原 seed 2025、1300 条均值/PSD 样本和 50 条 KDE 样本。对同一批程序生成的四组数组抽取 Matplotlib 曲线，三个子图共 12 条曲线的横纵坐标全部精确相同。图 7 保留 SpikeDetector、SpikeEvaluator、原评分和 Top-20 选择。边界棘波可能导致真实和生成波形局部窗口长度不同；原可视化共用横轴会报错，现按各自窗口长度绘图。

从复现角度，首次安装和方法验证可用单一 requirements.txt 和一个短流程命令完成。历史真实数据增强可由持有对应划分和 AE 的研究者执行。独立重建论文全部数字仍需兼容的历史生成器权重与代码、SleepEDF 原始受试者划分、历史伪标签预算和最终逐图逐种子运行清单。ECG 历史输入的测试集重叠也影响少标签效果解释。作者与第三方许可、真实数据和权重分发条件见上文。

本次在 macOS arm64 上重新创建 Python 3.9.25 venv，从合并后的 requirements.txt 安装全部依赖，pip check 通过。仅用 Git 索引导出的发布文件，在独立目录按 README 执行 smoke、reference、recompute，退出码均为 0。短流程核对了 32 条原始训练信号、16 条生成信号、两个分类器各 200 条测试预测；11 个参考字段的最大绝对差均为 0。另用 23 对含边界事件的信号比较旧 Notebook 与新图 7 入口，每对的全部指标、Top-20 索引和汇总统计均精确一致。

服务器提交 36a79a7 的新增入口复验：图 3 成功从历史四组数组生成图片；图 7 从原始数组重算的 1456 对逐例记录、Top-20、汇总及评级与原 Notebook 的结果字典精确相同。另从 BioDiff/data 中的三个历史 MAT 和项目内的 AE 副本分别训练一个优化步并做两步采样，生成数组的形状为 Epilepsy [2,178,1]、ECG [2,300,1]、SleepEDF [2,128,1]，均为有限值。实测日志、图表及私有输入哈希保存在服务器 runs/data-inventory/。作者旧环境清单的原磁盘版本和当时未保存的编辑版本也分别保存在该私有目录。
