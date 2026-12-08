import torch
import os

import argparse

parser = argparse.ArgumentParser()
parser.add_argument("--input", default="data_files/train.pt")
parser.add_argument("--output", default="../../data/SleepEDF")
parser.add_argument("--seed", type=int, help="Optional repeatable subset sampling")
args = parser.parse_args()
if args.seed is not None:
    torch.manual_seed(args.seed)

data = torch.load(args.input)
print('successfully read data')

X_train = data['samples']
y_train = data['labels']

output_dir = args.output
os.makedirs(output_dir, exist_ok=True)


# 进行百分比抽取构建少标签数据集
percs = [1, 5, 10]
for perc in percs:
    num_samples = int(len(X_train) * perc / 100)

    indices = torch.randperm(len(X_train))[:num_samples]  # 随机选取索引
    X_train_sampled = X_train[indices]
    y_train_sampled = y_train[indices]

    # 保存少标签的训练数据
    dat_dict = dict()
    dat_dict["samples"] = X_train_sampled
    dat_dict["labels"] = y_train_sampled
    torch.save(dat_dict, os.path.join(output_dir, f"train_{perc}perc.pt"))