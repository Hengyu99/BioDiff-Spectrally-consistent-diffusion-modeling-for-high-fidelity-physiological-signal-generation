import os
import pandas as pd
from sklearn.model_selection import train_test_split
import torch
from sklearn.preprocessing import MinMaxScaler

import argparse

parser = argparse.ArgumentParser()
parser.add_argument("--input", default="data_files/epilepsy_data.csv")
parser.add_argument("--output", default="../../data/Epilepsy")
parser.add_argument("--seed", type=int, help="Optional repeatable subset sampling")
args = parser.parse_args()
if args.seed is not None:
    torch.manual_seed(args.seed)

data = pd.read_csv(args.input)
print('successfully read data')

output_dir = args.output
os.makedirs(output_dir, exist_ok=True)

y = data.iloc[:, -1]
x = data.iloc[:, 1:-1]

x = x.to_numpy()
y = y.to_numpy()
y = y - 1
scaler = MinMaxScaler()
x = scaler.fit_transform(x)

for i, j in enumerate(y):
    if j != 0:
        y[i] = 1

X_train, X_test, y_train, y_test = train_test_split(x, y, test_size=0.2, random_state=42)
X_train, X_val, y_train, y_val = train_test_split(X_train, y_train, test_size=0.2, random_state=42)

dat_dict = dict()
dat_dict["samples"] = torch.from_numpy(X_train).unsqueeze(1)
dat_dict["labels"] = torch.from_numpy(y_train)
torch.save(dat_dict, os.path.join(output_dir, "train_100perc.pt"))

dat_dict = dict()
dat_dict["samples"] = torch.from_numpy(X_val).unsqueeze(1)
dat_dict["labels"] = torch.from_numpy(y_val)
torch.save(dat_dict, os.path.join(output_dir, "val_100perc.pt"))

dat_dict = dict()
dat_dict["samples"] = torch.from_numpy(X_test).unsqueeze(1)
dat_dict["labels"] = torch.from_numpy(y_test)
torch.save(dat_dict, os.path.join(output_dir, "test_100perc.pt"))

# 进行百分比抽取构建少标签数据集
percs = [1, 5, 10]
for perc in percs:
    num_samples = int(len(X_train) * perc / 100)

    indices = torch.randperm(len(X_train))[:num_samples]  # 随机选取索引
    X_train_sampled = X_train[indices]
    y_train_sampled = y_train[indices]

    # 保存少标签的训练数据
    dat_dict = dict()
    dat_dict["samples"] = torch.from_numpy(X_train_sampled).unsqueeze(1)
    dat_dict["labels"] = torch.from_numpy(y_train_sampled)
    torch.save(dat_dict, os.path.join(output_dir, f"train_{perc}perc.pt"))