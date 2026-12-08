import argparse
import os
import sys
from datetime import datetime

import numpy as np
import torch

from dataloader.dataloader import data_generator
from models.TC import TC
from models.model import base_Model
from trainer.trainer import Trainer, model_evaluate, gen_pseudo_labels
from utils import _calc_metrics, copy_Files
from utils import _logger, set_requires_grad

start_time = datetime.now()

# 创建命令行参数解析器
parser = argparse.ArgumentParser()

######################## Model parameters ########################
home_dir = os.getcwd()
# 添加命令行参数
parser.add_argument('--experiment_description', default='Epilepsy_experiments', type=str, help='Experiment Description')
parser.add_argument('--run_description', default='test1', type=str, help='Experiment Description')
parser.add_argument('--seed', default=0, type=int, help='seed value')
parser.add_argument('--training_mode', default='self_supervised', type=str,
                    help='Modes of choice: random_init, supervised, self_supervised, SupCon, ft_1p, gen_pseudo_labels')

parser.add_argument('--selected_dataset', default='Epilepsy', type=str,
                    help='Dataset of choice: EEG, HAR, Epilepsy, pFD')
parser.add_argument('--data_path', default=r'data/', type=str, help='Path containing dataset')

parser.add_argument('--logs_save_dir', default='experiments_logs', type=str, help='saving directory')
parser.add_argument('--device', default='cuda:0', type=str, help='cpu or cuda')
parser.add_argument('--home_path', default=home_dir, type=str, help='Project home directory')
parser.add_argument('--subset', choices=['Ours', 'original'], default='Ours')
parser.add_argument('--pseudo-percent', choices=['1p', '5p', '10p'], default='5p')
parser.add_argument('--epochs', type=int, help='Override configured epochs for a short run')
args = parser.parse_args()

# 获取设备
device = torch.device(args.device)
# 获取实验描述
experiment_description = args.experiment_description
# 获取数据集类型
data_type = args.selected_dataset
# 获取训练模式
training_mode = args.training_mode
# 获取运行描述
run_description = args.run_description

# 获取日志保存目录
logs_save_dir = args.logs_save_dir
# 创建日志保存目录
os.makedirs(logs_save_dir, exist_ok=True)

# 根据数据集类型导入配置文件
from importlib import import_module
Configs = import_module(f"config_files.{data_type}_Configs").Config
configs = Configs()
if args.epochs is not None:
    configs.num_epoch = args.epochs

# ##### fix random seeds for reproducibility ########
SEED = args.seed
# 设置随机种子
torch.manual_seed(SEED)
# 设置cuDNN的确定性
torch.backends.cudnn.deterministic = False
# 设置cuDNN的基准
torch.backends.cudnn.benchmark = False
# 设置numpy的随机种子
np.random.seed(SEED)
#####################################################


# 获取实验日志目录
experiment_log_dir = os.path.join(logs_save_dir, experiment_description, run_description,
                                  training_mode + f"_seed_{SEED}")
# 创建实验日志目录
os.makedirs(experiment_log_dir, exist_ok=True)

# 循环遍历域
counter = 0
src_counter = 0

# Logging
# 获取日志文件名
log_file_name = os.path.join(experiment_log_dir, f"logs_{datetime.now().strftime('%d_%m_%Y_%H_%M_%S')}.log")
# 创建日志记录器
logger = _logger(log_file_name)
logger.debug("=" * 45)
logger.debug(f'Dataset: {data_type}')
logger.debug(f'Mode:    {training_mode}')
logger.debug("=" * 45)

# Load datasets
# 获取数据集路径
data_path = os.path.join(args.data_path, data_type)

# 见 from dataloader.dataloader import data_generator
# 加载数据集
train_dl, valid_dl, test_dl = data_generator(data_path, configs, training_mode, args.subset)
logger.debug("Data loaded ...")

# Load Model
# 加载模型
model = base_Model(configs).to(device)
# 加载时序对比模型
temporal_contr_model = TC(configs, device).to(device)

# 如果训练模式为fine_tune或ft_1p，则加载保存的模型
if "fine_tune" in training_mode or "ft_" in training_mode:
    # load saved model of this experiment
    if 'SupCon' not in training_mode:
        load_from = os.path.join(
            os.path.join(logs_save_dir, experiment_description, run_description, f"self_supervised_seed_{SEED}",
                         "saved_models"))
    else:
        load_from = os.path.join(
            os.path.join(logs_save_dir, experiment_description, run_description, f"SupCon_seed_{SEED}", "saved_models"))
    # print(load_from)
    chkpoint = torch.load(os.path.join(load_from, "ckp_last.pt"), map_location=device)
    pretrained_dict = chkpoint["model_state_dict"]
    model_dict = model.state_dict()
    del_list = ['logits']
    pretrained_dict_copy = pretrained_dict.copy()
    for i in pretrained_dict_copy.keys():
        for j in del_list:
            if j in i:
                del pretrained_dict[i]
    model_dict.update(pretrained_dict)
    model.load_state_dict(model_dict)

# 伪标签生成
if training_mode == "gen_pseudo_labels":
    ft_perc = args.pseudo_percent
    load_from = os.path.join(
        os.path.join(logs_save_dir, experiment_description, run_description, f"ft_{ft_perc}_seed_{SEED}",
                     "saved_models"))
    chkpoint = torch.load(os.path.join(load_from, "ckp_last.pt"), map_location=device)
    pretrained_dict = chkpoint["model_state_dict"]
    model.load_state_dict(pretrained_dict)
    gen_pseudo_labels(model, train_dl, device, data_path, percentage = ft_perc)
    sys.exit(0)

# 如果训练模式为train_linear或tl，则加载保存的模型
if "train_linear" in training_mode or "tl" in training_mode:
    if 'SupCon' not in training_mode:
        load_from = os.path.join(
            os.path.join(logs_save_dir, experiment_description, run_description, f"self_supervised_seed_{SEED}",
                         "saved_models"))
    else:
        load_from = os.path.join(
            os.path.join(logs_save_dir, experiment_description, run_description, f"SupCon_seed_{SEED}", "saved_models"))
    chkpoint = torch.load(os.path.join(load_from, "ckp_last.pt"), map_location=device)
    pretrained_dict = chkpoint["model_state_dict"]
    model_dict = model.state_dict()

    # 1. filter out unnecessary keys
    pretrained_dict = {k: v for k, v in pretrained_dict.items() if k in model_dict}

    # delete these parameters (Ex: the linear layer at the end)
    del_list = ['logits']
    pretrained_dict_copy = pretrained_dict.copy()
    for i in pretrained_dict_copy.keys():
        for j in del_list:
            if j in i:
                del pretrained_dict[i]

    model_dict.update(pretrained_dict)
    model.load_state_dict(model_dict)
    set_requires_grad(model, pretrained_dict, requires_grad=False)  # Freeze everything except last layer.

# 如果训练模式为random_init，则删除所有参数，除了logits
if training_mode == "random_init":
    model_dict = model.state_dict()

    # delete all the parameters except for logits
    del_list = ['logits']
    pretrained_dict_copy = model_dict.copy()
    for i in pretrained_dict_copy.keys():
        for j in del_list:
            if j in i:
                del model_dict[i]
    set_requires_grad(model, model_dict, requires_grad=False)  # Freeze everything except last layer.

# 如果训练模式为SupCon，则加载保存的模型
if training_mode == "SupCon":
    load_from = os.path.join(
        os.path.join(logs_save_dir, experiment_description, run_description, f"ft_1p_seed_{SEED}", "saved_models"))
    chkpoint = torch.load(os.path.join(load_from, "ckp_last.pt"), map_location=device)
    pretrained_dict = chkpoint["model_state_dict"]
    model.load_state_dict(pretrained_dict)

# 创建模型优化器
model_optimizer = torch.optim.Adam(model.parameters(), lr=configs.lr, betas=(configs.beta1, configs.beta2),
                                   weight_decay=3e-4)

# 创建时序对比模型优化器
temporal_contr_optimizer = torch.optim.Adam(temporal_contr_model.parameters(), lr=configs.lr,
                                            betas=(configs.beta1, configs.beta2), weight_decay=3e-4)

# 如果训练模式为self_supervised或SupCon，则复制文件
if training_mode == "self_supervised" or training_mode == "SupCon":  # to do it only once
    copy_Files(os.path.join(logs_save_dir, experiment_description, run_description), data_type)

# Trainer
# 创建训练器
Trainer(model, temporal_contr_model, model_optimizer, temporal_contr_optimizer, train_dl, valid_dl, test_dl, device,
        logger, configs, experiment_log_dir, training_mode)

# 如果训练模式不为self_supervised、SupCon或SupCon_pseudo，则进行测试
if training_mode != "self_supervised" and training_mode != "SupCon" and training_mode != "SupCon_pseudo":
    # Testing
    # 进行模型评估
    outs = model_evaluate(model, temporal_contr_model, test_dl, device, training_mode)
    total_loss, total_acc, pred_labels, true_labels = outs
    # 计算指标
    _calc_metrics(pred_labels, true_labels, experiment_log_dir, args.home_path)

# 打印训练时间
logger.debug(f"Training time is : {datetime.now() - start_time}")

