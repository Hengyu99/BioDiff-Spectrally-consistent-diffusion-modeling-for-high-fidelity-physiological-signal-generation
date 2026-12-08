"""Train a BioDiff downstream classifier or export pseudo-labels for diffusion."""
import argparse
import os
from importlib import import_module
from pathlib import Path
from datetime import datetime

import numpy as np
import torch

from dataloader.dataloader import data_generator
from models.TC import TC
from models.model import base_Model
from trainer.trainer import Trainer, model_evaluate, gen_pseudo_labels
from utils import _calc_metrics, copy_Files
from utils import _logger, set_requires_grad


def parse_args():
    parser = argparse.ArgumentParser()

    parser.add_argument('--experiment_description', default='Epilepsy_experiments', type=str, help='Experiment Description')
    parser.add_argument('--run_description', default='test1', type=str, help='Experiment Description')
    parser.add_argument('--seed', default=0, type=int, help='seed value')
    parser.add_argument('--training_mode', default='self_supervised', type=str,
                        help='Modes of choice: random_init, supervised, self_supervised, SupCon, ft_1p, gen_pseudo_labels')

    parser.add_argument('--selected_dataset', default='Epilepsy', type=str,
                        choices=['Epilepsy', 'ECG', 'SleepEDF'])
    parser.add_argument('--data_path', default=r'data/', type=str, help='Path containing dataset')

    parser.add_argument('--logs_save_dir', default='experiments_logs', type=str, help='saving directory')
    parser.add_argument('--device', default='cuda:0', type=str, help='cpu or cuda')
    parser.add_argument('--home_path', default=os.getcwd(), type=str, help='Project home directory')
    parser.add_argument('--subset', choices=['Ours', 'original'], default='Ours')
    parser.add_argument('--pseudo-percent', choices=['1p', '5p', '10p'], default='5p')
    parser.add_argument('--epochs', type=int, help='Override configured epochs for a short run')
    return parser.parse_args()


def load_classifier(run_dir, mode, seed, device):
    path = run_dir / f"{mode}_seed_{seed}" / "saved_models" / "ckp_last.pt"
    return torch.load(path, map_location=device)["model_state_dict"]


def initialize_classifier(model, mode, run_dir, seed, device):
    """Restore the parameters used by the requested classification protocol."""
    fine_tune = "fine_tune" in mode or "ft_" in mode
    linear_probe = "train_linear" in mode or "tl" in mode
    if fine_tune or linear_probe:
        source = "SupCon" if "SupCon" in mode else "self_supervised"
        saved = load_classifier(run_dir, source, seed, device)
        state = model.state_dict()
        backbone = {k: v for k, v in saved.items()
                    if "logits" not in k and (not linear_probe or k in state)}
        state.update(backbone)
        model.load_state_dict(state)
        if linear_probe:
            set_requires_grad(model, backbone, requires_grad=False)
    elif mode == "random_init":
        backbone = {k for k in model.state_dict() if "logits" not in k}
        set_requires_grad(model, backbone, requires_grad=False)
    elif mode == "SupCon":
        model.load_state_dict(load_classifier(run_dir, "ft_1p", seed, device))


def main():
    start_time = datetime.now()
    args = parse_args()
    mode = args.training_mode
    device = torch.device(args.device)
    configs = import_module(f"config_files.{args.selected_dataset}_Configs").Config()
    if args.epochs is not None:
        configs.num_epoch = args.epochs

    torch.manual_seed(args.seed)
    torch.backends.cudnn.deterministic = False
    torch.backends.cudnn.benchmark = False
    np.random.seed(args.seed)

    run_dir = Path(args.logs_save_dir) / args.experiment_description / args.run_description
    log_dir = run_dir / f"{mode}_seed_{args.seed}"
    log_dir.mkdir(exist_ok=True, parents=True)
    logger = _logger(str(log_dir / f"logs_{datetime.now():%d_%m_%Y_%H_%M_%S}.log"))
    logger.debug("Dataset: %s; mode: %s", args.selected_dataset, mode)
    data_path = Path(args.data_path) / args.selected_dataset
    train_dl, valid_dl, test_dl = data_generator(data_path, configs, mode, args.subset)

    model = base_Model(configs).to(device)
    temporal_contr_model = TC(configs, device).to(device)
    if mode == "gen_pseudo_labels":
        saved = load_classifier(run_dir, f"ft_{args.pseudo_percent}", args.seed, device)
        model.load_state_dict(saved)
        gen_pseudo_labels(model, train_dl, device, data_path, percentage=args.pseudo_percent)
        return

    initialize_classifier(model, mode, run_dir, args.seed, device)
    adam = dict(lr=configs.lr, betas=(configs.beta1, configs.beta2), weight_decay=3e-4)
    model_optimizer = torch.optim.Adam(model.parameters(), **adam)
    temporal_optimizer = torch.optim.Adam(temporal_contr_model.parameters(), **adam)
    if mode in ("self_supervised", "SupCon"):
        copy_Files(run_dir, args.selected_dataset)

    Trainer(model, temporal_contr_model, model_optimizer, temporal_optimizer,
            train_dl, valid_dl, test_dl, device, logger, configs, str(log_dir), mode)
    if mode not in ("self_supervised", "SupCon", "SupCon_pseudo"):
        _, _, pred, truth = model_evaluate(model, temporal_contr_model, test_dl, device, mode)
        _calc_metrics(pred, truth, str(log_dir), args.home_path)
    logger.debug("Training time is : %s", datetime.now() - start_time)


if __name__ == "__main__":
    main()
