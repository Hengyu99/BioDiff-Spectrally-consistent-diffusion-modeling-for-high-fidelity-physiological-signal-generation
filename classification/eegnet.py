"""Fit the DTS single-channel EEGNet on a BioDiff train/validation/test split."""
import argparse
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset, WeightedRandomSampler
from sklearn.metrics import accuracy_score, f1_score

from models.eegnet import EEGNetForSignal


def preprocess_signal(samples, target_length, normalize=True):
    """
    统一长度 + 归一化
    """
    # 1. 统一长度
    if samples.shape[1] != target_length:
        if samples.shape[1] > target_length:
            # 中心截断
            start = (samples.shape[1] - target_length) // 2
            samples = samples[:, start:start+target_length]
        else:
            # 反射填充
            pad_width = ((0, 0), (0, target_length - samples.shape[1]))
            samples = np.pad(samples, pad_width, mode='reflect')

    # 2. Z-score 归一化
    if normalize:
        mean = np.mean(samples, axis=1, keepdims=True)
        std = np.std(samples, axis=1, keepdims=True) + 1e-8
        samples = (samples - mean) / std

    return samples.astype(np.float32)


def load_split(path, length, classes):
    split = torch.load(path, map_location="cpu")
    x, y = split["samples"], split["labels"]
    if x.ndim != 3 or x.shape[1] != 1 or y.shape != (len(x),) or not len(x):
        raise ValueError(f"{path}: expected nonempty samples[N,1,T] and labels[N]")
    if y.is_floating_point() or y.min() < 0 or y.max() >= classes:
        raise ValueError(f"{path}: labels must be integer BioDiff class IDs")
    x = preprocess_signal(x[:, 0, :].numpy(), length)
    return TensorDataset(torch.from_numpy(x).unsqueeze(1), y.long())


def epoch(model, loader, criterion, device, optimizer=None):
    model.train(optimizer is not None)
    predictions, targets, losses = [], [], []
    with torch.set_grad_enabled(optimizer is not None):
        for x, y in loader:
            x, y = x.to(device), y.to(device)
            logits = model(x)
            loss = criterion(logits, y)
            if optimizer is not None:
                optimizer.zero_grad()
                loss.backward()
                nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
                optimizer.step()
            losses.append(loss.item())
            predictions.append(logits.detach().argmax(1).cpu().numpy())
            targets.append(y.cpu().numpy())
    return np.mean(losses), np.concatenate(targets), np.concatenate(predictions)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", choices=["Epilepsy", "SleepEDF"], required=True)
    for name in ("train", "val", "test", "output"):
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument("--epochs", type=int, default=100)
    parser.add_argument("--batch-size", type=int, default=512)
    parser.add_argument("--seed", type=int, default=123)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args()
    if args.epochs < 1 or args.batch_size < 1:
        parser.error("epochs and batch-size must be positive")
    if len({path.resolve() for path in (args.train, args.val, args.test)}) != 3:
        parser.error("train, val and test must be separate splits")
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    length, classes = {"Epilepsy": (178, 2), "SleepEDF": (3000, 5)}[args.dataset]
    train, val, test = [load_split(path, length, classes)
                        for path in (args.train, args.val, args.test)]
    counts = torch.bincount(train.tensors[1], minlength=classes).double()
    if (counts == 0).any():
        parser.error("the training split must contain each class for inverse-frequency weighting")
    weights = 1 / counts
    weights /= weights.sum()
    sampler = WeightedRandomSampler(weights[train.tensors[1]], len(train), replacement=True)
    train_loader = DataLoader(train, batch_size=args.batch_size, sampler=sampler)
    val_loader = DataLoader(val, batch_size=args.batch_size)
    test_loader = DataLoader(test, batch_size=args.batch_size)
    model = EEGNetForSignal(time_points=length, classes=classes, temp_kernel=min(32, length // 4),
                            pk1=min(8, length // 8), pk2=min(16, length // 16)).to(args.device)
    optimizer = torch.optim.Adam(model.parameters(), lr=0.001, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, patience=10, factor=0.5)
    criterion = nn.CrossEntropyLoss(weight=weights.float().to(args.device))
    args.output.mkdir(parents=True, exist_ok=False)
    checkpoint = args.output / "best_model.pt"
    best = -1.0
    for step in range(1, args.epochs + 1):
        epoch(model, train_loader, criterion, args.device, optimizer)
        loss, true, pred = epoch(model, val_loader, criterion, args.device)
        scheduler.step(loss)
        if step == 1 or step % 10 == 0 or step == args.epochs:
            score = accuracy_score(true, pred)
            print(f"Epoch {step}: validation accuracy {score:.4f}", flush=True)
            if score > best:
                torch.save(model.state_dict(), checkpoint)
                best = score
    model.load_state_dict(torch.load(checkpoint, map_location=args.device))
    _, true, pred = epoch(model, test_loader, criterion, args.device)
    labels = args.output / "labels"
    labels.mkdir()
    np.save(labels / "true_labels.npy", true)
    np.save(labels / "predicted_labels.npy", pred)
    print(f"Test accuracy {accuracy_score(true, pred):.4f}, "
          f"macro-F1 {f1_score(true, pred, average='macro', zero_division=0):.4f}, "
          f"weighted-F1 {f1_score(true, pred, average='weighted', zero_division=0):.4f}")


if __name__ == "__main__":
    main()
