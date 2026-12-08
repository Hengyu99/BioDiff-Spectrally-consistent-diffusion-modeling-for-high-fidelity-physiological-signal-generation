"""Single-channel model from DTS/分类病理/EEGNet.ipynb."""
import torch.nn as nn


class EEGNetForSignal(nn.Module):
    """
    EEGNet 适配单通道生理信号（ECG/EEG）
    支持动态序列长度
    """
    def __init__(self, time_points=300, classes=5, temp_kernel=32,
                 f1=16, f2=32, d=2, pk1=8, pk2=16, dropout_rate=0.5):
        super(EEGNetForSignal, self).__init__()

        chans = 1  # 单通道

        # 计算 FC 层输入维度
        self.time_points = time_points
        # 经过两次 AvgPool: time_points -> time_points//pk1 -> time_points//(pk1*pk2)
        self.linear_size = (time_points // (pk1 * pk2)) * f2

        # Block 1: 时间卷积
        self.block1 = nn.Sequential(
            nn.Conv2d(1, f1, (1, min(temp_kernel, time_points)),
                      padding='same', bias=False),
            nn.BatchNorm2d(f1),
        )

        # Block 2: 深度卷积
        self.block2 = nn.Sequential(
            nn.Conv2d(f1, d * f1, (chans, 1), groups=f1, bias=False),
            nn.BatchNorm2d(d * f1),
            nn.ELU(),
            nn.AvgPool2d((1, min(pk1, time_points // 2))),
            nn.Dropout(dropout_rate)
        )

        # Block 3: 可分离卷积
        self.block3 = nn.Sequential(
            nn.Conv2d(d * f1, f2, (1, 16), groups=f2, bias=False, padding='same'),
            nn.Conv2d(f2, f2, kernel_size=1, bias=False),
            nn.BatchNorm2d(f2),
            nn.ELU(),
            nn.AvgPool2d((1, min(pk2, time_points // 4))),
            nn.Dropout(dropout_rate)
        )

        self.flatten = nn.Flatten()
        self.fc = nn.Linear(self.linear_size, classes)

    def forward(self, x):
        # 输入: (batch, 1, time_points) -> (batch, 1, 1, time_points)
        if x.dim() == 3:
            x = x.unsqueeze(2)

        x = self.block1(x)
        x = self.block2(x)
        x = self.block3(x)
        x = self.flatten(x)
        x = self.fc(x)
        return x
