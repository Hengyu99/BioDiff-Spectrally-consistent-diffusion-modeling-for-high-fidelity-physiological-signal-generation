import torch
import torch.nn as nn
import torch.optim as optim

class Encoder(nn.Module):
    def __init__(self, input_channels, hidden_size, hidden_channels, input_length):
        super(Encoder, self).__init__()
        self.conv1 = nn.Conv1d(input_channels, hidden_channels, kernel_size=3, stride=2, padding=1)  # (N, hidden_channels, 1500)
        self.relu = nn.ReLU()
        self.conv2 = nn.Conv1d(hidden_channels, hidden_channels, kernel_size=3, stride=2, padding=1)  # (N, hidden_channels, 750)
        self.flatten = nn.Flatten()
        self.fc = nn.Linear(hidden_channels * (input_length // 4), hidden_size)  # (N, hidden_size)

    def forward(self, x):
        # x: (N, 1, 3000)
        x = self.conv1(x)  # (N, hidden_channels, 1500)
        x = self.relu(x)
        x = self.conv2(x)  # (N, hidden_channels, 750)
        x = self.relu(x)
        x = self.flatten(x)  # (N, hidden_channels * 750)
        encoded = self.fc(x)  # (N, hidden_size)
        return encoded

class Decoder(nn.Module):
    def __init__(self, hidden_size, hidden_channels, output_length):
        super(Decoder, self).__init__()
        # output_length should be same as input_length (3000)
        self.fc = nn.Linear(hidden_size, hidden_channels * (output_length // 4))  # (N, hidden_channels * 750)
        self.relu = nn.ReLU()
        self.deconv1 = nn.ConvTranspose1d(hidden_channels, hidden_channels, kernel_size=3, stride=2, padding=1, output_padding=1)  # (N, hidden_channels, 1500)
        self.deconv2 = nn.ConvTranspose1d(hidden_channels, 1, kernel_size=3, stride=2, padding=1, output_padding=1)  # (N, 1, 3000)

    def forward(self, x):
        x = self.fc(x)  # (N, hidden_channels * 750)
        x = self.relu(x)
        x = x.view(x.size(0), -1, 750)  # (N, hidden_channels, 750)
        x = self.deconv1(x)  # (N, hidden_channels, 1500)
        x = self.relu(x)
        x = self.deconv2(x)  # (N, 1, 3000)
        return x

class Autoencoder(nn.Module):
    def __init__(self, input_channels, hidden_size, hidden_channels, input_length):
        super(Autoencoder, self).__init__()
        self.encoder = Encoder(input_channels, hidden_size, hidden_channels, input_length)
        self.decoder = Decoder(hidden_size, hidden_channels, input_length)

    def forward(self, x):
        encoded = self.encoder(x)
        decoded = self.decoder(encoded)
        return decoded


