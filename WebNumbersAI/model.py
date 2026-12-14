import torch
from torch import nn


class NumberCRNN(nn.Module):
    """CNN + BiLSTM + CTC classifier for digit sequences (0-9 + blank)."""

    def __init__(self, hidden=128):
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(1, 32, 3, padding=1), nn.ReLU(inplace=True),
            nn.MaxPool2d(2, 2),
            nn.Conv2d(32, 64, 3, padding=1), nn.ReLU(inplace=True),
            nn.MaxPool2d(2, 2),
            nn.Conv2d(64, 128, 3, padding=1), nn.ReLU(inplace=True),
            nn.Conv2d(128, 128, 3, padding=1), nn.ReLU(inplace=True),
        )
        self.rnn = nn.LSTM(128, hidden, bidirectional=True, batch_first=True)
        self.classifier = nn.Linear(hidden * 2, 11)

    def forward(self, x):
        x = self.features(x)
        x = x.mean(dim=2).transpose(1, 2)
        x, _ = self.rnn(x)
        return self.classifier(x)
