"""CorrNet temporal convolution, restricted to the released conv_type=2."""
import torch
from torch import nn


class TemporalConv(nn.Module):
    def __init__(self, classifier):
        super().__init__()
        modules = []
        for channels in (512, 1024):
            modules.extend([nn.Conv1d(channels, 1024, 5), nn.BatchNorm1d(1024),
                            nn.ReLU(inplace=True), nn.MaxPool1d(2)])
        self.temporal_conv = nn.Sequential(*modules)
        self.fc = classifier

    @staticmethod
    def update_lgt(lengths):
        for _ in range(2):
            lengths = (lengths - 4) // 2
        return lengths

    def forward(self, x, lengths):
        features = self.temporal_conv(x).permute(2, 0, 1)
        return features, self.fc(features), self.update_lgt(lengths)
