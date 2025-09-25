import torch
import torch.nn as nn
import torch.nn.functional as F

class EEGMotorImageryNet(nn.Module):
    def __init__(self, input_size=320, num_classes=3):
        super(EEGMotorImageryNet, self).__init__()
        self.features = nn.Sequential(
            nn.Linear(input_size, 256),
            nn.ReLU(),
            nn.Dropout(0.5),
            nn.Linear(256, 128),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(128, 64),
            nn.ReLU()
        )
        self.classifier = nn.Linear(64, num_classes)

    def forward(self, x):
        x = x.view(x.size(0), -1)  # Flatten
        x = self.features(x)
        x = self.classifier(x)
        return x
