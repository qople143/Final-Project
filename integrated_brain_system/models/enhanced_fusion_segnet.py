import torch
import torch.nn as nn
import torch.nn.functional as F

class ChannelAttention(nn.Module):
    def __init__(self, in_planes, ratio=16):
        super(ChannelAttention, self).__init__()
        self.avg_pool = nn.AdaptiveAvgPool2d(1)
        self.max_pool = nn.AdaptiveMaxPool2d(1)
        self.fc1 = nn.Conv2d(in_planes, in_planes // ratio, 1, bias=False)
        self.relu1 = nn.ReLU()
        self.fc2 = nn.Conv2d(in_planes // ratio, in_planes, 1, bias=False)
        self.sigmoid = nn.Sigmoid()

    def forward(self, x):
        avg_out = self.fc2(self.relu1(self.fc1(self.avg_pool(x))))
        max_out = self.fc2(self.relu1(self.fc1(self.max_pool(x))))
        out = avg_out + max_out
        return self.sigmoid(out)

class EnhancedFusionSegNet(nn.Module):
    def __init__(self, in_channels=2, num_classes=1):
        super(EnhancedFusionSegNet, self).__init__()
        self.conv1 = nn.Conv2d(in_channels, 64, kernel_size=3, padding=1)
        self.ca1 = ChannelAttention(64)
        self.conv2 = nn.Conv2d(64, 128, kernel_size=3, padding=1)
        self.ca2 = ChannelAttention(128)
        self.conv3 = nn.Conv2d(128, 256, kernel_size=3, padding=1)
        self.ca3 = ChannelAttention(256)
        self.classifier = nn.Conv2d(256, num_classes, kernel_size=1)

    def forward(self, x):
        x = F.relu(self.conv1(x))
        x = self.ca1(x) * x
        x = F.relu(self.conv2(x))
        x = self.ca2(x) * x
        x = F.relu(self.conv3(x))
        x = self.ca3(x) * x
        x = self.classifier(x)
        return x
