"""Model architectures aligned with the three models in Project 5 notebook.

CNN has exactly the classroom layer shapes. VGG19 and ResNet18 keep ImageNet
feature weights by summing the RGB convolution filters for grayscale input.
"""
from __future__ import annotations

import torch
from torch import nn
from torchvision import models


class SteelDefectCNN(nn.Module):
    def __init__(self, num_classes: int = 6):
        super().__init__()
        self.conv1 = nn.Sequential(nn.Conv2d(1, 32, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2, 2))
        self.conv2 = nn.Sequential(nn.Conv2d(32, 64, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2, 2))
        self.conv3 = nn.Sequential(nn.Conv2d(64, 128, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2, 2))
        self.fc = nn.Sequential(nn.Flatten(), nn.Linear(128 * 28 * 28, 256), nn.ReLU(),
                                nn.Dropout(0.5), nn.Linear(256, num_classes))

    def forward(self, x):
        return self.fc(self.conv3(self.conv2(self.conv1(x))))


def rgb_to_gray_conv(conv: nn.Conv2d) -> nn.Conv2d:
    gray = nn.Conv2d(1, conv.out_channels, kernel_size=conv.kernel_size,
                     stride=conv.stride, padding=conv.padding, dilation=conv.dilation,
                     bias=(conv.bias is not None))
    with torch.no_grad():
        gray.weight.copy_(conv.weight.sum(dim=1, keepdim=True))
        if conv.bias is not None:
            gray.bias.copy_(conv.bias)
    return gray


def build_model(architecture: str, num_classes: int = 6,
                pretrained_state: dict | None = None) -> nn.Module:
    if architecture == "cnn":
        return SteelDefectCNN(num_classes)
    if architecture == "resnet18":
        network = models.resnet18(weights=None)
        if pretrained_state is not None:
            network.load_state_dict(pretrained_state, strict=True)
        network.conv1 = rgb_to_gray_conv(network.conv1) if pretrained_state is not None else nn.Conv2d(
            1, 64, 7, stride=2, padding=3, bias=False)
        network.fc = nn.Linear(network.fc.in_features, num_classes)
        return network
    if architecture == "vgg19":
        network = models.vgg19(weights=None)
        if pretrained_state is not None:
            network.load_state_dict(pretrained_state, strict=True)
        network.features[0] = rgb_to_gray_conv(network.features[0]) if pretrained_state is not None else nn.Conv2d(
            1, 64, 3, padding=1)
        input_features = network.classifier[0].in_features
        network.classifier = nn.Sequential(nn.Linear(input_features, 512), nn.ReLU(), nn.Dropout(0.5),
                                           nn.Linear(512, num_classes))
        return network
    raise ValueError(f"Unsupported model architecture: {architecture}")
