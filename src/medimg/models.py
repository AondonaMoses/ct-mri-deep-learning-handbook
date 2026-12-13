"""Compact 2D/3D networks for medical images."""

from __future__ import annotations

import torch
from torch import nn


def _layers(dims):
    if dims == 2:
        return nn.Conv2d, nn.InstanceNorm2d, nn.ConvTranspose2d, nn.MaxPool2d
    if dims == 3:
        return nn.Conv3d, nn.InstanceNorm3d, nn.ConvTranspose3d, nn.MaxPool3d
    raise ValueError("dims must be 2 or 3")


class ConvBlock(nn.Module):
    def __init__(self, dims, in_ch, out_ch, dropout=0.0):
        super().__init__()
        conv, norm, _, _ = _layers(dims)
        self.block = nn.Sequential(
            conv(in_ch, out_ch, 3, padding=1, bias=False), norm(out_ch, affine=True), nn.LeakyReLU(0.01, inplace=True),
            nn.Dropout(dropout) if dropout else nn.Identity(),
            conv(out_ch, out_ch, 3, padding=1, bias=False), norm(out_ch, affine=True), nn.LeakyReLU(0.01, inplace=True),
        )

    def forward(self, x):
        return self.block(x)


class UNet(nn.Module):
    """U-Net with a configurable number of levels for 2D or 3D inputs."""

    def __init__(self, in_channels=1, out_channels=2, dims=3, features=(16, 32, 64, 128), dropout=0.0):
        super().__init__()
        _, _, up, pool = _layers(dims)
        self.encoders = nn.ModuleList()
        ch = in_channels
        for f in features:
            self.encoders.append(ConvBlock(dims, ch, f, dropout))
            ch = f
        self.pool = pool(2)
        self.ups = nn.ModuleList()
        self.decoders = nn.ModuleList()
        for f in reversed(features[:-1]):
            self.ups.append(up(ch, f, 2, stride=2))
            self.decoders.append(ConvBlock(dims, 2 * f, f, dropout))
            ch = f
        conv, _, _, _ = _layers(dims)
        self.head = conv(ch, out_channels, 1)
        self.depth = len(features) - 1

    def forward(self, x):
        skips = []
        for i, enc in enumerate(self.encoders):
            x = enc(x)
            if i < self.depth:
                skips.append(x)
                x = self.pool(x)
        for up, dec, skip in zip(self.ups, self.decoders, reversed(skips)):
            x = dec(torch.cat([up(x), skip], dim=1))
        return self.head(x)

    def encoder_parameters(self):
        return self.encoders.parameters()


class SmallCNN(nn.Module):
    """A small 2D classifier that trains on a CPU in minutes."""

    def __init__(self, in_channels=1, n_classes=2, width=16):
        super().__init__()
        layers, ch = [], in_channels
        for i in range(4):
            out = width * 2**i
            layers += [nn.Conv2d(ch, out, 3, padding=1, bias=False), nn.BatchNorm2d(out), nn.ReLU(inplace=True), nn.MaxPool2d(2)]
            ch = out
        self.features = nn.Sequential(*layers)
        self.classifier = nn.Sequential(nn.AdaptiveAvgPool2d(1), nn.Flatten(), nn.Dropout(0.2), nn.Linear(ch, n_classes))

    def forward(self, x):
        return self.classifier(self.features(x))


def resnet18_for_medical(in_channels=1, n_classes=2, pretrained=True):
    """ImageNet ResNet-18 adapted to grey-scale inputs and a new class count.

    For one input channel the pretrained RGB filters are summed, which keeps
    the response to a grey image equal to the response to its RGB copy.
    """
    from torchvision.models import ResNet18_Weights, resnet18

    model = resnet18(weights=ResNet18_Weights.IMAGENET1K_V1 if pretrained else None)
    if in_channels != 3:
        old = model.conv1
        new = nn.Conv2d(in_channels, 64, kernel_size=7, stride=2, padding=3, bias=False)
        with torch.no_grad():
            if in_channels == 1:
                new.weight.copy_(old.weight.sum(dim=1, keepdim=True))
            else:
                new.weight.copy_(old.weight.mean(dim=1, keepdim=True).repeat(1, in_channels, 1, 1))
        model.conv1 = new
    model.fc = nn.Linear(model.fc.in_features, n_classes)
    return model


def set_trainable(module, trainable):
    for p in module.parameters():
        p.requires_grad = trainable


def count_parameters(model, trainable_only=False):
    return sum(p.numel() for p in model.parameters() if p.requires_grad or not trainable_only)
