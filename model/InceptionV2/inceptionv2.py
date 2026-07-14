 # -*- coding: utf-8 -*-
"""
M-NET paper-aligned InceptionV2 classifier.

This implementation follows the architecture information visible in the M-NET paper:
    conv_7x7/2 -> maxpool_3x3/2 -> conv_3x3/1 -> maxpool_3x3/2
    -> inception(3a) -> inception(3b) -> inception(3c reduction)
    -> inception(4a) -> inception(4b) -> inception(4e reduction)
    -> inception(5a) -> inception(5b)
    -> average pool -> dropout -> linear -> softmax/logits

Important note:
The paper states that the exact InceptionV2 architecture is provided in its supplementary
Table S1. If you have Table S1, replace the channel numbers below with the table values.
The ordering, block types, BN after each convolution, Xavier initialization, dropout,
and 2-class logits follow the paper-described modeling logic.
"""

from __future__ import annotations

import torch
import torch.nn as nn


class BasicConvBNReLU(nn.Module):
    """Conv2d + BatchNorm2d + ReLU, matching the paper's conv-BN design."""

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        kernel_size,
        stride=1,
        padding=0,
        bias: bool = False,
        bn_momentum: float = 0.002,
        bn_eps: float = 1e-3,
    ) -> None:
        super().__init__()
        self.conv = nn.Conv2d(
            in_channels,
            out_channels,
            kernel_size=kernel_size,
            stride=stride,
            padding=padding,
            bias=bias,
        )
        self.bn = nn.BatchNorm2d(out_channels, eps=bn_eps, momentum=bn_momentum)
        self.relu = nn.ReLU(inplace=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.relu(self.bn(self.conv(x)))


class InceptionV2Module(nn.Module):
    """
    Inception-v2 style module.

    Branches:
        1) 1x1
        2) 1x1 -> 3x3
        3) 1x1 -> 3x3 -> 3x3  (factorized larger receptive field)
        4) avgpool -> 1x1
    """

    def __init__(
        self,
        in_channels: int,
        b1: int,
        b2_reduce: int,
        b2: int,
        b3_reduce: int,
        b3: int,
        pool_proj: int,
        bn_momentum: float = 0.002,
        bn_eps: float = 1e-3,
    ) -> None:
        super().__init__()
        self.branch1 = BasicConvBNReLU(
            in_channels, b1, kernel_size=1, bn_momentum=bn_momentum, bn_eps=bn_eps
        )
        self.branch2 = nn.Sequential(
            BasicConvBNReLU(
                in_channels, b2_reduce, kernel_size=1,
                bn_momentum=bn_momentum, bn_eps=bn_eps,
            ),
            BasicConvBNReLU(
                b2_reduce, b2, kernel_size=3, padding=1,
                bn_momentum=bn_momentum, bn_eps=bn_eps,
            ),
        )
        self.branch3 = nn.Sequential(
            BasicConvBNReLU(
                in_channels, b3_reduce, kernel_size=1,
                bn_momentum=bn_momentum, bn_eps=bn_eps,
            ),
            BasicConvBNReLU(
                b3_reduce, b3, kernel_size=3, padding=1,
                bn_momentum=bn_momentum, bn_eps=bn_eps,
            ),
            BasicConvBNReLU(
                b3, b3, kernel_size=3, padding=1,
                bn_momentum=bn_momentum, bn_eps=bn_eps,
            ),
        )
        self.branch4 = nn.Sequential(
            nn.AvgPool2d(kernel_size=3, stride=1, padding=1),
            BasicConvBNReLU(
                in_channels, pool_proj, kernel_size=1,
                bn_momentum=bn_momentum, bn_eps=bn_eps,
            ),
        )
        self.out_channels = b1 + b2 + b3 + pool_proj

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return torch.cat(
            [self.branch1(x), self.branch2(x), self.branch3(x), self.branch4(x)],
            dim=1,
        )


class ReductionV2Module(nn.Module):
    """
    Inception-v2 style spatial reduction module.

    Branches:
        1) 3x3 stride 2
        2) 1x1 -> 3x3 -> 3x3 stride 2
        3) maxpool stride 2
    """

    def __init__(
        self,
        in_channels: int,
        b1: int,
        b2_reduce: int,
        b2: int,
        bn_momentum: float = 0.002,
        bn_eps: float = 1e-3,
    ) -> None:
        super().__init__()
        self.branch1 = BasicConvBNReLU(
            in_channels, b1, kernel_size=3, stride=2, padding=1,
            bn_momentum=bn_momentum, bn_eps=bn_eps,
        )
        self.branch2 = nn.Sequential(
            BasicConvBNReLU(
                in_channels, b2_reduce, kernel_size=1,
                bn_momentum=bn_momentum, bn_eps=bn_eps,
            ),
            BasicConvBNReLU(
                b2_reduce, b2, kernel_size=3, padding=1,
                bn_momentum=bn_momentum, bn_eps=bn_eps,
            ),
            BasicConvBNReLU(
                b2, b2, kernel_size=3, stride=2, padding=1,
                bn_momentum=bn_momentum, bn_eps=bn_eps,
            ),
        )
        self.branch3 = nn.MaxPool2d(kernel_size=3, stride=2, padding=1)
        self.out_channels = b1 + b2 + in_channels

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return torch.cat([self.branch1(x), self.branch2(x), self.branch3(x)], dim=1)


class InceptionV2(nn.Module):
    """
    M-NET InceptionV2 classifier for patient feature images.

    Expected input:
        channel-first tensor: [batch, 2, H, H]

    Output:
        logits: [batch, 2]
    """

    def __init__(
        self,
        in_channels: int = 2,
        num_classes: int = 2,
        dropout: float = 0.2,
        bn_momentum: float = 0.002,  # PyTorch momentum = 1 - TensorFlow decay; paper BN momentum/decay 0.998
        bn_eps: float = 1e-3,
    ) -> None:
        super().__init__()

        # Stem following the paper figure: convolution_7x7/2, maxpool_3x3/2,
        # convolution_3x3/1, maxpool_3x3/2.
        self.conv_7x7_2 = BasicConvBNReLU(
            in_channels, 64, kernel_size=7, stride=2, padding=3,
            bn_momentum=bn_momentum, bn_eps=bn_eps,
        )
        self.maxpool_3x3_2_a = nn.MaxPool2d(kernel_size=3, stride=2, padding=1)
        self.conv_3x3_1 = BasicConvBNReLU(
            64, 192, kernel_size=3, stride=1, padding=1,
            bn_momentum=bn_momentum, bn_eps=bn_eps,
        )
        self.maxpool_3x3_2_b = nn.MaxPool2d(kernel_size=3, stride=2, padding=1)

        # Inception blocks with names matching the paper figure.
        self.inception_3a = InceptionV2Module(
            192, b1=64, b2_reduce=64, b2=64, b3_reduce=64, b3=96, pool_proj=32,
            bn_momentum=bn_momentum, bn_eps=bn_eps,
        )  # 256
        self.inception_3b = InceptionV2Module(
            256, b1=64, b2_reduce=64, b2=96, b3_reduce=64, b3=96, pool_proj=64,
            bn_momentum=bn_momentum, bn_eps=bn_eps,
        )  # 320
        self.inception_3c = ReductionV2Module(
            320, b1=160, b2_reduce=64, b2=96,
            bn_momentum=bn_momentum, bn_eps=bn_eps,
        )  # 576

        self.inception_4a = InceptionV2Module(
            576, b1=224, b2_reduce=64, b2=96, b3_reduce=96, b3=128, pool_proj=128,
            bn_momentum=bn_momentum, bn_eps=bn_eps,
        )  # 576
        self.inception_4b = InceptionV2Module(
            576, b1=192, b2_reduce=96, b2=128, b3_reduce=96, b3=128, pool_proj=128,
            bn_momentum=bn_momentum, bn_eps=bn_eps,
        )  # 576
        self.inception_4e = ReductionV2Module(
            576, b1=192, b2_reduce=128, b2=128,
            bn_momentum=bn_momentum, bn_eps=bn_eps,
        )  # 896

        self.inception_5a = InceptionV2Module(
            896, b1=352, b2_reduce=192, b2=320, b3_reduce=160, b3=224, pool_proj=128,
            bn_momentum=bn_momentum, bn_eps=bn_eps,
        )  # 1024
        self.inception_5b = InceptionV2Module(
            1024, b1=352, b2_reduce=192, b2=320, b3_reduce=160, b3=224, pool_proj=128,
            bn_momentum=bn_momentum, bn_eps=bn_eps,
        )  # 1024

        self.avgpool = nn.AdaptiveAvgPool2d((1, 1))
        self.dropout = nn.Dropout(p=dropout)
        self.linear = nn.Linear(1024, num_classes)

        self.initialize_xavier()

    def initialize_xavier(self) -> None:
        """Xavier initialization, consistent with the paper's initialization description."""
        for module in self.modules():
            if isinstance(module, nn.Conv2d):
                nn.init.xavier_uniform_(module.weight)
                if module.bias is not None:
                    nn.init.zeros_(module.bias)
            elif isinstance(module, nn.Linear):
                nn.init.xavier_uniform_(module.weight)
                nn.init.zeros_(module.bias)
            elif isinstance(module, nn.BatchNorm2d):
                nn.init.ones_(module.weight)
                nn.init.zeros_(module.bias)

    def forward_features(self, x: torch.Tensor) -> torch.Tensor:
        x = self.conv_7x7_2(x)
        x = self.maxpool_3x3_2_a(x)
        x = self.conv_3x3_1(x)
        x = self.maxpool_3x3_2_b(x)

        x = self.inception_3a(x)
        x = self.inception_3b(x)
        x = self.inception_3c(x)
        x = self.inception_4a(x)
        x = self.inception_4b(x)
        x = self.inception_4e(x)
        x = self.inception_5a(x)
        x = self.inception_5b(x)
        return x

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.forward_features(x)
        x = self.avgpool(x)
        x = torch.flatten(x, 1)
        x = self.dropout(x)
        return self.linear(x)


if __name__ == "__main__":
    model = InceptionV2(in_channels=2, num_classes=2, dropout=0.2)
    x = torch.randn(2, 2, 128, 128)
    y = model(x)
    print(model.__class__.__name__)
    print("Input :", tuple(x.shape))
    print("Output:", tuple(y.shape))
