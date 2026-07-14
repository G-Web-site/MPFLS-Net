

from __future__ import annotations

import torch
import torch.nn as nn


class BasicConvBNReLU(nn.Module):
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
        self.conv = nn.Conv2d(in_channels, out_channels, kernel_size, stride=stride, padding=padding, bias=bias)
        self.bn = nn.BatchNorm2d(out_channels, eps=bn_eps, momentum=bn_momentum)
        self.relu = nn.ReLU(inplace=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.relu(self.bn(self.conv(x)))


class InceptionA(nn.Module):
    """Inception-v3 A-style block: 1x1, 5x5, double-3x3, pool projection."""

    def __init__(
        self,
        in_channels: int,
        b1: int = 16,
        b5_reduce: int = 12,
        b5: int = 16,
        b3_reduce: int = 16,
        b3: int = 24,
        pool_proj: int = 16,
        bn_momentum: float = 0.002,
        bn_eps: float = 1e-3,
    ) -> None:
        super().__init__()
        self.branch1 = BasicConvBNReLU(in_channels, b1, 1, bn_momentum=bn_momentum, bn_eps=bn_eps)
        self.branch5 = nn.Sequential(
            BasicConvBNReLU(in_channels, b5_reduce, 1, bn_momentum=bn_momentum, bn_eps=bn_eps),
            BasicConvBNReLU(b5_reduce, b5, 5, padding=2, bn_momentum=bn_momentum, bn_eps=bn_eps),
        )
        self.branch3dbl = nn.Sequential(
            BasicConvBNReLU(in_channels, b3_reduce, 1, bn_momentum=bn_momentum, bn_eps=bn_eps),
            BasicConvBNReLU(b3_reduce, b3, 3, padding=1, bn_momentum=bn_momentum, bn_eps=bn_eps),
            BasicConvBNReLU(b3, b3, 3, padding=1, bn_momentum=bn_momentum, bn_eps=bn_eps),
        )
        self.branch_pool = nn.Sequential(
            nn.AvgPool2d(3, stride=1, padding=1),
            BasicConvBNReLU(in_channels, pool_proj, 1, bn_momentum=bn_momentum, bn_eps=bn_eps),
        )
        self.out_channels = b1 + b5 + b3 + pool_proj

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return torch.cat([self.branch1(x), self.branch5(x), self.branch3dbl(x), self.branch_pool(x)], dim=1)


class ReductionA(nn.Module):
    """Compact Inception-v3 Reduction-A style block."""

    def __init__(self, in_channels: int, bn_momentum: float = 0.002, bn_eps: float = 1e-3) -> None:
        super().__init__()
        self.branch3 = BasicConvBNReLU(in_channels, 64, 3, stride=2, padding=1, bn_momentum=bn_momentum, bn_eps=bn_eps)
        self.branch3dbl = nn.Sequential(
            BasicConvBNReLU(in_channels, 32, 1, bn_momentum=bn_momentum, bn_eps=bn_eps),
            BasicConvBNReLU(32, 40, 3, padding=1, bn_momentum=bn_momentum, bn_eps=bn_eps),
            BasicConvBNReLU(40, 48, 3, stride=2, padding=1, bn_momentum=bn_momentum, bn_eps=bn_eps),
        )
        self.branch_pool = nn.MaxPool2d(3, stride=2, padding=1)
        self.out_channels = 64 + 48 + in_channels

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return torch.cat([self.branch3(x), self.branch3dbl(x), self.branch_pool(x)], dim=1)


class InceptionB(nn.Module):
    """Compact Inception-v3 B-style block with 1x7 and 7x1 factorization."""

    def __init__(self, in_channels: int, c7: int = 48, bn_momentum: float = 0.002, bn_eps: float = 1e-3) -> None:
        super().__init__()
        self.branch1 = BasicConvBNReLU(in_channels, 64, 1, bn_momentum=bn_momentum, bn_eps=bn_eps)
        self.branch7 = nn.Sequential(
            BasicConvBNReLU(in_channels, c7, 1, bn_momentum=bn_momentum, bn_eps=bn_eps),
            BasicConvBNReLU(c7, c7, (1, 7), padding=(0, 3), bn_momentum=bn_momentum, bn_eps=bn_eps),
            BasicConvBNReLU(c7, 64, (7, 1), padding=(3, 0), bn_momentum=bn_momentum, bn_eps=bn_eps),
        )
        self.branch7dbl = nn.Sequential(
            BasicConvBNReLU(in_channels, c7, 1, bn_momentum=bn_momentum, bn_eps=bn_eps),
            BasicConvBNReLU(c7, c7, (7, 1), padding=(3, 0), bn_momentum=bn_momentum, bn_eps=bn_eps),
            BasicConvBNReLU(c7, c7, (1, 7), padding=(0, 3), bn_momentum=bn_momentum, bn_eps=bn_eps),
            BasicConvBNReLU(c7, 64, (7, 1), padding=(3, 0), bn_momentum=bn_momentum, bn_eps=bn_eps),
        )
        self.branch_pool = nn.Sequential(
            nn.AvgPool2d(3, stride=1, padding=1),
            BasicConvBNReLU(in_channels, 64, 1, bn_momentum=bn_momentum, bn_eps=bn_eps),
        )
        self.out_channels = 256

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return torch.cat([self.branch1(x), self.branch7(x), self.branch7dbl(x), self.branch_pool(x)], dim=1)


class ReductionB(nn.Module):
    """Compact Inception-v3 Reduction-B style block."""

    def __init__(self, in_channels: int, bn_momentum: float = 0.002, bn_eps: float = 1e-3) -> None:
        super().__init__()
        self.branch3 = nn.Sequential(
            BasicConvBNReLU(in_channels, 64, 1, bn_momentum=bn_momentum, bn_eps=bn_eps),
            BasicConvBNReLU(64, 96, 3, stride=2, padding=1, bn_momentum=bn_momentum, bn_eps=bn_eps),
        )
        self.branch7 = nn.Sequential(
            BasicConvBNReLU(in_channels, 64, 1, bn_momentum=bn_momentum, bn_eps=bn_eps),
            BasicConvBNReLU(64, 64, (1, 7), padding=(0, 3), bn_momentum=bn_momentum, bn_eps=bn_eps),
            BasicConvBNReLU(64, 80, (7, 1), padding=(3, 0), bn_momentum=bn_momentum, bn_eps=bn_eps),
            BasicConvBNReLU(80, 96, 3, stride=2, padding=1, bn_momentum=bn_momentum, bn_eps=bn_eps),
        )
        self.branch_pool = nn.MaxPool2d(3, stride=2, padding=1)
        self.out_channels = 96 + 96 + in_channels

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return torch.cat([self.branch3(x), self.branch7(x), self.branch_pool(x)], dim=1)


class InceptionC(nn.Module):
    """Compact Inception-v3 C-style block with split 1x3 and 3x1 branches."""

    def __init__(self, in_channels: int, bn_momentum: float = 0.002, bn_eps: float = 1e-3) -> None:
        super().__init__()
        self.branch1 = BasicConvBNReLU(in_channels, 96, 1, bn_momentum=bn_momentum, bn_eps=bn_eps)

        self.branch3_reduce = BasicConvBNReLU(in_channels, 96, 1, bn_momentum=bn_momentum, bn_eps=bn_eps)
        self.branch3_1 = BasicConvBNReLU(96, 96, (1, 3), padding=(0, 1), bn_momentum=bn_momentum, bn_eps=bn_eps)
        self.branch3_2 = BasicConvBNReLU(96, 96, (3, 1), padding=(1, 0), bn_momentum=bn_momentum, bn_eps=bn_eps)

        self.branch3dbl = nn.Sequential(
            BasicConvBNReLU(in_channels, 112, 1, bn_momentum=bn_momentum, bn_eps=bn_eps),
            BasicConvBNReLU(112, 96, 3, padding=1, bn_momentum=bn_momentum, bn_eps=bn_eps),
        )
        self.branch3dbl_1 = BasicConvBNReLU(96, 96, (1, 3), padding=(0, 1), bn_momentum=bn_momentum, bn_eps=bn_eps)
        self.branch3dbl_2 = BasicConvBNReLU(96, 96, (3, 1), padding=(1, 0), bn_momentum=bn_momentum, bn_eps=bn_eps)

        self.branch_pool = nn.Sequential(
            nn.AvgPool2d(3, stride=1, padding=1),
            BasicConvBNReLU(in_channels, 64, 1, bn_momentum=bn_momentum, bn_eps=bn_eps),
        )
        self.out_channels = 96 + 192 + 192 + 64

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        branch1 = self.branch1(x)
        branch3 = self.branch3_reduce(x)
        branch3 = torch.cat([self.branch3_1(branch3), self.branch3_2(branch3)], dim=1)
        branch3dbl = self.branch3dbl(x)
        branch3dbl = torch.cat([self.branch3dbl_1(branch3dbl), self.branch3dbl_2(branch3dbl)], dim=1)
        branch_pool = self.branch_pool(x)
        return torch.cat([branch1, branch3, branch3dbl, branch_pool], dim=1)


class InceptionV3(nn.Module):
    def __init__(
        self,
        in_channels: int = 2,
        num_classes: int = 2,
        dropout: float = 0.2,
        bn_momentum: float = 0.002,
        bn_eps: float = 1e-3,
    ) -> None:
        super().__init__()
        self.stem = nn.Sequential(
            BasicConvBNReLU(in_channels, 16, 3, stride=2, padding=1, bn_momentum=bn_momentum, bn_eps=bn_eps),
            BasicConvBNReLU(16, 16, 3, padding=1, bn_momentum=bn_momentum, bn_eps=bn_eps),
            BasicConvBNReLU(16, 32, 3, padding=1, bn_momentum=bn_momentum, bn_eps=bn_eps),
            nn.MaxPool2d(3, stride=2, padding=1),
            BasicConvBNReLU(32, 48, 1, bn_momentum=bn_momentum, bn_eps=bn_eps),
            BasicConvBNReLU(48, 64, 3, padding=1, bn_momentum=bn_momentum, bn_eps=bn_eps),
            nn.MaxPool2d(3, stride=2, padding=1),
        )

        self.inception_a1 = InceptionA(64, pool_proj=16, bn_momentum=bn_momentum, bn_eps=bn_eps)    # 72
        self.inception_a2 = InceptionA(72, pool_proj=24, bn_momentum=bn_momentum, bn_eps=bn_eps)    # 80
        self.reduction_a = ReductionA(80, bn_momentum=bn_momentum, bn_eps=bn_eps)                   # 192

        self.inception_b1 = InceptionB(192, c7=48, bn_momentum=bn_momentum, bn_eps=bn_eps)          # 256
        self.inception_b2 = InceptionB(256, c7=64, bn_momentum=bn_momentum, bn_eps=bn_eps)          # 256
        self.reduction_b = ReductionB(256, bn_momentum=bn_momentum, bn_eps=bn_eps)                  # 448

        self.inception_c1 = InceptionC(448, bn_momentum=bn_momentum, bn_eps=bn_eps)                 # 544
        self.inception_c2 = InceptionC(544, bn_momentum=bn_momentum, bn_eps=bn_eps)                 # 544

        self.avgpool = nn.AdaptiveAvgPool2d((1, 1))
        self.dropout = nn.Dropout(p=dropout)
        self.linear = nn.Linear(544, num_classes)
        self.initialize_xavier()

    def initialize_xavier(self) -> None:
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
        x = self.stem(x)
        x = self.inception_a1(x)
        x = self.inception_a2(x)
        x = self.reduction_a(x)
        x = self.inception_b1(x)
        x = self.inception_b2(x)
        x = self.reduction_b(x)
        x = self.inception_c1(x)
        x = self.inception_c2(x)
        return x

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.forward_features(x)
        x = self.avgpool(x)
        x = torch.flatten(x, 1)
        x = self.dropout(x)
        return self.linear(x)


if __name__ == "__main__":
    model = InceptionV3(in_channels=2, num_classes=2, dropout=0.2)
    x = torch.randn(1, 2, 128, 128)
    y = model(x)
    print(model.__class__.__name__)
    print("Input :", tuple(x.shape))
    print("Output:", tuple(y.shape))
