"""Model definitions, unchanged in architecture from the original notebook."""
import torch
import torch.nn as nn


class SimpleFCN(nn.Module):
    """Three conv-BN-ReLU blocks and a 1x1 classifier, full resolution."""

    def __init__(self, in_channels: int, num_classes: int):
        super().__init__()

        def block(i, o):
            return nn.Sequential(nn.Conv2d(i, o, 3, padding=1), nn.BatchNorm2d(o), nn.ReLU(inplace=True))

        # attribute names match the original notebook so old checkpoints load
        self.block1, self.block2, self.block3 = block(in_channels, 16), block(16, 32), block(32, 64)
        self.final_conv = nn.Conv2d(64, num_classes, 1)

    def forward(self, x):
        return self.final_conv(self.block3(self.block2(self.block1(x))))


class DoubleConv(nn.Module):
    def __init__(self, i, o):
        super().__init__()
        self.double_conv = nn.Sequential(
            nn.Conv2d(i, o, 3, padding=1), nn.BatchNorm2d(o), nn.ReLU(inplace=True),
            nn.Conv2d(o, o, 3, padding=1), nn.BatchNorm2d(o), nn.ReLU(inplace=True))

    def forward(self, x):
        return self.double_conv(x)


class UNet(nn.Module):
    """Three-level U-Net (64-128-256-512), as in the original notebook."""

    def __init__(self, in_channels: int, num_classes: int):
        super().__init__()
        self.inc = DoubleConv(in_channels, 64)
        self.down1 = nn.Sequential(nn.MaxPool2d(2), DoubleConv(64, 128))
        self.down2 = nn.Sequential(nn.MaxPool2d(2), DoubleConv(128, 256))
        self.down3 = nn.Sequential(nn.MaxPool2d(2), DoubleConv(256, 512))
        self.up1, self.conv1 = nn.ConvTranspose2d(512, 256, 2, stride=2), DoubleConv(512, 256)
        self.up2, self.conv2 = nn.ConvTranspose2d(256, 128, 2, stride=2), DoubleConv(256, 128)
        self.up3, self.conv3 = nn.ConvTranspose2d(128, 64, 2, stride=2), DoubleConv(128, 64)
        self.outc = nn.Conv2d(64, num_classes, 1)

    def forward(self, x):
        x1 = self.inc(x); x2 = self.down1(x1); x3 = self.down2(x2); x4 = self.down3(x3)
        x = self.conv1(torch.cat([self.up1(x4), x3], 1))
        x = self.conv2(torch.cat([self.up2(x), x2], 1))
        x = self.conv3(torch.cat([self.up3(x), x1], 1))
        return self.outc(x)


MODELS = {"fcn": SimpleFCN, "unet": UNet}
