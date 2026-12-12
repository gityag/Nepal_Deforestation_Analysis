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


class SiameseUNet(nn.Module):
    """Bi-temporal U-Net: one shared encoder per date, fused at every scale.

    Input channels: [date A bands | date B bands | extra (e.g. elevation, slope)].
    Each date is encoded with the extra layers appended; at each scale the two
    feature maps and their absolute difference are fused by a 1x1 conv, so the
    decoder sees what changed as well as what is there.
    """

    def __init__(self, in_channels: int = 14, num_classes: int = 5, bands_per_date: int = 6,
                 widths=(32, 64, 128, 256)):
        super().__init__()
        self.k = bands_per_date
        self.n_extra = in_channels - 2 * bands_per_date
        c_in = bands_per_date + self.n_extra
        w = widths
        self.enc = nn.ModuleList([DoubleConv(c_in, w[0])] + [nn.Sequential(nn.MaxPool2d(2), DoubleConv(w[i - 1], w[i]))
                                                          for i in range(1, len(w))])
        self.fuse = nn.ModuleList([nn.Sequential(nn.Conv2d(3 * c, c, 1), nn.BatchNorm2d(c), nn.ReLU(inplace=True)) for c in w])
        self.up = nn.ModuleList([nn.ConvTranspose2d(w[i], w[i - 1], 2, stride=2) for i in range(len(w) - 1, 0, -1)])
        self.dec = nn.ModuleList([DoubleConv(2 * w[i - 1], w[i - 1]) for i in range(len(w) - 1, 0, -1)])
        self.outc = nn.Conv2d(w[0], num_classes, 1)

    def _encode(self, x):
        feats = []
        for layer in self.enc:
            x = layer(x); feats.append(x)
        return feats

    def forward(self, x):
        extra = x[:, 2 * self.k:]
        fa = self._encode(torch.cat([x[:, :self.k], extra], 1))
        fb = self._encode(torch.cat([x[:, self.k:2 * self.k], extra], 1))
        fused = [f(torch.cat([a, b, (a - b).abs()], 1)) for f, a, b in zip(self.fuse, fa, fb)]
        y = fused[-1]
        for up, dec, skip in zip(self.up, self.dec, reversed(fused[:-1])):
            y = dec(torch.cat([up(y), skip], 1))
        return self.outc(y)


MODELS = {"fcn": SimpleFCN, "unet": UNet, "siamese_unet": SiameseUNet}
