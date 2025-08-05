import torch
import torch.nn as nn
# from torchvision import models


class DoubleConv(nn.Module):
    def __init__(self, in_channels, out_channels):
        super().__init__()
        self.double_conv = nn.Sequential(
            nn.Conv2d(in_channels, out_channels, 3, padding=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(out_channels, out_channels, 3, padding=1),
            nn.ReLU(inplace=True)
        )

    def forward(self, x):
        return self.double_conv(x)


class UNet(nn.Module):
    def __init__(self, n_classes=3, text_embedding_dim=32):
        super().__init__()
        self.text_encoder = nn.Sequential(
            nn.Embedding(20, text_embedding_dim),
            nn.Linear(text_embedding_dim, 64 * 64)  # condition map
        )

        self.down1 = DoubleConv(4, 64)
        self.pool1 = nn.MaxPool2d(2)
        self.down2 = DoubleConv(64, 128)
        self.pool2 = nn.MaxPool2d(2)

        self.middle = DoubleConv(128, 256)

        self.up1 = nn.ConvTranspose2d(256, 128, 2, stride=2)
        self.conv1 = DoubleConv(256, 128)
        self.up2 = nn.ConvTranspose2d(128, 64, 2, stride=2)
        self.conv2 = DoubleConv(128, 64)

        self.out = nn.Conv2d(64, n_classes, kernel_size=1)

    def forward(self, image, color_idx):
        # Text to feature map
        cond_map = self.text_encoder(color_idx)  # [B, 64*64]
        cond_map = cond_map.view(-1, 1, 64, 64)  # [B, 1, H, W]

        x = torch.cat([image, cond_map], dim=1)  # [B, 4, H, W]

        d1 = self.down1(x)
        p1 = self.pool1(d1)
        d2 = self.down2(p1)
        p2 = self.pool2(d2)

        m = self.middle(p2)

        u1 = self.up1(m)
        c1 = self.conv1(torch.cat([u1, d2], dim=1))
        u2 = self.up2(c1)
        c2 = self.conv2(torch.cat([u2, d1], dim=1))

        return self.out(c2)
