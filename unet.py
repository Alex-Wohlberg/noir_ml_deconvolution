"""
U-Net for image deblurring (Phase 2 baseline).

Same-resolution image-to-image: a single-channel blurry patch goes in,
a single-channel sharp patch of the SAME size comes out. The final layer's
activations ARE the output pixels -- that's how the network "generates" an image.

Structure (matches the diagram):
    encoder  -> downsample, gather context (channels grow, spatial shrinks)
    bottleneck -> widest receptive field
    decoder  -> upsample back to full resolution (channels shrink, spatial grows)
    skips    -> copy encoder detail across to the decoder so positions stay sharp
"""

import torch
import torch.nn as nn


class DoubleConv(nn.Module):
    """The repeated building block: conv -> ReLU -> conv -> ReLU.

    Two 3x3 convolutions with a nonlinearity after each. 'padding=1' keeps the
    spatial size unchanged so only the explicit down/up steps change resolution.
    """
    def __init__(self, in_ch, out_ch):
        super().__init__()
        self.block = nn.Sequential(
            nn.Conv2d(in_ch, out_ch, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(out_ch, out_ch, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
        )

    def forward(self, x):
        return self.block(x)


class UNet(nn.Module):
    def __init__(self, in_ch=1, out_ch=1, base=32):
        """
        in_ch  : input channels  (1 for single-band astronomical images)
        out_ch : output channels (1 -> one sharp grayscale image)
        base   : channel count at the first level. 32 is a small baseline;
                 64 is the classic U-Net width. Start small to train fast / overfit less.
        """
        super().__init__()

        # ---- Encoder (downsampling path) ----
        # Each enc block doubles channels; each pool halves spatial size.
        self.enc1 = DoubleConv(in_ch,   base)        # e.g. 1   -> 32
        self.enc2 = DoubleConv(base,     base * 2)    #      32  -> 64
        self.enc3 = DoubleConv(base * 2, base * 4)    #      64  -> 128
        self.pool = nn.MaxPool2d(2)                   # halves H and W

        # ---- Bottleneck (widest view) ----
        self.bottleneck = DoubleConv(base * 4, base * 8)  # 128 -> 256

        # ---- Decoder (upsampling path) ----
        # ConvTranspose2d doubles spatial size; then we concat the skip and
        # run a DoubleConv. Input channels to each dec block = upsampled + skip.
        self.up3  = nn.ConvTranspose2d(base * 8, base * 4, kernel_size=2, stride=2)
        self.dec3 = DoubleConv(base * 8, base * 4)   # (128 up + 128 skip) -> 128
        self.up2  = nn.ConvTranspose2d(base * 4, base * 2, kernel_size=2, stride=2)
        self.dec2 = DoubleConv(base * 4, base * 2)   # (64 up + 64 skip)   -> 64
        self.up1  = nn.ConvTranspose2d(base * 2, base,     kernel_size=2, stride=2)
        self.dec1 = DoubleConv(base * 2, base)       # (32 up + 32 skip)   -> 32

        # ---- Output head ----
        # 1x1 conv mapping 'base' feature channels down to out_ch image channels.
        # No activation here: these raw activations are the predicted pixels.
        self.head = nn.Conv2d(base, out_ch, kernel_size=1)

    def forward(self, x):
        # Encoder: keep each level's output to use as a skip connection later.
        s1 = self.enc1(x)              # full res,      base channels
        s2 = self.enc2(self.pool(s1))  # 1/2 res,       base*2
        s3 = self.enc3(self.pool(s2))  # 1/4 res,       base*4

        b  = self.bottleneck(self.pool(s3))  # 1/8 res,  base*8

        # Decoder: upsample, glue the matching skip on with torch.cat, conv.
        d3 = self.dec3(torch.cat([self.up3(b),  s3], dim=1))  # back to 1/4 res
        d2 = self.dec2(torch.cat([self.up2(d3), s2], dim=1))  # back to 1/2 res
        d1 = self.dec1(torch.cat([self.up1(d2), s1], dim=1))  # back to full res

        return self.head(d1)  # same H,W as input; out_ch channels


# --------------------------------------------------------------------------
# Sanity check: push a dummy batch through and confirm a same-size image
# comes out the other end. Run this in IPython with %run unet.py
# --------------------------------------------------------------------------
if __name__ == "__main__":
    model = UNet(in_ch=1, out_ch=1, base=32)

    # (batch=4, channels=1, H=64, W=64) -- pretend these are 4 blurry patches.
    dummy = torch.rand(4, 1, 64, 64)
    out = model(dummy)

    n_params = sum(p.numel() for p in model.parameters())
    print("input shape :", tuple(dummy.shape))
    print("output shape:", tuple(out.shape))
    print("same size?  :", dummy.shape == out.shape)
    print("parameters  :", f"{n_params:,}")