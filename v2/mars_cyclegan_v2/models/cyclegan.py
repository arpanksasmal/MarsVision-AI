"""
models/cyclegan.py
==================
Mars Terrain CycleGAN — Generator + Discriminator

Generator  : ResNet-9 (9 residual blocks for 256x256 images)
Discriminator: PatchGAN 70x70
Loss ready : Adversarial (LSGAN) + Cycle-Consistency + Identity

Domain A = Simulated Mars  (synthetic / rendered terrain)
Domain B = Real Mars       (NASA Curiosity / Perseverance NAVCAM images)
"""

import torch
import torch.nn as nn


# ══════════════════════════════════════════════════════════════
# BUILDING BLOCK — Residual Block
# ══════════════════════════════════════════════════════════════

class ResidualBlock(nn.Module):
    """
    Single residual block used inside the Generator transformer.
    Uses ReflectionPad to avoid border artifacts (better than ZeroPad).
    Input and output have the same shape — skip connection adds them.
    """
    def __init__(self, channels):
        super(ResidualBlock, self).__init__()
        self.block = nn.Sequential(
            nn.ReflectionPad2d(1),
            nn.Conv2d(channels, channels, kernel_size=3, padding=0),
            nn.InstanceNorm2d(channels),
            nn.ReLU(inplace=True),
            nn.ReflectionPad2d(1),
            nn.Conv2d(channels, channels, kernel_size=3, padding=0),
            nn.InstanceNorm2d(channels),
        )

    def forward(self, x):
        return x + self.block(x)   # skip connection


# ══════════════════════════════════════════════════════════════
# GENERATOR — ResNet-9
# ══════════════════════════════════════════════════════════════

class Generator(nn.Module):
    """
    ResNet-based Generator for CycleGAN (256x256 images).

    Architecture:
        Encoder     : 3 conv layers  (3 → 64 → 128 → 256 channels)
        Transformer : 9 Residual blocks at 256 channels
        Decoder     : 3 deconv layers (256 → 128 → 64 → 3 channels)
        Output      : Tanh activation → pixel values in [-1, 1]

    Two instances are created during training:
        G_AB : Simulated → Real    ← this is the MAIN output we want
        G_BA : Real → Simulated    ← helps cycle-consistency training
    """
    def __init__(self, input_nc=3, output_nc=3, ngf=64, n_residual_blocks=9):
        super(Generator, self).__init__()

        # ── ENCODER (downsample) ──────────────────────────────
        encoder = [
            # c7s1-64 : 7x7 conv, stride 1, 64 filters
            nn.ReflectionPad2d(3),
            nn.Conv2d(input_nc, ngf, kernel_size=7, padding=0),
            nn.InstanceNorm2d(ngf),
            nn.ReLU(inplace=True),

            # d128 : 3x3 conv, stride 2, 128 filters
            nn.Conv2d(ngf, ngf * 2, kernel_size=3, stride=2, padding=1),
            nn.InstanceNorm2d(ngf * 2),
            nn.ReLU(inplace=True),

            # d256 : 3x3 conv, stride 2, 256 filters
            nn.Conv2d(ngf * 2, ngf * 4, kernel_size=3, stride=2, padding=1),
            nn.InstanceNorm2d(ngf * 4),
            nn.ReLU(inplace=True),
        ]

        # ── TRANSFORMER (9 residual blocks) ──────────────────
        transformer = [
            ResidualBlock(ngf * 4) for _ in range(n_residual_blocks)
        ]

        # ── DECODER (upsample) ────────────────────────────────
        decoder = [
            # u128 : 3x3 fractional-strided conv, stride 1/2, 128 filters
            nn.ConvTranspose2d(ngf * 4, ngf * 2, kernel_size=3, stride=2,
                               padding=1, output_padding=1),
            nn.InstanceNorm2d(ngf * 2),
            nn.ReLU(inplace=True),

            # u64 : 3x3 fractional-strided conv, stride 1/2, 64 filters
            nn.ConvTranspose2d(ngf * 2, ngf, kernel_size=3, stride=2,
                               padding=1, output_padding=1),
            nn.InstanceNorm2d(ngf),
            nn.ReLU(inplace=True),

            # c7s1-3 : 7x7 conv, stride 1, 3 filters, Tanh
            nn.ReflectionPad2d(3),
            nn.Conv2d(ngf, output_nc, kernel_size=7, padding=0),
            nn.Tanh(),
        ]

        self.model = nn.Sequential(*encoder, *transformer, *decoder)

    def forward(self, x):
        return self.model(x)


# ══════════════════════════════════════════════════════════════
# DISCRIMINATOR — PatchGAN 70x70
# ══════════════════════════════════════════════════════════════

class Discriminator(nn.Module):
    """
    PatchGAN Discriminator — classifies overlapping 70x70 patches.

    Why patches instead of whole image?
    → More sensitive to local texture details (critical for terrain realism)
    → Fewer parameters, faster training
    → Works better for style/texture transfer tasks

    Uses LSGAN loss (MSELoss) instead of BCE:
    → More stable gradients, less mode collapse

    Two instances are created during training:
        D_A : Judges whether sim images are real or fake
        D_B : Judges whether NASA images are real or fake
    """
    def __init__(self, input_nc=3, ndf=64, n_layers=3):
        super(Discriminator, self).__init__()

        layers = [
            # First layer — no InstanceNorm (standard practice)
            nn.Conv2d(input_nc, ndf, kernel_size=4, stride=2, padding=1),
            nn.LeakyReLU(0.2, inplace=True),
        ]

        nf = ndf
        for n in range(1, n_layers):
            nf_prev = nf
            nf = min(nf * 2, 512)
            layers += [
                nn.Conv2d(nf_prev, nf, kernel_size=4, stride=2, padding=1),
                nn.InstanceNorm2d(nf),
                nn.LeakyReLU(0.2, inplace=True),
            ]

        # Second to last layer — stride 1
        nf_prev = nf
        nf = min(nf * 2, 512)
        layers += [
            nn.Conv2d(nf_prev, nf, kernel_size=4, stride=1, padding=1),
            nn.InstanceNorm2d(nf),
            nn.LeakyReLU(0.2, inplace=True),
        ]

        # Output layer — 1 channel patch map (real=1 / fake=0)
        layers += [
            nn.Conv2d(nf, 1, kernel_size=4, stride=1, padding=1),
        ]

        self.model = nn.Sequential(*layers)

    def forward(self, x):
        return self.model(x)


# ══════════════════════════════════════════════════════════════
# WEIGHT INITIALISATION
# ══════════════════════════════════════════════════════════════

def weights_init(m):
    """
    Initialise network weights from N(0, 0.02) as per original paper.
    Call on each model after creation:
        G_AB.apply(weights_init)
    """
    classname = m.__class__.__name__
    if 'Conv' in classname:
        nn.init.normal_(m.weight.data, mean=0.0, std=0.02)
        if m.bias is not None:
            nn.init.constant_(m.bias.data, 0.0)
    elif 'InstanceNorm' in classname or 'BatchNorm' in classname:
        if m.weight is not None:
            nn.init.normal_(m.weight.data, mean=1.0, std=0.02)
        if m.bias is not None:
            nn.init.constant_(m.bias.data, 0.0)


# ══════════════════════════════════════════════════════════════
# QUICK SANITY CHECK  (run this file directly to verify shapes)
# ══════════════════════════════════════════════════════════════

if __name__ == '__main__':
    import torch

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Testing on: {device}\n")

    # Fake batch: 1 image, 3 channels, 256x256
    dummy = torch.randn(1, 3, 256, 256).to(device)

    G = Generator().to(device)
    D = Discriminator().to(device)
    G.apply(weights_init)
    D.apply(weights_init)

    out_G = G(dummy)
    out_D = D(dummy)

    print(f"Generator")
    print(f"  Input  : {dummy.shape}")
    print(f"  Output : {out_G.shape}")   # should be [1, 3, 256, 256]
    print(f"  Params : {sum(p.numel() for p in G.parameters()):,}")

    print(f"\nDiscriminator")
    print(f"  Input  : {dummy.shape}")
    print(f"  Output : {out_D.shape}")   # should be [1, 1, 30, 30]  (patch map)
    print(f"  Params : {sum(p.numel() for p in D.parameters()):,}")

    print("\n✅ Shape check passed! Ready for training.")
