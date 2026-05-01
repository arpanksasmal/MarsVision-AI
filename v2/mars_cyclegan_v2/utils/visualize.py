"""
utils/visualize.py
==================
Visualization utilities for Mars Terrain CycleGAN.

Three functions:
    1. save_sample_grid()    → saves a 2-row comparison image during training
    2. plot_losses()         → saves loss curve charts every 10 epochs
    3. visualize_inference() → single image before/after for LinkedIn demo

The sample grid is your most important visual — it shows the full
CycleGAN cycle and is what you'll post on LinkedIn!

Row 1:  Simulated (input) | Sim→Real (generated) | Cycle-reconstructed
Row 2:  Real NASA (input) | Real→Sim (generated) | Cycle-reconstructed
"""

import os
import torch
import numpy as np
import matplotlib
matplotlib.use('Agg')          # non-interactive backend (safe for training loops)
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from torchvision.utils import make_grid
from PIL import Image


# ══════════════════════════════════════════════════════════════
# HELPER — Denormalize
# ══════════════════════════════════════════════════════════════

def denorm(tensor):
    """
    Convert tensor from [-1, 1] back to [0, 1] for display.
    Clamps to handle tiny numerical overshoots from Tanh.

    Input : tensor any shape, values in [-1, 1]
    Output: same shape, values in [0, 1]
    """
    return (tensor * 0.5 + 0.5).clamp(0.0, 1.0)


# ══════════════════════════════════════════════════════════════
# 1. SAMPLE GRID  — saved during training every N iterations
# ══════════════════════════════════════════════════════════════

def save_sample_grid(real_A, fake_B, cycle_A,
                     real_B, fake_A, cycle_B,
                     path='results/sample.png'):
    """
    Save a clearly labelled 2-row image grid showing the full CycleGAN cycle.

    Layout (each column = one image from the batch):
    ┌──────────────────┬──────────────────────┬────────────────────────┐
    │  Simulated Input │  Sim → Real  ⭐       │  Cycle Reconstructed   │
    │  (Domain A)      │  (G_AB output)        │  (should ≈ input)      │
    ├──────────────────┼──────────────────────┼────────────────────────┤
    │  Real NASA Input │  Real → Sim           │  Cycle Reconstructed   │
    │  (Domain B)      │  (G_BA output)        │  (should ≈ input)      │
    └──────────────────┴──────────────────────┴────────────────────────┘

    The ⭐ column (Sim→Real) is the main output of our project.
    Over training, it should look increasingly like real Mars terrain.

    Args:
        real_A  : tensor [B, 3, H, W]  — simulated input
        fake_B  : tensor [B, 3, H, W]  — G_AB(real_A)  ← KEY OUTPUT
        cycle_A : tensor [B, 3, H, W]  — G_BA(fake_B)
        real_B  : tensor [B, 3, H, W]  — real NASA input
        fake_A  : tensor [B, 3, H, W]  — G_BA(real_B)
        cycle_B : tensor [B, 3, H, W]  — G_AB(fake_A)
        path    : where to save the image
    """
    os.makedirs(os.path.dirname(path) if os.path.dirname(path) else '.', exist_ok=True)

    # Take at most 4 images from the batch for display
    n = min(real_A.size(0), 4)

    # Denormalize all tensors → [0, 1], move to CPU
    def prep(t):
        return denorm(t[:n].detach().cpu())

    # Row 1: Simulated domain journey
    row1 = [prep(real_A), prep(fake_B), prep(cycle_A)]
    # Row 2: Real domain journey
    row2 = [prep(real_B), prep(fake_A), prep(cycle_B)]

    col_labels = ['Input', 'Translated  ⭐', 'Cycle Reconstructed']
    row_labels  = ['Simulated\n(Domain A)', 'Real NASA\n(Domain B)']
    col_colors  = ['#3a86ff', '#ff006e', '#8338ec']

    # ── Build figure ──────────────────────────────────────────
    fig, axes = plt.subplots(
        nrows=2, ncols=3,
        figsize=(n * 4.5, 2 * 4.5),
        facecolor='#0d0d0d'
    )
    fig.suptitle(
        'Mars Terrain CycleGAN -- Sim-to-Real Translation Progress',
        fontsize=14, fontweight='bold', color='white', y=1.01
    )

    for row_idx, (row_data, row_label) in enumerate(zip([row1, row2], row_labels)):
        for col_idx, (imgs, col_label, col_color) in enumerate(
                zip(row_data, col_labels, col_colors)):

            ax = axes[row_idx][col_idx]

            # Make a grid of the n images in this cell side by side
            grid = make_grid(imgs, nrow=n, padding=2, normalize=False)
            grid_np = grid.permute(1, 2, 0).numpy()

            ax.imshow(grid_np)
            ax.axis('off')

            # Column header (top row only)
            if row_idx == 0:
                ax.set_title(col_label, fontsize=11, fontweight='bold',
                             color=col_color, pad=6)

            # Row label (left column only)
            if col_idx == 0:
                ax.set_ylabel(row_label, fontsize=10, color='white',
                              rotation=0, labelpad=60, va='center')

            # Highlight the KEY output cell
            if row_idx == 0 and col_idx == 1:
                for spine in ax.spines.values():
                    spine.set_edgecolor('#ff006e')
                    spine.set_linewidth(3)
                    spine.set_visible(True)

    plt.tight_layout()
    plt.savefig(path, dpi=130, bbox_inches='tight',
                facecolor=fig.get_facecolor())
    plt.close(fig)
    print(f"  🖼️  Sample grid saved → {path}")


# ══════════════════════════════════════════════════════════════
# 2. LOSS CURVES  — saved every 10 epochs
# ══════════════════════════════════════════════════════════════

def plot_losses(history, save_path='results/loss_curves.png'):
    """
    Plot training loss curves across epochs.
    Save to file — use this in your GitHub README and LinkedIn post.

    What healthy training looks like:
        Generator loss   : starts high (~5–10), slowly decreases, stabilises ~2–4
        Discriminator    : starts ~0.5, stays near 0.5 (means D and G are balanced)
        Cycle loss       : starts high, should drop steadily → good sign
        Identity loss    : should drop and stay low

    Warning signs:
        D loss → 0       : Discriminator winning too easily (G not learning)
        D loss → 1+      : Generator winning too easily (mode collapse risk)
        Cycle loss stuck : Generator ignoring cycle constraint (raise lambda)

    Args:
        history   : dict with keys 'G', 'D_A', 'D_B', 'cycle', 'iden'
                    each containing a list of per-epoch average losses
        save_path : where to save the chart
    """
    os.makedirs(os.path.dirname(save_path) if os.path.dirname(save_path) else '.',
                exist_ok=True)

    epochs = list(range(1, len(history['G']) + 1))

    fig, axes = plt.subplots(1, 3, figsize=(18, 5), facecolor='#0d0d0d')
    fig.suptitle('Mars CycleGAN - Training Loss Curves',
                 fontsize=14, fontweight='bold', color='white')

    plot_cfg = [
        {
            'ax'    : axes[0],
            'lines' : [('G', '#ff006e', 'Generator (G_AB + G_BA)')],
            'title' : 'Generator Loss',
            'note'  : 'Should slowly decrease\nand stabilise ~2–4',
        },
        {
            'ax'    : axes[1],
            'lines' : [
                ('D_A', '#3a86ff', 'D_A  (judges simulated)'),
                ('D_B', '#06d6a0', 'D_B  (judges real NASA)'),
            ],
            'title' : 'Discriminator Losses',
            'note'  : 'Should stay near 0.5\n(balanced with Generator)',
        },
        {
            'ax'    : axes[2],
            'lines' : [
                ('cycle', '#ffbe0b', 'Cycle Consistency  (λ=10)'),
                ('iden',  '#fb5607', 'Identity Loss      (λ=5)'),
            ],
            'title' : 'Cycle & Identity Losses',
            'note'  : 'Should drop steadily\n(lower = better)',
        },
    ]

    for cfg in plot_cfg:
        ax = cfg['ax']
        ax.set_facecolor('#1a1a2e')

        for key, color, label in cfg['lines']:
            if key in history and len(history[key]) > 0:
                ax.plot(epochs, history[key],
                        color=color, linewidth=1.8,
                        label=label, alpha=0.9)

        ax.set_title(cfg['title'], color='white', fontsize=11, fontweight='bold')
        ax.set_xlabel('Epoch', color='#aaaaaa', fontsize=9)
        ax.set_ylabel('Loss',  color='#aaaaaa', fontsize=9)
        ax.tick_params(colors='#aaaaaa')
        ax.legend(fontsize=8, facecolor='#1a1a2e', labelcolor='white',
                  edgecolor='#333333')
        ax.grid(True, alpha=0.15, color='white')

        # Add note text
        ax.text(0.97, 0.97, cfg['note'],
                transform=ax.transAxes,
                fontsize=7.5, color='#aaaaaa',
                ha='right', va='top',
                bbox=dict(boxstyle='round,pad=0.3',
                          facecolor='#0d0d0d', alpha=0.7))

        for spine in ax.spines.values():
            spine.set_edgecolor('#333333')

    plt.tight_layout()
    plt.savefig(save_path, dpi=130, bbox_inches='tight',
                facecolor=fig.get_facecolor())
    plt.close(fig)
    print(f"  📊 Loss curves saved → {save_path}")


# ══════════════════════════════════════════════════════════════
# 3. INFERENCE VISUAL  — for Streamlit app + LinkedIn post
# ══════════════════════════════════════════════════════════════

def visualize_inference(input_tensor, output_tensor,
                        epoch=None, fid=None,
                        save_path='results/inference.png'):
    """
    Create a clean before/after comparison image for a single sample.
    Used by the Streamlit app to display results to LinkedIn viewers.

    Args:
        input_tensor  : [1, 3, H, W] — simulated Mars input  (range [-1,1])
        output_tensor : [1, 3, H, W] — realistic Mars output  (range [-1,1])
        epoch         : int — training epoch (shown in title if provided)
        fid           : float — FID score (shown if provided)
        save_path     : where to save the image

    Returns:
        numpy array [H, W, 3]  — the output image (used by Streamlit)
    """
    os.makedirs(os.path.dirname(save_path) if os.path.dirname(save_path) else '.',
                exist_ok=True)

    # Denormalize
    inp = denorm(input_tensor.squeeze(0).detach().cpu())   # [3, H, W]
    out = denorm(output_tensor.squeeze(0).detach().cpu())  # [3, H, W]

    inp_np = inp.permute(1, 2, 0).numpy()   # [H, W, 3]
    out_np = out.permute(1, 2, 0).numpy()   # [H, W, 3]

    # ── Figure ────────────────────────────────────────────────
    fig, axes = plt.subplots(1, 2, figsize=(10, 5), facecolor='#0d0d0d')

    title = '🚀 Mars Terrain CycleGAN — Sim-to-Real'
    if epoch is not None:
        title += f'  |  Epoch {epoch}'
    if fid is not None:
        title += f'  |  FID: {fid:.1f}'

    fig.suptitle(title, fontsize=13, fontweight='bold',
                 color='white', y=1.01)

    # Left: input
    axes[0].imshow(inp_np)
    axes[0].set_title('INPUT — Simulated Terrain\n(Domain A)',
                      color='#3a86ff', fontsize=11, fontweight='bold')
    axes[0].axis('off')

    # Right: output  (highlighted)
    axes[1].imshow(out_np)
    axes[1].set_title('OUTPUT -- Photorealistic Mars [KEY]\n(G_AB output)',
                      color='#ff006e', fontsize=11, fontweight='bold')
    axes[1].axis('off')

    # Red border on output to draw attention
    for spine in axes[1].spines.values():
        spine.set_edgecolor('#ff006e')
        spine.set_linewidth(3)
        spine.set_visible(True)

    # NASA logo watermark text
    fig.text(0.99, 0.01,
             'Inspired by NASA JPL AI4Mars Research',
             ha='right', va='bottom', fontsize=7,
             color='#555555', style='italic')

    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches='tight',
                facecolor=fig.get_facecolor())
    plt.close(fig)

    return out_np   # return numpy array for Streamlit's st.image()


# ══════════════════════════════════════════════════════════════
# QUICK SANITY CHECK
# ══════════════════════════════════════════════════════════════

if __name__ == '__main__':
    import os
    os.makedirs('results', exist_ok=True)

    print("Testing visualize.py with random tensors...\n")

    # Fake batch of 2 images, 3 channels, 256x256, range [-1,1]
    B = 2
    fake_tensor = lambda: torch.randn(B, 3, 256, 256)

    # 1. Test sample grid
    save_sample_grid(
        real_A  = fake_tensor(),
        fake_B  = fake_tensor(),
        cycle_A = fake_tensor(),
        real_B  = fake_tensor(),
        fake_A  = fake_tensor(),
        cycle_B = fake_tensor(),
        path    = 'results/test_sample_grid.png'
    )

    # 2. Test loss curves
    dummy_history = {
        'G'    : [8.0, 6.5, 5.2, 4.8, 4.1, 3.9, 3.5, 3.2, 3.0, 2.8],
        'D_A'  : [0.6, 0.55, 0.52, 0.50, 0.49, 0.50, 0.48, 0.50, 0.51, 0.50],
        'D_B'  : [0.6, 0.55, 0.52, 0.50, 0.49, 0.50, 0.48, 0.50, 0.51, 0.50],
        'cycle': [12.0, 9.5, 7.8, 6.2, 5.1, 4.3, 3.7, 3.2, 2.9, 2.6],
        'iden' : [5.0, 4.0, 3.2, 2.6, 2.2, 1.9, 1.7, 1.5, 1.4, 1.3],
    }
    plot_losses(dummy_history, save_path='results/test_loss_curves.png')

    # 3. Test inference visual
    out = visualize_inference(
        input_tensor  = torch.randn(1, 3, 256, 256),
        output_tensor = torch.randn(1, 3, 256, 256),
        epoch         = 50,
        fid           = 42.7,
        save_path     = 'results/test_inference.png'
    )
    print(f"  Inference output numpy shape: {out.shape}")   # (256, 256, 3)

    print("\n✅ visualize.py check passed!")
    print("   Open results/ folder to see the 3 test images generated.")
