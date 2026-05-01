"""
utils/dataset.py
================
Mars Terrain Dataset — Unpaired Image Loader + Replay Buffer

Key concept: CycleGAN does NOT need paired images.
  trainA/ = simulated Mars images  (no labels needed)
  trainB/ = real NASA images       (no labels needed)

They are loaded INDEPENDENTLY and randomly matched each iteration.
This is fundamentally different from supervised learning.
"""

import os
import random
import torch
from PIL import Image
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms


# ══════════════════════════════════════════════════════════════
# TRANSFORMS
# ══════════════════════════════════════════════════════════════

def get_transforms(image_size=256, is_train=True):
    """
    Standard CycleGAN augmentation pipeline.

    Training:
        1. Resize to 286x286  (slightly bigger than target)
        2. Random crop 256x256  (adds positional variation)
        3. Random horizontal flip  (doubles effective dataset size)
        4. Normalize to [-1, 1]   (matches Generator Tanh output)

    Testing:
        1. Resize to 256x256
        2. Center crop
        3. Normalize to [-1, 1]
    """
    if is_train:
        return transforms.Compose([
            transforms.Resize(
                int(image_size * 1.12),   # 286 for 256 target
                transforms.InterpolationMode.BICUBIC
            ),
            transforms.RandomCrop(image_size),
            transforms.RandomHorizontalFlip(),
            transforms.ToTensor(),
            # Normalize: pixel ∈ [0,1] → [-1,1]
            # Mean=0.5, Std=0.5 per channel
            transforms.Normalize(
                mean=(0.5, 0.5, 0.5),
                std=(0.5, 0.5, 0.5)
            ),
        ])
    else:
        return transforms.Compose([
            transforms.Resize(
                image_size,
                transforms.InterpolationMode.BICUBIC
            ),
            transforms.CenterCrop(image_size),
            transforms.ToTensor(),
            transforms.Normalize(
                mean=(0.5, 0.5, 0.5),
                std=(0.5, 0.5, 0.5)
            ),
        ])


# ══════════════════════════════════════════════════════════════
# DATASET
# ══════════════════════════════════════════════════════════════

class MarsTerrainDataset(Dataset):
    """
    Unpaired Mars terrain dataset.

    Loads images from two separate folders independently.
    Each __getitem__ returns one random image from Domain A
    and one random image from Domain B — they are NOT paired.

    Folder structure:
        data/
          trainA/   ← simulated Mars  (from generate_sim_terrain.py)
          trainB/   ← real NASA Mars  (from AI4Mars / HiRISE)
          testA/
          testB/

    HOW TO GET DATA:
    ─────────────────
    Domain A (Simulated) — generate instantly, no download:
        python scripts/generate_sim_terrain.py --n_images 1000 --output data/trainA
        python scripts/generate_sim_terrain.py --n_images 100  --output data/testA

    Domain B (Real NASA) — two options:

        Option 1 — Kaggle (easiest):
            pip install kaggle
            kaggle datasets download -d yash92328/ai4mars-terrainaware-autonomous-driving-on-mars
            → unzip → copy .jpg files into data/trainB/ and data/testB/

        Option 2 — Direct NASA:
            https://data.nasa.gov/dataset/ai4mars-a-dataset-for-terrain-aware-autonomous-driving-on-mars
            → Download msl-images.zip (~2GB)
            → Unzip → copy any 1000 images into data/trainB/
            → Copy any 100 images into data/testB/

    How many images?
        Minimum : 300 per domain  (will train but results mediocre)
        Good    : 700–1000 per domain  ← our target ✅
        Best    : 2000+ per domain
    """

    # Supported image file types
    IMG_EXTENSIONS = {'.jpg', '.jpeg', '.png', '.bmp', '.tiff', '.webp'}

    def __init__(self, root, mode='train', image_size=256):
        """
        Args:
            root        : path to data/ folder
            mode        : 'train' or 'test'
            image_size  : resize target (256 recommended)
        """
        self.root      = root
        self.mode      = mode
        self.transform = get_transforms(image_size, is_train=(mode == 'train'))

        # Build file lists for both domains
        dir_A = os.path.join(root, f'{mode}A')
        dir_B = os.path.join(root, f'{mode}B')

        self.files_A = self._scan_images(dir_A)
        self.files_B = self._scan_images(dir_B)

        # Friendly error if folders are empty
        if len(self.files_A) == 0:
            raise RuntimeError(
                f"\n❌  No images found in: {dir_A}\n"
                f"    Run: python scripts/generate_sim_terrain.py "
                f"--n_images 1000 --output {dir_A}\n"
            )
        if len(self.files_B) == 0:
            raise RuntimeError(
                f"\n❌  No images found in: {dir_B}\n"
                f"    Download NASA AI4Mars and place images in: {dir_B}\n"
                f"    See README.md → Dataset section for full instructions.\n"
            )

        print(f"[Dataset] mode={mode}")
        print(f"  Domain A (simulated) : {len(self.files_A):,} images  ← {dir_A}")
        print(f"  Domain B (real NASA) : {len(self.files_B):,} images  ← {dir_B}")

    def _scan_images(self, directory):
        """Scan directory and return sorted list of image file paths."""
        if not os.path.exists(directory):
            os.makedirs(directory, exist_ok=True)
            return []

        files = []
        for fname in sorted(os.listdir(directory)):
            ext = os.path.splitext(fname)[-1].lower()
            if ext in self.IMG_EXTENSIONS:
                files.append(os.path.join(directory, fname))
        return files

    def __len__(self):
        # Dataset length = larger of the two domains
        # The smaller domain will be randomly re-sampled
        return max(len(self.files_A), len(self.files_B))

    def __getitem__(self, idx):
        # Domain A: cycle through sequentially
        path_A = self.files_A[idx % len(self.files_A)]

        # Domain B: pick RANDOMLY — unpaired by design!
        path_B = self.files_B[random.randint(0, len(self.files_B) - 1)]

        # Load and convert to RGB (handles grayscale / RGBA images too)
        img_A = Image.open(path_A).convert('RGB')
        img_B = Image.open(path_B).convert('RGB')

        # Apply transforms (resize, crop, flip, normalize)
        tensor_A = self.transform(img_A)
        tensor_B = self.transform(img_B)

        return {
            'A'      : tensor_A,     # shape: [3, 256, 256]  range: [-1, 1]
            'B'      : tensor_B,     # shape: [3, 256, 256]  range: [-1, 1]
            'A_path' : path_A,       # useful for debugging / saving results
            'B_path' : path_B,
        }


# ══════════════════════════════════════════════════════════════
# IMAGE REPLAY BUFFER
# ══════════════════════════════════════════════════════════════

class ImageReplayBuffer:
    """
    Stores previously generated fake images and returns a mix of
    new and old images to the Discriminator during training.

    WHY THIS EXISTS:
        Without it, the Discriminator only sees the latest batch
        of fakes — it can overfit to the current Generator style
        and training becomes unstable (oscillates back and forth).

        With the buffer, the Discriminator must stay vigilant
        against ALL previously generated fakes → more stable training.

    FROM: Shrivastava et al. (2017) — "Learning from Simulated and
          Unsupervised Images through Adversarial Training"
          (same paper that inspired NASA's sim-to-real work!)

    Behaviour:
        - Buffer not full  → store image and return it
        - Buffer full, 50% chance → return a stored old image
                                    (and replace it with the new one)
        - Buffer full, 50% chance → return the new image directly
    """
    def __init__(self, max_size=50):
        self.max_size = max_size
        self.buffer   = []

    def push_and_pop(self, images):
        """
        Args:
            images : tensor of shape [B, C, H, W]
        Returns:
            tensor of shape [B, C, H, W] — mix of new + old
        """
        result = []
        for image in images:          # process one image at a time
            image = image.unsqueeze(0)   # [C,H,W] → [1,C,H,W]

            if len(self.buffer) < self.max_size:
                # Buffer not full — store and return this image
                self.buffer.append(image.clone())
                result.append(image)

            else:
                if random.random() > 0.5:
                    # 50%: return an old image from buffer
                    idx = random.randint(0, self.max_size - 1)
                    old_image = self.buffer[idx].clone()
                    self.buffer[idx] = image   # replace with new
                    result.append(old_image)
                else:
                    # 50%: return the new image directly
                    result.append(image)

        return torch.cat(result, dim=0)   # → [B, C, H, W]


# ══════════════════════════════════════════════════════════════
# DATALOADER FACTORY
# ══════════════════════════════════════════════════════════════

def get_dataloader(root, mode='train', image_size=256,
                   batch_size=1, num_workers=4):
    """
    Convenience function — creates Dataset + wraps in DataLoader.

    Args:
        root        : path to data/ folder
        mode        : 'train' or 'test'
        image_size  : 256 (default) or 512 for high-res
        batch_size  : 1 recommended for CycleGAN (paper default)
        num_workers : parallel data loading workers
                      (set to 0 on Windows if you get errors)
    """
    dataset = MarsTerrainDataset(root, mode=mode, image_size=image_size)

    loader = DataLoader(
        dataset,
        batch_size  = batch_size,
        shuffle     = (mode == 'train'),
        num_workers = num_workers,
        pin_memory  = True,    # faster GPU transfer
        drop_last   = True,    # avoid batch-size-1 issues with InstanceNorm
    )
    return loader


# ══════════════════════════════════════════════════════════════
# QUICK SANITY CHECK
# ══════════════════════════════════════════════════════════════

if __name__ == '__main__':
    import sys

    print("Testing MarsTerrainDataset...\n")

    # Test with a dummy folder of random images
    import tempfile, numpy as np
    from PIL import Image as PILImage

    with tempfile.TemporaryDirectory() as tmpdir:
        # Create dummy train folders
        for split in ['trainA', 'trainB']:
            folder = os.path.join(tmpdir, split)
            os.makedirs(folder)
            for i in range(10):
                # Save 10 random RGB images per domain
                arr = np.random.randint(0, 255, (300, 300, 3), dtype=np.uint8)
                PILImage.fromarray(arr).save(
                    os.path.join(folder, f'dummy_{i:03d}.jpg')
                )

        print("Created 10 dummy images per domain.\n")

        dataset = MarsTerrainDataset(tmpdir, mode='train', image_size=256)
        sample  = dataset[0]

        print(f"\nSample batch:")
        print(f"  A shape : {sample['A'].shape}")    # [3, 256, 256]
        print(f"  B shape : {sample['B'].shape}")    # [3, 256, 256]
        print(f"  A range : [{sample['A'].min():.2f}, {sample['A'].max():.2f}]")  # [-1, 1]
        print(f"  B range : [{sample['B'].min():.2f}, {sample['B'].max():.2f}]")  # [-1, 1]

        # Test Replay Buffer
        buf = ImageReplayBuffer(max_size=5)
        fake = torch.randn(1, 3, 256, 256)
        out  = buf.push_and_pop(fake)
        print(f"\nReplayBuffer output shape: {out.shape}")   # [1, 3, 256, 256]

        print("\n✅ dataset.py check passed!")
