"""
scripts/sort_nasa_data.py
==========================
Automatically sorts NASA AI4Mars EDR images into two visual domains
based on image brightness and complexity score.

Domain A (trainA) = Brighter, simpler terrain
                    (open flat ground, less shadow)
Domain B (trainB) = Darker, more complex terrain
                    (rocks, shadows, rover parts, cracks)

Usage (default 1000 train, 100 test):
    python scripts/sort_nasa_data.py

Usage (custom counts):
    python scripts/sort_nasa_data.py --train 2000 --test 200
    python scripts/sort_nasa_data.py --train 500  --test 50
"""

import os
import sys
import shutil
import argparse
import random
from PIL import Image
import numpy as np


# ══════════════════════════════════════════════════════════════
# HARDCODED PATHS  ← change these to match your machine
# ══════════════════════════════════════════════════════════════

# Full path to your downloaded edr/ folder
SOURCE_DIR = r"C:\Users\arpan\Downloads\archive\ai4mars-dataset-merged-0.1\msl\images\edr"

# Destination: the data/ folder inside your mars_cyclegan project
# Using relative path so it always points to mars_cyclegan/data/
# regardless of where you installed the project
DEST_DIR = os.path.join(
    os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
    "data"
)

IMG_EXTENSIONS = {'.jpg', '.jpeg', '.png', '.bmp'}


# ══════════════════════════════════════════════════════════════
# ARGUMENT PARSER  (only counts are configurable — paths are fixed)
# ══════════════════════════════════════════════════════════════

def parse_args():
    p = argparse.ArgumentParser(
        description='Sort NASA AI4Mars EDR images into CycleGAN train/test domains'
    )
    p.add_argument(
        '--train',
        type=int,
        default=1000,
        help='Number of images per domain for training  (default: 1000)\n'
             'Example: --train 2000  gives 2000 in trainA + 2000 in trainB'
    )
    p.add_argument(
        '--test',
        type=int,
        default=100,
        help='Number of images per domain for testing  (default: 100)\n'
             'Example: --test 200  gives 200 in testA + 200 in testB'
    )
    p.add_argument(
        '--source',
        type=str,
        default=SOURCE_DIR,
        help=f'Override source path  (default: {SOURCE_DIR})'
    )
    p.add_argument(
        '--dest',
        type=str,
        default=DEST_DIR,
        help=f'Override destination path  (default: auto-detected)'
    )
    return p.parse_args()


# ══════════════════════════════════════════════════════════════
# SCORE FUNCTION
# ══════════════════════════════════════════════════════════════

def compute_score(image_path):
    """
    Compute brightness score for one image.

    High score = bright open terrain     → Domain A (simpler)
    Low  score = dark  complex terrain   → Domain B (complex)

    Uses a 64x64 thumbnail for speed — processes 18K images fast.
    """
    try:
        img = Image.open(image_path).convert('L')  # grayscale
        img = img.resize((64, 64))                  # fast thumbnail
        arr = np.array(img, dtype=np.float32)
        return float(arr.mean())
    except Exception:
        return None    # skip corrupt / unreadable files


# ══════════════════════════════════════════════════════════════
# MAIN SORTER
# ══════════════════════════════════════════════════════════════

def sort_dataset(source_dir, dest_dir, train_per_domain, test_per_domain):

    needed = (train_per_domain + test_per_domain) * 2

    print("\n" + "="*62)
    print("  NASA AI4Mars EDR -- Smart Domain Sorter")
    print("="*62)
    print(f"  Source      : {source_dir}")
    print(f"  Destination : {dest_dir}")
    print(f"  Train/domain: {train_per_domain}  images")
    print(f"  Test/domain : {test_per_domain}  images")
    print(f"  Total needed: {needed}  images  "
          f"({train_per_domain}+{test_per_domain}) x 2 domains")
    print("="*62 + "\n")

    # ── Validate source ───────────────────────────────────────
    if not os.path.exists(source_dir):
        print(f"  ERROR: Source folder not found:")
        print(f"         {source_dir}")
        print(f"\n  Fix: Open scripts/sort_nasa_data.py")
        print(f"       Update SOURCE_DIR on line 31 to your edr/ path")
        sys.exit(1)

    # ── Step 1: Scan all images ───────────────────────────────
    print("Step 1/4 -- Scanning source folder for images...")

    all_files = []
    for root, dirs, files in os.walk(source_dir):
        for fname in files:
            ext = os.path.splitext(fname)[-1].lower()
            if ext in IMG_EXTENSIONS:
                all_files.append(os.path.join(root, fname))

    if len(all_files) == 0:
        print(f"\n  ERROR: No images found in:")
        print(f"         {source_dir}")
        print(f"  Make sure SOURCE_DIR points to the edr/ folder")
        sys.exit(1)

    print(f"  Found {len(all_files):,} total images\n")

    # ── Check if enough images ────────────────────────────────
    if len(all_files) < needed:
        print(f"  WARNING: You requested {needed} total images")
        print(f"           but only {len(all_files):,} images found.")
        # Auto-scale down to what's available
        ratio            = len(all_files) / needed
        train_per_domain = int(train_per_domain * ratio * 0.9)
        test_per_domain  = int(test_per_domain  * ratio * 0.9)
        needed           = (train_per_domain + test_per_domain) * 2
        print(f"  Auto-scaled to: train={train_per_domain}, test={test_per_domain}\n")

    # ── Step 2: Score every image ─────────────────────────────
    print("Step 2/4 -- Scoring images by brightness...")
    print("  (Takes about 1-3 minutes for 18K images...)\n")

    scored = []
    errors = 0

    for i, fpath in enumerate(all_files):
        score = compute_score(fpath)
        if score is not None:
            scored.append((score, fpath))
        else:
            errors += 1

        # Progress bar every 1000 images
        if (i + 1) % 1000 == 0:
            pct      = (i + 1) / len(all_files) * 100
            bar_done = int(pct / 5)
            bar      = '#' * bar_done + '-' * (20 - bar_done)
            print(f"  [{bar}] {pct:5.1f}%  ({i+1:,}/{len(all_files):,})")

    print(f"\n  Scored : {len(scored):,} images successfully")
    if errors:
        print(f"  Skipped: {errors} corrupt/unreadable files")

    # ── Step 3: Sort by brightness score ─────────────────────
    print("\nStep 3/4 -- Splitting into two visual domains...")

    # Sort ascending: darkest first → brightest last
    scored.sort(key=lambda x: x[0])

    total = len(scored)
    mid   = total // 2

    # Bottom half  = dark / complex images   → Domain B (target/real)
    domain_B_pool = scored[:mid]
    # Top half     = bright / simple images  → Domain A (source/sim-like)
    domain_A_pool = scored[mid:]

    # Shuffle within each domain (avoid sequential bias)
    random.seed(42)    # reproducible — same split every run
    random.shuffle(domain_A_pool)
    random.shuffle(domain_B_pool)

    # ── Select train + test from each domain ──────────────────
    trainA = [p for _, p in domain_A_pool[:train_per_domain]]
    testA  = [p for _, p in domain_A_pool[train_per_domain:
                                           train_per_domain + test_per_domain]]

    trainB = [p for _, p in domain_B_pool[:train_per_domain]]
    testB  = [p for _, p in domain_B_pool[train_per_domain:
                                           train_per_domain + test_per_domain]]

    # ── Print domain statistics ───────────────────────────────
    a_scores = [s for s, _ in domain_A_pool[:train_per_domain]]
    b_scores = [s for s, _ in domain_B_pool[:train_per_domain]]
    gap      = np.mean(a_scores) - np.mean(b_scores)

    print(f"\n  Domain A  avg brightness : {np.mean(a_scores):.1f} / 255"
          f"  (bright / simple terrain)")
    print(f"  Domain B  avg brightness : {np.mean(b_scores):.1f} / 255"
          f"  (dark  / complex terrain)")
    print(f"  Domain gap               : {gap:.1f} brightness points")

    if gap < 20:
        print("  NOTE: Gap is small — CycleGAN will learn subtle style transfer")
    elif gap < 50:
        print("  GOOD: Meaningful domain gap — CycleGAN has a real job to do!")
    else:
        print("  GREAT: Large domain gap — expect visually dramatic translations!")

    # ── Step 4: Copy files into data/ folders ─────────────────
    print("\nStep 4/4 -- Copying images into project data/ folders...")
    print(f"  Destination: {dest_dir}\n")

    splits = {
        'trainA': trainA,
        'trainB': trainB,
        'testA' : testA,
        'testB' : testB,
    }

    for split_name, file_list in splits.items():
        out_dir = os.path.join(dest_dir, split_name)
        os.makedirs(out_dir, exist_ok=True)

        # Clear any existing images in destination folder
        existing = [
            f for f in os.listdir(out_dir)
            if os.path.splitext(f)[-1].lower() in IMG_EXTENSIONS
        ]
        if existing:
            print(f"  Clearing {len(existing):4d} old files from {split_name}/")
            for f in existing:
                os.remove(os.path.join(out_dir, f))

        # Copy with clean sequential names  mars_0000.jpg, mars_0001.jpg ...
        for i, src_path in enumerate(file_list):
            ext      = os.path.splitext(src_path)[-1].lower()
            dst_name = f'mars_{i:04d}{ext}'
            dst_path = os.path.join(out_dir, dst_name)
            shutil.copy2(src_path, dst_path)

        print(f"  Copied {len(file_list):4d} images  ->  {split_name}/")

    # ── Final summary ─────────────────────────────────────────
    print("\n" + "="*62)
    print("  Done! Your data/ folder is ready for training.")
    print("="*62)
    print(f"""
  data/
    trainA/  {len(trainA):5d} images  (bright / simple terrain)
    trainB/  {len(trainB):5d} images  (dark   / complex terrain)
    testA/   {len(testA):5d} images
    testB/   {len(testB):5d} images

  What CycleGAN will learn:
    G_AB : bright simple terrain  ->  dark complex terrain
    G_BA : dark complex terrain   ->  bright simple terrain

  Both domains are 100% real NASA Curiosity rover images.

  To increase images later, just re-run with:
    python scripts/sort_nasa_data.py --train 2000 --test 200

  Next step -- start training:
    python train.py --data_root ./data --epochs 200
""")


# ══════════════════════════════════════════════════════════════
# ENTRY POINT
# ══════════════════════════════════════════════════════════════

if __name__ == '__main__':
    args = parse_args()
    sort_dataset(
        source_dir       = args.source,
        dest_dir         = args.dest,
        train_per_domain = args.train,
        test_per_domain  = args.test,
    )