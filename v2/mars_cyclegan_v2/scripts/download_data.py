"""
Mars Dataset Setup Script
===========================
Downloads and organises all required datasets for Mars CycleGAN.

Datasets:
  Domain B (Real Mars): NASA AI4Mars — 35K real rover images
  Domain A (Simulated): HiRISE orbital + synthetic terrain renders

Run: python scripts/download_data.py
"""

import os
import sys
import urllib.request
import zipfile
import shutil
import subprocess
from pathlib import Path


DATA_DIR = Path(__file__).parent.parent / 'data'

# ─────────────────────────────────────────────────────────────
# DATASET SOURCES
# ─────────────────────────────────────────────────────────────

SOURCES = {
    'ai4mars_kaggle': {
        'description': 'AI4Mars — 35K NASA Curiosity/Opportunity/Spirit rover images',
        'method': 'kaggle',
        'dataset': 'yash92328/ai4mars-terrainaware-autonomous-driving-on-mars',
        'target_domain': 'B',  # Real Mars images
    },
    'hirise_kaggle': {
        'description': 'HiRISE Mars Orbital Images — NASA MRO camera',
        'method': 'kaggle',
        'dataset': 'brsdincer/hirise-map-mars-nasa-image',
        'target_domain': 'A',  # Used as simulated/reference domain
    },
}


# ─────────────────────────────────────────────────────────────
# INSTRUCTIONS
# ─────────────────────────────────────────────────────────────

def print_instructions():
    print("""
╔══════════════════════════════════════════════════════════════╗
║        Mars Terrain CycleGAN — Dataset Setup Guide          ║
╚══════════════════════════════════════════════════════════════╝

OPTION 1: Kaggle CLI (Recommended — fastest)
────────────────────────────────────────────
  1. Install Kaggle API:
       pip install kaggle

  2. Get your API key from: https://www.kaggle.com/settings
     → "Create New Token" → downloads kaggle.json

  3. Place kaggle.json at: ~/.kaggle/kaggle.json
     chmod 600 ~/.kaggle/kaggle.json

  4. Run:
       python scripts/download_data.py --method kaggle


OPTION 2: Manual Download (No account needed)
─────────────────────────────────────────────
  🔴 Real Mars Images (Domain B — trainB/, testB/):
     URL: https://data.nasa.gov/dataset/ai4mars-a-dataset-for-terrain-aware-autonomous-driving-on-mars
     → Download "msl-images.zip" (~2GB)
     → Extract JPGs to: data/trainB/ and data/testB/

  🔵 Simulated Mars Images (Domain A — trainA/, testA/):
     URL: https://www.kaggle.com/datasets/brsdincer/hirise-map-mars-nasa-image
     → These are orbital/overhead Mars images (different texture → perfect for sim domain)
     OR: Generate synthetic terrain using our Blender script (see Option 3)

  Quick start with just ~500 images each:
     → Pick ANY 500 real NASA rover JPGs → put in data/trainB/
     → Pick ANY 500 HiRISE/orbital Mars JPGs → put in data/trainA/
     → data/testA/ and data/testB/ need ~50 images each


OPTION 3: Generate Synthetic Domain A (No downloads)
─────────────────────────────────────────────────────
  We provide a script to generate simulated Mars terrain using:
  - Perlin noise + Mars color palette
  - No internet needed!

  Run:
    python scripts/generate_sim_terrain.py --n_images 1000

  This creates 1000 synthetic "simulated" Mars terrain images in data/trainA/
  Combined with real NASA images in data/trainB/ → ready to train!

══════════════════════════════════════════════════════════════

After setup, your data/ folder should look like:
  data/
    trainA/   ← ~1000+ simulated/synthetic terrain images
    trainB/   ← ~1000+ real NASA rover photos
    testA/    ← ~100 test simulated images
    testB/    ← ~100 test real images

Then run:
  python train.py --data_root ./data --epochs 200

══════════════════════════════════════════════════════════════
""")


def download_via_kaggle(dataset_slug, output_dir):
    """Download dataset using Kaggle API."""
    try:
        import os
    except ImportError:
        print("❌ Kaggle not installed. Run: pip install kaggle")
        return False

    print(f"⬇️  Downloading {dataset_slug}...")
    os.makedirs(output_dir, exist_ok=True)
    result = subprocess.run(
        ['kaggle', 'datasets', 'download', '-d', dataset_slug, '-p', str(output_dir), '--unzip'],
        capture_output=True, text=True
    )
    if result.returncode != 0:
        print(f"❌ Download failed: {result.stderr}")
        return False
    print(f"✅ Downloaded to: {output_dir}")
    return True


def check_data_status():
    """Check what data is already present."""
    print("\n📁 Current data status:")
    for split in ['trainA', 'trainB', 'testA', 'testB']:
        d = DATA_DIR / split
        if d.exists():
            n = len([f for f in d.iterdir() if f.suffix.lower() in ['.jpg', '.jpeg', '.png']])
            status = '✅' if n > 0 else '❌'
            print(f"  {status} {split}/  — {n} images")
        else:
            print(f"  ❌ {split}/  — MISSING")


def create_dir_structure():
    for split in ['trainA', 'trainB', 'testA', 'testB']:
        (DATA_DIR / split).mkdir(parents=True, exist_ok=True)
    print("✅ Data directory structure created.")


if __name__ == '__main__':
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument('--method', type=str, default='info',
                        choices=['info', 'kaggle', 'check'],
                        help='info = show instructions, kaggle = download via API, check = check existing data')
    args = parser.parse_args()

    create_dir_structure()

    if args.method == 'info':
        print_instructions()
        check_data_status()

    elif args.method == 'check':
        check_data_status()

    elif args.method == 'kaggle':
        print("\n🚀 Downloading datasets via Kaggle API...")

        # Domain B: Real Mars (AI4Mars)
        b_dir = DATA_DIR / 'raw_trainB'
        download_via_kaggle('yash92328/ai4mars-terrainaware-autonomous-driving-on-mars', b_dir)

        # Domain A: HiRISE orbital
        a_dir = DATA_DIR / 'raw_trainA'
        download_via_kaggle('brsdincer/hirise-map-mars-nasa-image', a_dir)

        check_data_status()
        print("\n💡 Next: manually move images to trainA/ trainB/ testA/ testB/ folders")
        print("   Suggested split: 90% train, 10% test")
