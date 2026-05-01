"""
Synthetic Mars Terrain Generator
==================================
Generates realistic-looking SIMULATED Mars terrain images using:
  - Perlin-like noise for terrain topology
  - Mars-accurate color palette (iron oxide / reddish brown)
  - Random rock placement and dust textures

This is your Domain A (simulated) training data.
Domain B (real) comes from NASA AI4Mars dataset.

No internet or Blender needed — run this to instantly generate
1000+ simulated terrain images to start training!

Usage:
  python scripts/generate_sim_terrain.py --n_images 1000 --output data/trainA
  python scripts/generate_sim_terrain.py --n_images 100  --output data/testA
"""

import os
import sys
import random
import argparse
import numpy as np
from PIL import Image, ImageFilter, ImageDraw, ImageEnhance
from pathlib import Path


# ─────────────────────────────────────────────
# MARS COLOR PALETTES  (from Curiosity photos)
# ─────────────────────────────────────────────

MARS_PALETTES = [
    # Iron oxide reddish brown (most common)
    {'base': (140, 80, 50),  'rock': (100, 60, 40),  'dust': (180, 120, 80)},
    # Sandy ochre terrain
    {'base': (160, 110, 70), 'rock': (120, 80, 55),  'dust': (200, 150, 100)},
    # Dark basalt rock
    {'base': (90, 60, 45),   'rock': (70, 45, 35),   'dust': (150, 100, 70)},
    # Light sandy terrain (like Jezero crater)
    {'base': (180, 140, 100),'rock': (130, 95, 70),  'dust': (210, 175, 130)},
    # Dusty grey-brown
    {'base': (130, 100, 80), 'rock': (100, 75, 60),  'dust': (170, 135, 105)},
]


# ─────────────────────────────────────────────
# NOISE FUNCTIONS
# ─────────────────────────────────────────────

def simple_noise(size, scale=0.1, octaves=4):
    """
    Multi-octave Perlin-like noise using numpy.
    Creates realistic terrain height maps.
    """
    noise = np.zeros((size, size))
    amplitude = 1.0
    frequency = scale

    for _ in range(octaves):
        # Random phase offsets
        x = np.linspace(0, frequency * 2 * np.pi, size)
        y = np.linspace(0, frequency * 2 * np.pi, size)
        xx, yy = np.meshgrid(x, y)

        phase_x = random.uniform(0, 2 * np.pi)
        phase_y = random.uniform(0, 2 * np.pi)

        noise += amplitude * (
            np.sin(xx + phase_x) * np.cos(yy + phase_y) +
            0.5 * np.cos(2*xx + phase_x) * np.sin(2*yy + phase_y)
        )

        amplitude *= 0.5
        frequency *= 2

    # Normalize to [0, 1]
    noise = (noise - noise.min()) / (noise.max() - noise.min() + 1e-8)
    return noise


def generate_terrain_heightmap(size=256):
    """Generate a terrain height map with multiple frequency bands."""
    # Large scale terrain features
    large = simple_noise(size, scale=0.05, octaves=3)
    # Medium scale (rocks, ridges)
    medium = simple_noise(size, scale=0.15, octaves=4)
    # Fine scale (dust, small pebbles)
    fine = simple_noise(size, scale=0.4, octaves=2)

    # Weighted combination
    heightmap = 0.5 * large + 0.35 * medium + 0.15 * fine
    return heightmap


# ─────────────────────────────────────────────
# MARS IMAGE GENERATOR
# ─────────────────────────────────────────────

def generate_mars_terrain(size=256, palette=None):
    """
    Generate a single synthetic Mars terrain image.
    Simulates what a ground rover camera would see.
    """
    if palette is None:
        palette = random.choice(MARS_PALETTES)

    # Generate height map
    heightmap = generate_terrain_heightmap(size)

    # Create RGB image from heightmap
    img_array = np.zeros((size, size, 3), dtype=np.float32)

    base = np.array(palette['base'], dtype=np.float32)
    rock = np.array(palette['rock'], dtype=np.float32)
    dust = np.array(palette['dust'], dtype=np.float32)

    # Map height to color
    for i in range(3):
        # Low areas → dark rock color
        # Mid areas → base terrain
        # High areas → dust/lighter tone
        img_array[:, :, i] = (
            (1 - heightmap) * rock[i] +
            heightmap * (0.6 * base[i] + 0.4 * dust[i])
        )

    # Add texture variation
    texture = simple_noise(size, scale=0.3, octaves=3)
    for i in range(3):
        img_array[:, :, i] += (texture - 0.5) * 20

    # Clip to valid range
    img_array = np.clip(img_array, 0, 255).astype(np.uint8)

    img = Image.fromarray(img_array, 'RGB')

    # ── Add rocks ──────────────────────────────────────────────
    img = add_rocks(img, heightmap, palette, n_rocks=random.randint(3, 20))

    # ── Add horizon-like gradient (rover POV) ───────────────────
    if random.random() > 0.5:
        img = add_rover_perspective(img)

    # ── Post-processing ─────────────────────────────────────────
    img = img.filter(ImageFilter.GaussianBlur(radius=random.uniform(0.3, 0.8)))

    # Random brightness/contrast variation
    enhancer = ImageEnhance.Brightness(img)
    img = enhancer.enhance(random.uniform(0.7, 1.3))

    enhancer = ImageEnhance.Contrast(img)
    img = enhancer.enhance(random.uniform(0.8, 1.2))

    return img


def add_rocks(img, heightmap, palette, n_rocks=10):
    """Place rock-like dark ellipses on high-elevation areas."""
    draw = ImageDraw.Draw(img)
    size = img.size[0]

    rock_color = tuple(max(0, c - random.randint(20, 50)) for c in palette['rock'])

    # Find high-elevation pixels (likely to have rocks)
    high_elev = np.argwhere(heightmap > 0.6)

    for _ in range(n_rocks):
        if len(high_elev) == 0:
            # Fall back to random placement
            cx, cy = random.randint(0, size-1), random.randint(0, size-1)
        else:
            idx = random.randint(0, len(high_elev)-1)
            cy, cx = high_elev[idx]

        # Rock size
        rw = random.randint(5, 35)
        rh = random.randint(3, 20)
        angle_variation = random.uniform(-rw//3, rw//3)

        # Draw rock as dark ellipse
        bbox = [cx - rw, cy - rh, cx + rw, cy + rh]
        # Slightly darker shadow
        shadow_color = tuple(max(0, c - 30) for c in rock_color)
        draw.ellipse([b + 2 for b in bbox], fill=shadow_color)
        draw.ellipse(bbox, fill=rock_color)

    return img


def add_rover_perspective(img):
    """
    Add a subtle gradient to simulate rover ground-level perspective:
    - Bottom half slightly darker (foreground terrain, shadow)
    - Top half slightly lighter (horizon, sky haze)
    """
    size = img.size[0]
    gradient = Image.new('L', (size, size))
    for y in range(size):
        # Dark at bottom (close to rover), lighter at top
        val = int(80 + (y / size) * 80)  # 80 to 160
        for x in range(size):
            gradient.putpixel((x, y), val)

    # Blend subtly
    img_array = np.array(img, dtype=np.float32)
    grad_array = np.array(gradient, dtype=np.float32)[:, :, np.newaxis] / 255.0

    # Just slightly darken top (simulates distance haze)
    result = img_array * (0.7 + 0.3 * grad_array)
    return Image.fromarray(np.clip(result, 0, 255).astype(np.uint8))


# ─────────────────────────────────────────────
# BATCH GENERATOR
# ─────────────────────────────────────────────

def generate_dataset(n_images, output_dir, image_size=256):
    os.makedirs(output_dir, exist_ok=True)

    print(f"\n🔴 Generating {n_images} synthetic Mars terrain images...")
    print(f"   Output: {output_dir}")
    print(f"   Size: {image_size}x{image_size}\n")

    for i in range(n_images):
        palette = MARS_PALETTES[i % len(MARS_PALETTES)]
        img = generate_mars_terrain(size=image_size, palette=palette)

        fname = f'sim_mars_{i:05d}.jpg'
        img.save(os.path.join(output_dir, fname), 'JPEG', quality=90)

        if (i + 1) % 100 == 0 or i == 0:
            print(f"  [{i+1:4d}/{n_images}] Generated {fname}")

    print(f"\n✅ Done! {n_images} simulated Mars images saved to: {output_dir}")
    print("   These are your Domain A (simulated) training images.")
    print("   Now download NASA AI4Mars images for Domain B (real).\n")


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='Generate synthetic Mars terrain images')
    parser.add_argument('--n_images',  type=int, default=1000, help='Number of images to generate')
    parser.add_argument('--output',    type=str, default='data/trainA', help='Output directory')
    parser.add_argument('--test',      type=int, default=100, help='Also generate N test images')
    parser.add_argument('--image_size',type=int, default=256, help='Image size in pixels')
    args = parser.parse_args()

    generate_dataset(args.n_images, args.output, args.image_size)

    if args.test > 0:
        test_dir = args.output.replace('train', 'test')
        generate_dataset(args.test, test_dir, args.image_size)
