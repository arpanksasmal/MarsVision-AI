"""
build_project.py
=================
Run this script ONCE to create the full mars_cyclegan_v2 project structure.

    python build_project.py

It creates all folders and empty placeholder files.
You then paste code into each file as instructed.
"""

import os

# ── Project root (sibling to your existing mars_cyclegan folder) ──
ROOT = "mars_cyclegan_v2"

# ── Full folder + file tree ────────────────────────────────────────
STRUCTURE = {
    # ── Core config ──────────────────────────────────────────────
    "config.py": "# Central config — all hyperparams live here\n",
    "requirements.txt": (
        "torch>=2.0\ntorchvision\npillow\nnumpy\n"
        "ultralytics\nstreamlit>=1.32\nopencv-python\n"
        "matplotlib\nscipy\ntqdm\n"
    ),
    "README.md": "# Mars Terrain CycleGAN v2 — GAN + YOLO + Navigation\n",

    # ── Data folders (images go here manually) ────────────────────
    "data/trainA/.gitkeep": "",
    "data/trainB/.gitkeep": "",
    "data/testA/.gitkeep":  "",
    "data/testB/.gitkeep":  "",
    "data/yolo_labels/.gitkeep": "",  # YOLO annotation XMLs/txts

    # ── Models ────────────────────────────────────────────────────
    "models/__init__.py": "",
    "models/cyclegan.py": "# CycleGAN Generator + Discriminator (copy from v1, paste here)\n",
    "models/yolo_wrapper.py": "# YOLOv8 wrapper for rock/terrain detection\n",

    # ── Utils ─────────────────────────────────────────────────────
    "utils/__init__.py": "",
    "utils/dataset.py":   "# Dataset + ReplayBuffer (copy from v1, paste here)\n",
    "utils/visualize.py": "# Visualisation helpers (copy from v1, paste here)\n",
    "utils/yolo_label_gen.py": "# Auto-generate YOLO labels from CycleGAN output\n",

    # ── Scripts ───────────────────────────────────────────────────
    "scripts/__init__.py": "",
    "scripts/sort_nasa_data.py":      "# Copy from v1\n",
    "scripts/download_data.py":       "# Copy from v1\n",
    "scripts/train_yolo.py":          "# Fine-tune YOLOv8 on translated Mars images\n",
    "scripts/generate_sim_terrain.py":"# Synthetic terrain generator (copy from v1 if you have it)\n",

    # ── Navigation / Robotics logic ───────────────────────────────
    "navigation/__init__.py": "",
    "navigation/hazard_map.py":    "# Build occupancy grid from YOLO detections\n",
    "navigation/path_planner.py":  "# A* / greedy path planning on hazard map\n",
    "navigation/rover_sim.py":     "# Simulated rover that uses hazard map to navigate\n",

    # ── Training ──────────────────────────────────────────────────
    "train_gan.py":  "# CycleGAN training loop (upgraded from v1 train.py)\n",
    "train_yolo.py": "# YOLO fine-tuning entry point\n",

    # ── Streamlit app ─────────────────────────────────────────────
    "app/__init__.py": "",
    "app/main.py":          "# Main Streamlit entry point\n",
    "app/tab_translate.py": "# Tab 1: CycleGAN image translation\n",
    "app/tab_detect.py":    "# Tab 2: YOLO rock/hazard detection\n",
    "app/tab_navigate.py":  "# Tab 3: Rover path planning demo\n",
    "app/tab_about.py":     "# Tab 4: Architecture explainer\n",

    # ── Checkpoints (populated during training) ───────────────────
    "checkpoints/.gitkeep": "",
    "results/.gitkeep":     "",
    "yolo_runs/.gitkeep":   "",
}


def build(root, structure):
    print(f"\n{'='*58}")
    print(f"  Building: {os.path.abspath(root)}")
    print(f"{'='*58}\n")

    created_dirs  = 0
    created_files = 0

    for rel_path, content in structure.items():
        full_path = os.path.join(root, rel_path)
        dir_path  = os.path.dirname(full_path)

        # Create parent directories
        if dir_path and not os.path.exists(dir_path):
            os.makedirs(dir_path, exist_ok=True)
            print(f"  📁  {dir_path}/")
            created_dirs += 1

        # Create file if it doesn't exist
        if not os.path.exists(full_path):
            with open(full_path, 'w', encoding='utf-8') as f:
                f.write(content)
            print(f"  📄  {rel_path}")
            created_files += 1
        else:
            print(f"  ✅  {rel_path}  (already exists, skipped)")

    print(f"\n{'='*58}")
    print(f"  ✅  Done!  {created_dirs} dirs  +  {created_files} files created")
    print(f"{'='*58}")
    print(f"""
  Next steps:
  ───────────
  1. Copy models/cyclegan.py    from mars_cyclegan/models/cyclegan.py
  2. Copy utils/dataset.py      from mars_cyclegan/utils/dataset.py
  3. Copy utils/visualize.py    from mars_cyclegan/utils/visualize.py
  4. Copy scripts/sort_nasa_data.py + download_data.py
  5. Ask Claude for:  config.py              (new)
  6. Ask Claude for:  models/yolo_wrapper.py (new)
  7. Ask Claude for:  utils/yolo_label_gen.py(new)
  8. Ask Claude for:  navigation/*.py        (new — 3 files)
  9. Ask Claude for:  train_gan.py           (upgraded)
  10. Ask Claude for: app/main.py + tabs     (upgraded 4-tab app)
""")


if __name__ == '__main__':
    build(ROOT, STRUCTURE)