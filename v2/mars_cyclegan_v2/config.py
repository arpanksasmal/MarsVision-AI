"""
config.py
==========
Central configuration for Mars CycleGAN v2.
All hyperparameters, paths, and VRAM budgets live here.
Edit ONLY this file to change training behaviour.

VRAM Budget (RTX 4070 8GB):
    CycleGAN training  : 6.0 GB  (runs alone)
    YOLO inference     : 1.5 GB  (runs in app, not during GAN training)
    System overhead    : 0.5 GB
    Total              : 8.0 GB  ✅
"""

import os
import torch

# ══════════════════════════════════════════════════════════════
# AUTO DEVICE DETECTION
# ══════════════════════════════════════════════════════════════

DEVICE = 'cuda' if torch.cuda.is_available() else 'cpu'

# ══════════════════════════════════════════════════════════════
# PATHS
# ══════════════════════════════════════════════════════════════

BASE_DIR        = os.path.dirname(os.path.abspath(__file__))
DATA_DIR        = os.path.join(BASE_DIR, 'data')
CHECKPOINT_DIR  = os.path.join(BASE_DIR, 'checkpoints')
RESULTS_DIR     = os.path.join(BASE_DIR, 'results')
YOLO_RUNS_DIR   = os.path.join(BASE_DIR, 'yolo_runs')
YOLO_LABELS_DIR = os.path.join(DATA_DIR, 'yolo_labels')

# ══════════════════════════════════════════════════════════════
# CYCLEGAN TRAINING CONFIG
# ══════════════════════════════════════════════════════════════

GAN = {
    'image_size'    : 256,       # 256x256 — fits in 6GB with batch=1
    'batch_size'    : 1,         # CycleGAN paper default
    'epochs'        : 80,        # 80 sufficient (200 is overkill)
    'decay_epoch'   : 40,        # LR linear decay starts here
    'lr'            : 2e-4,
    'beta1'         : 0.5,       # Adam momentum
    'lambda_cycle'  : 10.0,      # cycle-consistency loss weight
    'lambda_iden'   : 5.0,       # identity loss weight
    'n_workers'     : 0,         # 0 = safe on Windows
    'save_freq'     : 5,         # checkpoint every N epochs
    'sample_freq'   : 50,        # save image grid every N iters
    'buffer_size'   : 50,        # replay buffer size
    'ngf'           : 64,        # generator base filters
    'ndf'           : 64,        # discriminator base filters
    'n_res_blocks'  : 9,         # ResNet blocks (9 for 256px)
}

# ══════════════════════════════════════════════════════════════
# YOLO CONFIG
# ══════════════════════════════════════════════════════════════

YOLO = {
    # Model selection
    # yolo11n = nano  (1.5GB VRAM, 39.5 mAP) ← our choice
    # yolo11s = small (2.5GB VRAM, 47.0 mAP) ← if you want more accuracy
    # yolo11m = medium(4.5GB VRAM, 51.5 mAP) ← only for inference-only mode
    'model'         : r'best.pt',  ## testing latest best yolo model

    # Mars terrain classes — what YOLO will detect
    # These map to label indices 0,1,2,3,4
    'classes': {
        0: 'rock',          # navigation hazard
        1: 'sand',          # safe traversable terrain
        2: 'bedrock',       # rough but passable
        3: 'slope',         # moderate hazard
        4: 'rover_part',    # self-detection (Curiosity arm etc.)
    },

    # Training config (fine-tuning on Mars images)
    'epochs'        : 50,
    'batch_size'    : 16,        # YOLO can handle larger batches
    'image_size'    : 640,       # YOLO standard input size
    'lr0'           : 1e-3,      # initial LR
    'lrf'           : 0.01,      # final LR factor
    'momentum'      : 0.937,
    'weight_decay'  : 5e-4,
    'warmup_epochs' : 3,
    'conf_threshold': 0.25,      # detection confidence threshold
    'iou_threshold' : 0.45,      # NMS IoU threshold
    'save_dir'      : YOLO_RUNS_DIR,

    # Label generation thresholds (used by yolo_label_gen.py)
    'rock_edge_threshold'  : 45,   # Canny edge threshold for rock detection
    'rock_min_area'        : 400,  # min pixel area to count as rock (256x256 image)
    'rock_max_area'        : 8000, # max pixel area
    'sand_brightness_min'  : 140,  # avg brightness for sand regions
}

# ══════════════════════════════════════════════════════════════
# NAVIGATION CONFIG
# ══════════════════════════════════════════════════════════════

NAV = {
    'grid_size'     : 64,        # occupancy grid resolution (64x64)
    'hazard_classes': [0, 3],    # class indices treated as hazards (rock, slope)
    'safe_classes'  : [1, 2],    # class indices treated as safe (sand, bedrock)
    'hazard_inflate': 3,         # inflate hazard cells by N pixels (safety margin)
    'rover_size'    : 2,         # rover footprint in grid cells
    'start_row'     : 60,        # default start position (bottom of image)
    'goal_row'      : 3,         # default goal position (top of image)
}

# ══════════════════════════════════════════════════════════════
# STREAMLIT APP CONFIG
# ══════════════════════════════════════════════════════════════

APP = {
    'page_title'    : 'Mars Terrain Translator',
    'page_icon'     : '🔴',
    'layout'        : 'wide',
    'max_upload_mb' : 10,
    'demo_images_dir': os.path.join(BASE_DIR, 'data', 'testB'),
}

# ══════════════════════════════════════════════════════════════
# HELPER — ensure all output dirs exist
# ══════════════════════════════════════════════════════════════

def ensure_dirs():
    for d in [DATA_DIR, CHECKPOINT_DIR, RESULTS_DIR,
              YOLO_RUNS_DIR, YOLO_LABELS_DIR]:
        os.makedirs(d, exist_ok=True)

if __name__ == '__main__':
    ensure_dirs()
    print("Config loaded successfully.")
    print(f"  Device     : {DEVICE}")
    print(f"  Base dir   : {BASE_DIR}")
    print(f"  YOLO model : {YOLO['model']}")
    print(f"  Classes    : {list(YOLO['classes'].values())}")