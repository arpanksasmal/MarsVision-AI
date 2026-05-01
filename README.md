# 🔴 MarsVision AI

**Mars Terrain Intelligence System** — CycleGAN Domain Translation · YOLOv11n Fine-Tuned Detection · Terrain-Aware A* Navigation · Autonomous Rover Simulation

Built with PyTorch, Ultralytics YOLOv11, Streamlit, and OpenCV.

![Python](https://img.shields.io/badge/Python-3.10+-blue?logo=python)
![PyTorch](https://img.shields.io/badge/PyTorch-2.0+-red?logo=pytorch)
![Streamlit](https://img.shields.io/badge/Streamlit-1.32+-FF4B4B?logo=streamlit)
![YOLO](https://img.shields.io/badge/YOLOv11n-Ultralytics-00FFFF?logo=yolo)

---

## Overview

MarsVision AI is an end-to-end Mars terrain analysis pipeline with four core modules:

| Module | What it does | Inspired by |
|--------|-------------|-------------|
| **Translate** | CycleGAN converts simulated Mars images ↔ realistic NASA-style images | Domain adaptation for sim-to-real transfer |
| **Detect** | YOLOv11n fine-tuned on 2564 Mars images detects Rocks, Rovers, and Tracks | NASA AEGIS autonomous targeting |
| **Navigate** | Builds hazard occupancy grid + A* path planning around obstacles | NASA AutoNav / GESTALT |
| **Autonomous** | Live step-by-step rover mission: SENSE → PERCEIVE → MAP → PLAN → ACT | Mars 2020 autonomous driving loop |

---

## Demo

https://github.com/user-attachments/assets/mars_demo.mp4

---

## Project Structure

```
MarsVision-AI/
├── mars_demo.mp4                    # Project demo video
├── model_training/
│   ├── custom_model_training.ipynb  # YOLO training notebook
│   ├── data.yaml                    # YOLO dataset config
│   ├── data/test/                   # YOLO test images + labels
│   └── training_results/            # Metrics, confusion matrices, curves
│
└── v2/mars_cyclegan_v2/
    ├── config.py                    # Central configuration
    ├── best.pt                      # Fine-tuned YOLOv11n weights (5 MB)
    ├── train_gan.py                 # CycleGAN training script
    ├── train_yolo.py                # YOLO fine-tuning script
    ├── requirements.txt
    │
    ├── app/                         # Streamlit application
    │   ├── main.py                  # Entry point
    │   ├── tab_translate.py         # CycleGAN translation tab
    │   ├── tab_detect.py            # YOLO detection tab
    │   ├── tab_navigate.py          # A* navigation tab
    │   └── tab_autonomous.py        # Autonomous rover mission tab
    │
    ├── models/
    │   ├── cyclegan.py              # Generator + Discriminator architecture
    │   └── yolo_wrapper.py          # YOLO inference wrapper
    │
    ├── navigation/
    │   ├── hazard_map.py            # Occupancy grid from YOLO detections
    │   ├── path_planner.py          # A* pathfinding
    │   └── rover_sim.py             # Rover movement simulator
    │
    ├── utils/
    │   ├── dataset.py               # Unpaired image dataset loader
    │   ├── visualize.py             # Training visualisation helpers
    │   └── yolo_label_gen.py        # Auto label generation
    │
    ├── scripts/                     # Data download & preprocessing
    ├── checkpoints/                 # CycleGAN weights (download from Releases)
    └── test_images/                 # 8 sample Mars images for demo
```

---

## Quick Start

### 1. Clone the repo

```bash
git clone https://github.com/arpanksasmal/MarsVision-AI.git
cd MarsVision-AI
```

### 2. Install dependencies

```bash
pip install -r v2/mars_cyclegan_v2/requirements.txt
```

### 3. Download CycleGAN checkpoint

Download `epoch_050.pth` from the [Releases page](https://github.com/arpanksasmal/MarsVision-AI/releases) and place it in:

```
v2/mars_cyclegan_v2/checkpoints/epoch_050.pth
```

### 4. Run the app

```bash
cd v2/mars_cyclegan_v2
streamlit run app/main.py
```

---

## Model Performance

### YOLOv11n — Fine-Tuned on Mars Terrain

| Metric | Value |
|--------|-------|
| Dataset | 2564 images (Rocks · Rovers · Tracks) |
| mAP50 | 85.1% |
| Inference | ~1.3 ms @ 640px |
| Model size | 5.2 MB |

### CycleGAN — Domain Translation

| Metric | Value |
|--------|-------|
| Training | 50 epochs on 500 image pairs |
| Architecture | ResNet-9 blocks, 256×256 |
| GPU | RTX 4070 (8 GB VRAM) |

---

## Datasets

- **CycleGAN training images**: [AI4Mars — Kaggle](https://www.kaggle.com/datasets/yash92328/ai4mars-terrainaware-autonomous-driving-on-mars)
- **YOLO training dataset**: Sourced from Roboflow (Rocks, Rovers, Tracks — 3 classes)
- **NASA source**: [AI4Mars on NASA Open Data](https://data.nasa.gov/Space-Science/AI4Mars-A-Dataset-for-Terrain-Aware-Autonomous-Dri/cykx-waxb)

---

## Tech Stack

- **PyTorch 2.0+** — CycleGAN training
- **Ultralytics YOLOv11** — Object detection
- **Streamlit** — Interactive web UI
- **OpenCV** — Image processing & heatmaps
- **SciPy** — A* pathfinding
- **NumPy / Matplotlib** — Data processing & visualisation

---

## License

This project is for educational and research purposes.

---

*Built by [Arpan Kumar Sasmal](https://github.com/arpanksasmal)*
