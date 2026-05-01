"""
app/tab_about.py
=================
Tab 4 — Architecture Explainer
System overview, NASA context, research references
"""

import streamlit as st
import os, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from config import GAN, YOLO as YOLO_CFG, NAV, DEVICE


def render_about():

    # ── Two-column layout ──────────────────────────────────────
    col_l, col_r = st.columns([3, 2], gap="large")

    with col_l:
        # ── System pipeline diagram ────────────────────────────
        st.markdown('<div class="panel-title">▣ Full System Pipeline</div>',
                    unsafe_allow_html=True)

        pipeline_steps = [
            ("01 · INPUT",
             "NASA AI4Mars image (Curiosity / Perseverance NAVCAM)",
             "Real 256×256 grayscale terrain photograph from Mars surface"),

            ("02 · CYCLEGAN G_BA",
             "Domain translation: Real Mars → Simulated terrain style",
             f"ResNet-9 Generator · {GAN['n_res_blocks']} residual blocks · "
             f"11.4M params · LSGAN + Cycle (λ={GAN['lambda_cycle']}) + "
             f"Identity (λ={GAN['lambda_iden']}) loss"),

            ("03 · YOLOv11n",
             "Terrain feature detection on translated image",
             f"YOLOv11n Fine-Tuned · mAP50 85.1% · 1.3ms inference · "
             f"{len(YOLO_CFG['classes'])} classes: "
             + ', '.join(YOLO_CFG['classes'].values())),

            ("04 · HAZARD MAP",
             f"Build {NAV['grid_size']}×{NAV['grid_size']} occupancy grid from detections",
             f"YOLO boxes → float32 grid · Confidence-weighted hazard values · "
             f"Safety inflation: {NAV['hazard_inflate']} cells · "
             "Mirrors NASA GESTALT system (MER rovers)"),

            ("05 · A* PLANNER",
             "Find lowest-cost path through hazard grid",
             "8-connected A* · Octile distance heuristic · "
             f"Hazard weight: {NAV.get('hazard_inflate', 3.0)} · "
             "Bresenham line-of-sight smoothing · <1ms on 64×64"),

            ("06 · ROVER SIM",
             "Animate rover traversal along planned path",
             "Step-by-step animation · Live HUD telemetry · "
             "Hazard profile chart · Mission complete detection"),
        ]

        for step, title, desc in pipeline_steps:
            st.markdown(f"""
            <div class="arch-box">
              <div class="arch-label">{step}</div>
              <div style="font-family:'Barlow Condensed',sans-serif;font-size:1.0rem;
                          font-weight:700;color:#c8d8e0;margin:2px 0 4px 0;">
                {title}
              </div>
              <div class="arch-desc">{desc}</div>
            </div>
            """, unsafe_allow_html=True)

        # ── CycleGAN loss equations ────────────────────────────
        st.markdown("<br>", unsafe_allow_html=True)
        st.markdown('<div class="panel-title">▣ Loss Functions</div>',
                    unsafe_allow_html=True)

        st.markdown("""
        <div class="panel">
        <div style="font-family:'Share Tech Mono',monospace;font-size:0.72rem;
                    color:#4a8fa0;line-height:2.4;">

          <div style="color:#ff5500;margin-bottom:4px;">Adversarial (LSGAN):</div>
          L_adv = E[( D_B(G_AB(a)) - 1 )²] + E[( D_A(G_BA(b)) - 1 )²]

          <div style="color:#ff5500;margin:8px 0 4px 0;">Cycle Consistency (λ=10):</div>
          L_cyc = ||G_BA(G_AB(a)) - a||₁  +  ||G_AB(G_BA(b)) - b||₁

          <div style="color:#ff5500;margin:8px 0 4px 0;">Identity (λ=5):</div>
          L_id  = ||G_AB(b) - b||₁  +  ||G_BA(a) - a||₁

          <div style="color:#ff5500;margin:8px 0 4px 0;">Total Generator Loss:</div>
          L_G   = L_adv + λ_cyc · L_cyc + λ_id · L_id

        </div>
        </div>
        """, unsafe_allow_html=True)

    with col_r:
        # ── NASA / Research connections ────────────────────────
        st.markdown('<div class="panel-title">▣ Research Connections</div>',
                    unsafe_allow_html=True)

        connections = [
            ("NASA JPL · 2024",
             "CycleGAN + Segment Anything Model",
             "Instance-level sim-to-real domain transfer for generating "
             "realistic labelled data from synthetic Mars images. "
             "Directly mirrors this project's pipeline.",
             "tag-nasa"),
            ("NASA MER · GESTALT",
             "Terrain Safety Assessment",
             "Good Engineering System Test and Assessment for Long Term "
             "Traverses — occupancy grid hazard mapping identical to "
             "this project's HazardMap module.",
             "tag-nasa"),
            ("Google Robotics · RetinaGAN",
             "Sim-to-Real for Grasping",
             "CycleGAN variant for domain adaptation in robotic manipulation. "
             "Same unpaired translation principle applied to grasping.",
             "tag-esa"),
            ("Zhu et al. · 2017",
             "Unpaired Image-to-Image Translation",
             "Original CycleGAN paper. This project implements the full "
             "ResNet-9 architecture with LSGAN loss as specified.",
             "tag-isro"),
        ]

        for title, subtitle, desc, tag_cls in connections:
            st.markdown(f"""
            <div class="panel" style="margin-bottom:10px;">
              <div style="display:flex;align-items:center;gap:8px;margin-bottom:6px;">
                <span class="tag {tag_cls}">{title.split('·')[0].strip()}</span>
              </div>
              <div style="font-family:'Barlow Condensed',sans-serif;font-weight:700;
                          font-size:0.9rem;color:#c8d8e0;margin-bottom:4px;">
                {subtitle}
              </div>
              <div style="font-family:'Barlow',sans-serif;font-size:0.78rem;
                          color:#6a8a9a;line-height:1.5;">
                {desc}
              </div>
            </div>
            """, unsafe_allow_html=True)

        # ── System specs ───────────────────────────────────────
        st.markdown("<br>", unsafe_allow_html=True)
        st.markdown('<div class="panel-title">▣ System Specs</div>',
                    unsafe_allow_html=True)

        st.markdown(f"""
        <div class="panel">
        <div style="font-family:'Share Tech Mono',monospace;font-size:0.65rem;
                    color:#4a7080;line-height:2.2;">

          <span style="color:#ff5500;">DEVICE</span><br>
          {DEVICE.upper()}<br><br>

          <span style="color:#ff5500;">CYCLEGAN</span><br>
          Generator   ResNet-9  11.4M params<br>
          Discriminator  PatchGAN 70×70  2.8M params<br>
          Image size  {GAN['image_size']}×{GAN['image_size']}<br>
          Epochs      {GAN['epochs']}  (decay at {GAN['decay_epoch']})<br>
          VRAM        ~6 GB during training<br><br>

          <span style="color:#ff5500;">YOLOv11n — Mars Fine-Tuned</span><br>
          mAP50 &nbsp;&nbsp;&nbsp;&nbsp;&nbsp; 85.1% (Rocks/Rovers/Tracks)<br>
          mAP50-95 &nbsp;&nbsp; 61.4%<br>
          Speed &nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp; 1.3ms @ 640px<br>
          Params &nbsp;&nbsp;&nbsp;&nbsp;&nbsp; 2.6M · FLOPs 6.3B<br>
          Dataset &nbsp;&nbsp;&nbsp;&nbsp; SRL · 2564 images · 3 classes<br>
          VRAM &nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp; ~1.5 GB inference<br><br>

          <span style="color:#ff5500;">NAVIGATION</span><br>
          Grid        {NAV['grid_size']}×{NAV['grid_size']} cells<br>
          Algorithm   A* (8-connected)<br>
          Heuristic   Octile distance<br>
          Plan time   &lt;1ms<br>

        </div>
        </div>
        """, unsafe_allow_html=True)

        # ── How to use ─────────────────────────────────────────
        st.markdown("<br>", unsafe_allow_html=True)
        st.markdown('<div class="panel-title">▣ Workflow</div>',
                    unsafe_allow_html=True)

        steps = [
            ("1", "Train GAN",     "python train_gan.py"),
            ("2", "Label data",    "python utils/yolo_label_gen.py --input data/trainB --vis"),
            ("3", "Train YOLO",    "python train_yolo.py"),
            ("4", "Launch app",    "streamlit run app/main.py"),
            ("5", "Upload image",  "Translate → Detect → Navigate"),
        ]

        for num, title, cmd in steps:
            st.markdown(f"""
            <div style="display:flex;gap:10px;margin:8px 0;align-items:flex-start;">
              <div style="font-family:'Share Tech Mono',monospace;font-size:0.7rem;
                          color:#ff5500;background:rgba(255,85,0,0.1);
                          border:1px solid #ff5500;padding:2px 7px;
                          border-radius:2px;flex-shrink:0;">{num}</div>
              <div>
                <div style="font-family:'Barlow',sans-serif;font-weight:600;
                            font-size:0.82rem;color:#c8d8e0;">{title}</div>
                <div style="font-family:'Share Tech Mono',monospace;font-size:0.6rem;
                            color:#4a7080;margin-top:1px;">{cmd}</div>
              </div>
            </div>
            """, unsafe_allow_html=True)