"""
app/main.py  — Mars Terrain Intelligence System v2
Run: streamlit run app/main.py
"""
import sys, os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import streamlit as st

st.set_page_config(
    page_title="Mars Terrain AI", page_icon="🔴",
    layout="wide", initial_sidebar_state="collapsed",
)

st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Orbitron:wght@600;900&family=Rajdhani:wght@500;600;700&family=Share+Tech+Mono&display=swap');

html, body, [class*="css"] {
    background-color:#060a0d !important;
    color:#d4e8f0 !important;
    font-family:'Rajdhani',sans-serif !important;
}
/* Full width — remove Streamlit's default max-width padding on block container */
.block-container {
    padding-top:0 !important;
    padding-left:1rem !important;
    padding-right:1rem !important;
    max-width:100% !important;
}
#MainMenu, footer, header { visibility:hidden; }

/* scanline texture */
body::after {
    content:''; position:fixed; top:0;left:0;right:0;bottom:0;
    background:repeating-linear-gradient(
        0deg,transparent,transparent 3px,rgba(0,0,0,0.04) 3px,rgba(0,0,0,0.04) 4px);
    pointer-events:none; z-index:9999;
}

/* ── Full-width header bar ─────────────────────── */
.app-header-bar {
    width:100%;
    background: linear-gradient(90deg, #0e0200, #140800, #0e0200);
    border-bottom: 2px solid #ff4400;
    padding: 14px 32px 12px 32px;
    display: flex;
    align-items: center;
    justify-content: space-between;
    margin-bottom: 16px;
    box-sizing: border-box;
}
.header-left {}
.app-title {
    font-family:'Orbitron',monospace; font-size:1.9rem; font-weight:900;
    color:#ff4400; text-shadow:0 0 24px rgba(255,68,0,0.45);
    letter-spacing:0.05em; line-height:1; margin:0;
    white-space: nowrap;
}
.app-sub {
    font-family:'Share Tech Mono',monospace; font-size:0.76rem;
    color:#3a6878; letter-spacing:0.18em; text-transform:uppercase; margin:5px 0 0;
}
.header-right {
    display:flex; align-items:center; gap:14px; flex-shrink:0;
}
.status-dot {
    width:8px; height:8px; border-radius:50%; background:#00ff88;
    box-shadow:0 0 10px #00ff88; display:inline-block;
    animation:blink 2s infinite;
}
@keyframes blink { 0%,100%{opacity:1} 50%{opacity:0.2} }
.status-txt {
    font-family:'Share Tech Mono',monospace; font-size:0.76rem;
    color:#3a6878; letter-spacing:0.16em; text-transform:uppercase;
    white-space:nowrap;
}
.badge {
    font-family:'Share Tech Mono',monospace; font-size:0.68rem;
    letter-spacing:0.10em; text-transform:uppercase;
    padding:3px 10px; border-radius:2px; white-space:nowrap;
}
.badge-nasa { background:rgba(255,68,0,0.15);  color:#ff4400; border:1px solid #ff4400; }
.badge-esa  { background:rgba(0,110,255,0.12); color:#5599ff; border:1px solid #2255cc; }
.badge-isro { background:rgba(0,200,80,0.12);  color:#00cc55; border:1px solid #009940; }
.badge-live { background:rgba(0,255,136,0.12); color:#00ff88; border:1px solid #00cc66; }

/* ── Tabs ──────────────────────────────────────── */
.stTabs [data-baseweb="tab-list"] {
    background:transparent !important; border-bottom:1px solid #142030 !important; gap:0 !important;
}
.stTabs [data-baseweb="tab"] {
    font-family:'Share Tech Mono',monospace !important; font-size:0.82rem !important;
    letter-spacing:0.18em !important; text-transform:uppercase !important;
    color:#2a5570 !important; background:transparent !important; border:none !important;
    border-bottom:3px solid transparent !important; padding:12px 32px !important;
    transition:all 0.2s !important;
}
.stTabs [aria-selected="true"] {
    color:#ff4400 !important; border-bottom:3px solid #ff4400 !important;
    background:rgba(255,68,0,0.06) !important;
}
.stTabs [data-baseweb="tab"]:hover { color:#ff7744 !important; }
.stTabs [data-baseweb="tab-panel"] { padding-top:20px !important; }

/* ── Panels ────────────────────────────────────── */
.panel {
    background:#0c1318; border:1px solid #142030; border-top:2px solid #ff4400;
    padding:18px 20px; border-radius:2px; margin-bottom:16px;
}
.panel-title {
    font-family:'Share Tech Mono',monospace; font-size:0.80rem; font-weight:700;
    color:#ff4400; letter-spacing:0.22em; text-transform:uppercase;
    margin-bottom:14px; border-bottom:1px solid #142030; padding-bottom:8px;
}
.panel-body {
    font-family:'Share Tech Mono',monospace; font-size:0.76rem; color:#4a7888; line-height:2.1;
}

/* ── KPI cards ─────────────────────────────────── */
.kpi {
    background:#0a1014; border:1px solid #142030; border-left:3px solid #ff4400;
    padding:14px 10px; text-align:center; border-radius:2px;
}
.kpi-val {
    font-family:'Orbitron',monospace; font-size:1.4rem; font-weight:600;
    color:#ff4400; line-height:1.1;
}
.kpi-lbl {
    font-family:'Share Tech Mono',monospace; font-size:0.66rem;
    color:#2a5570; letter-spacing:0.18em; text-transform:uppercase; margin-top:5px;
}
.kpi-safe { border-left-color:#00cc55; }
.kpi-safe .kpi-val { color:#00cc55; }
.kpi-warn { border-left-color:#ffaa00; }
.kpi-warn .kpi-val { color:#ffaa00; }

/* ── Buttons ───────────────────────────────────── */
.stButton > button {
    font-family:'Share Tech Mono',monospace !important; font-size:0.84rem !important;
    letter-spacing:0.20em !important; text-transform:uppercase !important;
    background:transparent !important; border:1.5px solid #ff4400 !important;
    color:#ff4400 !important; padding:12px 28px !important;
    border-radius:2px !important; width:100% !important; transition:all 0.2s !important;
}
.stButton > button:hover {
    background:rgba(255,68,0,0.12) !important;
    box-shadow:0 0 18px rgba(255,68,0,0.3) !important;
}

/* ── File uploader ─────────────────────────────── */
[data-testid="stFileUploader"] {
    background:#0a1014 !important; border:1px dashed #1a3545 !important; border-radius:2px !important;
}
[data-testid="stFileUploader"] p,
[data-testid="stFileUploader"] span {
    font-family:'Share Tech Mono',monospace !important; font-size:0.80rem !important; color:#3a6070 !important;
}

/* ── Form labels ───────────────────────────────── */
.stSelectbox label, .stRadio label, .stSlider label, .stCheckbox label {
    font-family:'Rajdhani',sans-serif !important; font-size:1.0rem !important;
    font-weight:600 !important; color:#90bac8 !important;
}
.stSelectbox > div > div {
    background:#0a1014 !important; border:1px solid #1a3545 !important;
    font-family:'Share Tech Mono',monospace !important; font-size:0.82rem !important; color:#c8dce8 !important;
}
.stRadio [data-testid="stMarkdownContainer"] p {
    font-family:'Rajdhani',sans-serif !important; font-size:0.96rem !important;
    color:#90bac8 !important; font-weight:500 !important;
}
.stSlider > div > div > div > div { background:#ff4400 !important; }
.stCheckbox > label span {
    font-family:'Rajdhani',sans-serif !important; font-size:0.96rem !important; color:#90bac8 !important;
}

/* ── Image captions ────────────────────────────── */
.img-cap {
    font-family:'Share Tech Mono',monospace; font-size:0.72rem; color:#2a5570;
    letter-spacing:0.18em; text-transform:uppercase; text-align:center;
    padding:7px 0 4px; border-top:1px solid #142030; margin-top:4px;
}

/* ── Alerts ────────────────────────────────────── */
[data-testid="stAlert"] {
    background:#0a1014 !important; border:1px solid #1a3040 !important;
    border-left:3px solid #3a7090 !important;
    font-family:'Rajdhani',sans-serif !important; font-size:0.96rem !important;
}

/* ── Download button ───────────────────────────── */
[data-testid="stDownloadButton"] > button {
    font-family:'Share Tech Mono',monospace !important; font-size:0.80rem !important;
    letter-spacing:0.16em !important; text-transform:uppercase !important;
    background:transparent !important; border:1.5px solid #2a5570 !important;
    color:#5a8a9a !important; width:100% !important; padding:10px !important;
}
[data-testid="stDownloadButton"] > button:hover {
    border-color:#ff4400 !important; color:#ff4400 !important;
}

/* General text */
p, li { font-size:0.96rem !important; line-height:1.6 !important; }
.panel-body div, .panel-body span { font-size:0.76rem !important; }
::-webkit-scrollbar { width:4px; }
::-webkit-scrollbar-track { background:#060a0d; }
::-webkit-scrollbar-thumb { background:#1a3545; border-radius:2px; }
::-webkit-scrollbar-thumb:hover { background:#ff4400; }
</style>
""", unsafe_allow_html=True)

# ── Full-width header (outside any column) ─────────────────────
st.markdown("""
<div class="app-header-bar">
  <div class="header-left">
    <div class="app-title">🔴 Mars Terrain Intelligence</div>
    <div class="app-sub">CycleGAN · YOLOv11n Fine-Tuned · Terrain-Aware A* Navigation · Autonomous Rover Loop · NASA AI4Mars Dataset</div>
  </div>
  <div class="header-right">
    <span class="status-dot"></span>
    <span class="status-txt">System Online</span>
    <span class="badge badge-nasa">NASA JPL</span>
    <span class="badge badge-esa">ESA ExoMars</span>
    <span class="badge badge-isro">ISRO</span>
    <span class="badge badge-live">Live Demo</span>
  </div>
</div>
""", unsafe_allow_html=True)

from app.tab_translate  import render_translate
from app.tab_detect     import render_detect
from app.tab_navigate   import render_navigate
from app.tab_about      import render_about
from app.tab_autonomous import render_autonomous

t1, t2, t3, t4, t5 = st.tabs([
    "⬡  TRANSLATE",
    "◈  DETECT",
    "⬢  NAVIGATE",
    "⬟  AUTONOMOUS",
    "▣  ARCHITECTURE",
])
with t1: render_translate()
with t2: render_detect()
with t3: render_navigate()
with t4: render_autonomous()
with t5: render_about()