"""
app/tab_translate.py
FIXES: translate button under input image, 3 KPIs only (no checkpoint), clean layout
"""
import os, sys, io, time
import numpy as np
import streamlit as st
from PIL import Image
import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from config import GAN, CHECKPOINT_DIR, DATA_DIR, DEVICE


@st.cache_resource(show_spinner=False)
def _load_gen(ck_path, direction):
    from models.cyclegan import Generator
    G = Generator(input_nc=3, output_nc=3,
                  ngf=GAN['ngf'], n_residual_blocks=GAN['n_res_blocks']).to(DEVICE)
    ck = torch.load(ck_path, map_location=DEVICE)
    key = 'G_AB' if direction == 'AB' else 'G_BA'
    if isinstance(ck, dict) and key in ck:
        G.load_state_dict(ck[key])
    else:
        G.load_state_dict(ck)
    G.eval()
    return G


def _to_pil(tensor):
    img = tensor.squeeze(0).cpu().detach().numpy()
    img = np.clip(img*0.5+0.5,0,1)*255
    return Image.fromarray(img.astype(np.uint8).transpose(1,2,0))


def _to_tensor(pil, size=256):
    from torchvision import transforms
    tf = transforms.Compose([
        transforms.Resize(size, Image.BICUBIC),
        transforms.CenterCrop(size),
        transforms.ToTensor(),
        transforms.Normalize((0.5,0.5,0.5),(0.5,0.5,0.5)),
    ])
    return tf(pil).unsqueeze(0).to(DEVICE)


def _ckpts():
    if not os.path.exists(CHECKPOINT_DIR): return []
    return sorted([f for f in os.listdir(CHECKPOINT_DIR) if f.endswith('.pth')], reverse=True)


def _demos():
    d = os.path.join(DATA_DIR, 'testB')
    if not os.path.exists(d): return []
    return [os.path.join(d,f) for f in sorted(os.listdir(d))
            if os.path.splitext(f)[1].lower() in {'.jpg','.jpeg','.png'}][:8]


def render_translate():
    col_ctrl, col_main = st.columns([1, 3], gap="large")

    with col_ctrl:
        st.markdown('<div class="panel"><div class="panel-title">⬡ Model Config</div>',
                    unsafe_allow_html=True)
        ckpts = _ckpts()
        if ckpts:
            sel_ck  = st.selectbox("Checkpoint", ckpts, label_visibility='visible')
            ck_path = os.path.join(CHECKPOINT_DIR, sel_ck)
        else:
            st.warning("No checkpoints found.\nTrain first: `python train_gan.py`")
            sel_ck = None; ck_path = None

        direction = st.radio("Direction",
                             ["A → B  (Sim → Real)", "B → A  (Real → Sim)"],
                             index=0)
        dir_key = "AB" if "A →" in direction else "BA"
        st.markdown('</div>', unsafe_allow_html=True)

        st.markdown(f"""
        <div class="panel"><div class="panel-title">⬡ Architecture</div>
        <div class="panel-body">
        Generator &nbsp;&nbsp; ResNet-9<br>
        Params &nbsp;&nbsp;&nbsp;&nbsp; 11.4M<br>
        Disc &nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp; PatchGAN 70×70<br>
        Loss &nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp; LSGAN + Cycle<br>
        λ_cycle &nbsp;&nbsp;&nbsp; {GAN['lambda_cycle']}<br>
        λ_iden &nbsp;&nbsp;&nbsp;&nbsp; {GAN['lambda_iden']}<br>
        Image &nbsp;&nbsp;&nbsp;&nbsp;&nbsp; {GAN['image_size']}×{GAN['image_size']}<br>
        Device &nbsp;&nbsp;&nbsp;&nbsp; {DEVICE.upper()}
        </div></div>""", unsafe_allow_html=True)

    with col_main:
        ut1, ut2 = st.tabs(["  Upload  ", "  Demo Images  "])
        input_pil = None

        with ut1:
            up = st.file_uploader("Upload image", type=['jpg','jpeg','png'],
                                  label_visibility='collapsed')
            if up:
                # Track file identity — clear old result when a NEW image is uploaded
                file_id = f"{up.name}_{up.size}"
                if st.session_state.get('_translate_file_id') != file_id:
                    st.session_state.pop('translated_pil', None)
                    st.session_state.pop('translate_ms', None)
                    st.session_state['_translate_file_id'] = file_id
                input_pil = Image.open(up).convert('RGB')

        with ut2:
            demos = _demos()
            if demos:
                dc = st.columns(min(4, len(demos)))
                for i,(col,fp) in enumerate(zip(dc, demos[:4])):
                    with col:
                        st.image(Image.open(fp).resize((120,120)),
                                 use_container_width=True)
                        if st.button(f"Use #{i+1}", key=f"demo_{i}"):
                            if st.session_state.get('demo_img') != fp:
                                st.session_state.pop('translated_pil', None)
                                st.session_state.pop('translate_ms', None)
                            st.session_state['demo_img'] = fp
                if 'demo_img' in st.session_state:
                    input_pil = Image.open(st.session_state['demo_img']).convert('RGB')
            else:
                st.info("Place images in data/testB/ for demo mode.")

        st.markdown("---")

        # Clear stale result if user switched translation direction
        dir_key_tracked = st.session_state.get('_translate_dir_key')
        if dir_key_tracked is not None and dir_key_tracked != dir_key:
            st.session_state.pop('translated_pil', None)
            st.session_state.pop('translate_ms', None)
        st.session_state['_translate_dir_key'] = dir_key

        if input_pil and ck_path:
            cin, cgap, cout = st.columns([10,1,10])

            with cin:
                st.image(input_pil, use_container_width=True)
                in_lbl = "Domain B (Real)" if "B →" in direction else "Domain A (Sim)"
                st.markdown(f'<div class="img-cap">INPUT · {in_lbl}</div>',
                            unsafe_allow_html=True)
                st.markdown("<div style='height:8px'></div>", unsafe_allow_html=True)
                run = st.button("⬡  TRANSLATE", key="btn_translate")

            with cgap:
                st.markdown(
                    '<div style="display:flex;align-items:center;justify-content:center;'
                    'height:260px;font-size:2rem;color:#ff4400;">→</div>',
                    unsafe_allow_html=True)

            with cout:
                if run:
                    with st.spinner("Translating..."):
                        try:
                            G  = _load_gen(ck_path, dir_key)
                            t0 = time.time()
                            with torch.no_grad():
                                out_t = G(_to_tensor(input_pil, GAN['image_size']))
                            ms = (time.time()-t0)*1000
                            out_pil = _to_pil(out_t)
                            # save for Detect tab
                            st.session_state['translated_pil'] = out_pil
                            st.session_state['translate_ms']   = ms
                        except Exception as e:
                            st.error(f"Translation failed: {e}")

                if 'translated_pil' in st.session_state:
                    out_pil = st.session_state['translated_pil']
                    ms      = st.session_state.get('translate_ms', 0)

                    st.image(out_pil, use_container_width=True)
                    out_lbl = "Domain A (Sim)" if "A →" in direction else "Domain B (Real)"
                    st.markdown(f'<div class="img-cap">OUTPUT · {out_lbl}</div>',
                                unsafe_allow_html=True)
                    st.markdown("<div style='height:8px'></div>", unsafe_allow_html=True)

                    # 3 KPIs only — no checkpoint card
                    in_a  = np.array(input_pil.resize((64,64)))
                    out_a = np.array(out_pil.resize((64,64)))
                    bd    = float(out_a.mean()) - float(in_a.mean())
                    bsgn  = "+" if bd > 0 else ""

                    m1, m2, m3 = st.columns(3)
                    for cm, val, lbl, cls in zip(
                        [m1, m2, m3],
                        [f"{ms:.0f}ms", f"{bsgn}{bd:.1f}", f"{GAN['image_size']}px"],
                        ["Inference", "Brightness Δ", "Resolution"],
                        ["", "kpi-warn", "kpi-safe"],
                    ):
                        with cm:
                            st.markdown(f"""
                            <div class="kpi {cls}">
                              <div class="kpi-val">{val}</div>
                              <div class="kpi-lbl">{lbl}</div>
                            </div>""", unsafe_allow_html=True)

                    st.markdown("<div style='height:8px'></div>", unsafe_allow_html=True)
                    buf = io.BytesIO()
                    out_pil.save(buf, format='PNG')
                    st.download_button("⬡  DOWNLOAD OUTPUT",
                                       data=buf.getvalue(),
                                       file_name="mars_translated.png",
                                       mime="image/png",
                                       use_container_width=True)
                else:
                    st.markdown("""
                    <div style="height:260px;background:#0a1014;border:1px dashed #1a3040;
                    border-radius:2px;display:flex;align-items:center;justify-content:center;">
                    <span style="font-family:'Share Tech Mono',monospace;font-size:0.72rem;
                    color:#1a3040;letter-spacing:0.2em;">AWAITING TRANSLATION</span>
                    </div>""", unsafe_allow_html=True)

        elif not input_pil:
            st.markdown("""
            <div style="text-align:center;padding:80px 0;color:#1a3040;">
              <div style="font-size:3rem">🔴</div>
              <div style="font-family:'Share Tech Mono',monospace;font-size:0.82rem;
              color:#1a3545;letter-spacing:0.2em;margin-top:14px;">
              UPLOAD AN IMAGE OR SELECT A DEMO TO BEGIN</div>
            </div>""", unsafe_allow_html=True)
        else:
            st.warning("No checkpoints found. Run `python train_gan.py` first.")