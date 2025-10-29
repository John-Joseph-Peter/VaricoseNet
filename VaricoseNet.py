# app_varicose_streamlit.py
# Unified "Screen & Explain" app with landing page

import os
import io
import math
from pathlib import Path
import numpy as np
import pandas as pd
from PIL import Image

import streamlit as st

# ML / DL
import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision import models, transforms
from torchvision.models import resnet18, ResNet18_Weights, mobilenet_v2, MobileNet_V2_Weights
from transformers import ViTModel, AutoImageProcessor

from sklearn.preprocessing import StandardScaler
from sklearn.isotonic import IsotonicRegression
import joblib

# Image processing
import cv2
from skimage.feature import graycomatrix, graycoprops
from skimage.morphology import skeletonize
from skimage.filters import threshold_otsu, frangi
from skimage.exposure import equalize_adapthist
from skimage.morphology import remove_small_objects, binary_opening, disk

# =========================
# Paths & Artifacts
# =========================
BASE_DIR   = Path(__file__).resolve().parent
PROJ_DIR   = BASE_DIR if BASE_DIR.name == "project_varicose_veins" else BASE_DIR / "project_varicose_veins"
ASSETS_DIR = PROJ_DIR / "assets"
RESULTS_D8 = PROJ_DIR / "results" / "day8"
RESULTS_D10= PROJ_DIR / "results" / "day10"

BG_IMAGE   = ASSETS_DIR / "veiny_texture.png"
SCALER_PTH = RESULTS_D10 / "scaler_day10.joblib"
MODEL_PTH  = RESULTS_D10 / "hybrid_severity_best.pt"
CALIB_PTH  = RESULTS_D10 / "iso_calibrator.joblib"
COLS_TXT   = RESULTS_D8  / "feature_columns_day8.txt"

# =========================
# Config / constants
# =========================
VARICOSE_THRESHOLD = 0.50
DISPLAY_H = 420
TRAIN_PREV = 0.796

# =========================
# Session state for navigation
# =========================
if 'page' not in st.session_state:
    st.session_state.page = 'landing'

# =========================
# Streamlit page config & style
# =========================
st.set_page_config(
    page_title="VaricoseNet – Screening & Severity",
    page_icon="🩸",
    layout="wide",
    initial_sidebar_state="collapsed",
)

# Inject custom CSS - white background for landing, blue sidebar
st.markdown(
    """
    <style>
    /* Landing page styles */
    .landing-page {
        background: linear-gradient(135deg, #ffffff 0%, #f0f4ff 100%);
        min-height: 100vh;
    }
    
    .landing-page .block-container {
        background: transparent;
        max-width: 1200px;
        padding: 2rem 3rem;
    }
    
    /* Hero section */
    .hero-section {
        text-align: center;
        padding: 4rem 2rem 3rem 2rem;
        background: linear-gradient(135deg, #1a5bb8 0%, #2e7be6 100%);
        border-radius: 24px;
        margin-bottom: 3rem;
        box-shadow: 0 10px 40px rgba(46, 123, 230, 0.3);
    }
    
    .hero-title {
        font-size: 72px;
        font-weight: 900;
        color: #ffffff;
        margin-bottom: 1rem;
        text-shadow: 2px 2px 8px rgba(0,0,0,0.2);
        letter-spacing: -1px;
    }
    
    .hero-subtitle {
        font-size: 28px;
        color: #e6f0ff;
        margin-bottom: 1.5rem;
        font-weight: 500;
    }
    
    .hero-description {
        font-size: 18px;
        color: #d4e4ff;
        max-width: 900px;
        margin: 0 auto;
        line-height: 1.7;
    }
    
    /* Section headers */
    .section-header {
        text-align: center;
        font-size: 42px;
        font-weight: 700;
        color: #1a5bb8;
        margin: 3rem 0 2rem 0;
        position: relative;
        padding-bottom: 1rem;
    }
    
    .section-header::after {
        content: '';
        position: absolute;
        bottom: 0;
        left: 50%;
        transform: translateX(-50%);
        width: 80px;
        height: 4px;
        background: linear-gradient(90deg, #2e7be6, #5fa3ff);
        border-radius: 2px;
    }
    
    /* Stats section */
    .stats-container {
        display: flex;
        justify-content: space-around;
        gap: 2rem;
        margin: 2rem 0;
        flex-wrap: wrap;
    }
    
    .stat-card {
        flex: 1;
        min-width: 250px;
        background: white;
        border: 3px solid #2e7be6;
        border-radius: 16px;
        padding: 2rem;
        text-align: center;
        box-shadow: 0 4px 20px rgba(46, 123, 230, 0.15);
        transition: all 0.3s ease;
    }
    
    .stat-card:hover {
        transform: translateY(-5px);
        box-shadow: 0 8px 30px rgba(46, 123, 230, 0.25);
    }
    
    .stat-number {
        font-size: 48px;
        font-weight: 800;
        color: #2e7be6;
        margin-bottom: 0.5rem;
    }
    
    .stat-label {
        font-size: 16px;
        color: #333333;
        font-weight: 500;
        line-height: 1.5;
    }
    
    /* Feature grid */
    .features-grid {
        display: grid;
        grid-template-columns: repeat(auto-fit, minmax(320px, 1fr));
        gap: 1.5rem;
        margin: 2rem 0;
    }
    
    .feature-card {
        background: white;
        border: 2px solid #e0e8f5;
        border-left: 5px solid #2e7be6;
        border-radius: 12px;
        padding: 2rem;
        transition: all 0.3s ease;
        box-shadow: 0 2px 10px rgba(0,0,0,0.05);
    }
    
    .feature-card:hover {
        border-color: #2e7be6;
        box-shadow: 0 6px 25px rgba(46, 123, 230, 0.2);
        transform: translateX(5px);
    }
    
    .feature-icon {
        font-size: 36px;
        margin-bottom: 1rem;
    }
    
    .feature-title {
        font-size: 22px;
        font-weight: 700;
        color: #1a5bb8;
        margin-bottom: 0.75rem;
    }
    
    .feature-text {
        font-size: 16px;
        color: #444444;
        line-height: 1.6;
    }
    
    /* Process section */
    .process-container {
        background: linear-gradient(135deg, #f8faff 0%, #e6f0ff 100%);
        border-radius: 20px;
        padding: 3rem 2rem;
        margin: 2rem 0;
        border: 2px solid #d0e0ff;
    }
    
    .process-steps {
        display: flex;
        justify-content: space-around;
        align-items: center;
        flex-wrap: wrap;
        gap: 1rem;
    }
    
    .process-step {
        text-align: center;
        flex: 1;
        min-width: 150px;
    }
    
    .process-icon {
        font-size: 56px;
        margin-bottom: 1rem;
    }
    
    .process-label {
        font-size: 16px;
        color: #1a5bb8;
        font-weight: 600;
    }
    
    .process-arrow {
        font-size: 36px;
        color: #2e7be6;
        font-weight: bold;
    }
    
    /* Technical section */
    .tech-box {
        background: white;
        border: 2px solid #e0e8f5;
        border-radius: 16px;
        padding: 2rem;
        margin: 2rem 0;
        box-shadow: 0 4px 15px rgba(0,0,0,0.08);
    }
    
    .tech-content {
        color: #333333;
        font-size: 16px;
        line-height: 1.8;
    }
    
    .tech-content strong {
        color: #1a5bb8;
        font-size: 18px;
    }
    
    /* Disclaimer section */
    .disclaimer-box {
        background: linear-gradient(135deg, #fff3cd 0%, #ffe8a1 100%);
        border: 3px solid #ffc107;
        border-radius: 16px;
        padding: 2rem;
        margin: 3rem 0 2rem 0;
        text-align: center;
    }
    
    .disclaimer-title {
        font-size: 28px;
        font-weight: 700;
        color: #856404;
        margin-bottom: 1rem;
    }
    
    .disclaimer-text {
        font-size: 16px;
        color: #856404;
        line-height: 1.7;
        max-width: 900px;
        margin: 0 auto 1rem auto;
    }
    
    .project-info {
        font-size: 15px;
        color: #856404;
        font-weight: 600;
        margin-top: 1.5rem;
    }
    
    /* CTA Button */
    .cta-container {
        text-align: center;
        margin: 3rem 0;
    }
    
    /* Sidebar styling for app page */
    [data-testid="stSidebar"] {
        background: linear-gradient(180deg, #1a5bb8 0%, #2e7be6 100%);
    }
    
    [data-testid="stSidebar"] * {
        color: #ffffff !important;
    }
    
    [data-testid="stSidebar"] .stMarkdown {
        color: #ffffff !important;
    }
    
    /* App page styles (blue/black theme) */
    .app-page .stApp {
        background: linear-gradient(135deg, #0a0e1a 0%, #1a2332 100%);
    }
    
    .app-page .block-container {
        backdrop-filter: blur(2px);
        background: rgba(0,0,0,0.45);
        border-radius: 16px;
        padding: 2rem;
    }
    
    .app-page .stMarkdown, 
    .app-page .stText, 
    .app-page .stMetric, 
    .app-page .stAlert, 
    .app-page .stDataFrame, 
    .app-page .stHeader, 
    .app-page .stSubheader {
        color: #e6f0ff !important;
    }
    
    .blue-card {
        background: rgba(13, 35, 58, 0.75);
        border: 2px solid #2e7be6;
        border-radius: 14px;
        padding: 1.5rem;
        margin-bottom: 1rem;
    }
    
    .big-number {
        font-size: 38px;
        font-weight: 700;
        color: #ffffff;
    }
    
    .label {
        font-size: 13px;
        color: #a6c8ff;
    }
    
    .stProgress > div > div > div > div {
        background-color: #2e7be6 !important;
    }
    
    /* Button styling */
    .stButton > button {
        background: linear-gradient(135deg, #2e7be6 0%, #1a5bb8 100%);
        color: white;
        border: none;
        padding: 0.75rem 2.5rem;
        font-size: 18px;
        font-weight: 600;
        border-radius: 50px;
        transition: all 0.3s ease;
        box-shadow: 0 4px 15px rgba(46, 123, 230, 0.3);
    }
    
    .stButton > button:hover {
        transform: scale(1.05);
        box-shadow: 0 6px 25px rgba(46, 123, 230, 0.5);
    }
    </style>
    """,
    unsafe_allow_html=True,
)

# =========================
# Helper functions
# =========================
def _logit(p, eps=1e-6):
    p = np.clip(p, eps, 1 - eps)
    return np.log(p / (1 - p))

def _inv_logit(z):
    return 1.0 / (1.0 + np.exp(-z))

def adjust_for_prevalence(p_calib, pi_train, pi_deploy):
    z = _logit(p_calib)
    z_shift = z + np.log(pi_deploy / (1 - pi_deploy)) - np.log(pi_train / (1 - pi_train))
    return float(_inv_logit(z_shift))

def severity_to_band33(sev_percent: float):
    idx = int(np.clip(np.round(sev_percent / 3.0), 0, 32))
    name = f"S{idx:02d}"
    return idx, name

def handcrafted_from_pil(pil_img):
    img = np.array(pil_img.convert("RGB"))
    gray = cv2.cvtColor(img, cv2.COLOR_RGB2GRAY)
    g = gray.astype(np.float32) / 255.0
    g_eq = equalize_adapthist(g, clip_limit=0.02)
    
    t = threshold_otsu((g_eq * 255).astype(np.uint8))
    _, binary = cv2.threshold((g_eq * 255).astype(np.uint8), int(t), 255, cv2.THRESH_BINARY)
    
    try:
        vessel = frangi(g_eq, scale_range=(1, 3), scale_step=2, beta1=0.5, beta2=15)
        vessel = (vessel - vessel.min()) / (vessel.max() - vessel.min() + 1e-8)
        vessel_bin = (vessel > 0.25)
    except Exception:
        vessel_bin = (binary > 0)
    
    vessel_bin = binary_opening(vessel_bin, footprint=disk(1))
    vessel_bin = remove_small_objects(vessel_bin, min_size=30)
    
    H, W = vessel_bin.shape
    v_density = float(vessel_bin.sum()) / float(H * W)
    skel = skeletonize(vessel_bin)
    skel_len = float(skel.sum()) / float(H * W)
    
    gl = (g_eq * 255).astype(np.uint8)
    glcm = graycomatrix(gl, [5], [0], levels=256, symmetric=True, normed=True)
    glcm_dict = {
        "contrast": float(graycoprops(glcm, 'contrast')[0, 0]),
        "homogeneity": float(graycoprops(glcm, 'homogeneity')[0, 0]),
        "energy": float(graycoprops(glcm, 'energy')[0, 0]),
        "correlation": float(graycoprops(glcm, 'correlation')[0, 0]),
    }
    
    vals = gl.flatten().astype(np.float32)
    mean = float(np.mean(vals))
    var = float(np.var(vals))
    std = float(np.std(vals) + 1e-6)
    skew = float(np.mean(((vals - mean) ** 3)) / (std ** 3))
    
    feats = {
        "vein_density": v_density,
        "skeleton_length": skel_len,
        "intensity_mean": mean,
        "intensity_variance": var,
        "intensity_skewness": skew,
    }
    feats.update(glcm_dict)
    return feats

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

@st.cache_resource(show_spinner=False)
def load_resnet():
    m = resnet18(weights=ResNet18_Weights.DEFAULT)
    m = nn.Sequential(*list(m.children())[:-1]).to(DEVICE).eval()
    tfm = transforms.Compose([
        transforms.Resize((224,224)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485,0.456,0.406], std=[0.229,0.224,0.225])
    ])
    return m, tfm

@st.cache_resource(show_spinner=False)
def load_mobilenet():
    m = mobilenet_v2(weights=MobileNet_V2_Weights.DEFAULT).features.to(DEVICE).eval()
    tfm = transforms.Compose([
        transforms.Resize((224,224)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485,0.456,0.406], std=[0.229,0.224,0.225])
    ])
    return m, tfm

@st.cache_resource(show_spinner=False)
def load_vit():
    proc = AutoImageProcessor.from_pretrained("google/vit-base-patch16-224-in21k")
    model = ViTModel.from_pretrained("google/vit-base-patch16-224-in21k").eval()
    return proc, model

def deep_resnet_feats(pil_img):
    model, tfm = load_resnet()
    x = tfm(pil_img).unsqueeze(0).to(DEVICE)
    with torch.no_grad():
        f = model(x).cpu().numpy().flatten()
    return {f"f{i}_2": float(v) for i, v in enumerate(f)}

def deep_mobilenet_feats(pil_img):
    model, tfm = load_mobilenet()
    x = tfm(pil_img).unsqueeze(0).to(DEVICE)
    with torch.no_grad():
        h = model(x)
        h = nn.AdaptiveAvgPool2d((1,1))(h)
        f = h.cpu().numpy().flatten()
    return {f"f{i}_3": float(v) for i, v in enumerate(f)}

def deep_vit_feats(pil_img):
    proc, model = load_vit()
    inputs = proc(images=pil_img, return_tensors="pt")
    with torch.no_grad():
        out = model(**inputs).last_hidden_state[:,0,:].cpu().numpy().flatten()
    return {f"f{i}_4": float(v) for i, v in enumerate(out)}

class AutoEncoderBranch(nn.Module):
    def __init__(self, in_dim, latent=64):
        super().__init__()
        self.enc = nn.Sequential(
            nn.Linear(in_dim, 512), nn.ReLU(),
            nn.Dropout(0.1),
            nn.Linear(512, 256), nn.ReLU(),
            nn.Linear(256, latent)
        )
        self.dec = nn.Sequential(
            nn.Linear(latent, 256), nn.ReLU(),
            nn.Linear(256, 512), nn.ReLU(),
            nn.Linear(512, in_dim)
        )
    def forward(self, x):
        z = self.enc(x)
        recon = self.dec(z)
        return z, recon

class CNN1DBranch(nn.Module):
    def __init__(self, in_len, out_dim=64):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv1d(1,16,5,padding=2), nn.ReLU(),
            nn.Conv1d(16,32,5,padding=2), nn.ReLU(),
            nn.AdaptiveAvgPool1d(32)
        )
        self.fc = nn.Sequential(
            nn.Flatten(),
            nn.Linear(32*32,128), nn.ReLU(),
            nn.Linear(128,out_dim)
        )
    def forward(self, x):
        x = x.unsqueeze(1)
        return self.fc(self.net(x))

class HybridSeverityModel(nn.Module):
    def __init__(self, in_dim):
        super().__init__()
        self.ae  = AutoEncoderBranch(in_dim)
        self.cnn = CNN1DBranch(in_dim)
        fused = 64 + 64
        self.shared = nn.Sequential(nn.Linear(fused,128), nn.ReLU())
        self.cls = nn.Linear(128,1)
        self.reg = nn.Sequential(nn.Linear(128,1), nn.Sigmoid())
    def forward(self, x):
        z, recon = self.ae(x)
        c = self.cnn(x)
        h = self.shared(torch.cat([z,c], dim=1))
        return self.cls(h).squeeze(1), self.reg(h).squeeze(1), recon

@st.cache_resource(show_spinner=False)
def load_artifacts():
    assert SCALER_PTH.exists(), f"Missing scaler at {SCALER_PTH}"
    assert MODEL_PTH.exists(),  f"Missing model at {MODEL_PTH}"
    assert COLS_TXT.exists(),   f"Missing feature column list at {COLS_TXT}"
    scaler = joblib.load(SCALER_PTH)
    with open(COLS_TXT, "r") as f:
        cols = [line.strip() for line in f if line.strip()]
    model = HybridSeverityModel(in_dim=len(cols))
    model.load_state_dict(torch.load(MODEL_PTH, map_location="cpu"))
    model.eval()
    iso = joblib.load(CALIB_PTH) if CALIB_PTH.exists() else None
    return scaler, cols, model, iso

class GradCAM:
    def __init__(self, model, target_layer):
        self.model = model.eval()
        self.target_layer = target_layer
        self.activations = None
        self.gradients   = None
        self._fwd = target_layer.register_forward_hook(self._save_activation)
        self._bwd = target_layer.register_full_backward_hook(self._save_gradient)
    def _save_activation(self, m, i, o): self.activations = o.detach()
    def _save_gradient(self, m, gi, go): self.gradients = go[0].detach()
    def generate(self, x):
        self.model.zero_grad()
        out = self.model(x)
        out[:, out.argmax(dim=1)].backward()
        weights = self.gradients.mean(dim=(2,3), keepdim=True)
        cam = F.relu((weights * self.activations).sum(dim=1, keepdim=True))
        cam = cam.squeeze().cpu().numpy()
        cam = (cam - cam.min()) / (cam.max() + 1e-8)
        return cam

def overlay_cam(pil_img, cam, alpha=0.45, cmap="jet", out_h=DISPLAY_H):
    import matplotlib.cm as cm
    w, h = pil_img.size
    scale = out_h / float(h)
    pil_resized = pil_img.resize((int(w*scale), out_h))
    img = np.array(pil_resized.convert("RGB")) / 255.0
    cam_resized = cv2.resize(cam, (img.shape[1], img.shape[0]))
    heatmap = cm.get_cmap(cmap)(cam_resized)[..., :3]
    heatmap = (heatmap - heatmap.min()) / (heatmap.max() + 1e-8)
    overlay = (1 - alpha) * img + alpha * heatmap
    overlay = np.clip(overlay, 0, 1)
    over_pil = Image.fromarray((overlay * 255).astype(np.uint8))
    return pil_resized, over_pil

def _split_fused_columns(cols):
    hand = [
        "vein_density","skeleton_length","contrast","homogeneity",
        "energy","correlation","intensity_mean","intensity_variance","intensity_skewness"
    ]
    hand_cols = [c for c in cols if c in hand]
    deep_cols = [c for c in cols if c not in hand_cols]
    
    g2 = [c for c in deep_cols if c.endswith("_2")]
    g3 = [c for c in deep_cols if c.endswith("_3")]
    g4 = [c for c in deep_cols if c.endswith("_4")]
    
    if not g2 and not g3 and not g4:
        tmp = [c for c in deep_cols if c.startswith("f")]
        resnet_cols = tmp[:512] if len(tmp) >= 512 else tmp
        mn_cols = tmp[512:512+1280] if len(tmp) >= 512+1280 else []
        vit_cols = tmp[512+1280:512+1280+768] if len(tmp) >= 512+1280+768 else []
        return hand_cols, resnet_cols, mn_cols, vit_cols
    
    return hand_cols, g2, g3, g4

def extract_all_features(pil_img):
    SCALER, FUSED_COLS, MODEL, ISO = load_artifacts()
    
    hand_feats = handcrafted_from_pil(pil_img)
    res_feats  = deep_resnet_feats(pil_img)
    mob_feats  = deep_mobilenet_feats(pil_img)
    vit_feats  = deep_vit_feats(pil_img)
    
    row = {c: 0.0 for c in FUSED_COLS}
    
    for k, v in hand_feats.items():
        if k in row:
            row[k] = float(v)
    
    hand_cols, resnet_cols, mobilenet_cols, vit_cols = _split_fused_columns(FUSED_COLS)
    
    res_vec = np.array([res_feats[k] for k in sorted(res_feats.keys(), key=lambda x: int(x.split('_')[0][1:]))], dtype=float)
    for i, col in enumerate(resnet_cols[:len(res_vec)]):
        row[col] = float(res_vec[i])
    
    mob_vec = np.array([mob_feats[k] for k in sorted(mob_feats.keys(), key=lambda x: int(x.split('_')[0][1:]))], dtype=float)
    for i, col in enumerate(mobilenet_cols[:len(mob_vec)]):
        row[col] = float(mob_vec[i])
    
    vit_vec = np.array([vit_feats[k] for k in sorted(vit_feats.keys(), key=lambda x: int(x.split('_')[0][1:]))], dtype=float)
    for i, col in enumerate(vit_cols[:len(vit_vec)]):
        row[col] = float(vit_vec[i])
    
    df = pd.DataFrame([row])[FUSED_COLS]
    
    zero_ratio = (df.values == 0).mean()
    if zero_ratio > 0.4:
        st.warning(f"Feature sparsity warning: {zero_ratio*100:.1f}% zeros.")
    return df

def predict_from_features(df_feat):
    SCALER, FUSED_COLS, MODEL, ISO = load_artifacts()
    x = SCALER.transform(df_feat.values.astype(np.float32))
    x = torch.tensor(x, dtype=torch.float32)
    with torch.no_grad():
        logits, sev, _ = MODEL(x)
        prob_raw = torch.sigmoid(logits).cpu().numpy()
        sev  = sev.cpu().numpy() * 100.0
    prob_calib = ISO.predict(prob_raw) if ISO is not None else prob_raw
    return float(prob_raw[0]), float(prob_calib[0]), float(sev[0])

# =========================
# LANDING PAGE
# =========================
def show_landing_page():
    # ===== Custom CSS for static gradient hero + cards =====
    st.markdown("""
    <style>
    .hero {
        text-align: center;
        padding: 4rem 1rem;
        background: linear-gradient(135deg, #061826 0%, #0e2a47 50%, #153c61 100%);
        border-radius: 16px;
        margin-bottom: 2rem;
        box-shadow: 0 0 25px rgba(0,0,0,0.5);
    }
    .hero h1 {
        color: #ffffff;
        font-size: 3rem;
        margin-bottom: 0.5rem;
    }
    .hero p {
        color: #a6c8ff;
        font-size: 1.2rem;
        margin-top: 0.5rem;
    }
    .section-title {
        font-size: 1.8rem;
        color: #e6f0ff;
        margin-top: 2rem;
        text-align: center;
    }
    .feature-card {
        background: rgba(14, 40, 65, 0.8);
        border-radius: 12px;
        border: 1px solid #2e7be6;
        padding: 1rem;
        text-align: center;
        color: #dbe9ff;
        box-shadow: 0 0 8px rgba(0,0,0,0.3);
    }
    .feature-grid {
        display: grid;
        grid-template-columns: repeat(auto-fit, minmax(230px, 1fr));
        gap: 1rem;
        margin-top: 1rem;
    }
    .cta-btn {
        background: linear-gradient(90deg, #1f67e0, #449bff);
        color: white;
        border: none;
        border-radius: 10px;
        padding: 0.9rem 2rem;
        font-size: 1.1rem;
        margin-top: 2rem;
        cursor: pointer;
        transition: 0.3s;
    }
    .cta-btn:hover {
        background: linear-gradient(90deg, #2e7be6, #57b0ff);
        transform: scale(1.05);
    }
    .pipeline {
        text-align: center;
        font-size: 1.1rem;
        color: #a6c8ff;
        margin: 1rem auto;
        max-width: 700px;
    }
    .tech-badges span {
        background: rgba(46, 123, 230, 0.2);
        border: 1px solid #2e7be6;
        color: #dbe9ff;
        padding: 0.3rem 0.7rem;
        border-radius: 6px;
        margin-right: 0.4rem;
        display: inline-block;
        margin-top: 0.4rem;
    }
    .disclaimer {
        background: rgba(10,20,35,0.7);
        border-left: 4px solid #2e7be6;
        padding: 1rem;
        border-radius: 8px;
        color: #b8cffe;
        font-size: 0.9rem;
        margin-top: 2rem;
    }
    </style>
    """, unsafe_allow_html=True)

    # ===== Hero Section =====
    st.markdown("""
    <div class="hero">
        <h1>🩸 VaricoseNet</h1>
        <p>AI-Powered Screening & Severity Estimation for Varicose Veins</p>
        <p style="margin-top:1rem;">Detect. Visualize. Understand.</p>
    </div>
    """, unsafe_allow_html=True)

    # ===== Challenge / Why VaricoseNet =====
    st.markdown('<div class="section-title">💡 Why VaricoseNet?</div>', unsafe_allow_html=True)
    c1, c2, c3 = st.columns(3)
    with c1:
        st.markdown('<div class="feature-card">High misdiagnosis risk and subjective evaluation across clinicians.</div>', unsafe_allow_html=True)
    with c2:
        st.markdown('<div class="feature-card">Early detection is key to avoid complications like ulcers and thrombosis.</div>', unsafe_allow_html=True)
    with c3:
        st.markdown('<div class="feature-card">AI augments screening accuracy using multimodal feature fusion.</div>', unsafe_allow_html=True)

    # ===== Key Features =====
    st.markdown('<div class="section-title">⚙️ Key Features</div>', unsafe_allow_html=True)
    st.markdown("""
    <div class="feature-grid">
        <div class="feature-card">🧬 Hybrid Model (AE + 1D-CNN)</div>
        <div class="feature-card">📊 Fused handcrafted + deep features</div>
        <div class="feature-card">🩻 Image-based Grad-CAM explainability</div>
        <div class="feature-card">🔢 33-band severity mapping</div>
        <div class="feature-card">⚖️ Prevalence-adjusted probability</div>
        <div class="feature-card">🌐 Streamlit interactive dashboard</div>
    </div>
    """, unsafe_allow_html=True)

    # ===== Pipeline Overview =====
    st.markdown('<div class="section-title">🧠 Pipeline Overview</div>', unsafe_allow_html=True)
    st.markdown("""
    <div class="pipeline">
        📸 Image Upload → 🔍 Feature Extraction → 🔗 Fusion → 🧠 Hybrid Inference → 📈 Severity Estimation → 🩻 Explainability
    </div>
    """, unsafe_allow_html=True)

    # ===== Tech Stack =====
    st.markdown('<div class="section-title">🧩 Tech Stack</div>', unsafe_allow_html=True)
    st.markdown("""
    <div class="tech-badges" style="text-align:center;">
        <span>Python</span><span>PyTorch</span><span>Streamlit</span>
        <span>ResNet18</span><span>MobileNetV2</span><span>ViT (CLS-token)</span>
        <span>Sklearn</span><span>Grad-CAM</span><span>OpenCV</span>
    </div>
    """, unsafe_allow_html=True)

    # ===== Disclaimer + CTA =====
    st.markdown("""
    <div class="disclaimer">
    ⚠️ <b>Disclaimer:</b> VaricoseNet is a research prototype for academic purposes. It is not a certified medical diagnostic tool.
    </div>
    """, unsafe_allow_html=True)

    # ===== CTA Button =====
    cta = st.button("🚀 Launch Screening Tool", key="cta_button", use_container_width=True)
    if cta:
        st.session_state.page = "app"
        st.rerun()


# =========================
# MAIN APP PAGE
# =========================
def show_main_app():
    st.markdown('<div class="app-page">', unsafe_allow_html=True)
    
    st.title("🩸 VaricoseNet – Screening & Severity")
    st.caption("Upload a leg photo; the app predicts Varicose Vein presence and a severity score, and renders Grad-CAM overlays. Research prototype – not a clinical device.")
    
    if st.button("← Back to Landing Page"):
        st.session_state.page = 'landing'
        st.rerun()
    
    SCALER, FUSED_COLS, MODEL, ISO = load_artifacts()
    
    with st.sidebar:
        st.header("⚙️ Controls")
        deploy_prev = st.slider(
            "Assumed prevalence in your population",
            min_value=0.05, max_value=0.95, value=0.30, step=0.05,
            help="Optional prior-shift correction to adjust for different disease prevalence."
        )
        st.markdown("---")
        st.write("**📁 Artifacts**")
        st.write(f"• Model: `{MODEL_PTH.name}`")
        st.write(f"• Scaler: `{SCALER_PTH.name}`")
        if ISO is not None:
            st.write(f"• Calibrator: `{CALIB_PTH.name}`")
        st.write(f"• Columns: `{COLS_TXT.name}`")
    
    uploaded = st.file_uploader("Upload a leg photo (JPG/PNG)", type=["jpg", "jpeg", "png"])
    if uploaded is None:
        st.info("Upload an image to get started.")
        st.markdown('</div>', unsafe_allow_html=True)
        return
    
    pil_orig = Image.open(uploaded).convert("RGB")
    
    with st.spinner("Extracting features, predicting, and preparing visualizations..."):
        df_feat = extract_all_features(pil_orig)
        prob_raw, prob_calib, sev_head = predict_from_features(df_feat)
        
        prob_adj  = adjust_for_prevalence(prob_calib, TRAIN_PREV, deploy_prev)
        prob_stable = float(np.clip(0.9 * prob_adj + 0.1 * prob_calib, 0.0, 1.0))
        
        severity = float(100.0 * prob_stable)
        severity = float(np.clip(severity, 0, 100))
        
        is_varicose = (prob_stable >= VARICOSE_THRESHOLD)
        
        sev3_label = "🟢 Low" if severity < 33 else ("🟡 Moderate" if severity < 66 else "🔴 High")
        band_idx, band_name = severity_to_band33(severity)
    
    c1, c2 = st.columns([1, 1], gap="large")
    
    with c1:
        w, h = pil_orig.size
        scale = DISPLAY_H / float(h)
        pil_disp = pil_orig.resize((int(w * scale), DISPLAY_H))
        st.image(pil_disp, caption="Uploaded image", use_column_width=False)
    
    with c2:
        st.markdown('<div class="blue-card">', unsafe_allow_html=True)
        decision_txt = "✅ Positive for Varicose Veins" if is_varicose else "🟦 Negative for Varicose Veins"
        st.markdown(f'<div class="big-number">{decision_txt}</div>', unsafe_allow_html=True)
        
        st.markdown('<div class="label" style="margin-top:8px;">Severity (0–100)</div>', unsafe_allow_html=True)
        st.markdown(f'<div class="big-number">{severity:.1f}</div>', unsafe_allow_html=True)
        st.progress(min(max(severity/100.0, 0.0), 1.0))
        
        st.markdown(f'<div class="label" style="margin-top:8px;">Bands</div>', unsafe_allow_html=True)
        st.markdown(f'<div class="big-number">{band_name} &nbsp;&nbsp;•&nbsp;&nbsp; {sev3_label}</div>', unsafe_allow_html=True)
        st.markdown("</div>", unsafe_allow_html=True)
    
    st.markdown("### 🔎 Visual explanation (Grad-CAM)")
    
    try:
        res_full = resnet18(weights=ResNet18_Weights.DEFAULT).eval()
        res_target = res_full.layer3[-1].conv2
        res_cam = GradCAM(res_full, res_target)
        tfm = transforms.Compose([
            transforms.Resize((224,224)),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485,0.456,0.406], std=[0.229,0.224,0.225])
        ])
        x = tfm(pil_orig).unsqueeze(0)
        with torch.enable_grad():
            cam_res = res_cam.generate(x)
        base_res, over_res = overlay_cam(pil_orig, cam_res, out_h=DISPLAY_H)
    except Exception as e:
        base_res, over_res = pil_disp, None
        st.warning(f"ResNet Grad-CAM failed: {e}")
    
    try:
        mob_full = mobilenet_v2(weights=MobileNet_V2_Weights.DEFAULT).eval()
        mob_target = mob_full.features[-1][0] if hasattr(mob_full.features[-1], "__getitem__") else mob_full.features[-1]
        mob_cam = GradCAM(mob_full, mob_target)
        with torch.enable_grad():
            cam_mob = mob_cam.generate(x)
        base_mob, over_mob = overlay_cam(pil_orig, cam_mob, out_h=DISPLAY_H)
    except Exception as e:
        base_mob, over_mob = pil_disp, None
        st.warning(f"MobileNet Grad-CAM failed: {e}")
    
    g1, g2 = st.columns(2, gap="large")
    with g1:
        st.image(over_res if over_res is not None else base_res, caption="Grad-CAM (ResNet18)", use_column_width=False)
    with g2:
        st.image(over_mob if over_mob is not None else base_mob, caption="Grad-CAM (MobileNetV2)", use_column_width=False)
    
    with st.expander("Advanced details (for reviewers)", expanded=False):
        vd = float(df_feat.get("vein_density", pd.Series([0.0])).iloc[0]) if "vein_density" in df_feat.columns else 0.0
        st.write(f"Decision threshold: {VARICOSE_THRESHOLD:.2f}")
        st.write(f"Raw probability: {prob_raw:.3f}")
        st.write(f"Calibrated probability: {prob_calib:.3f}")
        st.write(f"Prevalence-adjusted probability: {prob_adj:.3f}")
        st.write(f"Stable probability used: {prob_stable:.3f}")
        st.write(f"Model reg-head severity (pre-stabilize): {sev_head:.1f}")
        st.write(f"Vein density (raw): {vd:.4f}")
        st.write(f"33-Band index: {band_idx} ({band_name})")
        st.markdown("**Feature snapshot (first 10 cols):**")
        st.dataframe(df_feat.iloc[:, :10])
    
    st.markdown('</div>', unsafe_allow_html=True)

# =========================
# ROUTING
# =========================
if st.session_state.page == 'landing':
    show_landing_page()
else:
    show_main_app()
    