import streamlit as st
import cv2
import numpy as np
import onnxruntime as ort
import os
import io
import gc
import base64
import zipfile
from PIL import Image
import pytoshop
from pytoshop.user import nested_layers
from rapidocr_onnxruntime import RapidOCR
from brush_component import st_editor_canvas

# 1. Page Configuration
st.set_page_config(
    page_title="Manga & Manhwa Cleaner Studio Pro",
    page_icon="⬛",
    layout="wide",
    initial_sidebar_state="collapsed"
)

# Custom RTL Styling
st.markdown("""
<style>
    @import url('https://fonts.googleapis.com/css2?family=Vazirmatn:wght@300;400;600;700;900&display=swap');
    
    html, body, [class*="css"] {
        font-family: 'Vazirmatn', sans-serif;
        direction: rtl;
        text-align: right;
    }
    .main-title {
        font-size: 2.1rem;
        font-weight: 800;
        background: linear-gradient(135deg, #38bdf8 0%, #818cf8 100%);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        margin-bottom: 0.2rem;
    }
    .sub-title {
        color: #94a3b8;
        font-size: 1rem;
        margin-bottom: 1.2rem;
    }
    .stDownloadButton button {
        width: 100%;
        background-color: #2563eb !important;
        color: white !important;
        border-radius: 8px !important;
        font-weight: 600 !important;
    }
</style>
""", unsafe_allow_html=True)

# 2. Load Models (Cached & Portable)
@st.cache_resource
def load_models():
    base_dir = os.path.dirname(os.path.abspath(__file__))
    local_det = os.path.join(base_dir, 'models', 'comic-text-detector.onnx')
    local_lama = os.path.join(base_dir, 'models', 'lama_fp32.onnx')

    det_path = local_det if os.path.exists(local_det) else os.path.expanduser('~/manga_cleaner_models/comic-text-detector.onnx')
    lama_path = local_lama if os.path.exists(local_lama) else os.path.expanduser('~/manga_cleaner_models/lama_fp32.onnx')
    
    sess_options = ort.SessionOptions()
    sess_options.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    sess_options.intra_op_num_threads = 0  # Auto-detect CPU cores/threads
    
    providers = ort.get_available_providers()
    preferred = ['CUDAExecutionProvider', 'CPUExecutionProvider'] if 'CUDAExecutionProvider' in providers else ['CPUExecutionProvider']
    
    sess_det = ort.InferenceSession(det_path, sess_options, providers=preferred)
    sess_lama = ort.InferenceSession(lama_path, sess_options, providers=preferred)
    ocr_engine = RapidOCR()
    return sess_det, sess_lama, ocr_engine, sess_lama.get_providers()[0]

sess_det, sess_lama, ocr_engine, active_provider = load_models()

# 3. Helpers: PSD & Transparent Red Mask PNG Encoding
def create_layered_psd_bytes(orig_bgr: np.ndarray, clean_bgr: np.ndarray) -> bytes:
    h, w = orig_bgr.shape[:2]
    orig_rgb = cv2.cvtColor(orig_bgr, cv2.COLOR_BGR2RGB)
    clean_rgb = cv2.cvtColor(clean_bgr, cv2.COLOR_BGR2RGB)
    alpha = np.full((h, w), 255, dtype=np.uint8)

    layer_orig = nested_layers.Image(
        name='Original',
        visible=True, opacity=255, group_id=0,
        blend_mode=pytoshop.enums.BlendMode.normal,
        top=0, left=0, bottom=h, right=w,
        channels={-1: alpha, 0: orig_rgb[:, :, 0], 1: orig_rgb[:, :, 1], 2: orig_rgb[:, :, 2]}
    )
    layer_clean = nested_layers.Image(
        name='Cleaned_AI',
        visible=True, opacity=255, group_id=0,
        blend_mode=pytoshop.enums.BlendMode.normal,
        top=0, left=0, bottom=h, right=w,
        channels={-1: alpha, 0: clean_rgb[:, :, 0], 1: clean_rgb[:, :, 1], 2: clean_rgb[:, :, 2]}
    )

    psd = nested_layers.nested_layers_to_psd(
        [layer_clean, layer_orig],
        color_mode=pytoshop.enums.ColorMode.rgb,
        compression=pytoshop.enums.Compression.raw
    )
    buf = io.BytesIO()
    psd.write(buf)
    return buf.getvalue()

def encode_mask_overlay_b64(mask_gray: np.ndarray) -> str:
    h, w = mask_gray.shape[:2]
    max_w = 760
    if w > max_w:
        scale = max_w / w
        mask_small = cv2.resize(mask_gray, (max_w, max(1, int(h * scale))), interpolation=cv2.INTER_NEAREST)
    else:
        mask_small = mask_gray

    sh, sw = mask_small.shape[:2]
    rgba = np.zeros((sh, sw, 4), dtype=np.uint8)
    on = mask_small > 10
    rgba[on] = [239, 68, 68, 180]  # Semi-transparent red RGBA
    pil_img = Image.fromarray(rgba, mode="RGBA")
    buf = io.BytesIO()
    pil_img.save(buf, format="PNG")
    return base64.b64encode(buf.getvalue()).decode("utf-8")

# 4. High-Precision LaMa Inference (1:1 Native 512x512 Windowing + Soft Feathered Blending + 2-Pass)
def _run_lama_512(crop_bgr: np.ndarray, mask_bin: np.ndarray) -> np.ndarray:
    rgb = cv2.cvtColor(crop_bgr, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
    rgb = np.transpose(rgb, (2, 0, 1))[np.newaxis, ...]
    m_in = (mask_bin.astype(np.float32) / 255.0 > 0.5).astype(np.float32)[np.newaxis, np.newaxis, ...]
    out = sess_lama.run(None, {'image': rgb, 'mask': m_in})[0][0]
    out_img = np.clip(np.transpose(out, (1, 2, 0)), 0, 255).astype(np.uint8)
    return cv2.cvtColor(out_img, cv2.COLOR_RGB2BGR)

def _inpaint_single_box(img_bgr: np.ndarray, mask_gray: np.ndarray, x: int, y: int, bw: int, bh: int, high_precision: bool = True) -> np.ndarray:
    h, w = img_bgr.shape[:2]
    cx, cy = x + bw // 2, y + bh // 2

    if bw <= 420 and bh <= 420:
        x1, y1 = cx - 256, cy - 256
        x2, y2 = x1 + 512, y1 + 512

        pad_l, pad_t = max(0, -x1), max(0, -y1)
        pad_r, pad_b = max(0, x2 - w), max(0, y2 - h)
        sx1, sy1, sx2, sy2 = max(0, x1), max(0, y1), min(w, x2), min(h, y2)

        patch_img = img_bgr[sy1:sy2, sx1:sx2]
        patch_msk = mask_gray[sy1:sy2, sx1:sx2]

        if pad_l or pad_t or pad_r or pad_b:
            patch_img = cv2.copyMakeBorder(patch_img, pad_t, pad_b, pad_l, pad_r, cv2.BORDER_REFLECT_101)
            patch_msk = cv2.copyMakeBorder(patch_msk, pad_t, pad_b, pad_l, pad_r, cv2.BORDER_CONSTANT, value=0)

        out_512 = _run_lama_512(patch_img, patch_msk)
        if high_precision:
            out_512 = _run_lama_512(out_512, patch_msk)

        valid_out = out_512[pad_t:512 - pad_b, pad_l:512 - pad_r]
        valid_msk = mask_gray[sy1:sy2, sx1:sx2]

        alpha = cv2.GaussianBlur(valid_msk.astype(np.float32) / 255.0, (5, 5), 0)[..., np.newaxis]
        alpha = np.where(valid_msk[..., np.newaxis] > 0, np.clip(alpha * 1.4, 0.0, 1.0), 0.0)

        orig_region = img_bgr[sy1:sy2, sx1:sx2].astype(np.float32)
        blended = valid_out.astype(np.float32) * alpha + orig_region * (1.0 - alpha)
        img_bgr[sy1:sy2, sx1:sx2] = np.clip(blended, 0, 255).astype(np.uint8)
        return img_bgr

    pad = max(int(max(bw, bh) * 0.25), 64)
    x1, y1 = max(0, x - pad), max(0, y - pad)
    x2, y2 = min(w, x + bw + pad), min(h, y + bh + pad)
    side = max(x2 - x1, y2 - y1)
    x1_sq, y1_sq = max(0, cx - side // 2), max(0, cy - side // 2)
    x2_sq, y2_sq = min(w, x1_sq + side), min(h, y1_sq + side)
    x1_sq, y1_sq = max(0, x2_sq - side), max(0, y2_sq - side)

    crop_img = img_bgr[y1_sq:y2_sq, x1_sq:x2_sq]
    crop_msk = mask_gray[y1_sq:y2_sq, x1_sq:x2_sq]
    ch_sq, cw_sq = crop_img.shape[:2]

    c_512 = cv2.resize(crop_img, (512, 512), interpolation=cv2.INTER_AREA)
    m_512 = cv2.resize(crop_msk, (512, 512), interpolation=cv2.INTER_NEAREST)

    out_512 = _run_lama_512(c_512, m_512)
    if high_precision:
        out_512 = _run_lama_512(out_512, m_512)

    inp_crop = cv2.resize(out_512, (cw_sq, ch_sq), interpolation=cv2.INTER_LANCZOS4)
    alpha = cv2.GaussianBlur(crop_msk.astype(np.float32) / 255.0, (5, 5), 0)[..., np.newaxis]
    alpha = np.where(crop_msk[..., np.newaxis] > 0, np.clip(alpha * 1.4, 0.0, 1.0), 0.0)

    blended = inp_crop.astype(np.float32) * alpha + crop_img.astype(np.float32) * (1.0 - alpha)
    img_bgr[y1_sq:y2_sq, x1_sq:x2_sq] = np.clip(blended, 0, 255).astype(np.uint8)
    return img_bgr

def inpaint_with_mask(img_bgr: np.ndarray, mask_gray: np.ndarray, high_precision: bool = True, progress_callback=None) -> np.ndarray:
    merge_k = cv2.getStructuringElement(cv2.MORPH_RECT, (25, 25))
    merged = cv2.dilate(mask_gray, merge_k)
    contours, _ = cv2.findContours(merged, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

    clean_img = img_bgr.copy()
    valid_contours = [c for c in contours if cv2.boundingRect(c)[2] * cv2.boundingRect(c)[3] >= 30]
    total_blocks = len(valid_contours)

    for i, cnt in enumerate(valid_contours):
        if progress_callback:
            progress_callback(i + 1, total_blocks)
        x, y, bw, bh = cv2.boundingRect(cnt)
        clean_img = _inpaint_single_box(clean_img, mask_gray, x, y, bw, bh, high_precision=high_precision)

    return clean_img

# 5. Smart Extraction Inside User-Drawn Rectangles (Text & SFX Stroke Extraction)
def extract_text_mask_in_rects(img_bgr: np.ndarray, rects_norm: list, dilation_px: int = 9) -> np.ndarray:
    h, w = img_bgr.shape[:2]
    full_mask = np.zeros((h, w), dtype=np.uint8)

    for r in rects_norm:
        rx = max(0, int(r["x"] * w))
        ry = max(0, int(r["y"] * h))
        rw = max(1, int(r["w"] * w))
        rh = max(1, int(r["h"] * h))
        x2, y2 = min(w, rx + rw), min(h, ry + rh)

        # Pad context for AI detector
        pad = 64
        cx1, cy1 = max(0, rx - pad), max(0, ry - pad)
        cx2, cy2 = min(w, x2 + pad), min(h, y2 + pad)
        crop = img_bgr[cy1:cy2, cx1:cx2]
        ch, cw = crop.shape[:2]

        # 1. Comic-Text-Detector (high recall since user explicitly boxed text/SFX)
        det_inp = cv2.resize(crop, (1024, 1024)).astype(np.float32) / 255.0
        det_inp = np.transpose(det_inp, (2, 0, 1))[np.newaxis, ...]
        _, seg, _ = sess_det.run(None, {'images': det_inp})
        seg_mask = cv2.resize((seg[0, 0] > 0.14).astype(np.uint8) * 255, (cw, ch), interpolation=cv2.INTER_NEAREST)

        # 2. RapidOCR inside crop
        ocr_mask = np.zeros((ch, cw), dtype=np.uint8)
        ocr_res, _ = ocr_engine(crop)
        if ocr_res:
            for box, txt, score in ocr_res:
                if score >= 0.45 and len(txt.strip()) >= 1:
                    cv2.fillPoly(ocr_mask, [np.array(box, dtype=np.int32)], 255)

        combined = cv2.bitwise_or(seg_mask, ocr_mask)

        # 3. Dark ink extraction if box contains white bubble/SFX region (catches 'BANG BANG' & '......')
        roi = img_bgr[ry:y2, rx:x2]
        roi_gray = cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY)
        if np.mean(roi_gray > 220) > 0.30:
            dark_ink = (roi_gray < 85).astype(np.uint8) * 255
            # Keep ink components that don't span the entire outer border
            n_lbl, lbls, stats, _ = cv2.connectedComponentsWithStats(dark_ink)
            ink_clean = np.zeros_like(dark_ink)
            for l in range(1, n_lbl):
                area = stats[l, cv2.CC_STAT_AREA]
                if area >= 6:
                    ink_clean[lbls == l] = 255
            combined[ry - cy1:y2 - cy1, rx - cx1:x2 - cx1] = cv2.bitwise_or(
                combined[ry - cy1:y2 - cy1, rx - cx1:x2 - cx1],
                ink_clean
            )

        # Restrict strictly inside user's drawn rectangle!
        box_local_mask = combined[ry - cy1:y2 - cy1, rx - cx1:x2 - cx1]
        full_mask[ry:y2, rx:x2] = np.maximum(full_mask[ry:y2, rx:x2], box_local_mask)

    if dilation_px > 1 and np.count_nonzero(full_mask) > 0:
        k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (dilation_px, dilation_px))
        full_mask = cv2.dilate(full_mask, k, iterations=1)

    return full_mask

# 6. Auto Detection (Dual-Engine + White Speech Bubble Interior + Optional SFX Mode)
def _detect_white_bubbles_text(slice_bgr: np.ndarray) -> np.ndarray:
    sh, sw = slice_bgr.shape[:2]
    gray = cv2.cvtColor(slice_bgr, cv2.COLOR_BGR2GRAY)
    white = (gray > 238).astype(np.uint8) * 255

    # Close small dark dots ('......') inside white bubbles so the whole bubble becomes solid
    closed = cv2.morphologyEx(white, cv2.MORPH_CLOSE, np.ones((19, 19), np.uint8))
    n_lbl, lbls, stats, _ = cv2.connectedComponentsWithStats(closed)

    safe_interior = np.zeros((sh, sw), dtype=np.uint8)
    for l in range(1, n_lbl):
        area = stats[l, cv2.CC_STAT_AREA]
        bw, bh = stats[l, cv2.CC_STAT_WIDTH], stats[l, cv2.CC_STAT_HEIGHT]
        # Skip tiny noise and giant white page margins
        if 1500 <= area <= (sh * sw * 0.45) and bw < sw * 0.95:
            safe_interior[lbls == l] = 255

    # Erode inward by 9px so we NEVER touch black bubble borders or panel lines
    safe_interior = cv2.erode(safe_interior, np.ones((15, 15), np.uint8))
    dark_text = (gray < 95).astype(np.uint8) * 255
    return cv2.bitwise_and(dark_text, safe_interior)

def _detect_slice_mask(slice_bgr, det_thresh=0.25, blk_conf_thresh=0.22, include_sfx=False):
    sh, sw = slice_bgr.shape[:2]
    det_input = cv2.resize(slice_bgr, (1024, 1024)).astype(np.float32) / 255.0
    det_input = np.transpose(det_input, (2, 0, 1))[np.newaxis, ...]
    blk, seg, det = sess_det.run(None, {'images': det_input})

    eff_blk_thresh = 0.14 if include_sfx else blk_conf_thresh
    preds = blk[0]
    valid = preds[preds[:, 4] > eff_blk_thresh]

    blk_mask = np.zeros((1024, 1024), dtype=np.uint8)
    for box in valid:
        cx, cy, bw, bh = box[:4]
        x1, y1 = max(0, int(cx - bw / 2) - 12), max(0, int(cy - bh / 2) - 12)
        x2, y2 = min(1024, int(cx + bw / 2) + 12), min(1024, int(cy + bh / 2) + 12)
        cv2.rectangle(blk_mask, (x1, y1), (x2, y2), 255, -1)

    seg_bin = (seg[0, 0] > det_thresh).astype(np.uint8) * 255
    mask_ctd = cv2.bitwise_and(seg_bin, blk_mask)

    if include_sfx:
        # Include DBNet text-line confirmed regions for hand-drawn SFX
        seg_sfx = (seg[0, 0] > 0.30).astype(np.uint8) * 255
        det_line = cv2.dilate((det[0, 0] > 0.18).astype(np.uint8) * 255, np.ones((15, 15), np.uint8))
        sfx_mask = cv2.bitwise_and(seg_sfx, det_line)
        n_l, lbls, stats, _ = cv2.connectedComponentsWithStats(sfx_mask)
        for l in range(1, n_l):
            if stats[l, cv2.CC_STAT_AREA] >= 100:
                mask_ctd[lbls == l] = 255

    mask_ctd_full = cv2.resize(mask_ctd, (sw, sh), interpolation=cv2.INTER_NEAREST)

    # White bubble interior (catches '......', '?!' safely away from bubble outlines)
    bubble_text_mask = _detect_white_bubbles_text(slice_bgr)

    # RapidOCR (catches tilted/glowing text)
    ocr_mask = np.zeros((sh, sw), dtype=np.uint8)
    ocr_res, _ = ocr_engine(slice_bgr)
    if ocr_res:
        for box, txt, score in ocr_res:
            if score >= 0.70 and len(txt.strip()) >= 1:
                cv2.fillPoly(ocr_mask, [np.array(box, dtype=np.int32)], 255)

    combined = cv2.bitwise_or(mask_ctd_full, ocr_mask)
    return cv2.bitwise_or(combined, bubble_text_mask)

def detect_text_smart(img_bgr, det_thresh=0.25, blk_conf_thresh=0.22, include_sfx=False, slice_h=1200, overlap=200):
    h, w = img_bgr.shape[:2]
    if h <= 1600:
        return _detect_slice_mask(img_bgr, det_thresh=det_thresh, blk_conf_thresh=blk_conf_thresh, include_sfx=include_sfx)

    full_mask = np.zeros((h, w), dtype=np.uint8)
    y = 0
    while y < h:
        y_end = min(h, y + slice_h)
        slice_mask = _detect_slice_mask(img_bgr[y:y_end, :], det_thresh=det_thresh, blk_conf_thresh=blk_conf_thresh, include_sfx=include_sfx)
        full_mask[y:y_end, :] = np.maximum(full_mask[y:y_end, :], slice_mask)
        if y_end == h:
            break
        y += slice_h - overlap
    return full_mask

# Session State Setup
if "manual_orig" not in st.session_state:
    st.session_state["manual_orig"] = None
    st.session_state["manual_curr"] = None
    st.session_state["manual_history"] = []
    st.session_state["manual_name"] = "image.png"
    st.session_state["manual_ver"] = 0
    st.session_state["manual_step"] = "rect"  # "rect" | "mask_edit"
    st.session_state["manual_mask"] = None

if "auto_results" not in st.session_state:
    st.session_state["auto_results"] = []

# Header
st.markdown('<div class="main-title">⬛ استودیو کلینر هوشمند مانهوا و مانگا (دقت ۱:۱)</div>', unsafe_allow_html=True)
st.markdown('<div class="sub-title">جریان ۳ مرحله‌ای: کادر کشیدن ⬅️ تشخیص دقیق متن و ادیت ماسک ⬅️ پاکسازی نهایی با رزولوشن اصلی + کلین خودکار</div>', unsafe_allow_html=True)

mode = st.radio(
    "حالت کلین را انتخاب کنید:",
    [
        "⬛ کلین دستی هوشمند (مربع ⬅️ تشخیص متن ⬅️ ادیت ⬅️ پاک)",
        "🤖 کلین خودکار (هوش مصنوعی)",
        "✂️ برش، کراپ و کپی (Crop & Split)"
    ],
    horizontal=True,
    label_visibility="collapsed"
)

st.markdown("---")

# ==============================================================================
# MODE 1: RECTANGLE -> EXTRACT TEXT -> EDIT MASK -> INPAINT
# ==============================================================================
if mode.startswith("⬛"):
    up_col, ctrl_col = st.columns([2, 1])
    with up_col:
        manual_file = st.file_uploader(
            "تصویر خود را آپلود کنید (JPG, PNG, WebP):",
            type=["jpg", "jpeg", "png", "webp"],
            key="manual_uploader"
        )
        if manual_file is not None:
            file_id = f"{manual_file.name}_{manual_file.size}"
            if st.session_state.get("manual_file_id") != file_id:
                fb = np.asarray(bytearray(manual_file.read()), dtype=np.uint8)
                decoded = cv2.imdecode(fb, cv2.IMREAD_COLOR)
                if decoded is not None:
                    st.session_state["manual_orig"] = decoded
                    st.session_state["manual_curr"] = decoded.copy()
                    st.session_state["manual_history"] = []
                    st.session_state["manual_name"] = manual_file.name
                    st.session_state["manual_file_id"] = file_id
                    st.session_state["manual_step"] = "rect"
                    st.session_state["manual_mask"] = None
                    st.session_state["manual_ver"] += 1

    with ctrl_col:
        high_prec_manual = st.checkbox("🎯 دقت فوق‌العاده (۲ مرحله‌ای ۱:۱)", value=True)
        if st.session_state["manual_step"] == "rect":
            extract_dil = st.slider("ضخامت اولیه ماسک حروف (پیکسل)", 3, 21, 9, 2)
        else:
            brush_size = st.slider("ضخامت قلم‌مو / پاک‌کن", 6, 70, 22, 2)

        b_col1, b_col2 = st.columns(2)
        with b_col1:
            if st.session_state["manual_step"] == "mask_edit":
                if st.button("⬅️ برگشت به کادر کشیدن", width="stretch"):
                    st.session_state["manual_step"] = "rect"
                    st.session_state["manual_mask"] = None
                    st.session_state["manual_ver"] += 1
                    st.rerun()
            else:
                if st.button("↩️ برگشت مرحله قبل", disabled=len(st.session_state["manual_history"]) == 0, width="stretch"):
                    st.session_state["manual_curr"] = st.session_state["manual_history"].pop()
                    st.session_state["manual_ver"] += 1
                    st.rerun()
        with b_col2:
            if st.button("🔄 ریست به اصل", disabled=st.session_state["manual_orig"] is None, width="stretch"):
                st.session_state["manual_curr"] = st.session_state["manual_orig"].copy()
                st.session_state["manual_history"] = []
                st.session_state["manual_step"] = "rect"
                st.session_state["manual_mask"] = None
                st.session_state["manual_ver"] += 1
                st.rerun()

    if st.session_state["manual_curr"] is not None:
        curr_bgr = st.session_state["manual_curr"]
        orig_bgr = st.session_state["manual_orig"]
        h, w = curr_bgr.shape[:2]

        _, jpg_buf = cv2.imencode(".jpg", curr_bgr, [cv2.IMWRITE_JPEG_QUALITY, 92])
        img_b64 = base64.b64encode(jpg_buf).decode("utf-8")

        if st.session_state["manual_step"] == "rect":
            st.info("📌 **مرحله ۱ از ۲:** دور بخش‌هایی که باید تمیز شوند مستطیل بکشید و دکمه **«🔍 استخراج دقیق متن داخل کادرها»** را بزنید.")
            res = st_editor_canvas(
                img_b64,
                mode="rect",
                mime_type="image/jpeg",
                key=f"rect_{st.session_state['manual_ver']}"
            )
            if isinstance(res, dict) and res.get("action") == "extract_rects" and res.get("rects"):
                with st.spinner("🔍 در حال استخراج دقیق پیکسل‌های متن و افکت‌ها داخل کادرها..."):
                    extracted_mask = extract_text_mask_in_rects(curr_bgr, res["rects"], dilation_px=extract_dil)
                    st.session_state["manual_mask"] = extracted_mask
                    st.session_state["manual_step"] = "mask_edit"
                    st.session_state["manual_ver"] += 1
                st.rerun()

        else:
            st.warning("✏️ **مرحله ۲ از ۲ (ادیت ماسک):** نواحی قرمز پاک می‌شوند! با **قلم‌مو** بخش‌های جا مانده را اضافه و با **پاک‌کن** قسمت‌های اضافه (مثل لبه حباب/پنل) را حذف کنید، سپس **«✨ پاک کردن نهایی»** را بزنید.")
            mask_b64 = encode_mask_overlay_b64(st.session_state["manual_mask"])
            res = st_editor_canvas(
                img_b64,
                mode="mask_edit",
                mask_b64=mask_b64,
                mime_type="image/jpeg",
                brush_size=brush_size,
                key=f"mask_{st.session_state['manual_ver']}"
            )
            if isinstance(res, dict) and res.get("action") == "apply_mask" and res.get("mask_url"):
                mask_url = res["mask_url"]
                if mask_url.startswith("data:image/png;base64,"):
                    b64_str = mask_url.split(",", 1)[1]
                    mask_pil = Image.open(io.BytesIO(base64.b64decode(b64_str))).convert("RGBA")
                    alpha_ch = np.array(mask_pil)[:, :, 3]
                    if np.count_nonzero(alpha_ch) > 0:
                        mask_full = cv2.resize(alpha_ch, (w, h), interpolation=cv2.INTER_NEAREST)
                        binary_mask = (mask_full > 10).astype(np.uint8) * 255
                        with st.spinner("✨ در حال پاکسازی نهایی با رزولوشن ۱:۱..."):
                            st.session_state["manual_history"].append(curr_bgr.copy())
                            cleaned = inpaint_with_mask(curr_bgr, binary_mask, high_precision=high_prec_manual)
                            st.session_state["manual_curr"] = cleaned
                            st.session_state["manual_step"] = "rect"
                            st.session_state["manual_mask"] = None
                            st.session_state["manual_ver"] += 1
                        st.rerun()

        st.markdown("### 💾 ذخیره و دانلود خروجی")
        d1, d2, d3 = st.columns(3)
        fname = st.session_state["manual_name"]
        ext = ".png" if fname.lower().endswith(".png") else ".jpg"
        with d1:
            ok, out_buf = cv2.imencode(ext, curr_bgr)
            if ok:
                st.download_button(
                    label=f"⬇️ دانلود تصویر ({ext.upper()[1:]})",
                    data=out_buf.tobytes(),
                    file_name=f"cleaned_{fname}",
                    mime="image/png" if ext == ".png" else "image/jpeg",
                    key="dl_manual_img"
                )
        with d2:
            psd_bytes = create_layered_psd_bytes(orig_bgr, curr_bgr)
            base_n = os.path.splitext(fname)[0]
            st.download_button(
                label="🎨 دانلود لایه‌باز (PSD)",
                data=psd_bytes,
                file_name=f"cleaned_{base_n}.psd",
                mime="image/vnd.adobe.photoshop",
                key="dl_manual_psd"
            )
        with d3:
            if st.button("💾 ذخیره مستقیم در دسکتاپ", key="save_manual_disk", width="stretch"):
                manual_out_dir = os.path.expanduser("~/Desktop/Manga_Cleaner_Output")
                os.makedirs(manual_out_dir, exist_ok=True)
                save_p = os.path.join(manual_out_dir, f"cleaned_{fname}")
                cv2.imwrite(save_p, curr_bgr)
                st.success(f"✅ ذخیره شد در: {save_p}")
    else:
        st.info("👆 برای شروع، یک تصویر آپلود کنید؛ دور متن‌ها مستطیل بکشید، ماسک استخراج‌شده را ببینید و ادیت کنید، و در نهایت پاکسازی را انجام دهید.")


# ==============================================================================
# MODE 2: AUTO AI CLEANER
# ==============================================================================
elif mode.startswith("🤖"):
    c_left, c_right = st.columns([2, 1])
    with c_left:
        auto_files = st.file_uploader(
            "یک یا چند تصویر برای کلین خودکار آپلود کنید (JPG, PNG, WebP):",
            type=["jpg", "jpeg", "png", "webp"],
            accept_multiple_files=True,
            key="auto_uploader"
        )
    with c_right:
        preset = st.selectbox(
            "حالت پاکسازی خودکار:",
            [
                "⚡ استاندارد وب‌تون (پیشنهادی)",
                "🫧 فقط حباب‌های سفید (ظریف)",
                "✨ پاکسازی عمیق (افکت و سایه سنگین)"
            ]
        )
        if preset.startswith("⚡"):
            thresh, dilation = 0.24, 11
        elif preset.startswith("🫧"):
            thresh, dilation = 0.28, 9
        else:
            thresh, dilation = 0.18, 21

        include_sfx = st.checkbox("💥 شامل افکت‌های صوتی دست‌نویس (SFX)", value=True)
        high_prec_auto = st.checkbox("🎯 دقت فوق‌العاده (۲ مرحله‌ای ۱:۱)", value=True)
        output_dir = st.text_input(
            "📁 پوشه ذخیره خودکار روی سیستم:",
            value=os.path.expanduser("~/Desktop/Manga_Cleaner_Output")
        )
        with st.expander("⚙️ تنظیمات دستی پیشرفته"):
            dilation = st.slider("گستردگی هاله (Dilation)", 5, 45, dilation, 2)
            thresh = st.slider("حساسیت تشخیص (Threshold)", 0.10, 0.60, thresh, 0.05)

    if auto_files:
        act1, act2 = st.columns(2)
        with act1:
            run_direct = st.button("🚀 پاکسازی و ذخیره خودکار در پوشه", type="primary", width="stretch")
        with act2:
            run_review = st.button("🔍 استخراج ماسک برای ادیت دستی (تک‌عکس اول)", width="stretch")

        if run_review:
            uf = auto_files[0]
            fb = np.asarray(bytearray(uf.read()), dtype=np.uint8)
            img_bgr = cv2.imdecode(fb, cv2.IMREAD_COLOR)
            with st.spinner(f"🔍 در حال ساخت ماسک خودکار برای {uf.name}..."):
                raw_m = detect_text_smart(img_bgr, det_thresh=thresh, include_sfx=include_sfx)
                if np.count_nonzero(raw_m) > 0:
                    raw_m = cv2.dilate(raw_m, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (dilation, dilation)))
                st.session_state["manual_orig"] = img_bgr
                st.session_state["manual_curr"] = img_bgr.copy()
                st.session_state["manual_history"] = []
                st.session_state["manual_name"] = uf.name
                st.session_state["manual_file_id"] = f"auto_review_{uf.name}"
                st.session_state["manual_mask"] = raw_m
                st.session_state["manual_step"] = "mask_edit"
                st.session_state["manual_ver"] += 1
            st.success("✅ ماسک آماده است! از بالا گزینه «⬛ کلین دستی هوشمند» را انتخاب کنید تا ماسک را ادیت و پاک کنید.")

        if run_direct:
            os.makedirs(output_dir, exist_ok=True)
            orig_cache_dir = os.path.join(output_dir, ".originals")
            os.makedirs(orig_cache_dir, exist_ok=True)

            results = []
            prog = st.progress(0)
            status = st.empty()
            
            for idx, uf in enumerate(auto_files):
                fb = np.asarray(bytearray(uf.read()), dtype=np.uint8)
                img_bgr = cv2.imdecode(fb, cv2.IMREAD_COLOR)
                if img_bgr is None:
                    continue
                ih, iw = img_bgr.shape[:2]

                orig_path = os.path.join(orig_cache_dir, uf.name)
                cv2.imwrite(orig_path, img_bgr)
                
                def on_blk(cur, total):
                    status.text(f"در حال پاکسازی و ذخیره {uf.name} ({idx+1}/{len(auto_files)}) — بلاک {cur} از {total}...")

                status.text(f"در حال اسکن و تشخیص متن در {uf.name} ({idx+1}/{len(auto_files)})...")
                raw_mask = detect_text_smart(img_bgr, det_thresh=thresh, include_sfx=include_sfx)
                if np.count_nonzero(raw_mask) > 0:
                    mask_dil = cv2.dilate(raw_mask, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (dilation, dilation)))
                    clean_bgr = inpaint_with_mask(img_bgr, mask_dil, high_precision=high_prec_auto, progress_callback=on_blk)
                else:
                    clean_bgr = img_bgr

                out_path = os.path.join(output_dir, f"cleaned_{uf.name}")
                cv2.imwrite(out_path, clean_bgr)

                results.append({
                    "name": uf.name,
                    "out_path": out_path,
                    "orig_path": orig_path,
                    "shape": (iw, ih)
                })
                # Free RAM immediately so 80+ files never cause OOM!
                del img_bgr, clean_bgr, raw_mask
                gc.collect()
                prog.progress((idx + 1) / len(auto_files))
                
            st.session_state["auto_results"] = results
            st.session_state["auto_output_dir"] = output_dir
            status.success(f"🎉 تمام {len(results)} تصویر با موفقیت پاکسازی و مستقیم در `{output_dir}` ذخیره شدند!")

    if st.session_state["auto_results"]:
        saved_dir = st.session_state.get("auto_output_dir", os.path.expanduser("~/Desktop/Manga_Cleaner_Output"))
        st.success(f"📁 محل ذخیره فایل‌ها روی سیستم: `{saved_dir}` ({len(st.session_state['auto_results'])} فایل)")

        all_res = st.session_state["auto_results"]
        if len(all_res) > 5:
            st.info(f"برای جلوگیری از سنگین شدن مرورگر، می‌توانید صفحه مورد نظر را برای پیش‌نمایش انتخاب کنید (همه فایل‌ها در پوشه ذخیره شده‌اند).")
            preview_idx = st.selectbox(
                "انتخاب تصویر برای مشاهده پیش‌نمایش یا دانلود تکی:",
                range(len(all_res)),
                format_func=lambda i: f"{i+1}. {all_res[i]['name']}"
            )
            display_indices = [preview_idx]
        else:
            display_indices = list(range(len(all_res)))

        for idx in display_indices:
            res = all_res[idx]
            if not os.path.exists(res["out_path"]):
                continue
            orig_bgr = cv2.imread(res["orig_path"]) if os.path.exists(res["orig_path"]) else None
            clean_bgr = cv2.imread(res["out_path"])
            st.markdown(f"### 📄 `{res['name']}` ({res['shape'][0]}×{res['shape'][1]})")
            c1, c2 = st.columns(2)
            with c1:
                if orig_bgr is not None:
                    st.image(cv2.cvtColor(orig_bgr, cv2.COLOR_BGR2RGB), caption="قبل (اصلی)", width="stretch")
            with c2:
                st.image(cv2.cvtColor(clean_bgr, cv2.COLOR_BGR2RGB), caption="بعد (کلین خودکار)", width="stretch")
                b1, b2, b3 = st.columns(3)
                ext = ".png" if res["name"].lower().endswith(".png") else ".jpg"
                with b1:
                    with open(res["out_path"], "rb") as f_out:
                        st.download_button(
                            label=f"⬇️ {ext.upper()[1:]}",
                            data=f_out.read(),
                            file_name=f"cleaned_{res['name']}",
                            mime="image/png" if ext == ".png" else "image/jpeg",
                            key=f"auto_dl_{idx}"
                        )
                with b2:
                    if orig_bgr is not None:
                        psd_b = create_layered_psd_bytes(orig_bgr, clean_bgr)
                        st.download_button(
                            label="🎨 PSD",
                            data=psd_b,
                            file_name=f"cleaned_{os.path.splitext(res['name'])[0]}.psd",
                            mime="image/vnd.adobe.photoshop",
                            key=f"auto_psd_{idx}"
                        )
                with b3:
                    if st.button("⬛ روتوش با کادر", key=f"send_rect_{idx}", width="stretch"):
                        st.session_state["manual_orig"] = orig_bgr if orig_bgr is not None else clean_bgr
                        st.session_state["manual_curr"] = clean_bgr.copy()
                        st.session_state["manual_history"] = []
                        st.session_state["manual_name"] = res["name"]
                        st.session_state["manual_file_id"] = f"from_auto_{idx}_{res['name']}"
                        st.session_state["manual_step"] = "rect"
                        st.session_state["manual_mask"] = None
                        st.session_state["manual_ver"] += 1
                        st.info("تصویر به «کلین دستی هوشمند» ارسال شد! از بالا حالت اول را بزنید.")
            st.markdown("---")

        if len(all_res) > 1:
            zip_buf = io.BytesIO()
            with zipfile.ZipFile(zip_buf, "w", zipfile.ZIP_DEFLATED) as zf:
                for res in all_res:
                    if os.path.exists(res["out_path"]):
                        zf.write(res["out_path"], arcname=f"cleaned_{res['name']}")
            st.download_button(
                label="📦 دانلود همه تصاویر به صورت یکجا (ZIP)",
                data=zip_buf.getvalue(),
                file_name="cleaned_manga_pages.zip",
                mime="application/zip",
                key="auto_zip_all"
            )


# ==============================================================================
# MODE 3: CROP, TRIM & COPY / SPLIT
# ==============================================================================
else:
    st.subheader("✂️ برش از بالا و پایین، کراپ بخشی از تصویر و کپی‌گرفتن")

    src_col1, src_col2 = st.columns([2, 1])
    with src_col1:
        crop_up = st.file_uploader(
            "تصویر مورد نظر برای برش/کراپ را آپلود کنید (JPG, PNG, WebP):",
            type=["jpg", "jpeg", "png", "webp"],
            key="crop_uploader"
        )
        if crop_up is not None:
            cid = f"crop_{crop_up.name}_{crop_up.size}"
            if st.session_state.get("crop_file_id") != cid:
                fb = np.asarray(bytearray(crop_up.read()), dtype=np.uint8)
                dec = cv2.imdecode(fb, cv2.IMREAD_COLOR)
                if dec is not None:
                    st.session_state["crop_img"] = dec
                    st.session_state["crop_name"] = crop_up.name
                    st.session_state["crop_file_id"] = cid
                    st.session_state["crop_ver"] = st.session_state.get("crop_ver", 0) + 1

    with src_col2:
        if st.session_state.get("manual_curr") is not None:
            if st.button("📥 آوردن تصویر فعلی از کلینر دستی", width="stretch"):
                st.session_state["crop_img"] = st.session_state["manual_curr"].copy()
                st.session_state["crop_name"] = st.session_state.get("manual_name", "cleaned.png")
                st.session_state["crop_file_id"] = f"from_manual_{st.session_state.get('manual_ver', 0)}"
                st.session_state["crop_ver"] = st.session_state.get("crop_ver", 0) + 1
                st.rerun()

    if st.session_state.get("crop_img") is not None:
        c_img = st.session_state["crop_img"]
        cname = st.session_state.get("crop_name", "cropped.png")
        ch, cw = c_img.shape[:2]
        ext = ".png" if cname.lower().endswith(".png") else ".jpg"

        crop_tab1, crop_tab2, crop_tab3 = st.tabs([
            "✂️ برش از بالا/پایین/طرفین",
            "📐 برش با کادر مستطیل و کپی کردن",
            "🔪 تقسیم رول بلند به چند صفحه (Split)"
        ])

        # --- SUBTAB 1: Trim Top / Bottom / Left / Right ---
        with crop_tab1:
            if "trim_vals" not in st.session_state or st.session_state.get("trim_img_id") != st.session_state.get("crop_file_id"):
                st.session_state["trim_vals"] = [0, 0, 0, 0]  # top, bottom, left, right
                st.session_state["trim_img_id"] = st.session_state.get("crop_file_id")

            if st.button("🪄 حذف خودکار حاشیه‌های سفید بالا و پایین", key="auto_trim_btn"):
                gray = cv2.cvtColor(c_img, cv2.COLOR_BGR2GRAY)
                non_white_rows = np.where(np.min(gray, axis=1) < 245)[0]
                if len(non_white_rows) > 0:
                    t_top = int(non_white_rows[0])
                    t_bot = int(ch - 1 - non_white_rows[-1])
                    st.session_state["trim_vals"] = [t_top, t_bot, 0, 0]
                st.rerun()

            tc1, tc2, tc3, tc4 = st.columns(4)
            with tc1:
                trim_top = st.number_input("برش از بالا (پیکسل)", 0, max(0, ch - 20), st.session_state["trim_vals"][0], step=20)
            with tc2:
                trim_bot = st.number_input("برش از پایین (پیکسل)", 0, max(0, ch - 20), st.session_state["trim_vals"][1], step=20)
            with tc3:
                trim_left = st.number_input("برش از چپ (پیکسل)", 0, max(0, cw - 20), st.session_state["trim_vals"][2], step=10)
            with tc4:
                trim_right = st.number_input("برش از راست (پیکسل)", 0, max(0, cw - 20), st.session_state["trim_vals"][3], step=10)

            y1, y2 = int(trim_top), max(int(trim_top) + 10, ch - int(trim_bot))
            x1, x2 = int(trim_left), max(int(trim_left) + 10, cw - int(trim_right))

            # Preview with red cut guides
            guide_img = c_img.copy()
            if trim_top > 0:
                cv2.line(guide_img, (0, y1), (cw, y1), (0, 0, 255), max(3, cw // 200))
            if trim_bot > 0:
                cv2.line(guide_img, (0, y2), (cw, y2), (0, 0, 255), max(3, cw // 200))
            if trim_left > 0:
                cv2.line(guide_img, (x1, 0), (x1, ch), (0, 0, 255), max(3, cw // 200))
            if trim_right > 0:
                cv2.line(guide_img, (x2, 0), (x2, ch), (0, 0, 255), max(3, cw // 200))

            cropped_res = c_img[y1:y2, x1:x2]
            p1, p2 = st.columns(2)
            with p1:
                st.image(cv2.cvtColor(guide_img, cv2.COLOR_BGR2RGB), caption=f"محل برش (خطوط قرمز) — اصلی: {cw}×{ch}", width="stretch")
            with p2:
                st.image(cv2.cvtColor(cropped_res, cv2.COLOR_BGR2RGB), caption=f"پیش‌نمایش برش‌خورده: {cropped_res.shape[1]}×{cropped_res.shape[0]}", width="stretch")

                a1, a2, a3 = st.columns(3)
                with a1:
                    ok, cbuf = cv2.imencode(ext, cropped_res)
                    if ok:
                        st.download_button(
                            label=f"⬇️ دانلود ({ext.upper()[1:]})",
                            data=cbuf.tobytes(),
                            file_name=f"cropped_{cname}",
                            mime="image/png" if ext == ".png" else "image/jpeg",
                            key="dl_cropped_trim"
                        )
                with a2:
                    if st.button("💾 کپی در دسکتاپ", key="save_crop_desk", width="stretch"):
                        out_d = os.path.expanduser("~/Desktop/Manga_Cleaner_Output")
                        os.makedirs(out_d, exist_ok=True)
                        sp = os.path.join(out_d, f"cropped_{cname}")
                        cv2.imwrite(sp, cropped_res)
                        st.success(f"✅ ذخیره شد: {sp}")
                with a3:
                    if st.button("⬛ ارسال به کلینر", key="send_crop_to_clean", width="stretch"):
                        st.session_state["manual_orig"] = cropped_res.copy()
                        st.session_state["manual_curr"] = cropped_res.copy()
                        st.session_state["manual_history"] = []
                        st.session_state["manual_name"] = f"cropped_{cname}"
                        st.session_state["manual_file_id"] = f"cropped_{cname}_{cropped_res.shape}"
                        st.session_state["manual_step"] = "rect"
                        st.session_state["manual_mask"] = None
                        st.session_state["manual_ver"] += 1
                        st.info("ارسال شد! از بالا حالت «کلین دستی هوشمند» را انتخاب کنید.")

        # --- SUBTAB 2: Crop Boxes & Copy ---
        with crop_tab2:
            st.info("دور بخش‌های دلخواه کادر مستطیل بکشید و دکمه آبی بالای تصویر را بزنید تا هر کادر به صورت یک فایل جدید کپی و برش داده شود.")
            _, jbuf = cv2.imencode(".jpg", c_img, [cv2.IMWRITE_JPEG_QUALITY, 90])
            cb64 = base64.b64encode(jbuf).decode("utf-8")
            box_res = st_editor_canvas(
                cb64,
                mode="rect",
                mime_type="image/jpeg",
                key=f"crop_boxes_{st.session_state.get('crop_ver', 0)}"
            )
            if isinstance(box_res, dict) and box_res.get("action") == "extract_rects" and box_res.get("rects"):
                st.session_state["copied_crops"] = []
                for idx, r in enumerate(box_res["rects"]):
                    rx1 = max(0, int(r["x"] * cw))
                    ry1 = max(0, int(r["y"] * ch))
                    rx2 = min(cw, rx1 + max(1, int(r["w"] * cw)))
                    ry2 = min(ch, ry1 + max(1, int(r["h"] * ch)))
                    piece = c_img[ry1:ry2, rx1:rx2].copy()
                    st.session_state["copied_crops"].append((f"copy_{idx+1}_{cname}", piece))

            if st.session_state.get("copied_crops"):
                crops = st.session_state["copied_crops"]
                st.success(f"✅ {len(crops)} برش آماده شد!")
                cols = st.columns(min(3, len(crops)))
                zip_c = io.BytesIO()
                with zipfile.ZipFile(zip_c, "w", zipfile.ZIP_DEFLATED) as zf:
                    for i, (pn, piece) in enumerate(crops):
                        _, pbuf = cv2.imencode(ext, piece)
                        zf.writestr(pn, pbuf.tobytes())
                        with cols[i % len(cols)]:
                            st.image(cv2.cvtColor(piece, cv2.COLOR_BGR2RGB), caption=f"{pn} ({piece.shape[1]}×{piece.shape[0]})", width="stretch")
                            st.download_button(
                                label=f"⬇️ دانلود {i+1}",
                                data=pbuf.tobytes(),
                                file_name=pn,
                                mime="image/png" if ext == ".png" else "image/jpeg",
                                key=f"dl_copy_piece_{i}"
                            )
                if len(crops) > 1:
                    st.download_button(
                        label="📦 دانلود همه برش‌ها (ZIP)",
                        data=zip_c.getvalue(),
                        file_name="copied_crops.zip",
                        mime="application/zip",
                        key="dl_all_copied_crops"
                    )

        # --- SUBTAB 3: Auto-Split Long Strip ---
        with crop_tab3:
            split_h = st.slider("ارتفاع هر قطعه برش (پیکسل):", 800, 4000, 2000, 100)
            num_parts = max(1, (ch + split_h - 1) // split_h)
            st.write(f"این تصویر (`{cw}×{ch}`) به **{num_parts} قطعه** تقسیم می‌شود.")
            if st.button("🔪 برش و ذخیره همه قطعات روی دسکتاپ", key="btn_split_strip", width="stretch"):
                split_dir = os.path.expanduser("~/Desktop/Manga_Cleaner_Output/Split_Pages")
                os.makedirs(split_dir, exist_ok=True)
                base_n = os.path.splitext(cname)[0]
                zip_s = io.BytesIO()
                with zipfile.ZipFile(zip_s, "w", zipfile.ZIP_DEFLATED) as zf:
                    for i in range(num_parts):
                        sy1 = i * split_h
                        sy2 = min(ch, (i + 1) * split_h)
                        part = c_img[sy1:sy2, :]
                        part_name = f"{base_n}_part{i+1:02d}{ext}"
                        cv2.imwrite(os.path.join(split_dir, part_name), part)
                        _, pb = cv2.imencode(ext, part)
                        zf.writestr(part_name, pb.tobytes())
                st.success(f"✅ هر {num_parts} قطعه در `{split_dir}` ذخیره شدند!")
                st.download_button(
                    label="📦 دانلود قطعات (ZIP)",
                    data=zip_s.getvalue(),
                    file_name=f"{base_n}_split.zip",
                    mime="application/zip",
                    key="dl_split_zip"
                )
    else:
        st.info("👆 برای برش یا کپی، یک تصویر آپلود کنید یا با دکمه بالا تصویر فعلی را از کلینر دستی بیاورید.")
