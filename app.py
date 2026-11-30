import streamlit as st
import cv2
import numpy as np
import onnxruntime as ort
import os
import io
import base64
import zipfile
import pytoshop
from pytoshop.user import nested_layers
from rapidocr_onnxruntime import RapidOCR
from brush_component import st_rect_canvas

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

# 2. Load Models (Cached)
@st.cache_resource
def load_models():
    det_path = '/home/amirhossein/manga_cleaner_models/comic-text-detector.onnx'
    lama_path = '/home/amirhossein/manga_cleaner_models/lama_fp32.onnx'
    
    sess_options = ort.SessionOptions()
    sess_options.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    sess_options.intra_op_num_threads = 8
    
    providers = ort.get_available_providers()
    preferred = ['CUDAExecutionProvider', 'CPUExecutionProvider'] if 'CUDAExecutionProvider' in providers else ['CPUExecutionProvider']
    
    sess_det = ort.InferenceSession(det_path, sess_options, providers=preferred)
    sess_lama = ort.InferenceSession(lama_path, sess_options, providers=preferred)
    ocr_engine = RapidOCR()
    return sess_det, sess_lama, ocr_engine, sess_lama.get_providers()[0]

sess_det, sess_lama, ocr_engine, active_provider = load_models()

# 3. Layered PSD Export Helper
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

    # Native 1:1 512x512 window if box fits comfortably inside 420x420 (Zero Blur!)
    if bw <= 420 and bh <= 420:
        x1 = cx - 256
        y1 = cy - 256
        x2 = x1 + 512
        y2 = y1 + 512

        # Compute reflection padding if window crosses image boundaries
        pad_l = max(0, -x1)
        pad_t = max(0, -y1)
        pad_r = max(0, x2 - w)
        pad_b = max(0, y2 - h)

        sx1, sy1 = max(0, x1), max(0, y1)
        sx2, sy2 = min(w, x2), min(h, y2)

        patch_img = img_bgr[sy1:sy2, sx1:sx2]
        patch_msk = mask_gray[sy1:sy2, sx1:sx2]

        if pad_l or pad_t or pad_r or pad_b:
            patch_img = cv2.copyMakeBorder(patch_img, pad_t, pad_b, pad_l, pad_r, cv2.BORDER_REFLECT_101)
            patch_msk = cv2.copyMakeBorder(patch_msk, pad_t, pad_b, pad_l, pad_r, cv2.BORDER_CONSTANT, value=0)

        out_512 = _run_lama_512(patch_img, patch_msk)
        if high_precision:
            # Pass 2 refinement on inner repaired result for smoother textures
            out_512 = _run_lama_512(out_512, patch_msk)

        # Extract valid region back (without reflection borders)
        valid_out = out_512[pad_t:512 - pad_b, pad_l:512 - pad_r]
        valid_msk = mask_gray[sy1:sy2, sx1:sx2]

        # Soft 3px feathered edge blend for zero seam lines
        alpha = cv2.GaussianBlur(valid_msk.astype(np.float32) / 255.0, (5, 5), 0)[..., np.newaxis]
        alpha = np.where(valid_msk[..., np.newaxis] > 0, np.clip(alpha * 1.4, 0.0, 1.0), 0.0)

        orig_region = img_bgr[sy1:sy2, sx1:sx2].astype(np.float32)
        blended = valid_out.astype(np.float32) * alpha + orig_region * (1.0 - alpha)
        img_bgr[sy1:sy2, sx1:sx2] = np.clip(blended, 0, 255).astype(np.uint8)
        return img_bgr

    # For huge regions (> 420px): minimal context padding + Lanczos/Cubic + 2-Pass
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
    valid_contours = [c for c in contours if cv2.boundingRect(c)[2] * cv2.boundingRect(c)[3] >= 40]
    total_blocks = len(valid_contours)

    for i, cnt in enumerate(valid_contours):
        if progress_callback:
            progress_callback(i + 1, total_blocks)
        x, y, bw, bh = cv2.boundingRect(cnt)
        clean_img = _inpaint_single_box(clean_img, mask_gray, x, y, bw, bh, high_precision=high_precision)

    return clean_img

def inpaint_rects_directly(img_bgr: np.ndarray, rects_norm: list, high_precision: bool = True) -> np.ndarray:
    h, w = img_bgr.shape[:2]
    clean_img = img_bgr.copy()
    mask_full = np.zeros((h, w), dtype=np.uint8)

    for r in rects_norm:
        rx = max(0, int(r["x"] * w))
        ry = max(0, int(r["y"] * h))
        rw = max(1, int(r["w"] * w))
        rh = max(1, int(r["h"] * h))
        cv2.rectangle(mask_full, (rx, ry), (min(w, rx + rw), min(h, ry + rh)), 255, -1)

    for r in rects_norm:
        rx = max(0, int(r["x"] * w))
        ry = max(0, int(r["y"] * h))
        rw = max(1, int(r["w"] * w))
        rh = max(1, int(r["h"] * h))
        clean_img = _inpaint_single_box(clean_img, mask_full, rx, ry, rw, rh, high_precision=high_precision)

    return clean_img

# 5. Dual-Engine Auto Detection (Comic-Text-Detector + RapidOCR + Smart Slicing)
def _detect_slice_mask(slice_bgr, det_thresh=0.25, blk_conf_thresh=0.22):
    sh, sw = slice_bgr.shape[:2]
    det_input = cv2.resize(slice_bgr, (1024, 1024)).astype(np.float32) / 255.0
    det_input = np.transpose(det_input, (2, 0, 1))[np.newaxis, ...]
    blk, seg, _ = sess_det.run(None, {'images': det_input})

    preds = blk[0]
    valid = preds[preds[:, 4] > blk_conf_thresh]

    blk_mask = np.zeros((1024, 1024), dtype=np.uint8)
    for box in valid:
        cx, cy, bw, bh = box[:4]
        x1 = max(0, int(cx - bw / 2) - 12)
        y1 = max(0, int(cy - bh / 2) - 12)
        x2 = min(1024, int(cx + bw / 2) + 12)
        y2 = min(1024, int(cy + bh / 2) + 12)
        cv2.rectangle(blk_mask, (x1, y1), (x2, y2), 255, -1)

    seg_bin = (seg[0, 0] > det_thresh).astype(np.uint8) * 255
    mask_ctd = cv2.bitwise_and(seg_bin, blk_mask)
    mask_ctd_full = cv2.resize(mask_ctd, (sw, sh), interpolation=cv2.INTER_NEAREST)

    ocr_mask = np.zeros((sh, sw), dtype=np.uint8)
    ocr_res, _ = ocr_engine(slice_bgr)
    if ocr_res:
        for box, txt, score in ocr_res:
            if score >= 0.72 and len(txt.strip()) >= 1:
                pts = np.array(box, dtype=np.int32)
                cv2.fillPoly(ocr_mask, [pts], 255)

    return cv2.bitwise_or(mask_ctd_full, ocr_mask)

def detect_text_smart(img_bgr, det_thresh=0.25, blk_conf_thresh=0.22, slice_h=1200, overlap=200):
    h, w = img_bgr.shape[:2]
    if h <= 1600:
        return _detect_slice_mask(img_bgr, det_thresh=det_thresh, blk_conf_thresh=blk_conf_thresh)

    full_mask = np.zeros((h, w), dtype=np.uint8)
    y = 0
    while y < h:
        y_end = min(h, y + slice_h)
        slice_mask = _detect_slice_mask(img_bgr[y:y_end, :], det_thresh=det_thresh, blk_conf_thresh=blk_conf_thresh)
        full_mask[y:y_end, :] = np.maximum(full_mask[y:y_end, :], slice_mask)
        if y_end == h:
            break
        y += slice_h - overlap
    return full_mask

def auto_clean_image(img_bgr, det_thresh=0.25, dilation_size=15, high_precision=True, progress_callback=None):
    raw_mask = detect_text_smart(img_bgr, det_thresh=det_thresh)
    if np.count_nonzero(raw_mask) == 0:
        return img_bgr
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (dilation_size, dilation_size))
    mask_dilated = cv2.dilate(raw_mask, kernel, iterations=1)
    return inpaint_with_mask(img_bgr, mask_dilated, high_precision=high_precision, progress_callback=progress_callback)

# Session State Setup
if "manual_orig" not in st.session_state:
    st.session_state["manual_orig"] = None
    st.session_state["manual_curr"] = None
    st.session_state["manual_history"] = []
    st.session_state["manual_name"] = "image.png"
    st.session_state["manual_ver"] = 0

if "auto_results" not in st.session_state:
    st.session_state["auto_results"] = []

# Header
st.markdown('<div class="main-title">⬛ استودیو کلینر هوشمند مانهوا و مانگا (دقت ۱:۱)</div>', unsafe_allow_html=True)
st.markdown('<div class="sub-title">انتخاب دقیق مستطیلی نواحی + موتور بازسازی دو‌مرحله‌ای با کیفیت اصلی (بدون تاری) + حالت کلین خودکار</div>', unsafe_allow_html=True)

# Top-level Mode Switcher
mode = st.radio(
    "حالت کلین را انتخاب کنید:",
    ["⬛ انتخاب مستطیلی (کادر کشیدن توسط شما)", "🤖 کلین خودکار (هوش مصنوعی)"],
    horizontal=True,
    label_visibility="collapsed"
)

st.markdown("---")

# ==============================================================================
# MODE 1: RECTANGLE BOX CLEANER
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
                    st.session_state["manual_ver"] += 1

    with ctrl_col:
        high_prec_manual = st.checkbox("🎯 دقت فوق‌العاده (بازسازی ۲ مرحله‌ای بدون درز)", value=True)
        b_col1, b_col2 = st.columns(2)
        with b_col1:
            if st.button("↩️ بازگشت مرحله قبل", disabled=len(st.session_state["manual_history"]) == 0, use_container_width=True):
                st.session_state["manual_curr"] = st.session_state["manual_history"].pop()
                st.session_state["manual_ver"] += 1
                st.rerun()
        with b_col2:
            if st.button("🔄 ریست به اصل", disabled=st.session_state["manual_orig"] is None, use_container_width=True):
                st.session_state["manual_curr"] = st.session_state["manual_orig"].copy()
                st.session_state["manual_history"] = []
                st.session_state["manual_ver"] += 1
                st.rerun()

    if st.session_state["manual_curr"] is not None:
        curr_bgr = st.session_state["manual_curr"]
        orig_bgr = st.session_state["manual_orig"]

        _, jpg_buf = cv2.imencode(".jpg", curr_bgr, [cv2.IMWRITE_JPEG_QUALITY, 92])
        img_b64 = base64.b64encode(jpg_buf).decode("utf-8")

        canvas_key = f"rect_{st.session_state['manual_ver']}"
        selected_rects = st_rect_canvas(img_b64, mime_type="image/jpeg", key=canvas_key)

        if selected_rects and isinstance(selected_rects, list) and len(selected_rects) > 0:
            with st.spinner(f"✨ در حال بازسازی دقیق {len(selected_rects)} مستطیل با رزولوشن اصلی ۱:۱..."):
                st.session_state["manual_history"].append(curr_bgr.copy())
                cleaned = inpaint_rects_directly(curr_bgr, selected_rects, high_precision=high_prec_manual)
                st.session_state["manual_curr"] = cleaned
                st.session_state["manual_ver"] += 1
            st.rerun()

        st.markdown("### 💾 دانلود خروجی")
        d1, d2 = st.columns(2)
        fname = st.session_state["manual_name"]
        ext = ".png" if fname.lower().endswith(".png") else ".jpg"
        with d1:
            ok, out_buf = cv2.imencode(ext, curr_bgr)
            if ok:
                st.download_button(
                    label=f"⬇️ دانلود تصویر تمیزشده ({ext.upper()[1:]})",
                    data=out_buf.tobytes(),
                    file_name=f"cleaned_{fname}",
                    mime="image/png" if ext == ".png" else "image/jpeg",
                    key="dl_manual_img"
                )
        with d2:
            psd_bytes = create_layered_psd_bytes(orig_bgr, curr_bgr)
            base_n = os.path.splitext(fname)[0]
            st.download_button(
                label="🎨 دانلود لایه‌باز فتوشاپ (PSD)",
                data=psd_bytes,
                file_name=f"cleaned_{base_n}.psd",
                mime="image/vnd.adobe.photoshop",
                key="dl_manual_psd"
            )
    else:
        st.info("👆 برای شروع، یک تصویر آپلود کنید؛ سپس با موس روی متن‌ها و افکت‌هایی که باید پاک شوند مستطیل بکشید و دکمه «✨ پاکسازی مستطیل‌های انتخاب‌شده» را بزنید.")


# ==============================================================================
# MODE 2: AUTO AI CLEANER
# ==============================================================================
else:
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
            thresh, dilation = 0.25, 15
        elif preset.startswith("🫧"):
            thresh, dilation = 0.30, 11
        else:
            thresh, dilation = 0.20, 27

        high_prec_auto = st.checkbox("🎯 دقت فوق‌العاده (۲ مرحله‌ای ۱:۱)", value=True)
        with st.expander("⚙️ تنظیمات دستی پیشرفته"):
            dilation = st.slider("گستردگی هاله (Dilation)", 9, 55, dilation, 2)
            thresh = st.slider("حساسیت تشخیص (Threshold)", 0.10, 0.60, thresh, 0.05)

    if auto_files:
        if st.button("🚀 شروع کلین خودکار", type="primary", use_container_width=True):
            results = []
            prog = st.progress(0)
            status = st.empty()
            
            for idx, uf in enumerate(auto_files):
                fb = np.asarray(bytearray(uf.read()), dtype=np.uint8)
                img_bgr = cv2.imdecode(fb, cv2.IMREAD_COLOR)
                
                def on_blk(cur, total):
                    status.text(f"در حال پاکسازی {uf.name} ({idx+1}/{len(auto_files)}) — بلاک {cur} از {total}...")

                status.text(f"در حال اسکن و تشخیص متن در {uf.name}...")
                clean_bgr = auto_clean_image(img_bgr, det_thresh=thresh, dilation_size=dilation, high_precision=high_prec_auto, progress_callback=on_blk)
                results.append({"name": uf.name, "orig_bgr": img_bgr, "clean_bgr": clean_bgr})
                prog.progress((idx + 1) / len(auto_files))
                
            st.session_state["auto_results"] = results
            status.success("🎉 پاکسازی خودکار تمام صفحات با موفقیت انجام شد!")

    if st.session_state["auto_results"]:
        for idx, res in enumerate(st.session_state["auto_results"]):
            st.markdown(f"### 📄 `{res['name']}` ({res['orig_bgr'].shape[1]}×{res['orig_bgr'].shape[0]})")
            c1, c2 = st.columns(2)
            with c1:
                st.image(cv2.cvtColor(res["orig_bgr"], cv2.COLOR_BGR2RGB), caption="قبل (اصلی)", use_container_width=True)
            with c2:
                st.image(cv2.cvtColor(res["clean_bgr"], cv2.COLOR_BGR2RGB), caption="بعد (کلین خودکار)", use_container_width=True)
                b1, b2, b3 = st.columns(3)
                ext = ".png" if res["name"].lower().endswith(".png") else ".jpg"
                with b1:
                    ok, buf = cv2.imencode(ext, res["clean_bgr"])
                    if ok:
                        st.download_button(
                            label=f"⬇️ {ext.upper()[1:]}",
                            data=buf.tobytes(),
                            file_name=f"cleaned_{res['name']}",
                            mime="image/png" if ext == ".png" else "image/jpeg",
                            key=f"auto_dl_{idx}"
                        )
                with b2:
                    psd_b = create_layered_psd_bytes(res["orig_bgr"], res["clean_bgr"])
                    st.download_button(
                        label="🎨 PSD",
                        data=psd_b,
                        file_name=f"cleaned_{os.path.splitext(res['name'])[0]}.psd",
                        mime="image/vnd.adobe.photoshop",
                        key=f"auto_psd_{idx}"
                    )
                with b3:
                    if st.button("⬛ روتوش با مستطیل", key=f"send_rect_{idx}", use_container_width=True):
                        st.session_state["manual_orig"] = res["orig_bgr"]
                        st.session_state["manual_curr"] = res["clean_bgr"].copy()
                        st.session_state["manual_history"] = []
                        st.session_state["manual_name"] = res["name"]
                        st.session_state["manual_file_id"] = f"from_auto_{idx}_{res['name']}"
                        st.session_state["manual_ver"] += 1
                        st.info("تصویر به «انتخاب مستطیلی» ارسال شد! از بالا حالت اول را بزنید.")
            st.markdown("---")

        if len(st.session_state["auto_results"]) > 1:
            zip_buf = io.BytesIO()
            with zipfile.ZipFile(zip_buf, "w", zipfile.ZIP_DEFLATED) as zf:
                for res in st.session_state["auto_results"]:
                    ext = ".png" if res["name"].lower().endswith(".png") else ".jpg"
                    _, b = cv2.imencode(ext, res["clean_bgr"])
                    zf.writestr(f"cleaned_{res['name']}", b.tobytes())
            st.download_button(
                label="📦 دانلود همه تصاویر به صورت یکجا (ZIP)",
                data=zip_buf.getvalue(),
                file_name="cleaned_manga_pages.zip",
                mime="application/zip",
                key="auto_zip_all"
            )
