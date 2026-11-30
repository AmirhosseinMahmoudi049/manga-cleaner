import streamlit as st
import cv2
import numpy as np
import onnxruntime as ort
import os
import io
import base64
import zipfile
from PIL import Image
import pytoshop
from pytoshop.user import nested_layers
from rapidocr_onnxruntime import RapidOCR
from brush_component import st_brush_canvas

# 1. Page Configuration
st.set_page_config(
    page_title="Manga & Manhwa Cleaner Studio",
    page_icon="🖌️",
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

# 4. Core LaMa Inpainting Engine
def inpaint_with_mask(img_bgr: np.ndarray, mask_gray: np.ndarray, pad_size: int = 80, progress_callback=None) -> np.ndarray:
    h, w = img_bgr.shape[:2]
    merge_k = cv2.getStructuringElement(cv2.MORPH_RECT, (35, 35))
    merged = cv2.dilate(mask_gray, merge_k)
    contours, _ = cv2.findContours(merged, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    
    clean_img = img_bgr.copy()
    valid_contours = [c for c in contours if cv2.boundingRect(c)[2] * cv2.boundingRect(c)[3] >= 60]
    total_blocks = len(valid_contours)
    
    for i, cnt in enumerate(valid_contours):
        if progress_callback:
            progress_callback(i + 1, total_blocks)
            
        x, y, bw, bh = cv2.boundingRect(cnt)
        pad = max(int(max(bw, bh) * 0.35), pad_size)
        x1, y1 = max(0, x - pad), max(0, y - pad)
        x2, y2 = min(w, x + bw + pad), min(h, y + bh + pad)
        
        side = max(x2 - x1, y2 - y1)
        cx, cy = (x1 + x2) // 2, (y1 + y2) // 2
        x1_sq, y1_sq = max(0, cx - side // 2), max(0, cy - side // 2)
        x2_sq, y2_sq = min(w, x1_sq + side), min(h, y1_sq + side)
        x1_sq, y1_sq = max(0, x2_sq - side), max(0, y2_sq - side)
        
        crop_img = clean_img[y1_sq:y2_sq, x1_sq:x2_sq]
        crop_mask = mask_gray[y1_sq:y2_sq, x1_sq:x2_sq]
        ch_sq, cw_sq = crop_img.shape[:2]
        
        crop_512 = cv2.resize(crop_img, (512, 512), interpolation=cv2.INTER_AREA)
        mask_512 = cv2.resize(crop_mask, (512, 512), interpolation=cv2.INTER_NEAREST)
        
        crop_rgb = cv2.cvtColor(crop_512, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
        crop_rgb = np.transpose(crop_rgb, (2, 0, 1))[np.newaxis, ...]
        mask_in = (mask_512.astype(np.float32) / 255.0 > 0.5).astype(np.float32)[np.newaxis, np.newaxis, ...]
        
        lama_out = sess_lama.run(None, {'image': crop_rgb, 'mask': mask_in})[0][0]
        out_img = np.transpose(lama_out, (1, 2, 0))
        out_img = np.clip(out_img, 0, 255).astype(np.uint8)
        out_bgr = cv2.cvtColor(out_img, cv2.COLOR_RGB2BGR)
        
        inpainted_crop = cv2.resize(out_bgr, (cw_sq, ch_sq), interpolation=cv2.INTER_CUBIC)
        
        mask_region = crop_mask > 0
        clean_crop = clean_img[y1_sq:y2_sq, x1_sq:x2_sq]
        clean_crop[mask_region] = inpainted_crop[mask_region]
        clean_img[y1_sq:y2_sq, x1_sq:x2_sq] = clean_crop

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

def auto_clean_image(img_bgr, det_thresh=0.25, dilation_size=15, pad_size=80, progress_callback=None):
    raw_mask = detect_text_smart(img_bgr, det_thresh=det_thresh)
    if np.count_nonzero(raw_mask) == 0:
        return img_bgr
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (dilation_size, dilation_size))
    mask_dilated = cv2.dilate(raw_mask, kernel, iterations=1)
    return inpaint_with_mask(img_bgr, mask_dilated, pad_size=pad_size, progress_callback=progress_callback)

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
st.markdown('<div class="main-title">🖌️ استودیو کلینر هوشمند مانهوا و مانگا</div>', unsafe_allow_html=True)
st.markdown('<div class="sub-title">دو حالت کاری در یک ابزار: کلین دقیق دستی با براش روی نواحی دلخواه + کلین تمام‌اتوماتیک هوش مصنوعی</div>', unsafe_allow_html=True)

# Top-level Mode Switcher
mode = st.radio(
    "حالت کلین را انتخاب کنید:",
    ["🖌️ کلین دستی با براش (انتخاب ناحیه توسط شما)", "🤖 کلین خودکار (هوش مصنوعی)"],
    horizontal=True,
    label_visibility="collapsed"
)

st.markdown("---")

# ==============================================================================
# MODE 1: MANUAL BRUSH CLEANER
# ==============================================================================
if mode.startswith("🖌️"):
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
        brush_size = st.slider("ضخامت قلم‌مو (Brush Size)", 8, 90, 32, 2)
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
        h, w = curr_bgr.shape[:2]

        # Encode working image for canvas
        _, jpg_buf = cv2.imencode(".jpg", curr_bgr, [cv2.IMWRITE_JPEG_QUALITY, 90])
        img_b64 = base64.b64encode(jpg_buf).decode("utf-8")

        canvas_key = f"brush_{st.session_state['manual_ver']}"
        mask_data_url = st_brush_canvas(img_b64, mime_type="image/jpeg", brush_size=brush_size, key=canvas_key)

        if mask_data_url and isinstance(mask_data_url, str) and mask_data_url.startswith("data:image/png;base64,"):
            b64_str = mask_data_url.split(",", 1)[1]
            mask_pil = Image.open(io.BytesIO(base64.b64decode(b64_str))).convert("RGBA")
            alpha_ch = np.array(mask_pil)[:, :, 3]

            if np.count_nonzero(alpha_ch) > 0:
                mask_full = cv2.resize(alpha_ch, (w, h), interpolation=cv2.INTER_NEAREST)
                binary_mask = (mask_full > 10).astype(np.uint8) * 255

                with st.spinner("✨ در حال پاکسازی نواحی علامت‌گذاری‌شده..."):
                    st.session_state["manual_history"].append(curr_bgr.copy())
                    cleaned = inpaint_with_mask(curr_bgr, binary_mask, pad_size=80)
                    st.session_state["manual_curr"] = cleaned
                    st.session_state["manual_ver"] += 1
                st.rerun()

        # Download section for manual result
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
        st.info("👆 برای شروع، یک تصویر مانهوا یا وب‌تون آپلود کنید؛ سپس با قلم‌مو روی قسمت‌هایی که باید پاک شوند بکشید و دکمه «✨ پاکسازی نواحی انتخاب‌شده» را بزنید.")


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
            thresh, dilation, pad = 0.25, 15, 80
        elif preset.startswith("🫧"):
            thresh, dilation, pad = 0.30, 11, 60
        else:
            thresh, dilation, pad = 0.20, 29, 100

        with st.expander("⚙️ تنظیمات دستی پیشرفته"):
            dilation = st.slider("گستردگی هاله (Dilation)", 9, 55, dilation, 2)
            thresh = st.slider("حساسیت تشخیص (Threshold)", 0.10, 0.60, thresh, 0.05)
            pad = st.slider("حاشیه بافت (Context Pad)", 60, 160, pad, 10)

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
                clean_bgr = auto_clean_image(img_bgr, det_thresh=thresh, dilation_size=dilation, pad_size=pad, progress_callback=on_blk)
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
                    if st.button("🖌️ روتوش با براش", key=f"send_brush_{idx}", use_container_width=True):
                        st.session_state["manual_orig"] = res["orig_bgr"]
                        st.session_state["manual_curr"] = res["clean_bgr"].copy()
                        st.session_state["manual_history"] = []
                        st.session_state["manual_name"] = res["name"]
                        st.session_state["manual_file_id"] = f"from_auto_{idx}_{res['name']}"
                        st.session_state["manual_ver"] += 1
                        st.info("تصویر به «کلین دستی با براش» ارسال شد! از بالا حالت براش دستی را انتخاب کنید.")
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
