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
from brush_component import st_brush_canvas

# 1. Page Configuration
st.set_page_config(
    page_title="Manga & Manhwa Auto-Cleaner Pro",
    page_icon="🎨",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom Styling (RTL and Sleek Modern UI)
st.markdown("""
<style>
    @import url('https://fonts.googleapis.com/css2?family=Vazirmatn:wght@300;400;600;700;900&display=swap');
    
    html, body, [class*="css"] {
        font-family: 'Vazirmatn', sans-serif;
        direction: rtl;
        text-align: right;
    }
    .main-title {
        font-size: 2.2rem;
        font-weight: 800;
        background: linear-gradient(135deg, #00d2ff 0%, #3a7bd5 100%);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        margin-bottom: 0.4rem;
    }
    .sub-title {
        color: #8892b0;
        font-size: 1.05rem;
        margin-bottom: 1.5rem;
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

# 2. Load ONNX Models (Cached in Memory)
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
    return sess_det, sess_lama, sess_lama.get_providers()[0]

sess_det, sess_lama, active_provider = load_models()

# 3. Helper: Layered PSD Generator
def create_layered_psd_bytes(orig_bgr: np.ndarray, clean_bgr: np.ndarray) -> bytes:
    h, w = orig_bgr.shape[:2]
    orig_rgb = cv2.cvtColor(orig_bgr, cv2.COLOR_BGR2RGB)
    clean_rgb = cv2.cvtColor(clean_bgr, cv2.COLOR_BGR2RGB)
    alpha = np.full((h, w), 255, dtype=np.uint8)

    layer_orig = nested_layers.Image(
        name='Original',
        visible=True,
        opacity=255,
        group_id=0,
        blend_mode=pytoshop.enums.BlendMode.normal,
        top=0, left=0, bottom=h, right=w,
        channels={-1: alpha, 0: orig_rgb[:, :, 0], 1: orig_rgb[:, :, 1], 2: orig_rgb[:, :, 2]}
    )
    layer_clean = nested_layers.Image(
        name='Cleaned_AI',
        visible=True,
        opacity=255,
        group_id=0,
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

# 4. Inpaint Single Masked Image Region (Used by both Auto and Manual Brush)
def inpaint_with_mask(img_bgr: np.ndarray, mask_gray: np.ndarray, pad_size: int = 90, progress_callback=None) -> np.ndarray:
    h, w = img_bgr.shape[:2]
    merge_k = cv2.getStructuringElement(cv2.MORPH_RECT, (40, 40))
    merged = cv2.dilate(mask_gray, merge_k)
    contours, _ = cv2.findContours(merged, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    
    clean_img = img_bgr.copy()
    valid_contours = [c for c in contours if cv2.boundingRect(c)[2] * cv2.boundingRect(c)[3] >= 150]
    total_blocks = len(valid_contours)
    
    for i, cnt in enumerate(valid_contours):
        if progress_callback:
            progress_callback(i + 1, total_blocks)
            
        x, y, bw, bh = cv2.boundingRect(cnt)
        pad = max(int(max(bw, bh) * 0.35), pad_size)
        x1 = max(0, x - pad)
        y1 = max(0, y - pad)
        x2 = min(w, x + bw + pad)
        y2 = min(h, y + bh + pad)
        
        cw, ch = x2 - x1, y2 - y1
        side = max(cw, ch)
        cx, cy = (x1 + x2) // 2, (y1 + y2) // 2
        x1_sq = max(0, cx - side // 2)
        y1_sq = max(0, cy - side // 2)
        x2_sq = min(w, x1_sq + side)
        y2_sq = min(h, y1_sq + side)
        x1_sq = max(0, x2_sq - side)
        y1_sq = max(0, y2_sq - side)
        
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

# 5. Smart Sliced Detection (Supports Ultra-Long Webtoon Strips + Block Filtering)
def _detect_slice_mask(slice_bgr, det_thresh=0.25, blk_conf_thresh=0.35):
    sh, sw = slice_bgr.shape[:2]
    det_input = cv2.resize(slice_bgr, (1024, 1024)).astype(np.float32) / 255.0
    det_input = np.transpose(det_input, (2, 0, 1))[np.newaxis, ...]
    blk, seg, _ = sess_det.run(None, {'images': det_input})

    preds = blk[0]
    valid = preds[preds[:, 4] > blk_conf_thresh]

    blk_mask = np.zeros((1024, 1024), dtype=np.uint8)
    for box in valid:
        cx, cy, bw, bh = box[:4]
        x1 = max(0, int(cx - bw / 2) - 15)
        y1 = max(0, int(cy - bh / 2) - 15)
        x2 = min(1024, int(cx + bw / 2) + 15)
        y2 = min(1024, int(cy + bh / 2) + 15)
        cv2.rectangle(blk_mask, (x1, y1), (x2, y2), 255, -1)

    seg_bin = (seg[0, 0] > det_thresh).astype(np.uint8) * 255
    combined = cv2.bitwise_and(seg_bin, blk_mask)
    return cv2.resize(combined, (sw, sh), interpolation=cv2.INTER_NEAREST)

def detect_text_smart(img_bgr, det_thresh=0.25, blk_conf_thresh=0.35, slice_h=1200, overlap=200):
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

def clean_image(img_bgr, det_thresh=0.25, dilation_size=15, pad_size=80, blk_conf_thresh=0.35, progress_callback=None):
    raw_mask = detect_text_smart(img_bgr, det_thresh=det_thresh, blk_conf_thresh=blk_conf_thresh)
    if np.count_nonzero(raw_mask) == 0:
        return img_bgr, raw_mask
        
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (dilation_size, dilation_size))
    mask_dilated = cv2.dilate(raw_mask, kernel, iterations=1)
    clean_img = inpaint_with_mask(img_bgr, mask_dilated, pad_size=pad_size, progress_callback=progress_callback)
    return clean_img, mask_dilated

# Initialize Session State for Processed Images
if "processed_results" not in st.session_state:
    st.session_state["processed_results"] = []

# 6. Sidebar: Simple Presets + Collapsible Expert Settings
with st.sidebar:
    st.header("🎯 پروفایل پاکسازی")
    preset = st.radio(
        "حالت کلین را انتخاب کنید:",
        [
            "⚡ استاندارد وب‌تون (پیشنهادی)",
            "🫧 سریع (فقط حباب‌های سفید)",
            "✨ پاکسازی عمیق (افکت و سایه سنگین)"
        ],
        index=0
    )
    
    if preset.startswith("⚡"):
        default_thresh, default_dilation, default_pad = 0.25, 15, 80
    elif preset.startswith("🫧"):
        default_thresh, default_dilation, default_pad = 0.30, 11, 60
    else:
        default_thresh, default_dilation, default_pad = 0.20, 29, 100

    with st.expander("⚙️ تنظیمات تخصصی (دستی)", expanded=False):
        dilation = st.slider("گستردگی پوشش هاله متن (Dilation)", 9, 55, default_dilation, 2)
        thresh = st.slider("حساسیت تشخیص متن (Threshold)", 0.10, 0.60, default_thresh, 0.05)
        context_pad = st.slider("حاشیه بافت پس‌زمینه (Context Pad)", 60, 160, default_pad, 10)

    st.markdown("---")
    st.info(f"💻 موتور پردازش: **{active_provider.replace('ExecutionProvider', '')}** (۸ هسته‌ای)\n\n📜 اسلایسینگ هوشمند برای رول‌های بلند فعال است.")

# 7. Header
st.markdown('<div class="main-title">🎨 کلینر و ریدراو هوشمند مانهوا و مانگا (نسخه Pro)</div>', unsafe_allow_html=True)
st.markdown('<div class="sub-title">حذف خودکار متن با هوش مصنوعی + خروجی لایه‌باز فتوشاپ (PSD) + قلم‌موی ترمیم دستی</div>', unsafe_allow_html=True)

# 8. Tabs
tab1, tab2, tab3 = st.tabs([
    "📁 آپلود و کلین خودکار",
    "🧪 تست پوشه‌های سیستم",
    "🖌️ قلم‌مو و ترمیم دستی"
])

def render_results(results):
    for idx, res in enumerate(results):
        st.markdown(f"### 📄 `{res['name']}` ({res['orig_bgr'].shape[1]}×{res['orig_bgr'].shape[0]})")
        col1, col2 = st.columns(2)
        with col1:
            st.image(cv2.cvtColor(res["orig_bgr"], cv2.COLOR_BGR2RGB), caption="تصویر اصلی (قبل)", use_container_width=True)
        with col2:
            st.image(cv2.cvtColor(res["clean_bgr"], cv2.COLOR_BGR2RGB), caption="تصویر کلین‌شده (بعد)", use_container_width=True)

            dcol1, dcol2 = st.columns(2)
            with dcol1:
                ext = ".png" if res["name"].lower().endswith(".png") else ".jpg"
                ok, buffer = cv2.imencode(ext, res["clean_bgr"])
                if ok:
                    st.download_button(
                        label=f"⬇️ دانلود تصویر ({ext.upper()[1:]})",
                        data=buffer.tobytes(),
                        file_name=f"cleaned_{res['name']}",
                        mime="image/png" if ext == ".png" else "image/jpeg",
                        key=f"dl_img_{idx}_{res['name']}"
                    )
            with dcol2:
                psd_bytes = create_layered_psd_bytes(res["orig_bgr"], res["clean_bgr"])
                base_name = os.path.splitext(res["name"])[0]
                st.download_button(
                    label="🎨 دانلود لایه‌باز (PSD)",
                    data=psd_bytes,
                    file_name=f"cleaned_{base_name}.psd",
                    mime="image/vnd.adobe.photoshop",
                    key=f"dl_psd_{idx}_{res['name']}"
                )
        st.markdown("---")

# --- TAB 1: User Upload ---
with tab1:
    uploaded_files = st.file_uploader(
        "تصاویر خود را اینجا بکشید یا انتخاب کنید (JPG, PNG, WebP)",
        type=["jpg", "jpeg", "png", "webp"],
        accept_multiple_files=True
    )
    
    if uploaded_files:
        st.success(f"{len(uploaded_files)} تصویر انتخاب شد.")
        if st.button("🚀 شروع عملیات کلین خودکار", key="btn_upload"):
            results = []
            main_progress = st.progress(0)
            status_text = st.empty()
            
            for idx, uploaded_file in enumerate(uploaded_files):
                file_bytes = np.asarray(bytearray(uploaded_file.read()), dtype=np.uint8)
                img_bgr = cv2.imdecode(file_bytes, cv2.IMREAD_COLOR)
                
                def on_block(cur, total):
                    status_text.text(f"در حال پاکسازی {uploaded_file.name} ({idx+1}/{len(uploaded_files)}) — بلاک {cur} از {total}...")

                status_text.text(f"در حال تشخیص متن در {uploaded_file.name}...")
                clean_bgr, mask = clean_image(img_bgr, thresh, dilation, context_pad, progress_callback=on_block)
                
                results.append({
                    "name": uploaded_file.name,
                    "orig_bgr": img_bgr,
                    "clean_bgr": clean_bgr
                })
                main_progress.progress((idx + 1) / len(uploaded_files))
            
            st.session_state["processed_results"] = results
            status_text.success("🎉 پردازش تمام تصاویر با موفقیت کامل شد! اگر بخشی جا مانده، می‌توانید در تب «قلم‌مو و ترمیم دستی» آن را با موس ترمیم کنید.")

    if st.session_state["processed_results"]:
        render_results(st.session_state["processed_results"])
        if len(st.session_state["processed_results"]) > 1:
            zip_buffer = io.BytesIO()
            with zipfile.ZipFile(zip_buffer, "w", zipfile.ZIP_DEFLATED) as zip_file:
                for res in st.session_state["processed_results"]:
                    ext = ".png" if res["name"].lower().endswith(".png") else ".jpg"
                    _, buf = cv2.imencode(ext, res["clean_bgr"])
                    zip_file.writestr(f"cleaned_{res['name']}", buf.tobytes())
            st.download_button(
                label="📦 دانلود یکپارچه تمام تصاویر (ZIP)",
                data=zip_buffer.getvalue(),
                file_name="cleaned_manga_pages.zip",
                mime="application/zip",
                key="dl_all_zip"
            )

# --- TAB 2: Local Folders ---
with tab2:
    available_dirs = {
        "پوشه Horrible test (3)": "/home/amirhossein/Downloads/Telegram Desktop/Horrible test (3)",
        "پوشه Clean Test (رول‌های بلند)": "/home/amirhossein/Downloads/Telegram Desktop/Clean Test",
        "پوشه تست کلین (رول‌های کره‌ای PG1-PG5)": "/home/amirhossein/Downloads/Telegram Desktop/تست کلین",
        "پوشه تست کلین سیستمی (تصاویر انگلیسی)": "/home/amirhossein/Downloads/Telegram Desktop/تست کلین سیستمی"
    }
    
    selected_dir_name = st.selectbox("پوشه مورد نظر برای تست را انتخاب کنید:", list(available_dirs.keys()))
    target_dir = available_dirs[selected_dir_name]
    
    if os.path.exists(target_dir):
        files = [f for f in sorted(os.listdir(target_dir)) if f.lower().endswith(('.jpg', '.png', '.jpeg', '.webp'))]
        st.write(f"📁 تصاویر شناسایی‌شده ({len(files)} فایل): `{'` ، `'.join(files)}`")
            
        if st.button("⚡ اجرای کلین خودکار روی این پوشه", key="btn_local_dir"):
            prog = st.progress(0)
            status = st.empty()
            folder_results = []
            
            for idx, sf in enumerate(files):
                p = os.path.join(target_dir, sf)
                img_bgr = cv2.imread(p)
                
                def on_blk(cur, total):
                    status.text(f"پاکسازی `{sf}` ({idx+1}/{len(files)}) — بلاک {cur} از {total}...")

                status.text(f"تشخیص متن در `{sf}`...")
                clean_bgr, _ = clean_image(img_bgr, thresh, dilation, context_pad, progress_callback=on_blk)
                
                folder_results.append({
                    "name": sf,
                    "orig_bgr": img_bgr,
                    "clean_bgr": clean_bgr
                })
                prog.progress((idx + 1) / len(files))
                
            st.session_state["processed_results"] = folder_results
            status.success("✅ پاکسازی تمام فایل‌های پوشه با موفقیت به پایان رسید!")
            render_results(folder_results)
    else:
        st.error(f"مسیر {target_dir} یافت نشد.")

# --- TAB 3: Interactive Manual Brush Spot-Fixer ---
with tab3:
    st.markdown("### 🖌️ قلم‌موی ترمیم دستی لکه‌ها و متون جا مانده")
    st.caption("اگر هوش مصنوعی بخشی از افکت‌های صوتی (SFX) را جا انداخته یا گوشه‌ای تار شده، کافیست با موس روی آن خط بکشید و دکمه «ثبت خط‌کشی» را بزنید تا در کسری از ثانیه تمیز شود.")
    
    source_options = [f"{i}: {r['name']}" for i, r in enumerate(st.session_state["processed_results"])]
    manual_upload = st.file_uploader("یا یک تصویر دلخواه برای ویرایش دستی آپلود کنید:", type=["jpg", "jpeg", "png", "webp"], key="manual_up")
    
    target_idx = None
    edit_img_bgr = None
    edit_name = "manual_edit.png"
    
    if manual_upload is not None:
        fb = np.asarray(bytearray(manual_upload.read()), dtype=np.uint8)
        edit_img_bgr = cv2.imdecode(fb, cv2.IMREAD_COLOR)
        edit_name = manual_upload.name
    elif source_options:
        chosen = st.selectbox("انتخاب تصویر از تصاویر پردازش‌شده اخیر:", source_options)
        target_idx = int(chosen.split(":")[0])
        edit_img_bgr = st.session_state["processed_results"][target_idx]["clean_bgr"]
        edit_name = st.session_state["processed_results"][target_idx]["name"]
    else:
        st.info("ابتدا در تب «آپلود و کلین خودکار» یک تصویر را پردازش کنید یا در بالا یک تصویر آپلود کنید.")

    if edit_img_bgr is not None:
        eh, ew = edit_img_bgr.shape[:2]
        brush_size = st.slider("ضخامت قلم‌مو", 8, 80, 28, 2)
        
        # For very tall webtoon strips, allow scrolling through a 1200px viewport window
        if eh > 1400:
            y_start = st.slider("اسکرول عمودی در صفحه بلند (پیکسل):", 0, eh - 1200, 0, 100)
            y_end = min(eh, y_start + 1200)
        else:
            y_start, y_end = 0, eh
            
        view_bgr = edit_img_bgr[y_start:y_end, :]
        vh, vw = view_bgr.shape[:2]
        
        _, jpg_buf = cv2.imencode(".jpg", view_bgr, [cv2.IMWRITE_JPEG_QUALITY, 90])
        img_b64 = base64.b64encode(jpg_buf).decode("utf-8")
        
        mask_data_url = st_brush_canvas(img_b64, vw, vh, brush_size=brush_size, key=f"canvas_{edit_name}_{y_start}")
        
        if mask_data_url and isinstance(mask_data_url, str) and mask_data_url.startswith("data:image/png;base64,"):
            b64_str = mask_data_url.split(",", 1)[1]
            mask_bytes = base64.b64decode(b64_str)
            mask_pil = Image.open(io.BytesIO(mask_bytes)).convert("RGBA")
            alpha_channel = np.array(mask_pil)[:, :, 3]
            
            if np.count_nonzero(alpha_channel) > 0:
                mask_resized = cv2.resize(alpha_channel, (vw, vh), interpolation=cv2.INTER_NEAREST)
                binary_mask = (mask_resized > 10).astype(np.uint8) * 255
                
                with st.spinner("✨ در حال بازسازی هوشمند ناحیه علامت‌گذاری‌شده..."):
                    fixed_view = inpaint_with_mask(view_bgr, binary_mask, pad_size=80)
                    updated_full = edit_img_bgr.copy()
                    updated_full[y_start:y_end, :] = fixed_view
                    
                    if target_idx is not None:
                        st.session_state["processed_results"][target_idx]["clean_bgr"] = updated_full
                    
                    st.success("✅ بخش مورد نظر با موفقیت ترمیم شد!")
                    st.image(cv2.cvtColor(fixed_view, cv2.COLOR_BGR2RGB), caption="نتیجه پس از ترمیم دستی", use_container_width=True)
                    
                    ext = ".png" if edit_name.lower().endswith(".png") else ".jpg"
                    _, out_buf = cv2.imencode(ext, updated_full)
                    st.download_button(
                        label="⬇️ دانلود تصویر نهایی اصلاح‌شده",
                        data=out_buf.tobytes(),
                        file_name=f"manual_fixed_{edit_name}",
                        mime="image/png" if ext == ".png" else "image/jpeg",
                        key="dl_manual_fixed"
                    )
