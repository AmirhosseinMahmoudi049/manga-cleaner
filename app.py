import os
import io
import gc
import json
import base64
import zipfile
import cv2
import numpy as np
from PIL import Image
import streamlit as st

from brush_component import st_editor_canvas
from engine import (
    load_ai_engines,
    create_layered_psd_bytes,
    save_image_format,
    create_cbz_from_paths,
    create_pdf_from_paths,
    inpaint_with_mask,
    extract_text_mask_in_rects,
    detect_text_and_script,
    auto_trim_margins,
    stitch_images_vertically,
    smart_panel_split,
    enhance_image_dejpeg,
    get_available_persian_fonts,
    typeset_persian_boxes,
    extract_ocr_blocks_grouped,
    translate_text_to_persian,
    translate_text_with_gemini,
    translate_image_with_gemini,
    natural_sort_key,
    stitch_images_advanced,
)

# 1. Page Configuration
st.set_page_config(
    page_title="Manga Studio Pro — Full Scanlation Pipeline",
    page_icon="🎨",
    layout="wide",
    initial_sidebar_state="collapsed"
)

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

@st.cache_resource
def get_engines():
    return load_ai_engines()

sess_det, sess_lama, ocr_engine, active_provider = get_engines()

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
    rgba[mask_small > 10] = [239, 68, 68, 180]
    buf = io.BytesIO()
    Image.fromarray(rgba, mode="RGBA").save(buf, format="PNG")
    return base64.b64encode(buf.getvalue()).decode("utf-8")

# Session state initialization
for k, v in [
    ("manual_orig", None),
    ("manual_curr", None),
    ("manual_history", []),
    ("manual_name", "image.png"),
    ("manual_ver", 0),
    ("manual_step", "rect"),
    ("manual_mask", None),
    ("auto_results", []),
    ("crop_ver", 0),
    ("ts_ver", 0),
    ("ts_boxes", []),
    ("pipeline_files", []),
    ("pipeline_script", ""),
    ("pipeline_fa_lines", []),
]:
    if k not in st.session_state:
        st.session_state[k] = v

if st.session_state.get("pending_mode"):
    st.session_state["active_mode"] = st.session_state.pop("pending_mode")

# Header
st.markdown('<div class="main-title">🎨 استودیو کامل کلین، برش و تایپ‌ست مانهوا (Pipeline Pro)</div>', unsafe_allow_html=True)
st.markdown(f'<div class="sub-title">خط تولید یکپارچه از فایل خام تا چپتر آماده انتشار • موتور فعال: {active_provider.replace("ExecutionProvider", "")}</div>', unsafe_allow_html=True)

if st.session_state["pipeline_files"]:
    pb1, pb2 = st.columns([5, 1])
    with pb1:
        st.info(f"🔗 **صف پایپ‌لاین فعال:** **{len(st.session_state['pipeline_files'])} فایل** از مرحله قبل آماده استفاده در سایر تب‌هاست.")
    with pb2:
        if st.button("✖️ خالی کردن صف", key="clear_pipe_q", width="stretch"):
            st.session_state["pipeline_files"] = []
            st.rerun()

mode = st.radio(
    "انتخاب بخش:",
    [
        "⬛ کلین دستی هوشمند",
        "🤖 کلین خودکار + اسکریپت مترجم",
        "✂️ برش، چسباندن و تقسیم امن",
        "🚀 خط تولید یک‌کلیکی چپتر",
        "💬 دستیار تایپ‌ست فارسی",
        "🌍 ترجمه هوشمند (فقط ترجمه)",
        "🧩 ترکیب و دسته‌بندی (Batch Stitch)",
    ],
    horizontal=True,
    label_visibility="collapsed",
    key="active_mode"
)

st.markdown("---")


# ==============================================================================
# TAB 1: MANUAL 3-STEP CLEANER (RECT -> EXTRACT -> EDIT MASK -> INPAINT)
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
            res = st_editor_canvas(img_b64, mode="rect", mime_type="image/jpeg", key=f"rect_{st.session_state['manual_ver']}")
            if isinstance(res, dict) and res.get("action") == "extract_rects" and res.get("rects"):
                with st.spinner("🔍 در حال استخراج دقیق پیکسل‌های متن و افکت‌ها داخل کادرها..."):
                    extracted_mask = extract_text_mask_in_rects(sess_det, ocr_engine, curr_bgr, res["rects"], dilation_px=extract_dil)
                    st.session_state["manual_mask"] = extracted_mask
                    st.session_state["manual_step"] = "mask_edit"
                    st.session_state["manual_ver"] += 1
                st.rerun()
        else:
            st.warning("✏️ **مرحله ۲ از ۲ (ادیت ماسک):** نواحی قرمز پاک می‌شوند! با قلم‌مو و پاک‌کن ماسک را ویرایش کنید و **«✨ پاک کردن نهایی»** را بزنید.")
            mask_b64 = encode_mask_overlay_b64(st.session_state["manual_mask"])
            res = st_editor_canvas(img_b64, mode="mask_edit", mask_b64=mask_b64, mime_type="image/jpeg", brush_size=brush_size, key=f"mask_{st.session_state['manual_ver']}")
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
                            cleaned = inpaint_with_mask(sess_lama, curr_bgr, binary_mask, high_precision=high_prec_manual)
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
                    label=f"⬇️ دانلود ({ext.upper()[1:]})",
                    data=out_buf.tobytes(),
                    file_name=f"cleaned_{fname}",
                    mime="image/png" if ext == ".png" else "image/jpeg",
                    key="dl_manual_img"
                )
        with d2:
            psd_bytes = create_layered_psd_bytes(orig_bgr, curr_bgr)
            st.download_button(
                label="🎨 دانلود لایه‌باز (PSD)",
                data=psd_bytes,
                file_name=f"cleaned_{os.path.splitext(fname)[0]}.psd",
                mime="image/vnd.adobe.photoshop",
                key="dl_manual_psd"
            )
        with d3:
            if st.button("💾 ذخیره مستقیم در دسکتاپ", key="save_manual_disk", width="stretch"):
                out_d = os.path.expanduser("~/Desktop/Manga_Cleaner_Output")
                os.makedirs(out_d, exist_ok=True)
                sp = os.path.join(out_d, f"cleaned_{fname}")
                cv2.imwrite(sp, curr_bgr)
                st.success(f"✅ ذخیره شد: `{sp}`")

        p_nav1, p_nav2 = st.columns(2)
        with p_nav1:
            if st.button("💬 ارسال به تایپ‌ست فارسی ➔", key="man_to_ts", width="stretch"):
                st.session_state["ts_img"] = curr_bgr.copy()
                st.session_state["ts_name"] = f"cleaned_{fname}"
                st.session_state["ts_file_id"] = f"from_man_{st.session_state['manual_ver']}"
                st.session_state["ts_boxes"] = []
                st.session_state["ts_ver"] += 1
                st.session_state["pending_mode"] = "💬 دستیار تایپ‌ست فارسی"
                st.rerun()
        with p_nav2:
            if st.button("✂️ ارسال به برش و کراپ ➔", key="man_to_crop", width="stretch"):
                st.session_state["crop_img"] = curr_bgr.copy()
                st.session_state["crop_name"] = f"cleaned_{fname}"
                st.session_state["crop_file_id"] = f"from_man_{st.session_state['manual_ver']}"
                st.session_state["crop_ver"] += 1
                st.session_state["pending_mode"] = "✂️ برش، چسباندن و تقسیم امن"
                st.rerun()
    else:
        st.info("👆 برای شروع یک تصویر آپلود کنید تا جریان ۳ مرحله‌ای کلین دقیق را انجام دهید.")


# ==============================================================================
# TAB 2: AUTO AI CLEANER + LOCAL FOLDER + TRANSLATOR SCRIPT EXPORT
# ==============================================================================
elif mode.startswith("🤖"):
    c_left, c_right = st.columns([2, 1])
    with c_left:
        src_opts = ["📤 آپلود از مرورگر", "📂 خواندن مستقیم از پوشه روی سیستم (پیشنهادی برای ۸۰+ فایل)"]
        if st.session_state["pipeline_files"]:
            src_opts.insert(0, f"🔗 خروجی مرحله قبل ({len(st.session_state['pipeline_files'])} فایل)")
        src_type = st.radio("منبع فایل‌ها:", src_opts, horizontal=True)
        auto_files = None
        local_in_dir = ""
        use_pipe_auto = src_type.startswith("🔗")
        if src_type.startswith("📤"):
            auto_files = st.file_uploader(
                "تصاویر را بکشید یا انتخاب کنید (JPG, PNG, WebP):",
                type=["jpg", "jpeg", "png", "webp"],
                accept_multiple_files=True,
                key="auto_uploader"
            )
        elif src_type.startswith("📂"):
            local_in_dir = st.text_input("مسیر پوشه خام روی سیستم:", value="/home/amirhossein/Downloads/Telegram Desktop/Horrible test (3)")

    with c_right:
        preset = st.selectbox("حالت پاکسازی:", ["⚡ استاندارد وب‌تون (پیشنهادی)", "🫧 فقط حباب‌های سفید", "✨ پاکسازی عمیق"])
        if preset.startswith("⚡"):
            thresh, dilation = 0.24, 11
        elif preset.startswith("🫧"):
            thresh, dilation = 0.28, 9
        else:
            thresh, dilation = 0.18, 21

        include_sfx = st.checkbox("💥 شامل افکت‌های صوتی دست‌نویس (SFX)", value=True)
        high_prec_auto = st.checkbox("🎯 دقت فوق‌العاده (۲ مرحله‌ای ۱:۱)", value=True)
        export_script = st.checkbox("📝 خروجی متن دیالوگ‌ها برای مترجم (TXT & JSON)", value=True)
        output_dir = st.text_input("📁 پوشه ذخیره خودکار روی سیستم:", value=os.path.expanduser("~/Desktop/Manga_Cleaner_Output"))
        with st.expander("⚙️ تنظیمات دستی پیشرفته"):
            dilation = st.slider("گستردگی هاله (Dilation)", 5, 45, dilation, 2)
            thresh = st.slider("حساسیت تشخیص (Threshold)", 0.10, 0.60, thresh, 0.05)

    # Gather input pairs (name, loader_fn)
    work_items = []
    if use_pipe_auto:
        for pf in st.session_state["pipeline_files"]:
            if os.path.exists(pf["path"]):
                work_items.append((pf["name"], lambda path=pf["path"]: cv2.imread(path)))
    elif auto_files:
        for uf in auto_files:
            work_items.append((uf.name, lambda f=uf: cv2.imdecode(np.asarray(bytearray(f.read()), dtype=np.uint8), cv2.IMREAD_COLOR)))
    elif local_in_dir and os.path.isdir(local_in_dir):
        disk_files = [f for f in sorted(os.listdir(local_in_dir), key=natural_sort_key) if f.lower().endswith(('.jpg', '.jpeg', '.png', '.webp'))]
        st.caption(f"📂 تعداد **{len(disk_files)}** فایل تصویر در پوشه شناسایی شد.")
        for df in disk_files:
            p = os.path.join(local_in_dir, df)
            work_items.append((df, lambda path=p: cv2.imread(path)))

    if work_items:
        act1, act2 = st.columns(2)
        with act1:
            run_direct = st.button(f"🚀 پاکسازی و ذخیره خودکار ({len(work_items)} فایل)", type="primary", width="stretch")
        with act2:
            run_review = st.button("🔍 استخراج ماسک برای ادیت دستی (فایل اول)", width="stretch")

        if run_review:
            name0, loader0 = work_items[0]
            img_bgr = loader0()
            with st.spinner(f"🔍 در حال ساخت ماسک خودکار برای {name0}..."):
                raw_m, _ = detect_text_and_script(sess_det, ocr_engine, img_bgr, det_thresh=thresh, include_sfx=include_sfx)
                if np.count_nonzero(raw_m) > 0:
                    raw_m = cv2.dilate(raw_m, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (dilation, dilation)))
                st.session_state["manual_orig"] = img_bgr
                st.session_state["manual_curr"] = img_bgr.copy()
                st.session_state["manual_history"] = []
                st.session_state["manual_name"] = name0
                st.session_state["manual_file_id"] = f"auto_review_{name0}"
                st.session_state["manual_mask"] = raw_m
                st.session_state["manual_step"] = "mask_edit"
                st.session_state["manual_ver"] += 1
            st.success("✅ ماسک آماده است! به تب «⬛ کلین دستی هوشمند» بروید تا ادیت و پاک کنید.")

        if run_direct:
            os.makedirs(output_dir, exist_ok=True)
            orig_cache_dir = os.path.join(output_dir, ".originals")
            os.makedirs(orig_cache_dir, exist_ok=True)

            results = []
            all_scripts = []
            prog = st.progress(0)
            status = st.empty()

            for idx, (fname, loader) in enumerate(work_items):
                img_bgr = loader()
                if img_bgr is None:
                    continue
                ih, iw = img_bgr.shape[:2]
                orig_path = os.path.join(orig_cache_dir, fname)
                cv2.imwrite(orig_path, img_bgr)

                def on_blk(cur, total):
                    status.text(f"در حال پاکسازی و ذخیره {fname} ({idx+1}/{len(work_items)}) — بلاک {cur} از {total}...")

                status.text(f"در حال اسکن و تشخیص متن در {fname} ({idx+1}/{len(work_items)})...")
                raw_mask, ocr_items = detect_text_and_script(sess_det, ocr_engine, img_bgr, det_thresh=thresh, include_sfx=include_sfx)

                if np.count_nonzero(raw_mask) > 0:
                    mask_dil = cv2.dilate(raw_mask, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (dilation, dilation)))
                    clean_bgr = inpaint_with_mask(sess_lama, img_bgr, mask_dil, high_precision=high_prec_auto, progress_callback=on_blk)
                else:
                    clean_bgr = img_bgr

                out_path = os.path.join(output_dir, f"cleaned_{fname}")
                cv2.imwrite(out_path, clean_bgr)

                results.append({"name": fname, "out_path": out_path, "orig_path": orig_path, "shape": (iw, ih)})
                all_scripts.append({"file": fname, "dialogues": ocr_items})

                del img_bgr, clean_bgr, raw_mask
                gc.collect()
                prog.progress((idx + 1) / len(work_items))

            if export_script and all_scripts:
                txt_path = os.path.join(output_dir, "dialogue_script.txt")
                json_path = os.path.join(output_dir, "bubbles.json")
                with open(txt_path, "w", encoding="utf-8") as ft:
                    for page in all_scripts:
                        ft.write(f"=== {page['file']} ===\n")
                        for i_d, d in enumerate(page["dialogues"], 1):
                            ft.write(f"  [{i_d}] {d['text']}\n")
                        ft.write("\n")
                with open(json_path, "w", encoding="utf-8") as fj:
                    json.dump(all_scripts, fj, ensure_ascii=False, indent=2)

            st.session_state["auto_results"] = results
            st.session_state["auto_output_dir"] = output_dir
            status.success(f"🎉 تمام {len(results)} تصویر با موفقیت در `{output_dir}` ذخیره شدند!")

    if st.session_state["auto_results"]:
        saved_dir = st.session_state.get("auto_output_dir", os.path.expanduser("~/Desktop/Manga_Cleaner_Output"))
        all_res = st.session_state["auto_results"]
        st.success(f"📁 محل ذخیره: `{saved_dir}` ({len(all_res)} فایل کلین‌شده)")

        txt_p = os.path.join(saved_dir, "dialogue_script.txt")
        if os.path.exists(txt_p):
            with open(txt_p, "r", encoding="utf-8") as f:
                script_txt = f.read()
            with st.expander("📝 مشاهده، دانلود یا ارسال متن دیالوگ‌ها به مترجم"):
                st.text_area("متن دیالوگ‌ها:", script_txt, height=220)
                sc_b1, sc_b2 = st.columns(2)
                with sc_b1:
                    st.download_button("⬇️ دانلود فایل dialogue_script.txt", data=script_txt.encode("utf-8"), file_name="dialogue_script.txt", mime="text/plain")
                with sc_b2:
                    if st.button("🌍 ارسال این دیالوگ‌ها به تب ترجمه ➔", key="auto_to_tr", width="stretch"):
                        st.session_state["pipeline_script"] = script_txt
                        st.session_state["pending_mode"] = "🌍 ترجمه هوشمند (فقط ترجمه)"
                        st.rerun()

        # Quick pipeline handoff for cleaned images
        hp_c1, hp_c2 = st.columns(2)
        with hp_c1:
            if st.button("🧩 ارسال فایل‌های کلین‌شده به «ترکیب و دسته‌بندی» ➔", key="auto_to_bs", width="stretch"):
                st.session_state["pipeline_files"] = [{"name": f"cleaned_{r['name']}", "path": r["out_path"]} for r in all_res if os.path.exists(r["out_path"])]
                st.session_state["pending_mode"] = "🧩 ترکیب و دسته‌بندی (Batch Stitch)"
                st.rerun()
        with hp_c2:
            if st.button("✂️ ارسال فایل‌های کلین‌شده به صف پایپ‌لاین", key="auto_set_pipe", width="stretch"):
                st.session_state["pipeline_files"] = [{"name": f"cleaned_{r['name']}", "path": r["out_path"]} for r in all_res if os.path.exists(r["out_path"])]
                st.success("✅ فایل‌های کلین‌شده در صف پایپ‌لاین قرار گرفتند!")

        if len(all_res) > 5:
            preview_idx = st.selectbox("انتخاب صفحه برای پیش‌نمایش:", range(len(all_res)), format_func=lambda i: f"{i+1}. {all_res[i]['name']}")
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
                        st.download_button(label=f"⬇️ {ext.upper()[1:]}", data=f_out.read(), file_name=f"cleaned_{res['name']}", mime="image/png" if ext == ".png" else "image/jpeg", key=f"auto_dl_{idx}")
                with b2:
                    if orig_bgr is not None:
                        psd_b = create_layered_psd_bytes(orig_bgr, clean_bgr)
                        st.download_button(label="🎨 PSD", data=psd_b, file_name=f"cleaned_{os.path.splitext(res['name'])[0]}.psd", mime="image/vnd.adobe.photoshop", key=f"auto_psd_{idx}")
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
                        st.info("ارسال شد به «⬛ کلین دستی هوشمند»!")
            st.markdown("---")

        if len(all_res) > 1:
            zip_buf = io.BytesIO()
            with zipfile.ZipFile(zip_buf, "w", zipfile.ZIP_DEFLATED) as zf:
                for res in all_res:
                    if os.path.exists(res["out_path"]):
                        zf.write(res["out_path"], arcname=f"cleaned_{res['name']}")
                if os.path.exists(txt_p):
                    zf.write(txt_p, arcname="dialogue_script.txt")
            st.download_button("📦 دانلود همه فایل‌ها + اسکریپت (ZIP)", data=zip_buf.getvalue(), file_name="cleaned_manga_pages.zip", mime="application/zip", key="auto_zip_all")


# ==============================================================================
# TAB 3: CROP, TRIM, BOX COPY, STITCH & PANEL-SAFE SMART SPLIT
# ==============================================================================
elif mode.startswith("✂️"):
    st.subheader("✂️ ابزارهای برش، چسباندن صفحات و تقسیم امن بدون بریدن پنل")
    crop_tab1, crop_tab2, crop_tab3 = st.tabs([
        "✂️ برش از بالا/پایین/طرفین",
        "📐 کادر مستطیل و کپی کردن",
        "🧩 چسباندن و تقسیم امن پنل‌ها (Stitch & Panel-Safe Split)"
    ])

    # Shared single image selector for Tab 1 & Tab 2
    if crop_tab1 or crop_tab2:
        pass

    with crop_tab1:
        sc1, sc2 = st.columns([2, 1])
        with sc1:
            crop_up = st.file_uploader("آپلود تصویر برای برش از بالا/پایین:", type=["jpg", "jpeg", "png", "webp"], key="crop_up_1")
            if crop_up is not None:
                cid = f"crop_{crop_up.name}_{crop_up.size}"
                if st.session_state.get("crop_file_id") != cid:
                    dec = cv2.imdecode(np.asarray(bytearray(crop_up.read()), dtype=np.uint8), cv2.IMREAD_COLOR)
                    if dec is not None:
                        st.session_state["crop_img"] = dec
                        st.session_state["crop_name"] = crop_up.name
                        st.session_state["crop_file_id"] = cid
                        st.session_state["crop_ver"] += 1
        with sc2:
            if st.session_state.get("manual_curr") is not None:
                if st.button("📥 آوردن تصویر فعلی از کلینر دستی", key="imp_man_1", width="stretch"):
                    st.session_state["crop_img"] = st.session_state["manual_curr"].copy()
                    st.session_state["crop_name"] = st.session_state.get("manual_name", "cleaned.png")
                    st.session_state["crop_file_id"] = f"from_man_{st.session_state['manual_ver']}"
                    st.session_state["crop_ver"] += 1
                    st.rerun()

        if st.session_state.get("crop_img") is not None:
            c_img = st.session_state["crop_img"]
            cname = st.session_state.get("crop_name", "cropped.png")
            ch, cw = c_img.shape[:2]
            ext = ".png" if cname.lower().endswith(".png") else ".jpg"

            if "trim_vals" not in st.session_state or st.session_state.get("trim_img_id") != st.session_state.get("crop_file_id"):
                st.session_state["trim_vals"] = [0, 0, 0, 0]
                st.session_state["trim_img_id"] = st.session_state.get("crop_file_id")

            if st.button("🪄 حذف خودکار حاشیه‌های سفید/مشکی بالا و پایین", key="auto_trim_btn"):
                _, t_top, t_bot = auto_trim_margins(c_img)
                st.session_state["trim_vals"] = [t_top, t_bot, 0, 0]
                st.rerun()

            tc1, tc2, tc3, tc4 = st.columns(4)
            with tc1:
                trim_top = st.number_input("برش از بالا (px)", 0, max(0, ch - 20), st.session_state["trim_vals"][0], step=20)
            with tc2:
                trim_bot = st.number_input("برش از پایین (px)", 0, max(0, ch - 20), st.session_state["trim_vals"][1], step=20)
            with tc3:
                trim_left = st.number_input("برش از چپ (px)", 0, max(0, cw - 20), st.session_state["trim_vals"][2], step=10)
            with tc4:
                trim_right = st.number_input("برش از راست (px)", 0, max(0, cw - 20), st.session_state["trim_vals"][3], step=10)

            y1, y2 = int(trim_top), max(int(trim_top) + 10, ch - int(trim_bot))
            x1, x2 = int(trim_left), max(int(trim_left) + 10, cw - int(trim_right))

            guide_img = c_img.copy()
            thk = max(3, cw // 200)
            if trim_top > 0: cv2.line(guide_img, (0, y1), (cw, y1), (0, 0, 255), thk)
            if trim_bot > 0: cv2.line(guide_img, (0, y2), (cw, y2), (0, 0, 255), thk)
            if trim_left > 0: cv2.line(guide_img, (x1, 0), (x1, ch), (0, 0, 255), thk)
            if trim_right > 0: cv2.line(guide_img, (x2, 0), (x2, ch), (0, 0, 255), thk)

            cropped_res = c_img[y1:y2, x1:x2]
            p1, p2 = st.columns(2)
            with p1:
                st.image(cv2.cvtColor(guide_img, cv2.COLOR_BGR2RGB), caption=f"محل برش ({cw}×{ch})", width="stretch")
            with p2:
                st.image(cv2.cvtColor(cropped_res, cv2.COLOR_BGR2RGB), caption=f"خروجی ({cropped_res.shape[1]}×{cropped_res.shape[0]})", width="stretch")
                a1, a2, a3 = st.columns(3)
                with a1:
                    ok, cbuf = cv2.imencode(ext, cropped_res)
                    if ok:
                        st.download_button(label=f"⬇️ دانلود ({ext.upper()[1:]})", data=cbuf.tobytes(), file_name=f"cropped_{cname}", mime="image/png" if ext == ".png" else "image/jpeg", key="dl_cropped_trim")
                with a2:
                    if st.button("💾 کپی در دسکتاپ", key="save_crop_desk", width="stretch"):
                        out_d = os.path.expanduser("~/Desktop/Manga_Cleaner_Output")
                        os.makedirs(out_d, exist_ok=True)
                        sp = os.path.join(out_d, f"cropped_{cname}")
                        cv2.imwrite(sp, cropped_res)
                        st.success(f"✅ ذخیره شد: `{sp}`")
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
                        st.info("ارسال شد به «⬛ کلین دستی هوشمند»!")

    with crop_tab2:
        if st.session_state.get("crop_img") is not None:
            c_img = st.session_state["crop_img"]
            cname = st.session_state.get("crop_name", "cropped.png")
            ch, cw = c_img.shape[:2]
            ext = ".png" if cname.lower().endswith(".png") else ".jpg"
            st.info("دور بخش‌های دلخواه مستطیل بکشید و دکمه آبی بالای تصویر را بزنید تا هر کادر به عنوان یک عکس جداگانه کپی شود.")
            _, jbuf = cv2.imencode(".jpg", c_img, [cv2.IMWRITE_JPEG_QUALITY, 90])
            cb64 = base64.b64encode(jbuf).decode("utf-8")
            box_res = st_editor_canvas(cb64, mode="rect", mime_type="image/jpeg", key=f"crop_boxes_{st.session_state.get('crop_ver', 0)}")
            if isinstance(box_res, dict) and box_res.get("action") == "extract_rects" and box_res.get("rects"):
                st.session_state["copied_crops"] = []
                for idx, r in enumerate(box_res["rects"]):
                    rx1 = max(0, int(r["x"] * cw))
                    ry1 = max(0, int(r["y"] * ch))
                    rx2 = min(cw, rx1 + max(1, int(r["w"] * cw)))
                    ry2 = min(ch, ry1 + max(1, int(r["h"] * ch)))
                    st.session_state["copied_crops"].append((f"copy_{idx+1}_{cname}", c_img[ry1:ry2, rx1:rx2].copy()))

            if st.session_state.get("copied_crops"):
                crops = st.session_state["copied_crops"]
                st.success(f"✅ {len(crops)} برش استخراج شد!")
                cols = st.columns(min(3, len(crops)))
                zip_c = io.BytesIO()
                with zipfile.ZipFile(zip_c, "w", zipfile.ZIP_DEFLATED) as zf:
                    for i, (pn, piece) in enumerate(crops):
                        _, pbuf = cv2.imencode(ext, piece)
                        zf.writestr(pn, pbuf.tobytes())
                        with cols[i % len(cols)]:
                            st.image(cv2.cvtColor(piece, cv2.COLOR_BGR2RGB), caption=f"{pn} ({piece.shape[1]}×{piece.shape[0]})", width="stretch")
                            st.download_button(label=f"⬇️ دانلود {i+1}", data=pbuf.tobytes(), file_name=pn, mime="image/png" if ext == ".png" else "image/jpeg", key=f"dl_copy_piece_{i}")
                if len(crops) > 1:
                    st.download_button("📦 دانلود همه برش‌ها (ZIP)", data=zip_c.getvalue(), file_name="copied_crops.zip", mime="application/zip", key="dl_all_copied_crops")
        else:
            st.info("ابتدا در تب «✂️ برش از بالا/پایین» یک تصویر انتخاب یا آپلود کنید.")

    with crop_tab3:
        st.info("صفحات یک چپتر را به هم می‌چسباند، فضاهای خالی بین پنل‌ها را پیدا می‌کند و طوری برش می‌زند که **هیچ حباب دیالوگ یا چهره‌ای وسط برش نصف نشود**!")
        stitch_files = st.file_uploader("چند تصویر پشت سر هم آپلود کنید:", type=["jpg", "jpeg", "png", "webp"], accept_multiple_files=True, key="stitch_up")
        target_split_h = st.slider("ارتفاع تقریبی هر قطعه خروجی (پیکسل):", 1000, 5000, 2200, 100)
        out_fmt_split = st.selectbox("فرمت خروجی:", ["png", "jpg", "webp"], index=0, key="split_fmt")

        if stitch_files and st.button("🧩 چسباندن و برش امن بین پنل‌ها", type="primary", width="stretch"):
            with st.spinner("در حال چسباندن تصاویر و پیدا کردن نقاط امن بین پنل‌ها..."):
                imgs = [cv2.imdecode(np.asarray(bytearray(f.read()), dtype=np.uint8), cv2.IMREAD_COLOR) for f in stitch_files]
                imgs = [im for im in imgs if im is not None]
                stitched = stitch_images_vertically(imgs)
                parts = smart_panel_split(stitched, target_h=target_split_h)
                split_dir = os.path.expanduser("~/Desktop/Manga_Cleaner_Output/Panel_Safe_Split")
                os.makedirs(split_dir, exist_ok=True)

                zip_s = io.BytesIO()
                saved_paths = []
                with zipfile.ZipFile(zip_s, "w", zipfile.ZIP_DEFLATED) as zf:
                    for i, part in enumerate(parts, 1):
                        p_no_ext = os.path.join(split_dir, f"page_{i:03d}")
                        sp = save_image_format(part, p_no_ext, out_fmt_split)
                        saved_paths.append(sp)
                        zf.write(sp, arcname=os.path.basename(sp))

                st.success(f"✅ به **{len(parts)} قطعه امن** تقسیم شد و در `{split_dir}` ذخیره گردید!")
                st.session_state["split_saved_items"] = [{"name": os.path.basename(sp), "path": sp} for sp in saved_paths]
                st.download_button("📦 دانلود قطعات (ZIP)", data=zip_s.getvalue(), file_name="panel_safe_split.zip", mime="application/zip", key="dl_safe_split")

        if st.session_state.get("split_saved_items"):
            sp1, sp2 = st.columns(2)
            with sp1:
                if st.button("🤖 ارسال این قطعات به کلین خودکار ➔", key="split_to_auto", width="stretch"):
                    st.session_state["pipeline_files"] = st.session_state["split_saved_items"]
                    st.session_state["pending_mode"] = "🤖 کلین خودکار + اسکریپت مترجم"
                    st.rerun()
            with sp2:
                if st.button("🌍 ارسال این قطعات به مترجم ➔", key="split_to_tr", width="stretch"):
                    st.session_state["pipeline_files"] = st.session_state["split_saved_items"]
                    st.session_state["pending_mode"] = "🌍 ترجمه هوشمند (فقط ترجمه)"
                    st.rerun()


# ==============================================================================
# TAB 4: 1-CLICK FULL CHAPTER PIPELINE (LOCAL FOLDER -> EXPORT BUNDLE)
# ==============================================================================
elif mode.startswith("🚀"):
    st.subheader("🚀 خط تولید یک‌کلیکی چپتر (1-Click Full Chapter Pipeline)")
    st.info("مسیر پوشه خام را بدهید تا کل زنجیره خودکار اجرا شود: **حذف حاشیه‌ها ⬅️ چسباندن و برش امن پنل‌ها ⬅️ بهبود کیفیت/شارپ ⬅️ کلین هوش مصنوعی ⬅️ اسکریپت دیالوگ مترجم ⬅️ خروجی نهایی + CBZ/PDF**")

    p1, p2 = st.columns(2)
    with p1:
        pipe_in_dir = st.text_input("📂 مسیر پوشه فایل‌های خام چپتر:", value="/home/amirhossein/Downloads/Telegram Desktop/Horrible test (3)")
        pipe_out_dir = st.text_input("📁 مسیر پوشه خروجی نهایی:", value=os.path.expanduser("~/Desktop/Manga_Chapter_Ready"))
        do_trim = st.checkbox("✂️ حذف خودکار حاشیه‌های سفید/مشکی صفحات", value=True)
        do_panel_split = st.checkbox("🧩 چسباندن و تقسیم امن بین پنل‌ها (Panel-Safe Split)", value=False)
        pipe_split_h = st.slider("ارتفاع هدف تقسیم پنل (در صورت فعال بودن)", 1200, 4500, 2200, 100)

    with p2:
        do_sharpen = st.checkbox("✨ رفع نویز JPEG و شارپ کردن خطوط تار (De-JPEG)", value=False)
        pipe_sfx = st.checkbox("💥 کلین افکت‌های دست‌نویس (SFX)", value=True, key="pipe_sfx")
        pipe_high_prec = st.checkbox("🎯 دقت فوق‌العاده ۲ مرحله‌ای ۱:۱", value=True, key="pipe_hp")
        pipe_fmt = st.selectbox("فرمت تصاویر خروجی:", ["webp", "png", "jpg"], index=0)
        make_cbz = st.checkbox("📦 ساخت فایل آرشیو کمیک (CBZ)", value=True)
        make_pdf = st.checkbox("📕 ساخت فایل یکپارچه کتابچه (PDF)", value=False)

    if pipe_in_dir and os.path.isdir(pipe_in_dir):
        raw_files = [f for f in sorted(os.listdir(pipe_in_dir)) if f.lower().endswith(('.jpg', '.jpeg', '.png', '.webp'))]
        st.caption(f"تعداد **{len(raw_files)}** صفحه خام آماده پردازش است.")

        if raw_files and st.button("🚀 شروع خط تولید کامل چپتر", type="primary", width="stretch"):
            os.makedirs(pipe_out_dir, exist_ok=True)
            prog = st.progress(0)
            status = st.empty()

            # Step 1: Load & Optional Trim
            status.text("۱/۴ — در حال بارگذاری و آماده‌سازی صفحات...")
            pages = []
            for rf in raw_files:
                im = cv2.imread(os.path.join(pipe_in_dir, rf))
                if im is None:
                    continue
                if do_trim:
                    im, _, _ = auto_trim_margins(im)
                pages.append((os.path.splitext(rf)[0], im))

            # Step 2: Optional Panel-Safe Stitch & Split
            if do_panel_split and len(pages) > 0:
                status.text("۲/۴ — در حال چسباندن و برش امن بین پنل‌ها...")
                stitched = stitch_images_vertically([im for _, im in pages])
                split_parts = smart_panel_split(stitched, target_h=pipe_split_h)
                pages = [(f"page_{i+1:03d}", p_im) for i, p_im in enumerate(split_parts)]
                del stitched
                gc.collect()

            # Step 3: Enhance + AI Clean + OCR Script
            saved_outputs = []
            all_scripts = []
            for idx, (pname, im_bgr) in enumerate(pages):
                status.text(f"۳/۴ — در حال کلین صفحه {pname} ({idx+1}/{len(pages)})...")
                if do_sharpen:
                    im_bgr = enhance_image_dejpeg(im_bgr)

                raw_mask, ocr_items = detect_text_and_script(sess_det, ocr_engine, im_bgr, det_thresh=0.24, include_sfx=pipe_sfx)
                if np.count_nonzero(raw_mask) > 0:
                    mask_dil = cv2.dilate(raw_mask, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (11, 11)))
                    clean_bgr = inpaint_with_mask(sess_lama, im_bgr, mask_dil, high_precision=pipe_high_prec)
                else:
                    clean_bgr = im_bgr

                out_p = save_image_format(clean_bgr, os.path.join(pipe_out_dir, f"cleaned_{pname}"), fmt=pipe_fmt)
                saved_outputs.append(out_p)
                all_scripts.append({"file": os.path.basename(out_p), "dialogues": ocr_items})
                del im_bgr, clean_bgr, raw_mask
                gc.collect()
                prog.progress((idx + 1) / len(pages))

            # Step 4: Export Script, CBZ, PDF
            status.text("۴/۴ — در حال ساخت خروجی‌های نهایی (اسکریپت / CBZ / PDF)...")
            txt_p = os.path.join(pipe_out_dir, "dialogue_script.txt")
            with open(txt_p, "w", encoding="utf-8") as ft:
                for pg in all_scripts:
                    ft.write(f"=== {pg['file']} ===\n")
                    for i_d, d in enumerate(pg["dialogues"], 1):
                        ft.write(f"  [{i_d}] {d['text']}\n")
                    ft.write("\n")

            if make_cbz:
                create_cbz_from_paths(saved_outputs, os.path.join(pipe_out_dir, "chapter.cbz"))
            if make_pdf:
                create_pdf_from_paths(saved_outputs, os.path.join(pipe_out_dir, "chapter.pdf"))

            status.success(f"🎉 چپتر کامل آماده شد! تمام {len(saved_outputs)} صفحه به همراه اسکریپت در `{pipe_out_dir}` ذخیره شدند.")
    else:
        st.warning("لطفاً مسیر معتبر یک پوشه را وارد کنید.")


# ==============================================================================
# TAB 5: PERSIAN AUTO-TYPESET ASSISTANT
# ==============================================================================
elif mode.startswith("💬"):
    st.subheader("💬 دستیار تایپ‌ست خودکار فارسی")
    st.info("روی تصویر کلین‌شده مستطیل بکشید تا جای حباب‌ها مشخص شود، سپس متن فارسی هر کادر را وارد کنید تا با فونت مانهوا به صورت خودکار وسط کادر چیده شود و خروجی لایه‌باز PSD بگیرید!")

    tc1, tc2 = st.columns([2, 1])
    with tc1:
        ts_up = st.file_uploader("آپلود تصویر کلین‌شده:", type=["jpg", "jpeg", "png", "webp"], key="ts_up")
        if ts_up is not None:
            tid = f"ts_{ts_up.name}_{ts_up.size}"
            if st.session_state.get("ts_file_id") != tid:
                dec = cv2.imdecode(np.asarray(bytearray(ts_up.read()), dtype=np.uint8), cv2.IMREAD_COLOR)
                if dec is not None:
                    st.session_state["ts_img"] = dec
                    st.session_state["ts_name"] = ts_up.name
                    st.session_state["ts_file_id"] = tid
                    st.session_state["ts_boxes"] = []
                    st.session_state["ts_ver"] += 1
    with tc2:
        if st.session_state.get("manual_curr") is not None:
            if st.button("📥 آوردن تصویر کلین‌شده از تب اول", key="ts_imp_man", width="stretch"):
                st.session_state["ts_img"] = st.session_state["manual_curr"].copy()
                st.session_state["ts_name"] = st.session_state.get("manual_name", "cleaned.png")
                st.session_state["ts_file_id"] = f"ts_man_{st.session_state['manual_ver']}"
                st.session_state["ts_boxes"] = []
                st.session_state["ts_ver"] += 1
                st.rerun()

    if st.session_state.get("ts_img") is not None:
        ts_img = st.session_state["ts_img"]
        tname = st.session_state.get("ts_name", "typeset.png")
        th, tw = ts_img.shape[:2]

        fonts = get_available_persian_fonts()
        fc1, fc2, fc3, fc4 = st.columns(4)
        with fc1:
            font_name = st.selectbox("فونت فارسی:", list(fonts.keys()))
        with fc2:
            font_size = st.slider("حداکثر سایز فونت:", 14, 48, 24, 2)
        with fc3:
            text_hex = st.color_picker("رنگ متن:", "#111111")
        with fc4:
            use_stroke = st.checkbox("حاشیه سفید دور متن (برای پس‌زمینه تیره)", value=False)

        _, jbuf = cv2.imencode(".jpg", ts_img, [cv2.IMWRITE_JPEG_QUALITY, 90])
        tb64 = base64.b64encode(jbuf).decode("utf-8")
        rect_res = st_editor_canvas(tb64, mode="rect", mime_type="image/jpeg", key=f"ts_canvas_{st.session_state['ts_ver']}")
        if isinstance(rect_res, dict) and rect_res.get("action") == "extract_rects" and rect_res.get("rects"):
            st.session_state["ts_boxes"] = rect_res["rects"]

        if st.session_state["ts_boxes"]:
            boxes = st.session_state["ts_boxes"]
            st.markdown(f"### ✍️ متن فارسی برای {len(boxes)} کادر انتخاب‌شده")
            items_to_draw = []
            for i, r in enumerate(boxes):
                txt = st.text_input(f"متن کادر شماره {i+1}:", key=f"ts_txt_{i}", placeholder="مثلاً: سریع بیدار شو!")
                items_to_draw.append({
                    "x": int(r["x"] * tw),
                    "y": int(r["y"] * th),
                    "w": max(30, int(r["w"] * tw)),
                    "h": max(20, int(r["h"] * th)),
                    "text": txt
                })

            if st.button("💬 اعمال تایپ‌ست فارسی روی تصویر", type="primary", width="stretch"):
                rgb_c = tuple(int(text_hex.lstrip("#")[i:i+2], 16) for i in (0, 2, 4))
                stroke_c = (255, 255, 255) if use_stroke else None
                final_ts = typeset_persian_boxes(ts_img, items_to_draw, fonts[font_name], base_font_size=font_size, text_color=rgb_c, stroke_color=stroke_c)
                st.image(cv2.cvtColor(final_ts, cv2.COLOR_BGR2RGB), caption="نتیجه تایپ‌ست فارسی", width="stretch")

                ext = ".png" if tname.lower().endswith(".png") else ".jpg"
                d1, d2 = st.columns(2)
                with d1:
                    _, tbuf = cv2.imencode(ext, final_ts)
                    st.download_button(label=f"⬇️ دانلود ({ext.upper()[1:]})", data=tbuf.tobytes(), file_name=f"typeset_{tname}", mime="image/png" if ext == ".png" else "image/jpeg", key="dl_ts_img")
                with d2:
                    psd_ts = create_layered_psd_bytes(ts_img, final_ts, top_layer_name="Typeset_FA")
                    st.download_button(label="🎨 دانلود لایه‌باز (PSD)", data=psd_ts, file_name=f"typeset_{os.path.splitext(tname)[0]}.psd", mime="image/vnd.adobe.photoshop", key="dl_ts_psd")
    else:
        st.info("👆 یک تصویر کلین‌شده آپلود کنید یا از تب اول بیاورید، سپس روی حباب‌ها کادر بکشید و دکمه آبی بالای تصویر را بزنید تا باکس‌های تایپ فارسی ظاهر شوند.")


# ==============================================================================
# TAB 6: TRANSLATION ONLY (IMAGES OR TEXT/SCRIPT -> NATURAL PERSIAN)
# ==============================================================================
elif mode.startswith("🌍"):
    st.subheader("🌍 مترجم هوشمند مانهوا و مانگا (بدون نیاز به کلین)")
    st.info("عکس‌های خام را بدهید تا خودکار دیالوگ‌ها را بخواند و به فارسی ترجمه کند، یا متن/فایل `dialogue_script.txt` را برای ترجمه یک‌جا وارد کنید!")

    tr_c1, tr_c2 = st.columns([2, 1])
    with tr_c2:
        src_lang_opt = st.selectbox(
            "زبان متن اصلی:",
            ["تشخیص خودکار (auto)", "انگلیسی (en)", "کره‌ای (ko)", "ژاپنی (ja)"]
        )
        src_code = src_lang_opt.split("(")[1].rstrip(")")

        tr_engine_opt = st.selectbox(
            "موتور ترجمه:",
            [
                "💎 Gemini Vision (هوش مصنوعی جمینای - پیشنهادی)",
                "⚡ ترجمه رایگان سریع (Google GTX + MyMemory)",
                "🆓 MyMemory Translator",
                "🧠 هوش مصنوعی OpenAI-Compatible"
            ]
        )
        if tr_engine_opt.startswith("💎"):
            eng_mode = "gemini"
        elif tr_engine_opt.startswith("⚡"):
            eng_mode = "google_gtx"
        elif tr_engine_opt.startswith("🆓"):
            eng_mode = "mymemory"
        else:
            eng_mode = "llm"

        api_key = ""
        api_base = "https://api.openai.com/v1"
        model_name = "gemini-3.5-flash-lite"
        if eng_mode == "gemini":
            key_file = os.path.join(os.path.dirname(os.path.abspath(__file__)), ".gemini_key")
            saved_key = open(key_file).read().strip() if os.path.exists(key_file) else ""
            api_key = st.text_input("Gemini API Key:", value=saved_key, type="password")
            model_name = st.selectbox("مدل Gemini:", ["gemini-3.5-flash-lite", "gemini-3.8-flash"], index=0)
        elif eng_mode == "llm":
            api_key = st.text_input("API Key:", type="password")
            api_base = st.text_input("Base URL:", value="https://api.openai.com/v1")
            model_name = st.text_input("Model Name:", value="gpt-4o-mini")

    with tr_c1:
        tr_opts = ["🖼️ استخراج و ترجمه مستقیم از عکس‌ها", "📂 ترجمه مستقیم از پوشه عکس‌ها", "📝 ترجمه متن خام یا فایل dialogue_script.txt"]
        if st.session_state["pipeline_files"]:
            tr_opts.insert(0, f"🔗 خروجی مرحله قبل ({len(st.session_state['pipeline_files'])} فایل)")
        default_tr_idx = len(tr_opts) - 1 if st.session_state.get("pipeline_script") else 0
        tr_input_mode = st.radio(
            "نوع ورودی برای ترجمه:",
            tr_opts,
            index=default_tr_idx,
            horizontal=True
        )

    # --- SUBMODE A & B: Images / Folder / Pipeline ---
    if tr_input_mode.startswith("🖼️") or tr_input_mode.startswith("📂") or tr_input_mode.startswith("🔗"):
        tr_items = []
        if tr_input_mode.startswith("🔗"):
            for pf in st.session_state["pipeline_files"]:
                if os.path.exists(pf["path"]):
                    tr_items.append((pf["name"], lambda path=pf["path"]: cv2.imread(path)))
        elif tr_input_mode.startswith("🖼️"):
            tr_files = st.file_uploader("تصاویر خام مانهوا را آپلود کنید:", type=["jpg", "jpeg", "png", "webp"], accept_multiple_files=True, key="tr_img_up")
            if tr_files:
                for f in tr_files:
                    tr_items.append((f.name, lambda uf=f: cv2.imdecode(np.asarray(bytearray(uf.read()), dtype=np.uint8), cv2.IMREAD_COLOR)))
        else:
            tr_dir = st.text_input("مسیر پوشه عکس‌های خام:", value="/home/amirhossein/Downloads/Telegram Desktop/Horrible test (3)", key="tr_dir_in")
            if tr_dir and os.path.isdir(tr_dir):
                dfs = [f for f in sorted(os.listdir(tr_dir), key=natural_sort_key) if f.lower().endswith(('.jpg', '.jpeg', '.png', '.webp'))]
                st.caption(f"📂 تعداد **{len(dfs)}** تصویر در پوشه پیدا شد.")
                for df in dfs:
                    p = os.path.join(tr_dir, df)
                    tr_items.append((df, lambda path=p: cv2.imread(path)))

        if tr_items and st.button(f"🌍 استخراج و ترجمه {len(tr_items)} تصویر", type="primary", width="stretch"):
            prog = st.progress(0)
            status = st.empty()
            translated_pages = []

            for idx, (fname, loader) in enumerate(tr_items):
                status.text(f"در حال خواندن و ترجمه {fname} ({idx+1}/{len(tr_items)})...")
                img_bgr = loader()
                if img_bgr is None:
                    continue
                if eng_mode == "gemini" and api_key.strip():
                    page_rows = translate_image_with_gemini(img_bgr, api_key=api_key, model_name=model_name, src_lang=src_code)
                else:
                    blocks = extract_ocr_blocks_grouped(ocr_engine, img_bgr)
                    page_rows = []
                    for b in blocks:
                        fa_txt = translate_text_to_persian(
                            b["text"], src_lang=src_code, engine_mode=eng_mode,
                            api_key=api_key, api_base=api_base, model_name=model_name
                        )
                        page_rows.append({"orig": b["text"], "fa": fa_txt, "box": b})
                translated_pages.append({"file": fname, "rows": page_rows})
                del img_bgr
                gc.collect()
                prog.progress((idx + 1) / len(tr_items))

            st.session_state["tr_pages_result"] = translated_pages
            status.success("🎉 استخراج و ترجمه تمام صفحات انجام شد!")

        if st.session_state.get("tr_pages_result"):
            tr_res = st.session_state["tr_pages_result"]
            bilingual_lines = []
            fa_only_lines = []
            per_page_txts = []

            for pg_idx, pg in enumerate(tr_res):
                st.markdown(f"### 📄 `{pg['file']}` ({len(pg['rows'])} دیالوگ)")
                bilingual_lines.append(f"=== {pg['file']} ===")
                fa_only_lines.append(f"=== {pg['file']} ===")
                pg_fa_lines = []
                if not pg["rows"]:
                    st.caption("متنی در این صفحه یافت نشد.")
                for r_idx, row in enumerate(pg["rows"], 1):
                    col_orig, col_fa = st.columns(2)
                    with col_orig:
                        st.text_input(f"اصلی [{r_idx}]", value=row["orig"], key=f"tr_o_{pg_idx}_{r_idx}", disabled=True)
                    with col_fa:
                        edited_fa = st.text_input(f"ترجمه فارسی [{r_idx}]", value=row["fa"], key=f"tr_f_{pg_idx}_{r_idx}")
                    bilingual_lines.append(f"[{r_idx}] {row['orig']}\n    -> {edited_fa}")
                    fa_only_lines.append(f"[{r_idx}] {edited_fa}")
                    pg_fa_lines.append(edited_fa)

                base_pg = os.path.splitext(pg["file"])[0]
                pg_txt_name = f"{base_pg}_fa.txt"
                pg_txt_body = "\n".join(pg_fa_lines)
                per_page_txts.append((pg_txt_name, pg_txt_body))

                st.download_button(
                    f"⬇️ دانلود ترجمه فارسی فقط همین عکس ({pg_txt_name})",
                    data=pg_txt_body.encode("utf-8"),
                    file_name=pg_txt_name,
                    mime="text/plain",
                    key=f"dl_tr_pg_{pg_idx}"
                )
                bilingual_lines.append("")
                fa_only_lines.append("")
                st.markdown("---")

            d1, d2, d3, d4 = st.columns(4)
            with d1:
                st.download_button(
                    "⬇️ فایل یکپارچه فارسی",
                    data="\n".join(fa_only_lines).encode("utf-8"),
                    file_name="translated_fa.txt",
                    mime="text/plain",
                    key="dl_tr_fa_only"
                )
            with d2:
                st.download_button(
                    "⬇️ فایل دوزبانه",
                    data="\n".join(bilingual_lines).encode("utf-8"),
                    file_name="bilingual_script.txt",
                    mime="text/plain",
                    key="dl_tr_bi"
                )
            with d3:
                zip_tr = io.BytesIO()
                with zipfile.ZipFile(zip_tr, "w", zipfile.ZIP_DEFLATED) as zf:
                    for tname_p, tbody_p in per_page_txts:
                        zf.writestr(tname_p, tbody_p.encode("utf-8"))
                st.download_button(
                    "📦 زیپ تکست‌های جداگانه",
                    data=zip_tr.getvalue(),
                    file_name="per_page_translations.zip",
                    mime="application/zip",
                    key="dl_tr_zip_sep"
                )
            with d4:
                if st.button("💾 ذخیره جداگانه در دسکتاپ", key="save_tr_sep_desk", width="stretch"):
                    tr_out_dir = os.path.expanduser("~/Desktop/Manga_Translations_Output")
                    os.makedirs(tr_out_dir, exist_ok=True)
                    for tname_p, tbody_p in per_page_txts:
                        with open(os.path.join(tr_out_dir, tname_p), "w", encoding="utf-8") as fout:
                            fout.write(tbody_p)
                    st.success(f"✅ {len(per_page_txts)} فایل تکست در `{tr_out_dir}` ذخیره شد!")

    # --- SUBMODE C: Raw Text or Script File ---
    else:
        up_txt = st.file_uploader("آپلود فایل dialogue_script.txt (اختیاری):", type=["txt"], key="tr_txt_up")
        default_txt = st.session_state.get("pipeline_script", "")
        if up_txt is not None:
            default_txt = up_txt.read().decode("utf-8", errors="ignore")

        raw_text_in = st.text_area("متن یا اسکریپت خود را اینجا وارد کنید (هر خط یا هر دیالوگ جدا):", value=default_txt, height=220)
        if raw_text_in.strip() and st.button("🌍 ترجمه متن به فارسی", type="primary", width="stretch"):
            lines = [ln for ln in raw_text_in.splitlines()]
            out_lines = []
            prog = st.progress(0)
            for i, ln in enumerate(lines):
                s = ln.strip()
                if not s or (s.startswith("===") and s.endswith("===")):
                    out_lines.append(ln)
                else:
                    if eng_mode == "gemini" and api_key.strip():
                        fa = translate_text_with_gemini(s, api_key=api_key, model_name=model_name)
                    else:
                        fa = translate_text_to_persian(
                            s, src_lang=src_code, engine_mode=eng_mode,
                            api_key=api_key, api_base=api_base, model_name=model_name
                        )
                    out_lines.append(fa)
                prog.progress((i + 1) / len(lines))

            final_tr = "\n".join(out_lines)
            st.session_state["tr_text_out"] = final_tr

        if st.session_state.get("tr_text_out"):
            st.text_area("ترجمه فارسی آماده (قابل کپی و ویرایش):", value=st.session_state["tr_text_out"], height=260)
            st.download_button(
                "⬇️ دانلود فایل ترجمه (translated_fa.txt)",
                data=st.session_state["tr_text_out"].encode("utf-8"),
                file_name="translated_fa.txt",
                mime="text/plain",
                key="dl_tr_raw_txt"
            )


# ==============================================================================
# TAB 7: BATCH STITCH & GROUP EDITOR (e.g. 100 images -> 10 editable long strips)
# ==============================================================================
else:
    st.subheader("🧩 ترکیب و دسته‌بندی عکس‌ها (مثلاً تبدیل ۱۰۰ عکس به ۱۰ استریپ طولانی قابل ویرایش)")
    st.info("عکس‌ها را آپلود کنید یا مسیر پوشه را بدهید، دسته‌بندی اولیه را مشخص کنید، هر دسته و ترتیب عکس‌هایش را به دلخواه ادیت کنید و سپس خروجی طولانی بسازید!")

    bs_c1, bs_c2 = st.columns([2, 1])
    with bs_c1:
        bs_opts = ["📤 آپلود دسته‌ای از مرورگر", "📂 خواندن از پوشه سیستم (پیشنهادی برای ۱۰۰+ عکس)"]
        if st.session_state["pipeline_files"]:
            bs_opts.insert(0, f"🔗 خروجی مرحله قبل ({len(st.session_state['pipeline_files'])} فایل)")
        bs_src = st.radio("منبع تصاویر:", bs_opts, horizontal=True, key="bs_src")
        bs_items = {}  # name -> bytes or disk path
        bs_is_disk = False

        if bs_src.startswith("🔗"):
            bs_is_disk = True
            for pf in st.session_state["pipeline_files"]:
                if os.path.exists(pf["path"]):
                    bs_items[pf["name"]] = pf["path"]
        elif bs_src.startswith("📤"):
            bs_files = st.file_uploader("تصاویر را انتخاب کنید:", type=["jpg", "jpeg", "png", "webp"], accept_multiple_files=True, key="bs_up")
            if bs_files:
                for f in sorted(bs_files, key=lambda x: natural_sort_key(x.name)):
                    bs_items[f.name] = f.getvalue()
        else:
            bs_dir = st.text_input("مسیر پوشه تصاویر:", value="/home/amirhossein/Downloads/Telegram Desktop/Horrible test (3)", key="bs_dir")
            if bs_dir and os.path.isdir(bs_dir):
                bs_is_disk = True
                dfs = [f for f in sorted(os.listdir(bs_dir), key=natural_sort_key) if f.lower().endswith(('.jpg', '.jpeg', '.png', '.webp'))]
                for df in dfs:
                    bs_items[df] = os.path.join(bs_dir, df)
                st.caption(f"📂 تعداد **{len(bs_items)}** تصویر به ترتیب طبیعی شماره‌گذاری (`1, 2, ..., 100`) آماده است.")

    with bs_c2:
        group_mode = st.radio("روش دسته‌بندی اولیه:", ["🎯 بر اساس تعداد خروجی نهایی (مثلاً ۱۰ فایل)", "🔢 بر اساس تعداد عکس در هر دسته"], key="bs_gmode")
        if group_mode.startswith("🎯"):
            target_groups = st.number_input("تعداد فایل نهایی:", min_value=1, max_value=100, value=10, step=1)
        else:
            per_group = st.number_input("تعداد عکس در هر دسته:", min_value=1, max_value=100, value=10, step=1)

    all_names = list(bs_items.keys())
    if all_names:
        # Build / Rebuild initial groups when user clicks generate groups or source changes
        src_sig = f"{len(all_names)}_{all_names[0]}_{all_names[-1]}"
        need_init = st.session_state.get("bs_sig") != src_sig

        if st.button("🔄 اعمال / بازسازی دسته‌بندی اولیه", width="stretch") or need_init:
            st.session_state["bs_sig"] = src_sig
            groups = []
            if group_mode.startswith("🎯"):
                n_g = min(int(target_groups), len(all_names))
                chunks = np.array_split(all_names, n_g)
                for i, ch_arr in enumerate(chunks, 1):
                    if len(ch_arr) > 0:
                        groups.append({"name": f"strip_{i:02d}", "files": list(ch_arr)})
            else:
                step = int(per_group)
                for idx_g, i in enumerate(range(0, len(all_names), step), 1):
                    groups.append({"name": f"strip_{idx_g:02d}", "files": all_names[i:i + step]})
            st.session_state["bs_groups"] = groups

        groups = st.session_state.get("bs_groups", [])

        st.markdown("### ✏️ ویرایش دسته‌ها و ترتیب تصاویر")
        g_ctrl1, g_ctrl2 = st.columns([1, 3])
        with g_ctrl1:
            if st.button("➕ افزودن دسته خالی جدید", width="stretch"):
                groups.append({"name": f"strip_{len(groups)+1:02d}", "files": []})
                st.session_state["bs_groups"] = groups
                st.rerun()
        with g_ctrl2:
            st.caption("در هر دسته می‌توانید نام فایل خروجی را تغییر دهید، عکس اضافه/کم کنید یا ترتیبشان را عوض کنید.")

        updated_groups = []
        to_delete = None
        for g_idx, grp in enumerate(groups):
            with st.expander(f"📦 دسته {g_idx+1}: `{grp['name']}` ({len(grp['files'])} عکس)", expanded=(len(groups) <= 5)):
                ec1, ec2, ec3 = st.columns([2, 4, 1])
                with ec1:
                    new_name = st.text_input("نام فایل خروجی:", value=grp["name"], key=f"bs_gname_{g_idx}")
                with ec2:
                    valid_defaults = [f for f in grp["files"] if f in all_names]
                    new_files = st.multiselect(
                        "عکس‌های این دسته (به ترتیب بالا به پایین):",
                        options=all_names,
                        default=valid_defaults,
                        key=f"bs_gfiles_{g_idx}"
                    )
                with ec3:
                    st.write("")
                    st.write("")
                    if st.button("🗑️ حذف دسته", key=f"bs_del_{g_idx}", width="stretch"):
                        to_delete = g_idx

                if len(new_files) > 0:
                    st.caption(f"ترتیب: `{' ➔ '.join(new_files[:6])}{' ...' if len(new_files) > 6 else ''}`")
                updated_groups.append({"name": new_name, "files": new_files})

        if to_delete is not None:
            updated_groups.pop(to_delete)
            st.session_state["bs_groups"] = updated_groups
            st.rerun()
        else:
            st.session_state["bs_groups"] = updated_groups

        st.markdown("### ⚙️ تنظیمات چسباندن و ادیت ظاهری")
        opt1, opt2, opt3, opt4 = st.columns(4)
        with opt1:
            w_mode_label = st.selectbox("تراز عرض عکس‌ها:", ["هم‌عرض با بزرگ‌ترین (max)", "هم‌عرض با کوچک‌ترین (min)", "عرض دلخواه (custom)"])
            w_mode = "max" if "max" in w_mode_label else ("min" if "min" in w_mode_label else "custom")
            custom_w = st.number_input("عرض دلخواه (پیکسل):", 300, 3000, 800, 50) if w_mode == "custom" else 800
        with opt2:
            bs_auto_trim = st.checkbox("✂️ حذف حاشیه سفید بالا/پایین هر عکس قبل از چسباندن", value=False)
            bs_gap = st.number_input("فاصله بین عکس‌ها (پیکسل):", 0, 200, 0, 5)
        with opt3:
            bs_gap_hex = st.color_picker("رنگ خط/فاصله بین عکس‌ها:", "#FFFFFF")
            bs_fmt = st.selectbox("فرمت خروجی:", ["png", "jpg", "webp"], index=0, key="bs_fmt")
        with opt4:
            bs_out_dir = st.text_input("📁 پوشه ذخیره در سیستم:", value=os.path.expanduser("~/Desktop/Manga_Stitched_Output"), key="bs_out_dir")

        non_empty_groups = [g for g in st.session_state["bs_groups"] if len(g["files"]) > 0]
        if non_empty_groups and st.button(f"🧩 چسباندن و ساخت {len(non_empty_groups)} فایل طولانی", type="primary", width="stretch"):
            os.makedirs(bs_out_dir, exist_ok=True)
            # Hex RGB to BGR tuple for OpenCV
            rgb_g = tuple(int(bs_gap_hex.lstrip("#")[i:i+2], 16) for i in (0, 2, 4))
            bgr_g = (rgb_g[2], rgb_g[1], rgb_g[0])

            prog = st.progress(0)
            status = st.empty()
            stitched_results = []

            for idx, grp in enumerate(non_empty_groups):
                status.text(f"در حال چسباندن {grp['name']} ({len(grp['files'])} عکس)...")
                imgs_bgr = []
                for fn in grp["files"]:
                    src_val = bs_items[fn]
                    im = cv2.imread(src_val) if bs_is_disk else cv2.imdecode(np.asarray(bytearray(src_val), dtype=np.uint8), cv2.IMREAD_COLOR)
                    if im is not None:
                        imgs_bgr.append(im)

                if imgs_bgr:
                    merged = stitch_images_advanced(
                        imgs_bgr,
                        width_mode=w_mode,
                        custom_width=int(custom_w),
                        auto_trim=bs_auto_trim,
                        gap_px=int(bs_gap),
                        gap_color=bgr_g
                    )
                    mh, mw = merged.shape[:2]
                    out_p = save_image_format(merged, os.path.join(bs_out_dir, grp["name"]), fmt=bs_fmt)
                    stitched_results.append({"name": os.path.basename(out_p), "path": out_p, "shape": (mw, mh), "count": len(imgs_bgr)})
                    del merged
                del imgs_bgr
                gc.collect()
                prog.progress((idx + 1) / len(non_empty_groups))

            st.session_state["bs_results"] = stitched_results
            st.session_state["bs_saved_dir"] = bs_out_dir
            status.success(f"🎉 تمام {len(stitched_results)} فایل طولانی ساخته و در `{bs_out_dir}` ذخیره شدند!")

        if st.session_state.get("bs_results"):
            bs_res = st.session_state["bs_results"]
            st.success(f"📁 محل ذخیره: `{st.session_state.get('bs_saved_dir', '')}`")
            zip_bs = io.BytesIO()
            with zipfile.ZipFile(zip_bs, "w", zipfile.ZIP_DEFLATED) as zf:
                for r in bs_res:
                    if os.path.exists(r["path"]):
                        zf.write(r["path"], arcname=r["name"])

            st.download_button("📦 دانلود یکجای همه استریپ‌ها (ZIP)", data=zip_bs.getvalue(), file_name="stitched_strips.zip", mime="application/zip", key="dl_bs_zip")

            bs_p1, bs_p2 = st.columns(2)
            with bs_p1:
                if st.button("🤖 ارسال همه استریپ‌ها به کلین خودکار ➔", key="bs_all_to_auto", width="stretch"):
                    st.session_state["pipeline_files"] = [{"name": r["name"], "path": r["path"]} for r in bs_res if os.path.exists(r["path"])]
                    st.session_state["pending_mode"] = "🤖 کلین خودکار + اسکریپت مترجم"
                    st.rerun()
            with bs_p2:
                if st.button("🌍 ارسال همه استریپ‌ها به مترجم ➔", key="bs_all_to_tr", width="stretch"):
                    st.session_state["pipeline_files"] = [{"name": r["name"], "path": r["path"]} for r in bs_res if os.path.exists(r["path"])]
                    st.session_state["pending_mode"] = "🌍 ترجمه هوشمند (فقط ترجمه)"
                    st.rerun()

            sel_bs = st.selectbox("انتخاب استریپ برای مشاهده یا ارسال به کلینر:", range(len(bs_res)), format_func=lambda i: f"{bs_res[i]['name']} ({bs_res[i]['shape'][0]}×{bs_res[i]['shape'][1]} — {bs_res[i]['count']} عکس)")
            r_sel = bs_res[sel_bs]
            if os.path.exists(r_sel["path"]):
                im_prev = cv2.imread(r_sel["path"])
                p_c1, p_c2 = st.columns([3, 1])
                with p_c1:
                    st.image(cv2.cvtColor(im_prev, cv2.COLOR_BGR2RGB), caption=r_sel["name"], width="stretch")
                with p_c2:
                    with open(r_sel["path"], "rb") as fb:
                        st.download_button("⬇️ دانلود این فایل", data=fb.read(), file_name=r_sel["name"], key="dl_bs_single")
                    if st.button("⬛ ارسال این فایل به کلینر دستی ➔", key="bs_send_clean", width="stretch"):
                        st.session_state["manual_orig"] = im_prev.copy()
                        st.session_state["manual_curr"] = im_prev.copy()
                        st.session_state["manual_history"] = []
                        st.session_state["manual_name"] = r_sel["name"]
                        st.session_state["manual_file_id"] = f"from_bs_{r_sel['name']}"
                        st.session_state["manual_step"] = "rect"
                        st.session_state["manual_mask"] = None
                        st.session_state["manual_ver"] += 1
                        st.session_state["pending_mode"] = "⬛ کلین دستی هوشمند"
                        st.rerun()
    else:
        st.info("👆 برای شروع، تصاویر خود را آپلود کنید یا مسیر پوشه شامل عکس‌ها را وارد کنید.")
