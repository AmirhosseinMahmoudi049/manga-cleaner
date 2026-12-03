import re
import os
import io
import gc
import cv2
import json
import zipfile
import requests
import numpy as np
import onnxruntime as ort
from PIL import Image, ImageDraw, ImageFont
import pytoshop
from pytoshop.user import nested_layers
from rapidocr_onnxruntime import RapidOCR
from deep_translator import MyMemoryTranslator

# ------------------------------------------------------------------------------
# 1. Model Loading
# ------------------------------------------------------------------------------
def load_ai_engines():
    base_dir = os.path.dirname(os.path.abspath(__file__))
    local_det = os.path.join(base_dir, 'models', 'comic-text-detector.onnx')
    local_lama = os.path.join(base_dir, 'models', 'lama_fp32.onnx')

    det_path = local_det if os.path.exists(local_det) else os.path.expanduser('~/manga_cleaner_models/comic-text-detector.onnx')
    lama_path = local_lama if os.path.exists(local_lama) else os.path.expanduser('~/manga_cleaner_models/lama_fp32.onnx')

    sess_options = ort.SessionOptions()
    sess_options.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    sess_options.intra_op_num_threads = 0  # Auto-detect CPU cores

    providers = ort.get_available_providers()
    preferred = ['CUDAExecutionProvider', 'CPUExecutionProvider'] if 'CUDAExecutionProvider' in providers else ['CPUExecutionProvider']

    sess_det = ort.InferenceSession(det_path, sess_options, providers=preferred)
    sess_lama = ort.InferenceSession(lama_path, sess_options, providers=preferred)
    ocr_engine = RapidOCR()
    return sess_det, sess_lama, ocr_engine, sess_lama.get_providers()[0]


# ------------------------------------------------------------------------------
# 2. Export Helpers (PSD, CBZ, PDF, WebP)
# ------------------------------------------------------------------------------
def create_layered_psd_bytes(orig_bgr: np.ndarray, clean_bgr: np.ndarray, top_layer_name: str = 'Cleaned_AI') -> bytes:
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
    layer_top = nested_layers.Image(
        name=top_layer_name,
        visible=True, opacity=255, group_id=0,
        blend_mode=pytoshop.enums.BlendMode.normal,
        top=0, left=0, bottom=h, right=w,
        channels={-1: alpha, 0: clean_rgb[:, :, 0], 1: clean_rgb[:, :, 1], 2: clean_rgb[:, :, 2]}
    )

    psd = nested_layers.nested_layers_to_psd(
        [layer_top, layer_orig],
        color_mode=pytoshop.enums.ColorMode.rgb,
        compression=pytoshop.enums.Compression.raw
    )
    buf = io.BytesIO()
    psd.write(buf)
    return buf.getvalue()


def save_image_format(img_bgr: np.ndarray, out_path_no_ext: str, fmt: str = "png", quality: int = 92) -> str:
    fmt_l = fmt.lower().lstrip(".")
    out_path = f"{out_path_no_ext}.{fmt_l}"
    if fmt_l in ("jpg", "jpeg"):
        cv2.imwrite(out_path, img_bgr, [cv2.IMWRITE_JPEG_QUALITY, quality])
    elif fmt_l == "webp":
        cv2.imwrite(out_path, img_bgr, [cv2.IMWRITE_WEBP_QUALITY, quality])
    else:
        cv2.imwrite(out_path, img_bgr)
    return out_path


def create_cbz_from_paths(paths: list, cbz_path: str):
    with zipfile.ZipFile(cbz_path, "w", zipfile.ZIP_DEFLATED) as zf:
        for p in paths:
            if os.path.exists(p):
                zf.write(p, arcname=os.path.basename(p))


def create_pdf_from_paths(paths: list, pdf_path: str):
    pil_imgs = []
    for p in paths:
        if os.path.exists(p):
            pil_imgs.append(Image.open(p).convert("RGB"))
    if pil_imgs:
        pil_imgs[0].save(pdf_path, "PDF", resolution=100.0, save_all=True, append_images=pil_imgs[1:])
        for im in pil_imgs:
            im.close()


# ------------------------------------------------------------------------------
# 3. High-Precision LaMa Inference (1:1 Native 512x512 + 2-Pass + Feathering)
# ------------------------------------------------------------------------------
def _run_lama_512(sess_lama, crop_bgr: np.ndarray, mask_bin: np.ndarray) -> np.ndarray:
    rgb = cv2.cvtColor(crop_bgr, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
    rgb = np.transpose(rgb, (2, 0, 1))[np.newaxis, ...]
    m_in = (mask_bin.astype(np.float32) / 255.0 > 0.5).astype(np.float32)[np.newaxis, np.newaxis, ...]
    out = sess_lama.run(None, {'image': rgb, 'mask': m_in})[0][0]
    out_img = np.clip(np.transpose(out, (1, 2, 0)), 0, 255).astype(np.uint8)
    return cv2.cvtColor(out_img, cv2.COLOR_RGB2BGR)


def _inpaint_single_box(sess_lama, img_bgr: np.ndarray, mask_gray: np.ndarray, x: int, y: int, bw: int, bh: int, high_precision: bool = True) -> np.ndarray:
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

        out_512 = _run_lama_512(sess_lama, patch_img, patch_msk)
        if high_precision:
            out_512 = _run_lama_512(sess_lama, out_512, patch_msk)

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

    out_512 = _run_lama_512(sess_lama, c_512, m_512)
    if high_precision:
        out_512 = _run_lama_512(sess_lama, out_512, m_512)

    inp_crop = cv2.resize(out_512, (cw_sq, ch_sq), interpolation=cv2.INTER_LANCZOS4)
    alpha = cv2.GaussianBlur(crop_msk.astype(np.float32) / 255.0, (5, 5), 0)[..., np.newaxis]
    alpha = np.where(crop_msk[..., np.newaxis] > 0, np.clip(alpha * 1.4, 0.0, 1.0), 0.0)

    blended = inp_crop.astype(np.float32) * alpha + crop_img.astype(np.float32) * (1.0 - alpha)
    img_bgr[y1_sq:y2_sq, x1_sq:x2_sq] = np.clip(blended, 0, 255).astype(np.uint8)
    return img_bgr


def inpaint_with_mask(sess_lama, img_bgr: np.ndarray, mask_gray: np.ndarray, high_precision: bool = True, progress_callback=None) -> np.ndarray:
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
        clean_img = _inpaint_single_box(sess_lama, clean_img, mask_gray, x, y, bw, bh, high_precision=high_precision)

    return clean_img


# ------------------------------------------------------------------------------
# 4. Detection + Dialogue Script Extraction (For Translator & Typesetter)
# ------------------------------------------------------------------------------
def extract_text_mask_in_rects(sess_det, ocr_engine, img_bgr: np.ndarray, rects_norm: list, dilation_px: int = 9) -> np.ndarray:
    h, w = img_bgr.shape[:2]
    full_mask = np.zeros((h, w), dtype=np.uint8)

    for r in rects_norm:
        rx = max(0, int(r["x"] * w))
        ry = max(0, int(r["y"] * h))
        rw = max(1, int(r["w"] * w))
        rh = max(1, int(r["h"] * h))
        x2, y2 = min(w, rx + rw), min(h, ry + rh)

        pad = 64
        cx1, cy1 = max(0, rx - pad), max(0, ry - pad)
        cx2, cy2 = min(w, x2 + pad), min(h, y2 + pad)
        crop = img_bgr[cy1:cy2, cx1:cx2]
        ch, cw = crop.shape[:2]

        det_inp = cv2.resize(crop, (1024, 1024)).astype(np.float32) / 255.0
        det_inp = np.transpose(det_inp, (2, 0, 1))[np.newaxis, ...]
        _, seg, _ = sess_det.run(None, {'images': det_inp})
        seg_mask = cv2.resize((seg[0, 0] > 0.14).astype(np.uint8) * 255, (cw, ch), interpolation=cv2.INTER_NEAREST)

        ocr_mask = np.zeros((ch, cw), dtype=np.uint8)
        ocr_res, _ = ocr_engine(crop)
        if ocr_res:
            for box, txt, score in ocr_res:
                if score >= 0.45 and len(txt.strip()) >= 1:
                    cv2.fillPoly(ocr_mask, [np.array(box, dtype=np.int32)], 255)

        combined = cv2.bitwise_or(seg_mask, ocr_mask)

        roi = img_bgr[ry:y2, rx:x2]
        roi_gray = cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY)
        if np.mean(roi_gray > 220) > 0.30:
            dark_ink = (roi_gray < 85).astype(np.uint8) * 255
            n_lbl, lbls, stats, _ = cv2.connectedComponentsWithStats(dark_ink)
            ink_clean = np.zeros_like(dark_ink)
            for l in range(1, n_lbl):
                if stats[l, cv2.CC_STAT_AREA] >= 6:
                    ink_clean[lbls == l] = 255
            combined[ry - cy1:y2 - cy1, rx - cx1:x2 - cx1] = cv2.bitwise_or(
                combined[ry - cy1:y2 - cy1, rx - cx1:x2 - cx1],
                ink_clean
            )

        box_local_mask = combined[ry - cy1:y2 - cy1, rx - cx1:x2 - cx1]
        full_mask[ry:y2, rx:x2] = np.maximum(full_mask[ry:y2, rx:x2], box_local_mask)

    if dilation_px > 1 and np.count_nonzero(full_mask) > 0:
        k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (dilation_px, dilation_px))
        full_mask = cv2.dilate(full_mask, k, iterations=1)

    return full_mask


def _detect_white_bubbles_text(slice_bgr: np.ndarray) -> np.ndarray:
    sh, sw = slice_bgr.shape[:2]
    gray = cv2.cvtColor(slice_bgr, cv2.COLOR_BGR2GRAY)
    white = (gray > 238).astype(np.uint8) * 255
    closed = cv2.morphologyEx(white, cv2.MORPH_CLOSE, np.ones((19, 19), np.uint8))
    n_lbl, lbls, stats, _ = cv2.connectedComponentsWithStats(closed)

    safe_interior = np.zeros((sh, sw), dtype=np.uint8)
    for l in range(1, n_lbl):
        area = stats[l, cv2.CC_STAT_AREA]
        bw, bh = stats[l, cv2.CC_STAT_WIDTH], stats[l, cv2.CC_STAT_HEIGHT]
        if 1500 <= area <= (sh * sw * 0.45) and bw < sw * 0.95:
            safe_interior[lbls == l] = 255

    safe_interior = cv2.erode(safe_interior, np.ones((15, 15), np.uint8))
    dark_text = (gray < 95).astype(np.uint8) * 255
    return cv2.bitwise_and(dark_text, safe_interior)


def _detect_slice_with_ocr(sess_det, ocr_engine, slice_bgr, y_offset=0, det_thresh=0.25, blk_conf_thresh=0.22, include_sfx=False):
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
        seg_sfx = (seg[0, 0] > 0.30).astype(np.uint8) * 255
        det_line = cv2.dilate((det[0, 0] > 0.18).astype(np.uint8) * 255, np.ones((15, 15), np.uint8))
        sfx_mask = cv2.bitwise_and(seg_sfx, det_line)
        n_l, lbls, stats, _ = cv2.connectedComponentsWithStats(sfx_mask)
        for l in range(1, n_l):
            if stats[l, cv2.CC_STAT_AREA] >= 100:
                mask_ctd[lbls == l] = 255

    mask_ctd_full = cv2.resize(mask_ctd, (sw, sh), interpolation=cv2.INTER_NEAREST)
    bubble_text_mask = _detect_white_bubbles_text(slice_bgr)

    ocr_mask = np.zeros((sh, sw), dtype=np.uint8)
    ocr_items = []
    ocr_res, _ = ocr_engine(slice_bgr)
    if ocr_res:
        for box, txt, score in ocr_res:
            if score >= 0.68 and len(txt.strip()) >= 1:
                pts = np.array(box, dtype=np.int32)
                cv2.fillPoly(ocr_mask, [pts], 255)
                xs, ys = pts[:, 0], pts[:, 1]
                ocr_items.append({
                    "x": int(xs.min()),
                    "y": int(ys.min()) + y_offset,
                    "w": int(xs.max() - xs.min()),
                    "h": int(ys.max() - ys.min()),
                    "text": txt.strip(),
                    "score": round(float(score), 2)
                })

    combined = cv2.bitwise_or(mask_ctd_full, ocr_mask)
    combined = cv2.bitwise_or(combined, bubble_text_mask)
    return combined, ocr_items


def detect_text_and_script(sess_det, ocr_engine, img_bgr, det_thresh=0.25, blk_conf_thresh=0.22, include_sfx=False, slice_h=1200, overlap=200):
    h, w = img_bgr.shape[:2]
    if h <= 1600:
        m, items = _detect_slice_with_ocr(sess_det, ocr_engine, img_bgr, 0, det_thresh, blk_conf_thresh, include_sfx)
        items.sort(key=lambda d: (d["y"] // 30, d["x"]))
        return m, items

    full_mask = np.zeros((h, w), dtype=np.uint8)
    all_items = []
    y = 0
    while y < h:
        y_end = min(h, y + slice_h)
        sl_mask, sl_items = _detect_slice_with_ocr(
            sess_det, ocr_engine, img_bgr[y:y_end, :], y, det_thresh, blk_conf_thresh, include_sfx
        )
        full_mask[y:y_end, :] = np.maximum(full_mask[y:y_end, :], sl_mask)
        for it in sl_items:
            # Deduplicate overlap items by text + near Y
            dup = any(abs(ex["y"] - it["y"]) < 35 and ex["text"] == it["text"] for ex in all_items)
            if not dup:
                all_items.append(it)
        if y_end == h:
            break
        y += slice_h - overlap

    all_items.sort(key=lambda d: (d["y"] // 30, d["x"]))
    return full_mask, all_items


# ------------------------------------------------------------------------------
# 5. Pre/Post Pipeline Tools (Trim, Stitch, Panel-Safe Split, De-JPEG Sharpen)
# ------------------------------------------------------------------------------
def auto_trim_margins(img_bgr: np.ndarray, white_thresh: int = 245, black_thresh: int = 12):
    gray = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY)
    h, w = gray.shape
    row_min = np.min(gray, axis=1)
    row_max = np.max(gray, axis=1)
    non_blank = np.where((row_min < white_thresh) | (row_max > black_thresh))[0]
    # Specifically skip pure solid uniform rows (either pure white or pure black margins)
    row_std = np.std(gray, axis=1)
    content_rows = np.where(row_std > 2.5)[0]
    if len(content_rows) > 0:
        y1 = max(0, int(content_rows[0]) - 8)
        y2 = min(h, int(content_rows[-1]) + 8)
        return img_bgr[y1:y2, :], y1, h - y2
    return img_bgr, 0, 0


def natural_sort_key(filename: str):
    return [int(t) if t.isdigit() else t.lower() for t in re.split(r'(\d+)', filename)]


def stitch_images_vertically(images_bgr: list, target_width: int = 0) -> np.ndarray:
    if not images_bgr:
        return None
    if target_width <= 0:
        target_width = max(im.shape[1] for im in images_bgr)
    resized = []
    for im in images_bgr:
        ih, iw = im.shape[:2]
        if iw != target_width:
            nh = max(1, int(ih * (target_width / iw)))
            resized.append(cv2.resize(im, (target_width, nh), interpolation=cv2.INTER_AREA))
        else:
            resized.append(im)
    return np.vstack(resized)


def stitch_images_advanced(
    images_bgr: list,
    width_mode: str = "max",
    custom_width: int = 800,
    auto_trim: bool = False,
    gap_px: int = 0,
    gap_color: tuple = (255, 255, 255)
) -> np.ndarray:
    if not images_bgr:
        return None

    processed = []
    for im in images_bgr:
        if auto_trim:
            im, _, _ = auto_trim_margins(im)
        processed.append(im)

    if width_mode == "min":
        tw = min(im.shape[1] for im in processed)
    elif width_mode == "custom" and custom_width > 0:
        tw = custom_width
    else:
        tw = max(im.shape[1] for im in processed)

    chunks = []
    gap_block = np.full((gap_px, tw, 3), gap_color, dtype=np.uint8) if gap_px > 0 else None

    for idx, im in enumerate(processed):
        ih, iw = im.shape[:2]
        if iw != tw:
            nh = max(1, int(ih * (tw / iw)))
            interp = cv2.INTER_AREA if tw < iw else cv2.INTER_CUBIC
            im = cv2.resize(im, (tw, nh), interpolation=interp)
        chunks.append(im)
        if gap_block is not None and idx < len(processed) - 1:
            chunks.append(gap_block)

    return np.vstack(chunks)


def smart_panel_split(img_bgr: np.ndarray, target_h: int = 2000) -> list:
    h, w = img_bgr.shape[:2]
    if h <= target_h:
        return [img_bgr]

    gray = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY)
    # A row is a safe cut gap if pixel std across the row is tiny (uniform white/black/solid gutter)
    row_std = np.std(gray, axis=1)
    parts = []
    cur_y = 0

    while cur_y < h:
        if h - cur_y <= int(target_h * 1.25):
            parts.append(img_bgr[cur_y:h, :])
            break

        ideal_y = cur_y + target_h
        win_start = max(cur_y + int(target_h * 0.55), ideal_y - int(target_h * 0.40))
        win_end = min(h - 100, ideal_y + int(target_h * 0.40))

        cut_y = ideal_y
        if win_end > win_start:
            window_stds = row_std[win_start:win_end]
            # Prefer uniform rows (std < 3.0) closest to ideal_y
            safe_offsets = np.where(window_stds < 3.0)[0]
            if len(safe_offsets) > 0:
                candidates = win_start + safe_offsets
                # Pick the candidate closest to ideal_y
                cut_y = int(candidates[np.argmin(np.abs(candidates - ideal_y))])
            else:
                # Fallback: pick row with minimum visual variance in the search window
                cut_y = int(win_start + np.argmin(window_stds))

        parts.append(img_bgr[cur_y:cut_y, :])
        cur_y = cut_y

    return parts


def enhance_image_dejpeg(img_bgr: np.ndarray, strength: float = 1.0) -> np.ndarray:
    # Mild bilateral filter removes JPEG ringing while preserving sharp comic line-art
    denoised = cv2.bilateralFilter(img_bgr, d=5, sigmaColor=25, sigmaSpace=25)
    gaussian = cv2.GaussianBlur(denoised, (0, 0), 1.5)
    sharpened = cv2.addWeighted(denoised, 1.0 + 0.45 * strength, gaussian, -0.45 * strength, 0)
    return np.clip(sharpened, 0, 255).astype(np.uint8)


# ------------------------------------------------------------------------------
# 6. Persian Auto-Typesetting Helper (Uses Pillow + libRaqm RTL)
# ------------------------------------------------------------------------------
def get_available_persian_fonts() -> dict:
    candidates = {
        "Vazirmatn Bold": "/home/amirhossein/.local/share/fonts/Vazirmatn-Bold.ttf",
        "Vazirmatn SemiBold": "/usr/share/fonts/truetype/vazirmatn/Vazirmatn-SemiBold.ttf",
        "Vazirmatn Medium": "/home/amirhossein/.local/share/fonts/Vazirmatn-Medium.ttf",
        "Noto Sans Arabic Bold": "/usr/share/fonts/truetype/noto/NotoSansArabic-Bold.ttf",
        "Noto Naskh Arabic Bold": "/usr/share/fonts/truetype/noto/NotoNaskhArabic-Bold.ttf",
        "Amiri Regular": "/usr/share/fonts/opentype/fonts-hosny-amiri/Amiri-Regular.ttf",
    }
    available = {k: v for k, v in candidates.items() if os.path.exists(v)}
    if not available:
        available["Default"] = ""
    return available


def _wrap_text_to_width(draw: ImageDraw.ImageDraw, text: str, font, max_width: int) -> list:
    words = text.split()
    lines = []
    cur = []
    for w_tok in words:
        trial = " ".join(cur + [w_tok])
        bbox = draw.textbbox((0, 0), trial, font=font, direction="rtl")
        if bbox[2] - bbox[0] <= max_width or not cur:
            cur.append(w_tok)
        else:
            lines.append(" ".join(cur))
            cur = [w_tok]
    if cur:
        lines.append(" ".join(cur))
    return lines


def typeset_persian_boxes(img_bgr: np.ndarray, items: list, font_path: str, base_font_size: int = 24, text_color=(15, 15, 15), stroke_color=None) -> np.ndarray:
    """
    items: list of dicts {x, y, w, h, text} in pixel coordinates
    """
    pil_img = Image.fromarray(cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB))
    draw = ImageDraw.Draw(pil_img)

    for it in items:
        txt = it.get("text", "").strip()
        if not txt:
            continue
        bx, by, bw, bh = it["x"], it["y"], max(40, it["w"]), max(30, it["h"])
        cx, cy = bx + bw // 2, by + bh // 2

        # Fit font size cleanly inside the box
        chosen_font = None
        chosen_lines = [txt]
        for fs in range(base_font_size, 11, -2):
            fnt = ImageFont.truetype(font_path, fs) if font_path else ImageFont.load_default()
            lines = _wrap_text_to_width(draw, txt, fnt, int(bw * 0.92))
            line_h = fs * 1.45
            total_h = len(lines) * line_h
            if total_h <= bh * 0.95 or fs <= 14:
                chosen_font = fnt
                chosen_lines = lines
                break

        if chosen_font is None:
            chosen_font = ImageFont.truetype(font_path, 14) if font_path else ImageFont.load_default()

        fs_used = getattr(chosen_font, "size", 16)
        line_h = int(fs_used * 1.45)
        start_y = cy - (len(chosen_lines) * line_h) // 2

        for idx, ln in enumerate(chosen_lines):
            ly = start_y + idx * line_h
            bbox = draw.textbbox((0, 0), ln, font=chosen_font, direction="rtl")
            lw = bbox[2] - bbox[0]
            lx = cx - lw // 2
            if stroke_color is not None:
                draw.text((lx, ly), ln, font=chosen_font, fill=text_color, direction="rtl", stroke_width=2, stroke_fill=stroke_color)
            else:
                draw.text((lx, ly), ln, font=chosen_font, fill=text_color, direction="rtl")

    return cv2.cvtColor(np.array(pil_img), cv2.COLOR_RGB2BGR)


# ------------------------------------------------------------------------------
# 7. OCR Bubble Grouping & Multi-Engine Translation (GTX / MyMemory / LLM API)
# ------------------------------------------------------------------------------
def extract_ocr_blocks_grouped(ocr_engine, img_bgr: np.ndarray, slice_h: int = 1200, overlap: int = 200) -> list:
    """
    Runs RapidOCR across long strips and groups nearby lines in the same bubble into coherent blocks.
    Returns list of dicts: {x, y, w, h, text}
    """
    h, w = img_bgr.shape[:2]
    raw_lines = []

    if h <= 1600:
        res, _ = ocr_engine(img_bgr)
        if res:
            for box, txt, score in res:
                if score >= 0.60 and len(txt.strip()) >= 1:
                    pts = np.array(box, dtype=np.int32)
                    raw_lines.append({
                        "x1": int(pts[:, 0].min()), "y1": int(pts[:, 1].min()),
                        "x2": int(pts[:, 0].max()), "y2": int(pts[:, 1].max()),
                        "text": txt.strip()
                    })
    else:
        y = 0
        while y < h:
            ye = min(h, y + slice_h)
            res, _ = ocr_engine(img_bgr[y:ye, :])
            if res:
                for box, txt, score in res:
                    if score >= 0.60 and len(txt.strip()) >= 1:
                        pts = np.array(box, dtype=np.int32)
                        ny1, ny2 = int(pts[:, 1].min()) + y, int(pts[:, 1].max()) + y
                        nx1, nx2 = int(pts[:, 0].min()), int(pts[:, 0].max())
                        dup = any(abs(ex["y1"] - ny1) < 28 and ex["text"] == txt.strip() for ex in raw_lines)
                        if not dup:
                            raw_lines.append({"x1": nx1, "y1": ny1, "x2": nx2, "y2": ny2, "text": txt.strip()})
            if ye == h:
                break
            y += slice_h - overlap

    if not raw_lines:
        return []

    raw_lines.sort(key=lambda d: (d["y1"], d["x1"]))
    groups = []
    for ln in raw_lines:
        placed = False
        lh = max(12, ln["y2"] - ln["y1"])
        for grp in reversed(groups):
            # Merge if horizontally overlapping/close and vertically close (within 1.6x line height)
            v_gap = ln["y1"] - grp["y2"]
            h_overlap = min(ln["x2"], grp["x2"]) - max(ln["x1"], grp["x1"])
            h_dist = -h_overlap
            if -lh <= v_gap <= max(35, int(lh * 1.6)) and h_dist <= 80:
                grp["x1"] = min(grp["x1"], ln["x1"])
                grp["y1"] = min(grp["y1"], ln["y1"])
                grp["x2"] = max(grp["x2"], ln["x2"])
                grp["y2"] = max(grp["y2"], ln["y2"])
                grp["text"] = grp["text"] + " " + ln["text"]
                placed = True
                break
        if not placed:
            groups.append(dict(ln))

    return [
        {"x": g["x1"], "y": g["y1"], "w": g["x2"] - g["x1"], "h": g["y2"] - g["y1"], "text": g["text"]}
        for g in groups
    ]


def translate_text_to_persian(
    text: str,
    src_lang: str = "auto",
    engine_mode: str = "google_gtx",
    api_key: str = "",
    api_base: str = "https://api.openai.com/v1",
    model_name: str = "gpt-4o-mini"
) -> str:
    txt = text.strip()
    if not txt:
        return ""

    if engine_mode == "llm" and api_key.strip():
        url = api_base.rstrip("/") + "/chat/completions"
        headers = {"Authorization": f"Bearer {api_key.strip()}", "Content-Type": "application/json"}
        payload = {
            "model": model_name.strip() or "gpt-4o-mini",
            "messages": [
                {
                    "role": "system",
                    "content": "You are an expert Persian manhwa/manga translator. Translate the given dialogue into natural, fluent, conversational Persian suitable for comic speech bubbles. Output ONLY the Persian translation without any extra notes."
                },
                {"role": "user", "content": txt}
            ],
            "temperature": 0.3
        }
        try:
            r = requests.post(url, headers=headers, json=payload, timeout=25)
            if r.status_code == 200:
                return r.json()["choices"][0]["message"]["content"].strip()
        except Exception:
            pass

    if engine_mode in ("google_gtx", "auto"):
        try:
            r = requests.get(
                "https://translate.googleapis.com/translate_a/single",
                params={"client": "gtx", "sl": src_lang, "tl": "fa", "dt": "t", "q": txt},
                timeout=10
            )
            if r.status_code == 200:
                data = r.json()
                return "".join(seg[0] for seg in data[0] if seg[0]).strip()
        except Exception:
            pass

    # Fallback to MyMemory
    mm_src = {"auto": "en-US", "en": "en-US", "ko": "ko-KR", "ja": "ja-JP"}.get(src_lang, "en-US")
    try:
        return MyMemoryTranslator(source=mm_src, target="fa-IR").translate(txt)
    except Exception as e:
        return f"[خطا در ترجمه: {e}]"


def translate_text_with_gemini(text: str, api_key: str, model_name: str = "gemini-3.5-flash-lite") -> str:
    txt = text.strip()
    if not txt or not api_key.strip():
        return ""
    url = f"https://generativelanguage.googleapis.com/v1beta/models/{model_name}:generateContent?key={api_key.strip()}"
    payload = {
        "contents": [{
            "parts": [{
                "text": (
                    "You are an expert Persian manhwa/manga translator. Translate the following comic dialogue into natural, "
                    "fluent, conversational Persian suitable for speech bubbles. Output ONLY the Persian translation without any explanation.\n\n"
                    f"{txt}"
                )
            }]
        }],
        "generationConfig": {"temperature": 0.2}
    }
    try:
        r = requests.post(url, json=payload, timeout=25)
        if r.status_code == 200:
            return r.json()["candidates"][0]["content"]["parts"][0]["text"].strip()
    except Exception:
        pass
    return translate_text_to_persian(txt, engine_mode="google_gtx")


def translate_image_with_gemini(img_bgr: np.ndarray, api_key: str, model_name: str = "gemini-3.5-flash-lite", src_lang: str = "auto") -> list:
    """
    Uses Gemini Vision directly on the manga page (slicing tall strips if needed)
    to extract and translate all dialogues top-to-bottom into natural Persian.
    Returns list of dicts: [{"orig": "...", "fa": "..."}]
    """
    import base64 as _b64
    h, w = img_bgr.shape[:2]
    slices = []
    if h <= 3500:
        slices.append(img_bgr)
    else:
        y = 0
        while y < h:
            ye = min(h, y + 3200)
            slices.append(img_bgr[y:ye, :])
            if ye == h:
                break
            y += 3000

    all_rows = []
    lang_hint = "English, Korean, or Japanese" if src_lang == "auto" else src_lang
    prompt = (
        f"You are an expert Persian manhwa/manga translator. Read all speech bubbles, narration boxes, and important SFX "
        f"in this comic image from TOP to BOTTOM (in {lang_hint}). "
        "Translate each dialogue into natural, fluent, conversational Persian suitable for a comic speech bubble. "
        'Return ONLY a valid JSON array of objects with keys "orig" and "fa", e.g.: '
        '[{"orig": "Wake up!", "fa": "بیدار شو!"}]. '
        "If there is no text, return []."
    )

    url = f"https://generativelanguage.googleapis.com/v1beta/models/{model_name}:generateContent?key={api_key.strip()}"
    for sl in slices:
        ok, buf = cv2.imencode(".jpg", sl, [cv2.IMWRITE_JPEG_QUALITY, 90])
        if not ok:
            continue
        b64_img = _b64.b64encode(buf.tobytes()).decode("utf-8")
        payload = {
            "contents": [{
                "parts": [
                    {"text": prompt},
                    {"inline_data": {"mime_type": "image/jpeg", "data": b64_img}}
                ]
            }],
            "generationConfig": {
                "temperature": 0.2,
                "response_mime_type": "application/json"
            }
        }
        try:
            r = requests.post(url, json=payload, timeout=45)
            if r.status_code == 200:
                raw_txt = r.json()["candidates"][0]["content"]["parts"][0]["text"].strip()
                items = json.loads(raw_txt)
                if isinstance(items, list):
                    for it in items:
                        if isinstance(it, dict) and (it.get("orig") or it.get("fa")):
                            all_rows.append({
                                "orig": str(it.get("orig", "")).strip(),
                                "fa": str(it.get("fa", "")).strip()
                            })
        except Exception:
            pass

    return all_rows
