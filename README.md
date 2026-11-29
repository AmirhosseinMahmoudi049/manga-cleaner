# 🎨 Manga & Manhwa Auto-Cleaner Pro

AI-powered automated text removal and background inpainting tool built with **Streamlit**, **ONNX Runtime**, **Comic-Text-Detector**, and **LaMa**.

## ✨ Features
- **Smart Slicing (Sliding Window):** Automatically slices ultra-long vertical webtoon strips (10,000px+) to detect Korean, English, and Japanese text without aspect-ratio distortion.
- **High-Resolution Preservation:** Only inpaints masked text regions and stitches them back seamlessly into the original resolution image.
- **Interactive Manual Brush:** Custom HTML5 Canvas spot-fixer to manually paint over missed SFX or smudges and inpaint in <0.5s.
- **Layered PSD Export:** Export multi-layer `.psd` files (`Cleaned_AI` + `Original`) ready for final touch-ups in Adobe Photoshop.
- **Lightweight Local Execution:** Runs cleanly via ONNX Runtime without heavy VRAM requirements.

## 🚀 Setup & Usage

1. **Install dependencies:**
   ```bash
   pip install -r requirements.txt
   ```

2. **Download ONNX models** into `~/manga_cleaner_models/`:
   - `comic-text-detector.onnx` from [mayocream/comic-text-detector-onnx](https://huggingface.co/mayocream/comic-text-detector-onnx)
   - `lama_fp32.onnx` from [Carve/LaMa-ONNX](https://huggingface.co/Carve/LaMa-ONNX)

3. **Run the app:**
   ```bash
   streamlit run app.py
   ```
