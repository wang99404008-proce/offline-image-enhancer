import os
import sys
import threading
from pathlib import Path
import tkinter as tk
from tkinter import filedialog, messagebox
import cv2
import numpy as np
from PIL import Image, ImageTk
import ttkbootstrap as ttk
from ttkbootstrap.constants import *

# 嘗試載入 DirectML 加速的 ONNX Runtime
try:
    import onnxruntime as ort
    HAS_ORT = True
except ImportError:
    HAS_ORT = False


def get_base_dir() -> Path:
    """取得執行檔或腳本所在目錄（相容 PyInstaller --onedir）"""
    if getattr(sys, "frozen", False):
        return Path(sys.executable).parent
    return Path(__file__).parent


class ImageProcessor:
    """核心離線影像處理引擎（含 32-bit 浮點色彩運算與 ONNX 切片推論）"""

    def __init__(self):
        self.ort_session = None
        self.model_name = None
        self.model_dir = get_base_dir() / "models"
        self.load_first_available_model()

    def load_first_available_model(self):
        """自動載入 models/ 資料夾下的第一個 .onnx 模型"""
        if not HAS_ORT or not self.model_dir.exists():
            return
        onnx_files = sorted(self.model_dir.glob("*.onnx"))
        if not onnx_files:
            return
        model_path = onnx_files[0]
        try:
            # 優先使用 DirectML (呼叫 Quadro P2000)，失敗則退回 CPU
            providers = ["DmlExecutionProvider", "CPUExecutionProvider"]
            self.ort_session = ort.InferenceSession(str(model_path), providers=providers)
            self.model_name = model_path.name
        except Exception as e:
            print(f"[ONNX] 模型載入失敗: {e}")
            self.ort_session = None

    @staticmethod
    def read_image_unicode(path: str) -> np.ndarray | None:
        """支援中文路徑讀取圖片（回傳 BGR uint8）"""
        data = np.fromfile(path, dtype=np.uint8)
        if data.size == 0:
            return None
        return cv2.imdecode(data, cv2.IMREAD_COLOR)

    @staticmethod
    def write_image_unicode(path: str, img_bgr: np.ndarray, quality: int = 95) -> bool:
        """支援中文路徑寫入圖片"""
        ext = Path(path).suffix.lower()
        params = []
        if ext in (".jpg", ".jpeg"):
            params = [cv2.IMWRITE_JPEG_QUALITY, quality]
        elif ext == ".webp":
            params = [cv2.IMWRITE_WEBP_QUALITY, quality]
        success, encoded = cv2.imencode(ext if ext else ".png", img_bgr, params)
        if success:
            encoded.tofile(path)
            return True
        return False

    @staticmethod
    def adjust_exposure_contrast_saturation(
        img_bgr: np.ndarray,
        exposure_ev: float = 0.0,
        contrast: float = 1.0,
        saturation: float = 1.0,
        sharpness: float = 0.0,
        denoise: bool = False,
    ) -> np.ndarray:
        """
        exposure_ev: -2.0 ~ +2.0 (曝光補償 EV)
        contrast:    0.5 ~ 2.0
        saturation:  0.0 ~ 2.5
        sharpness:   0.0 ~ 3.0 (傳統 Unsharp Mask 銳化強度)
        """
        # 轉 32-bit 浮點避免色彩斷階 (Banding)
        img = img_bgr.astype(np.float32) / 255.0

        # 1. 曝光調整 (以 EV 為單位: 2^ev)
        if abs(exposure_ev) > 1e-3:
            gain = 2.0 ** exposure_ev
            img = img * gain

        # 2. 對比度調整 (以中灰 0.5 為基準)
        if abs(contrast - 1.0) > 1e-3:
            img = (img - 0.5) * contrast + 0.5

        img = np.clip(img, 0.0, 1.0)

        # 3. 飽和度調整 (HSV 空間)
        if abs(saturation - 1.0) > 1e-3:
            hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
            hsv[:, :, 1] = np.clip(hsv[:, :, 1] * saturation, 0.0, 1.0)
            img = cv2.cvtColor(hsv, cv2.COLOR_HSV2BGR)

        img_u8 = np.clip(img * 255.0, 0, 255).astype(np.uint8)

        # 4. 輕微降噪（適合拉高曝光或高銳化前）
        if denoise:
            img_u8 = cv2.bilateralFilter(img_u8, d=5, sigmaColor=25, sigmaSpace=25)

        # 5. 傳統銳化 (Unsharp Mask)
        if sharpness > 1e-3:
            gaussian = cv2.GaussianBlur(img_u8, (0, 0), sigmaX=1.5)
            img_u8 = cv2.addWeighted(img_u8, 1.0 + sharpness, gaussian, -sharpness, 0)

        return img_u8

    def run_onnx_tiled(self, img_bgr: np.ndarray, tile_size: int = 512, overlap: int = 32) -> np.ndarray:
        """
        使用切片方式 (Tiling) 執行 ONNX 模型，避免 Quadro P2000 5GB VRAM 爆顯存。
        自動支援 1x 去模糊 (NAFNet 等) 與 2x/4x 超解析模型。
        """
        if self.ort_session is None:
            return img_bgr

        input_name = self.ort_session.get_inputs()[0].name
        img_rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
        h, w, c = img_rgb.shape

        # 探測輸出倍率 (用小塊測試)
        sample = img_rgb[: min(h, 64), : min(w, 64), :]
        sh, sw, _ = sample.shape
        sample_in = np.transpose(sample, (2, 0, 1))[np.newaxis, ...]
        sample_out = self.ort_session.run(None, {input_name: sample_in})[0]
        scale = int(round(sample_out.shape[2] / sh))

        out_h, out_w = h * scale, w * scale
        output = np.zeros((out_h, out_w, c), dtype=np.float32)
        weight = np.zeros((out_h, out_w, 1), dtype=np.float32)

        step = tile_size - overlap * 2
        for y in range(0, h, step):
            for x in range(0, w, step):
                y1 = max(y - overlap, 0)
                x1 = max(x - overlap, 0)
                y2 = min(y + step + overlap, h)
                x2 = min(x + step + overlap, w)

                tile = img_rgb[y1:y2, x1:x2, :]
                tile_in = np.transpose(tile, (2, 0, 1))[np.newaxis, ...]
                pred = self.ort_session.run(None, {input_name: tile_in})[0]
                pred_img = np.transpose(pred[0], (1, 2, 0))
                pred_img = np.clip(pred_img, 0.0, 1.0)

                oy1, oy2 = y1 * scale, y2 * scale
                ox1, ox2 = x1 * scale, x2 * scale
                output[oy1:oy2, ox1:ox2, :] += pred_img
                weight[oy1:oy2, ox1:ox2, :] += 1.0

        output = output / np.maximum(weight, 1e-6)
        out_u8 = np.clip(output * 255.0, 0, 255).astype(np.uint8)
        return cv2.cvtColor(out_u8, cv2.COLOR_RGB2BGR)


class EnhancerApp(ttk.Window):
    def __init__(self):
        super().__init__(themename="flatly")
        self.title("離線影像清晰與色彩增強工具")
        self.geometry("1180x760")
        self.minsize(980, 640)

        # 設定全域中文字體
        self.style.configure(".", font=("Microsoft JhengHei UI", 10))
        self.style.configure("Title.TLabel", font=("Microsoft JhengHei UI", 13, "bold"), foreground="#4A5D73")
        self.style.configure("Sub.TLabel", font=("Microsoft JhengHei UI", 9), foreground="#6C7A89")

        self.processor = ImageProcessor()
        self.current_path: str | None = None
        self.orig_img: np.ndarray | None = None
        self.preview_img: np.ndarray | None = None
        self.tk_img = None
        self.show_original = tk.BooleanVar(value=False)

        # 參數變數
        self.exposure_var = tk.DoubleVar(value=0.0)
        self.contrast_var = tk.DoubleVar(value=1.0)
        self.saturation_var = tk.DoubleVar(value=1.0)
        self.sharpness_var = tk.DoubleVar(value=0.0)
        self.denoise_var = tk.BooleanVar(value=False)
        self.use_ai_var = tk.BooleanVar(value=False)

        self._build_ui()

    def _build_ui(self):
        # 頂部標題列
        top_bar = ttk.Frame(self, padding=(16, 12))
        top_bar.pack(fill=X)

        ttk.Label(top_bar, text="離線影像清晰與色彩增強工具", style="Title.TLabel").pack(side=LEFT)

        ai_status = (
            f"AI 模型已就緒：{self.processor.model_name}"
            if self.processor.ort_session
            else "AI 模型：未放入 models/*.onnx（目前僅使用傳統演算法）"
        )
        ttk.Label(top_bar, text=ai_status, style="Sub.TLabel").pack(side=RIGHT, padx=6)

        ttk.Separator(self).pack(fill=X)

        # 主內容區（左：預覽畫布，右：控制面板）
        main = ttk.Frame(self, padding=14)
        main.pack(fill=BOTH, expand=YES)

        # 左側預覽區
        left_panel = ttk.Frame(main)
        left_panel.pack(side=LEFT, fill=BOTH, expand=YES, padx=(0, 14))

        self.canvas = tk.Canvas(left_panel, bg="#E8EDF2", highlightthickness=1, highlightbackground="#C8D2DC")
        self.canvas.pack(fill=BOTH, expand=YES)
        self.canvas.bind("<Configure>", lambda e: self.refresh_canvas())

        # 預覽區底部操作列
        preview_bar = ttk.Frame(left_panel, padding=(0, 8, 0, 0))
        preview_bar.pack(fill=X)

        ttk.Button(preview_bar, text="開啟圖片", bootstyle="primary", command=self.open_image).pack(side=LEFT, padx=(0, 8))
        ttk.Button(preview_bar, text="批次處理資料夾", bootstyle="info-outline", command=self.batch_process).pack(side=LEFT, padx=(0, 8))
        ttk.Checkbutton(
            preview_bar,
            text="按住/勾選檢視原圖",
            variable=self.show_original,
            command=self.refresh_canvas,
            bootstyle="round-toggle",
        ).pack(side=LEFT, padx=10)

        self.info_label = ttk.Label(preview_bar, text="尚未載入圖片", style="Sub.TLabel")
        self.info_label.pack(side=RIGHT)

        # 右側控制面板
        right_panel = ttk.Frame(main, width=310)
        right_panel.pack(side=RIGHT, fill=Y)
        right_panel.pack_propagate(False)

        ctrl_box = ttk.Labelframe(right_panel, text=" 色彩與曝光調整 ", padding=14)
        ctrl_box.pack(fill=X, pady=(0, 12))

        self._add_slider(ctrl_box, "曝光補償 (EV)", self.exposure_var, -2.0, 2.0, 0.05)
        self._add_slider(ctrl_box, "對比度", self.contrast_var, 0.5, 2.0, 0.05)
        self._add_slider(ctrl_box, "色彩飽和度", self.saturation_var, 0.0, 2.5, 0.05)

        sharp_box = ttk.Labelframe(right_panel, text=" 清晰度與去模糊 ", padding=14)
        sharp_box.pack(fill=X, pady=(0, 12))

        self._add_slider(sharp_box, "傳統銳化 (USM)", self.sharpness_var, 0.0, 3.0, 0.1)
        ttk.Checkbutton(
            sharp_box,
            text="啟用雙邊降噪（減少銳化雜訊）",
            variable=self.denoise_var,
            command=self.update_preview,
        ).pack(anchor=W, pady=(6, 4))

        ai_chk = ttk.Checkbutton(
            sharp_box,
            text="套用 AI 去模糊 / 超解析 (DirectML)",
            variable=self.use_ai_var,
            command=self.update_preview,
        )
        ai_chk.pack(anchor=W, pady=(4, 2))
        if not self.processor.ort_session:
            ai_chk.configure(state=DISABLED)

        # 快速預設與動作按鈕
        action_box = ttk.Frame(right_panel, padding=(0, 4))
        action_box.pack(fill=X, pady=(0, 10))

        ttk.Button(action_box, text="重設參數", bootstyle="secondary-outline", command=self.reset_params).pack(fill=X, pady=(0, 8))
        ttk.Button(action_box, text="另存增強圖片", bootstyle="success", command=self.save_image).pack(fill=X, ipady=4)

        self.status_label = ttk.Label(right_panel, text="狀態：就緒", style="Sub.TLabel", wraplength=290)
        self.status_label.pack(anchor=W, pady=(10, 0))

    def _add_slider(self, parent, label_text, var, min_val, max_val, step):
        row = ttk.Frame(parent)
        row.pack(fill=X, pady=(4, 0))
        ttk.Label(row, text=label_text).pack(side=LEFT)
        val_lbl = ttk.Label(row, text=f"{var.get():.2f}", style="Sub.TLabel")
        val_lbl.pack(side=RIGHT)

        def on_change(val):
            v = round(float(val) / step) * step
            val_lbl.configure(text=f"{v:.2f}")
            self.update_preview()

        scale = ttk.Scale(parent, from_=min_val, to=max_val, variable=var, command=on_change)
        scale.pack(fill=X, pady=(2, 8))

    def reset_params(self):
        self.exposure_var.set(0.0)
        self.contrast_var.set(1.0)
        self.saturation_var.set(1.0)
        self.sharpness_var.set(0.0)
        self.denoise_var.set(False)
        self.use_ai_var.set(False)
        self.update_preview()

    def open_image(self):
        path = filedialog.askopenfilename(
            title="選擇圖片",
            filetypes=[("圖片檔案", "*.jpg *.jpeg *.png *.webp *.bmp *.tif *.tiff")],
        )
        if not path:
            return
        img = self.processor.read_image_unicode(path)
        if img is None:
            messagebox.showerror("錯誤", "無法讀取該圖片檔案。")
            return
        self.current_path = path
        self.orig_img = img
        h, w = img.shape[:2]
        self.info_label.configure(text=f"{Path(path).name} ({w}×{h})")
        self.update_preview()

    def _process_single(self, img_bgr: np.ndarray, apply_ai: bool) -> np.ndarray:
        out = img_bgr
        if apply_ai and self.processor.ort_session is not None:
            out = self.processor.run_onnx_tiled(out, tile_size=512, overlap=32)
        out = self.processor.adjust_exposure_contrast_saturation(
            out,
            exposure_ev=self.exposure_var.get(),
            contrast=self.contrast_var.get(),
            saturation=self.saturation_var.get(),
            sharpness=self.sharpness_var.get(),
            denoise=self.denoise_var.get(),
        )
        return out

    def update_preview(self):
        if self.orig_img is None:
            return
        # 為了讓拉桿即時流暢，預覽圖先縮放至長邊 1200px
        h, w = self.orig_img.shape[:2]
        max_side = 1200
        if max(h, w) > max_side and not self.use_ai_var.get():
            scale = max_side / max(h, w)
            work = cv2.resize(self.orig_img, (int(w * scale), int(h * scale)), interpolation=cv2.INTER_AREA)
        else:
            work = self.orig_img

        if self.use_ai_var.get() and self.processor.ort_session is not None:
            self.status_label.configure(text="狀態：正在呼叫 Quadro P2000 執行 AI 運算...")
            self.update_idletasks()

        self.preview_img = self._process_single(work, apply_ai=self.use_ai_var.get())
        self.status_label.configure(text="狀態：預覽已更新")
        self.refresh_canvas()

    def refresh_canvas(self):
        self.canvas.delete("all")
        img = self.orig_img if self.show_original.get() else self.preview_img
        if img is None:
            return

        cw = max(self.canvas.winfo_width(), 10)
        ch = max(self.canvas.winfo_height(), 10)
        ih, iw = img.shape[:2]
        scale = min(cw / iw, ch / ih) * 0.96
        nw, nh = max(int(iw * scale), 1), max(int(ih * scale), 1)

        rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        pil_img = Image.fromarray(rgb).resize((nw, nh), Image.Resampling.LANCZOS)
        self.tk_img = ImageTk.PhotoImage(pil_img)
        self.canvas.create_image(cw // 2, ch // 2, image=self.tk_img, anchor=CENTER)

    def save_image(self):
        if self.orig_img is None or self.current_path is None:
            messagebox.showinfo("提示", "請先開啟一張圖片。")
            return
        src = Path(self.current_path)
        save_path = filedialog.asksaveasfilename(
            title="另存增強圖片",
            initialfile=f"{src.stem}_enhanced{src.suffix}",
            defaultextension=src.suffix,
            filetypes=[("JPEG", "*.jpg"), ("PNG", "*.png"), ("WebP", "*.webp")],
        )
        if not save_path:
            return

        self.status_label.configure(text="狀態：正在輸出原始解析度檔案...")
        self.update_idletasks()
        full_result = self._process_single(self.orig_img, apply_ai=self.use_ai_var.get())
        ok = self.processor.write_image_unicode(save_path, full_result)
        if ok:
            self.status_label.configure(text=f"狀態：已儲存至 {Path(save_path).name}")
            messagebox.showinfo("完成", "圖片已成功儲存！")
        else:
            messagebox.showerror("錯誤", "圖片儲存失敗。")

    def batch_process(self):
        in_dir = filedialog.askdirectory(title="選擇要批次處理的圖片資料夾")
        if not in_dir:
            return
        out_dir = Path(in_dir) / "enhanced_output"
        out_dir.mkdir(exist_ok=True)

        exts = {".jpg", ".jpeg", ".png", ".webp", ".bmp", ".tif", ".tiff"}
        files = [p for p in Path(in_dir).iterdir() if p.is_file() and p.suffix.lower() in exts]
        if not files:
            messagebox.showinfo("提示", "資料夾中沒有支援的圖片檔案。")
            return

        def worker():
            for idx, fp in enumerate(files, 1):
                self.status_label.configure(text=f"批次處理中 ({idx}/{len(files)})：{fp.name}")
                img = self.processor.read_image_unicode(str(fp))
                if img is None:
                    continue
                res = self._process_single(img, apply_ai=self.use_ai_var.get())
                self.processor.write_image_unicode(str(out_dir / fp.name), res)
            self.status_label.configure(text=f"批次完成！已輸出 {len(files)} 張至 enhanced_output/")
            messagebox.showinfo("完成", f"批次處理完成，共 {len(files)} 張圖片。\n輸出資料夾：{out_dir}")

        threading.Thread(target=worker, daemon=True).start()


if __name__ == "__main__":
    app = EnhancerApp()
    app.mainloop()
