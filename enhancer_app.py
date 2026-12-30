import sys
import threading
from dataclasses import dataclass, field
from pathlib import Path
import tkinter as tk
from tkinter import filedialog, messagebox
import cv2
import numpy as np
from PIL import Image, ImageTk
import ttkbootstrap as ttk
from ttkbootstrap.constants import *

try:
    import onnxruntime as ort
    HAS_ORT = True
except ImportError:
    HAS_ORT = False

HAS_WIN_DND = False
if sys.platform == "win32":
    try:
        import ctypes
        from ctypes import wintypes
        HAS_WIN_DND = True
    except Exception:
        HAS_WIN_DND = False

SUPPORTED_EXTS = {".jpg", ".jpeg", ".png", ".webp", ".bmp", ".tif", ".tiff"}

# 無印風色票（不顯示 MUJI 字樣）
MUJI_BG = "#F4F1EA"          # 暖米白底色
MUJI_PANEL = "#FAF8F5"       # 象牙白面板
MUJI_CARD = "#EAE5DC"        # 原木卡紙灰
MUJI_BORDER = "#D5CFC4"      # 細棉紙邊框
MUJI_TEXT = "#3A3835"        # 炭灰墨字
MUJI_MUTED = "#7A756E"       # 淺灰字
MUJI_ACCENT = "#7F6A57"      # 木褐主色
MUJI_SELECT = "#5E564E"      # 選取深褐
MUJI_RED = "#9E3B33"         # 赤陶紅提示


def get_base_dir() -> Path:
    if getattr(sys, "frozen", False):
        return Path(sys.executable).parent
    return Path(__file__).parent


@dataclass
class EditParams:
    exposure_ev: float = 0.0
    contrast: float = 1.0
    saturation: float = 1.0
    sharpness: float = 0.0
    denoise: bool = False
    use_ai: bool = False
    modified: bool = False


@dataclass
class FileEntry:
    path: Path
    params: EditParams = field(default_factory=EditParams)
    orig_img: np.ndarray | None = None
    preview_img: np.ndarray | None = None


class ImageProcessor:
    def __init__(self):
        self.ort_session = None
        self.model_name = None
        self.model_dir = get_base_dir() / "models"
        self.load_first_available_model()

    def load_first_available_model(self):
        if not HAS_ORT or not self.model_dir.exists():
            return
        onnx_files = sorted(self.model_dir.glob("*.onnx"))
        if not onnx_files:
            return
        model_path = onnx_files[0]
        try:
            providers = ["DmlExecutionProvider", "CPUExecutionProvider"]
            self.ort_session = ort.InferenceSession(str(model_path), providers=providers)
            self.model_name = model_path.name
        except Exception as e:
            print(f"[ONNX] 模型載入失敗: {e}")
            self.ort_session = None

    @staticmethod
    def read_image_unicode(path: Path) -> np.ndarray | None:
        data = np.fromfile(str(path), dtype=np.uint8)
        if data.size == 0:
            return None
        return cv2.imdecode(data, cv2.IMREAD_COLOR)

    @staticmethod
    def write_image_unicode(path: Path, img_bgr: np.ndarray, quality: int = 95) -> bool:
        ext = path.suffix.lower()
        params = []
        if ext in (".jpg", ".jpeg"):
            params = [cv2.IMWRITE_JPEG_QUALITY, quality]
        elif ext == ".webp":
            params = [cv2.IMWRITE_WEBP_QUALITY, quality]
        ok, encoded = cv2.imencode(ext if ext else ".png", img_bgr, params)
        if ok:
            encoded.tofile(str(path))
            return True
        return False

    @staticmethod
    def adjust_color_and_sharpness(img_bgr: np.ndarray, p: EditParams) -> np.ndarray:
        img = img_bgr.astype(np.float32) / 255.0
        if abs(p.exposure_ev) > 1e-3:
            img = img * (2.0 ** p.exposure_ev)
        if abs(p.contrast - 1.0) > 1e-3:
            img = (img - 0.5) * p.contrast + 0.5
        img = np.clip(img, 0.0, 1.0)
        if abs(p.saturation - 1.0) > 1e-3:
            hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
            hsv[:, :, 1] = np.clip(hsv[:, :, 1] * p.saturation, 0.0, 1.0)
            img = cv2.cvtColor(hsv, cv2.COLOR_HSV2BGR)
        img_u8 = np.clip(img * 255.0, 0, 255).astype(np.uint8)
        if p.denoise:
            img_u8 = cv2.bilateralFilter(img_u8, d=5, sigmaColor=25, sigmaSpace=25)
        if p.sharpness > 1e-3:
            gaussian = cv2.GaussianBlur(img_u8, (0, 0), sigmaX=1.5)
            img_u8 = cv2.addWeighted(img_u8, 1.0 + p.sharpness, gaussian, -p.sharpness, 0)
        return img_u8

    def run_onnx_tiled(self, img_bgr: np.ndarray, tile_size: int = 512, overlap: int = 32) -> np.ndarray:
        if self.ort_session is None:
            return img_bgr
        input_name = self.ort_session.get_inputs()[0].name
        img_rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
        h, w, c = img_rgb.shape

        sample = img_rgb[: min(h, 64), : min(w, 64), :]
        sh, sw, _ = sample.shape
        sample_in = np.transpose(sample, (2, 0, 1))[np.newaxis, ...]
        sample_out = self.ort_session.run(None, {input_name: sample_in})[0]
        scale = max(1, int(round(sample_out.shape[2] / sh)))

        output = np.zeros((h * scale, w * scale, c), dtype=np.float32)
        weight = np.zeros((h * scale, w * scale, 1), dtype=np.float32)
        step = max(64, tile_size - overlap * 2)

        for y in range(0, h, step):
            for x in range(0, w, step):
                y1, x1 = max(y - overlap, 0), max(x - overlap, 0)
                y2, x2 = min(y + step + overlap, h), min(x + step + overlap, w)
                tile = img_rgb[y1:y2, x1:x2, :]
                tile_in = np.transpose(tile, (2, 0, 1))[np.newaxis, ...]
                pred = self.ort_session.run(None, {input_name: tile_in})[0]
                pred_img = np.clip(np.transpose(pred[0], (1, 2, 0)), 0.0, 1.0)
                output[y1 * scale : y2 * scale, x1 * scale : x2 * scale, :] += pred_img
                weight[y1 * scale : y2 * scale, x1 * scale : x2 * scale, :] += 1.0

        out_u8 = np.clip((output / np.maximum(weight, 1e-6)) * 255.0, 0, 255).astype(np.uint8)
        return cv2.cvtColor(out_u8, cv2.COLOR_RGB2BGR)

    def process_image(self, img_bgr: np.ndarray, p: EditParams) -> np.ndarray:
        out = img_bgr
        if p.use_ai and self.ort_session is not None:
            out = self.run_onnx_tiled(out)
        return self.adjust_color_and_sharpness(out, p)


class EnhancerApp(ttk.Window):
    def __init__(self):
        super().__init__(themename="flatly")
        self.title("離線影像清晰與色彩工作台")
        self.geometry("1360x800")
        self.minsize(1120, 680)
        self.configure(bg=MUJI_BG)

        self._setup_muji_styles()

        self.processor = ImageProcessor()
        self.entries: list[FileEntry] = []
        self.selected_idx: int | None = None
        self._syncing_ui = False
        self._tk_img = None
        self._dnd_hooks = []

        self.show_original = tk.BooleanVar(value=False)
        self.exposure_var = tk.DoubleVar(value=0.0)
        self.contrast_var = tk.DoubleVar(value=1.0)
        self.saturation_var = tk.DoubleVar(value=1.0)
        self.sharpness_var = tk.DoubleVar(value=0.0)
        self.denoise_var = tk.BooleanVar(value=False)
        self.use_ai_var = tk.BooleanVar(value=False)

        self._build_ui()
        self.bind("<Control-v>", self._on_paste_files)
        self.bind("<Control-V>", self._on_paste_files)
        self.after(250, self._enable_windows_drag_and_drop)

    def _setup_muji_styles(self):
        s = self.style
        s.configure(".", font=("Microsoft JhengHei UI", 10), background=MUJI_BG, foreground=MUJI_TEXT)
        s.configure("Muji.TFrame", background=MUJI_BG)
        s.configure("MujiCard.TFrame", background=MUJI_PANEL)
        s.configure("Muji.TLabelframe", background=MUJI_PANEL, bordercolor=MUJI_BORDER, relief="solid")
        s.configure("Muji.TLabelframe.Label", background=MUJI_PANEL, foreground=MUJI_ACCENT, font=("Microsoft JhengHei UI", 9, "bold"))
        s.configure("MujiTitle.TLabel", background=MUJI_BG, foreground=MUJI_TEXT, font=("Microsoft JhengHei UI", 14, "bold"))
        s.configure("MujiSub.TLabel", background=MUJI_BG, foreground=MUJI_MUTED, font=("Microsoft JhengHei UI", 9))
        s.configure("MujiCardSub.TLabel", background=MUJI_PANEL, foreground=MUJI_MUTED, font=("Microsoft JhengHei UI", 9))
        s.configure("Muji.TSeparator", background=MUJI_BORDER)

        # 還原原本的 round-toggle 開關樣式並套用暖米白/木褐
        s.configure("MujiToggle.RoundToggle.Toolbutton", background=MUJI_BG, foreground=MUJI_TEXT, font=("Microsoft JhengHei UI", 9))

        s.configure("MujiPrimary.TButton", background=MUJI_ACCENT, foreground="#FFFFFF", bordercolor=MUJI_ACCENT, focusthickness=0)
        s.map("MujiPrimary.TButton", background=[("active", MUJI_SELECT)])

        s.configure("MujiSoft.TButton", background=MUJI_CARD, foreground=MUJI_TEXT, bordercolor=MUJI_BORDER)
        s.map("MujiSoft.TButton", background=[("active", MUJI_BORDER)])

        s.configure("MujiDanger.TButton", background=MUJI_PANEL, foreground=MUJI_RED, bordercolor=MUJI_BORDER)
        s.map("MujiDanger.TButton", background=[("active", "#F3E7E6")])

        s.configure("Muji.Horizontal.TScale", background=MUJI_PANEL, troughcolor=MUJI_CARD, bordercolor=MUJI_BORDER)

    def _build_ui(self):
        # 頂部標題列（已移除 MUJI 徽章）
        top = ttk.Frame(self, style="Muji.TFrame", padding=(20, 14))
        top.pack(fill=X)
        ttk.Label(top, text="離線影像清晰與色彩工作台", style="MujiTitle.TLabel").pack(side=LEFT)

        ai_txt = (
            f"AI 模型：{self.processor.model_name} (DirectML)"
            if self.processor.ort_session
            else "AI 模型：未載入（傳統銳化＋色彩調整）"
        )
        ttk.Label(top, text=ai_txt, style="MujiSub.TLabel").pack(side=RIGHT)
        ttk.Separator(self, style="Muji.TSeparator").pack(fill=X)

        main = ttk.Frame(self, style="Muji.TFrame", padding=16)
        main.pack(fill=BOTH, expand=YES)

        # 1. 左側：多檔拖拉與檔名清單
        file_panel = ttk.Labelframe(main, text=" 檔案清單 / 拖曳區 ", style="Muji.TLabelframe", padding=12, width=290)
        file_panel.pack(side=LEFT, fill=Y, padx=(0, 14))
        file_panel.pack_propagate(False)

        drop_box = tk.Frame(
            file_panel,
            bg=MUJI_CARD,
            highlightbackground=MUJI_BORDER,
            highlightthickness=1,
            padx=10,
            pady=12,
            cursor="hand2",
        )
        drop_box.pack(fill=X, pady=(0, 10))
        drop_lbl = tk.Label(
            drop_box,
            text="拖曳多張圖片至此\n或點擊加入檔案（亦支援 Ctrl+V）",
            bg=MUJI_CARD,
            fg=MUJI_TEXT,
            font=("Microsoft JhengHei UI", 9),
            justify=CENTER,
        )
        drop_lbl.pack(fill=X)
        drop_box.bind("<Button-1>", lambda e: self.add_files())
        drop_lbl.bind("<Button-1>", lambda e: self.add_files())

        list_wrap = tk.Frame(file_panel, bg=MUJI_PANEL, highlightbackground=MUJI_BORDER, highlightthickness=1)
        list_wrap.pack(fill=BOTH, expand=YES)

        scrollbar = ttk.Scrollbar(list_wrap, orient=VERTICAL)
        self.file_listbox = tk.Listbox(
            list_wrap,
            selectmode=tk.SINGLE,
            activestyle="none",
            font=("Microsoft JhengHei UI", 9),
            bg=MUJI_PANEL,
            fg=MUJI_TEXT,
            selectbackground=MUJI_SELECT,
            selectforeground="#FFFFFF",
            relief=FLAT,
            highlightthickness=0,
            yscrollcommand=scrollbar.set,
        )
        scrollbar.config(command=self.file_listbox.yview)
        self.file_listbox.pack(side=LEFT, fill=BOTH, expand=YES)
        scrollbar.pack(side=RIGHT, fill=Y)
        self.file_listbox.bind("<<ListboxSelect>>", self.on_select_file)

        btn_row1 = ttk.Frame(file_panel, style="MujiCard.TFrame")
        btn_row1.pack(fill=X, pady=(10, 6))
        ttk.Button(btn_row1, text="加入檔案", style="MujiPrimary.TButton", command=self.add_files).pack(side=LEFT, fill=X, expand=YES, padx=(0, 4))
        ttk.Button(btn_row1, text="清除所選", style="MujiSoft.TButton", command=self.remove_selected).pack(side=LEFT, fill=X, expand=YES, padx=(4, 0))
        ttk.Button(file_panel, text="清空全部", style="MujiDanger.TButton", command=self.clear_all).pack(fill=X)

        # 2. 中央：預覽區＋單張輸出
        preview_panel = ttk.Frame(main, style="Muji.TFrame")
        preview_panel.pack(side=LEFT, fill=BOTH, expand=YES, padx=(0, 14))

        self.canvas = tk.Canvas(
            preview_panel,
            bg=MUJI_CARD,
            highlightthickness=1,
            highlightbackground=MUJI_BORDER,
        )
        self.canvas.pack(fill=BOTH, expand=YES)
        self.canvas.bind("<Configure>", lambda e: self.refresh_canvas())

        p_bar = ttk.Frame(preview_panel, style="Muji.TFrame", padding=(0, 10, 0, 0))
        p_bar.pack(fill=X)

        # 還原原本開關設定（round-toggle）
        ttk.Checkbutton(
            p_bar,
            text="檢視原圖",
            variable=self.show_original,
            command=self.refresh_canvas,
            bootstyle="round-toggle",
        ).pack(side=LEFT)

        self.info_label = ttk.Label(p_bar, text="尚未選擇檔案", style="MujiSub.TLabel")
        self.info_label.pack(side=LEFT, padx=14)

        ttk.Button(p_bar, text="單張輸出", style="MujiPrimary.TButton", command=self.export_single).pack(side=RIGHT)

        # 3. 右側：調整面板＋批次輸出
        ctrl_panel = ttk.Frame(main, style="Muji.TFrame", width=310)
        ctrl_panel.pack(side=RIGHT, fill=Y)
        ctrl_panel.pack_propagate(False)

        color_box = ttk.Labelframe(ctrl_panel, text=" 色彩與曝光 ", style="Muji.TLabelframe", padding=14)
        color_box.pack(fill=X, pady=(0, 12))
        self._add_slider(color_box, "曝光補償 (EV)", self.exposure_var, -2.0, 2.0, 0.05)
        self._add_slider(color_box, "對比度", self.contrast_var, 0.5, 2.0, 0.05)
        self._add_slider(color_box, "飽和度", self.saturation_var, 0.0, 2.5, 0.05)

        sharp_box = ttk.Labelframe(ctrl_panel, text=" 清晰度與去模糊 ", style="Muji.TLabelframe", padding=14)
        sharp_box.pack(fill=X, pady=(0, 12))
        self._add_slider(sharp_box, "傳統銳化 (USM)", self.sharpness_var, 0.0, 3.0, 0.1)

        tk.Checkbutton(
            sharp_box,
            text="雙邊降噪",
            variable=self.denoise_var,
            command=self.on_param_changed,
            bg=MUJI_PANEL,
            fg=MUJI_TEXT,
            activebackground=MUJI_PANEL,
            selectcolor=MUJI_CARD,
            font=("Microsoft JhengHei UI", 9),
        ).pack(anchor=W, pady=(4, 2))

        ai_chk = tk.Checkbutton(
            sharp_box,
            text="AI 去模糊 / 超解析",
            variable=self.use_ai_var,
            command=self.on_param_changed,
            bg=MUJI_PANEL,
            fg=MUJI_TEXT,
            activebackground=MUJI_PANEL,
            selectcolor=MUJI_CARD,
            font=("Microsoft JhengHei UI", 9),
        )
        ai_chk.pack(anchor=W, pady=(2, 0))
        if not self.processor.ort_session:
            ai_chk.configure(state=DISABLED)

        ttk.Button(ctrl_panel, text="重設目前檔案參數", style="MujiSoft.TButton", command=self.reset_current_params).pack(fill=X, pady=(0, 8))
        ttk.Button(ctrl_panel, text="批次輸出已修改檔案", style="MujiPrimary.TButton", command=self.export_modified_batch).pack(fill=X, ipady=4)

        self.status_label = ttk.Label(ctrl_panel, text="狀態：就緒", style="MujiSub.TLabel", wraplength=300)
        self.status_label.pack(anchor=W, pady=(12, 0))

    def _add_slider(self, parent, label, var, min_v, max_v, step):
        row = ttk.Frame(parent, style="MujiCard.TFrame")
        row.pack(fill=X, pady=(3, 0))
        ttk.Label(row, text=label, style="MujiCardSub.TLabel").pack(side=LEFT)
        val_lbl = ttk.Label(row, text=f"{var.get():.2f}", style="MujiCardSub.TLabel")
        val_lbl.pack(side=RIGHT)

        def on_slide(v):
            snapped = round(float(v) / step) * step
            val_lbl.configure(text=f"{snapped:.2f}")
            self.on_param_changed()

        ttk.Scale(parent, style="Muji.Horizontal.TScale", from_=min_v, to=max_v, variable=var, command=on_slide).pack(fill=X, pady=(2, 8))

    def _enable_windows_drag_and_drop(self):
        if not HAS_WIN_DND:
            return
        try:
            user32 = ctypes.windll.user32
            shell32 = ctypes.windll.shell32

            hwnd_child = int(self.winfo_id())
            hwnd_root = user32.GetAncestor(hwnd_child, 2) or hwnd_child
            targets = list(dict.fromkeys([hwnd_root, hwnd_child]))

            WM_DROPFILES = 0x0233
            WM_COPYGLOBALDATA = 0x0049
            MSGFLT_ALLOW = 1
            GWL_WNDPROC = -4
            WNDPROC = ctypes.WINFUNCTYPE(wintypes.LRESULT, wintypes.HWND, wintypes.UINT, wintypes.WPARAM, wintypes.LPARAM)

            change_filter = getattr(user32, "ChangeWindowMessageFilterEx", None)

            if sys.maxsize > 2**32:
                get_wndproc = user32.GetWindowLongPtrW
                set_wndproc = user32.SetWindowLongPtrW
                get_wndproc.restype = ctypes.c_ssize_t
                set_wndproc.restype = ctypes.c_ssize_t
            else:
                get_wndproc = user32.GetWindowLongW
                set_wndproc = user32.SetWindowLongW
                get_wndproc.restype = ctypes.c_long
                set_wndproc.restype = ctypes.c_long

            for hwnd in targets:
                if change_filter:
                    change_filter(hwnd, WM_DROPFILES, MSGFLT_ALLOW, None)
                    change_filter(hwnd, WM_COPYGLOBALDATA, MSGFLT_ALLOW, None)
                shell32.DragAcceptFiles(hwnd, True)

                state = {"old_proc": None}

                def make_proc(st):
                    def py_wndproc(h, msg, wparam, lparam):
                        if msg == WM_DROPFILES:
                            hdrop = wparam
                            count = shell32.DragQueryFileW(hdrop, 0xFFFFFFFF, None, 0)
                            paths = []
                            for i in range(count):
                                buf_len = shell32.DragQueryFileW(hdrop, i, None, 0) + 1
                                buf = ctypes.create_unicode_buffer(buf_len)
                                shell32.DragQueryFileW(hdrop, i, buf, buf_len)
                                paths.append(buf.value)
                            shell32.DragFinish(hdrop)
                            self.after(0, lambda p=paths: self.add_paths(p))
                            return 0
                        return user32.CallWindowProcW(st["old_proc"], h, msg, wparam, lparam)
                    return WNDPROC(py_wndproc)

                proc_ref = make_proc(state)
                old_proc = set_wndproc(hwnd, GWL_WNDPROC, ctypes.cast(proc_ref, ctypes.c_void_p).value)
                state["old_proc"] = old_proc
                self._dnd_hooks.append((hwnd, proc_ref, state))

            self.status_label.configure(text="狀態：就緒（支援拖曳、Ctrl+V 貼上）")
        except Exception as e:
            self.status_label.configure(text=f"狀態：拖曳受限({e})，請用 Ctrl+V 貼上")

    def _on_paste_files(self, event=None):
        """支援從剪貼簿貼上檔案路徑（如在檔案總管複製後按 Ctrl+V）"""
        try:
            clip = self.clipboard_get()
        except Exception:
            return
        lines = [line.strip().strip('"') for line in clip.splitlines() if line.strip()]
        valid = [p for p in lines if Path(p).exists()]
        if valid:
            self.add_paths(valid)

    def add_files(self):
        paths = filedialog.askopenfilenames(
            title="選擇多張圖片",
            filetypes=[("圖片檔案", "*.jpg *.jpeg *.png *.webp *.bmp *.tif *.tiff")],
        )
        if paths:
            self.add_paths(list(paths))

    def add_paths(self, raw_paths: list[str]):
        existing = {e.path.resolve() for e in self.entries}
        added = 0
        for rp in raw_paths:
            p = Path(rp)
            if p.is_dir():
                for sub in sorted(p.rglob("*")):
                    if sub.is_file() and sub.suffix.lower() in SUPPORTED_EXTS and sub.resolve() not in existing:
                        self.entries.append(FileEntry(path=sub))
                        existing.add(sub.resolve())
                        added += 1
            elif p.is_file() and p.suffix.lower() in SUPPORTED_EXTS and p.resolve() not in existing:
                self.entries.append(FileEntry(path=p))
                existing.add(p.resolve())
                added += 1

        if added > 0:
            self._refresh_listbox()
            if self.selected_idx is None:
                self.select_index(0)
            self.status_label.configure(text=f"狀態：已加入 {added} 個檔案")

    def _refresh_listbox(self):
        self.file_listbox.delete(0, END)
        for entry in self.entries:
            mark = "● " if entry.params.modified else "  "
            self.file_listbox.insert(END, f"{mark}{entry.path.name}")
        if self.selected_idx is not None and 0 <= self.selected_idx < len(self.entries):
            self.file_listbox.selection_set(self.selected_idx)

    def on_select_file(self, event=None):
        sel = self.file_listbox.curselection()
        if sel:
            self.select_index(sel[0])

    def select_index(self, idx: int):
        if idx < 0 or idx >= len(self.entries):
            return
        self.selected_idx = idx
        entry = self.entries[idx]

        if entry.orig_img is None:
            entry.orig_img = self.processor.read_image_unicode(str(entry.path))
            if entry.orig_img is None:
                messagebox.showerror("錯誤", f"無法讀取圖片：{entry.path.name}")
                return

        self._syncing_ui = True
        self.exposure_var.set(entry.params.exposure_ev)
        self.contrast_var.set(entry.params.contrast)
        self.saturation_var.set(entry.params.saturation)
        self.sharpness_var.set(entry.params.sharpness)
        self.denoise_var.set(entry.params.denoise)
        self.use_ai_var.set(entry.params.use_ai if self.processor.ort_session else False)
        self._syncing_ui = False

        h, w = entry.orig_img.shape[:2]
        self.info_label.configure(text=f"{entry.path.name} ({w}×{h})")

        if entry.preview_img is None:
            self._rebuild_preview(entry)
        self.refresh_canvas()

    def on_param_changed(self):
        if self._syncing_ui or self.selected_idx is None:
            return
        entry = self.entries[self.selected_idx]
        p = entry.params
        p.exposure_ev = round(float(self.exposure_var.get()), 2)
        p.contrast = round(float(self.contrast_var.get()), 2)
        p.saturation = round(float(self.saturation_var.get()), 2)
        p.sharpness = round(float(self.sharpness_var.get()), 2)
        p.denoise = bool(self.denoise_var.get())
        p.use_ai = bool(self.use_ai_var.get()) if self.processor.ort_session else False
        p.modified = (
            abs(p.exposure_ev) > 1e-3
            or abs(p.contrast - 1.0) > 1e-3
            or abs(p.saturation - 1.0) > 1e-3
            or abs(p.sharpness) > 1e-3
            or p.denoise
            or p.use_ai
        )
        self._rebuild_preview(entry)
        self._refresh_listbox()
        self.refresh_canvas()

    def _rebuild_preview(self, entry: FileEntry):
        if entry.orig_img is None:
            return
        h, w = entry.orig_img.shape[:2]
        max_side = 1200
        if max(h, w) > max_side and not entry.params.use_ai:
            scale = max_side / max(h, w)
            work = cv2.resize(entry.orig_img, (int(w * scale), int(h * scale)), interpolation=cv2.INTER_AREA)
        else:
            work = entry.orig_img
        entry.preview_img = self.processor.process_image(work, entry.params)

    def reset_current_params(self):
        if self.selected_idx is None:
            return
        entry = self.entries[self.selected_idx]
        entry.params = EditParams()
        entry.preview_img = None
        self.select_index(self.selected_idx)
        self._refresh_listbox()

    def remove_selected(self):
        if self.selected_idx is None or not self.entries:
            return
        del self.entries[self.selected_idx]
        self._refresh_listbox()
        if not self.entries:
            self.selected_idx = None
            self.canvas.delete("all")
            self.info_label.configure(text="尚未選擇檔案")
            self.status_label.configure(text="狀態：已清除所選檔案")
        else:
            self.select_index(min(self.selected_idx, len(self.entries) - 1))

    def clear_all(self):
        if not self.entries:
            return
        self.entries.clear()
        self.selected_idx = None
        self._tk_img = None
        self.file_listbox.delete(0, END)
        self.canvas.delete("all")
        self.info_label.configure(text="尚未選擇檔案")
        self.status_label.configure(text="狀態：已清空清單")

    def refresh_canvas(self):
        self.canvas.delete("all")
        if self.selected_idx is None or self.selected_idx >= len(self.entries):
            return
        entry = self.entries[self.selected_idx]
        img = entry.orig_img if self.show_original.get() else entry.preview_img
        if img is None:
            return

        cw = max(self.canvas.winfo_width(), 10)
        ch = max(self.canvas.winfo_height(), 10)
        ih, iw = img.shape[:2]
        scale = min(cw / iw, ch / ih) * 0.96
        nw, nh = max(int(iw * scale), 1), max(int(ih * scale), 1)

        rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        pil_img = Image.fromarray(rgb).resize((nw, nh), Image.Resampling.LANCZOS)
        self._tk_img = ImageTk.PhotoImage(pil_img)
        self.canvas.create_image(cw // 2, ch // 2, image=self._tk_img, anchor=CENTER)

    def export_single(self):
        if self.selected_idx is None:
            messagebox.showinfo("提示", "請先選擇一張圖片。")
            return
        entry = self.entries[self.selected_idx]
        if entry.orig_img is None:
            entry.orig_img = self.processor.read_image_unicode(str(entry.path))
        if entry.orig_img is None:
            return

        save_path = filedialog.asksaveasfilename(
            title="單張輸出",
            initialfile=f"{entry.path.stem}_enhanced{entry.path.suffix}",
            defaultextension=entry.path.suffix,
            filetypes=[("JPEG", "*.jpg"), ("PNG", "*.png"), ("WebP", "*.webp")],
        )
        if not save_path:
            return

        self.status_label.configure(text=f"狀態：正在輸出 {entry.path.name}...")
        self.update_idletasks()
        result = self.processor.process_image(entry.orig_img, entry.params)
        if self.processor.write_image_unicode(Path(save_path), result):
            self.status_label.configure(text=f"狀態：已輸出 {Path(save_path).name}")
            messagebox.showinfo("完成", "單張圖片輸出完成！")
        else:
            messagebox.showerror("錯誤", "輸出失敗。")

    def export_modified_batch(self):
        modified_entries = [e for e in self.entries if e.params.modified]
        if not modified_entries:
            messagebox.showinfo("提示", "目前沒有已修改的檔案可批次輸出。")
            return

        out_dir_str = filedialog.askdirectory(title="選擇批次輸出資料夾")
        if not out_dir_str:
            return
        out_dir = Path(out_dir_str)

        def worker():
            ok_count = 0
            total = len(modified_entries)
            for i, entry in enumerate(modified_entries, 1):
                self.after(0, lambda idx=i, name=entry.path.name: self.status_label.configure(
                    text=f"批次輸出中 ({idx}/{total})：{name}"
                ))
                orig = entry.orig_img if entry.orig_img is not None else self.processor.read_image_unicode(str(entry.path))
                if orig is None:
                    continue
                result = self.processor.process_image(orig, entry.params)
                target = out_dir / f"{entry.path.stem}_enhanced{entry.path.suffix}"
                if self.processor.write_image_unicode(target, result):
                    ok_count += 1

            self.after(0, lambda: self.status_label.configure(
                text=f"狀態：批次完成，已輸出 {ok_count}/{total} 張"
            ))
            self.after(0, lambda: messagebox.showinfo(
                "完成", f"已輸出 {ok_count} / {total} 張修改過的圖片至：\n{out_dir}"
            ))

        threading.Thread(target=worker, daemon=True).start()


if __name__ == "__main__":
    app = EnhancerApp()
    app.mainloop()
