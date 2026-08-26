"""
Tkinter GUI for the SVG / Image → G-code converter.

Layout
------
+-------------------------------------------+
|  Menu bar (File → Open / Save / Quit)     |
+------------------+------------------------+
|  Left panel      |  Right panel           |
|  - Image preview |  - Toolpath preview    |
|                  |  - G-code text preview |
+------------------+------------------------+
|  Bottom bar – CNC parameter controls      |
+-------------------------------------------+
"""

from __future__ import annotations

import os
import threading
import tkinter as tk
from tkinter import filedialog, messagebox, ttk
from typing import Optional

import numpy as np
from PIL import Image, ImageTk

from .image_processor import ImageData, load_and_process
from .gcode_generator import GCodeSettings, GenerationCancelled, generate_gcode, get_toolpath_preview, _rotate_points


class App(tk.Tk):
    """Main application window."""

    def __init__(self):
        super().__init__()
        self.title("SVG / Image → G-code Converter")
        self.geometry("1280x820")
        self.minsize(900, 600)

        # State
        self._filepath: Optional[str] = None
        self._image_data: Optional[ImageData] = None
        self._gcode: Optional[str] = None
        self._photo_image: Optional[ImageTk.PhotoImage] = None
        self._cancel_event = threading.Event()

        self._build_menu()
        self._build_ui()
        self._build_status_bar()

    # ------------------------------------------------------------------
    # Status bar
    # ------------------------------------------------------------------

    def _build_status_bar(self):
        self._status_var = tk.StringVar(value="Ready")
        bar = ttk.Frame(self, relief=tk.SUNKEN)
        bar.pack(side=tk.BOTTOM, fill=tk.X)
        ttk.Label(bar, textvariable=self._status_var, anchor=tk.W).pack(
            side=tk.LEFT, padx=6, pady=2
        )
        self._progress = ttk.Progressbar(bar, mode="indeterminate", length=140)
        self._progress.pack(side=tk.RIGHT, padx=6, pady=2)

    def _set_status(self, msg: str, busy: bool = False):
        """Thread-safe status update."""
        def _update():
            self._status_var.set(msg)
            if busy:
                self._progress.start(12)
                self.config(cursor="watch")
            else:
                self._progress.stop()
                self._progress["value"] = 0
                self.config(cursor="")
        self.after(0, _update)

    # ------------------------------------------------------------------
    # UI Construction
    # ------------------------------------------------------------------

    def _build_menu(self):
        menubar = tk.Menu(self)

        file_menu = tk.Menu(menubar, tearoff=0)
        file_menu.add_command(label="Open Image / SVG…", command=self._open_file, accelerator="Ctrl+O")
        file_menu.add_command(label="Save G-code…", command=self._save_gcode, accelerator="Ctrl+S")
        file_menu.add_separator()
        file_menu.add_command(label="Quit", command=self.destroy, accelerator="Ctrl+Q")
        menubar.add_cascade(label="File", menu=file_menu)

        self.config(menu=menubar)
        self.bind_all("<Control-o>", lambda e: self._open_file())
        self.bind_all("<Control-s>", lambda e: self._save_gcode())
        self.bind_all("<Control-q>", lambda e: self.destroy())

    def _build_ui(self):
        # ---- Top area: previews ---
        top = ttk.PanedWindow(self, orient=tk.HORIZONTAL)
        top.pack(fill=tk.BOTH, expand=True, padx=4, pady=4)

        # Left: image preview
        left_frame = ttk.LabelFrame(top, text="Image Preview")
        self.canvas_img = tk.Canvas(left_frame, bg="#222")
        self.canvas_img.pack(fill=tk.BOTH, expand=True)
        top.add(left_frame, weight=1)

        # Right: toolpath preview + gcode text
        right_frame = ttk.Frame(top)
        top.add(right_frame, weight=1)

        tp_frame = ttk.LabelFrame(right_frame, text="Toolpath Preview")
        tp_frame.pack(fill=tk.BOTH, expand=True)
        self.canvas_tp = tk.Canvas(tp_frame, bg="#fff")
        self.canvas_tp.pack(fill=tk.BOTH, expand=True)

        gc_frame = ttk.LabelFrame(right_frame, text="G-code Preview")
        gc_frame.pack(fill=tk.BOTH, expand=True)
        self.gcode_text = tk.Text(gc_frame, wrap=tk.NONE, font=("Consolas", 9),
                                  height=10, state=tk.DISABLED)
        gc_scroll = ttk.Scrollbar(gc_frame, command=self.gcode_text.yview)
        self.gcode_text.configure(yscrollcommand=gc_scroll.set)
        gc_scroll.pack(side=tk.RIGHT, fill=tk.Y)
        self.gcode_text.pack(fill=tk.BOTH, expand=True)

        # ---- Bottom: parameters ----
        self._build_params()

    def _build_params(self):
        params = ttk.LabelFrame(self, text="CNC Parameters")
        params.pack(fill=tk.X, padx=4, pady=(0, 4))

        self._vars: dict[str, tk.Variable] = {}

        # 11 numeric fields in 3 rows of 4 / 4 / 3
        field_rows = [
            [
                ("Work Width (mm)",      "work_width",    29.0),
                ("Work Height (mm)",     "work_height",   29.0),
                ("Cut Depth (mm)",       "cut_depth",     0.06),
                ("Step Down (mm)",       "step_down",     0.06),
            ],
            [
                ("Tool Diameter (mm)",   "tool_diameter", 0.1),
                ("Step Over (%)",        "step_over",     50.0),
                ("Feed Rate (mm/min)",   "feed_rate",     200.0),
                ("Plunge Rate (mm/min)", "plunge_rate",   300.0),
            ],
            [
                ("Spindle RPM",          "spindle_speed",    12000),
                ("Safe Z (mm)",          "safe_z",           1.5),
                ("Threshold (0-255)",    "threshold",        128),
                ("Rotation (\u00b0)",    "rotation_angle",   0.0),
            ],
            [
                ("Tab Count",            "tab_count",        0),
                ("Tab Width (mm)",       "tab_width",        3.0),
                ("Tab Height (mm)",      "tab_height",       0.5),
                ("Thin Line (px)",       "thin_line_threshold", 30.0),
            ],
            [
                ("Contour Offset (mm)",  "contour_offset",   0.0),
            ],
        ]

        for row_idx, row_fields in enumerate(field_rows):
            gr = row_idx * 2  # grid row for labels; gr+1 for entries
            for col, (label, key, default) in enumerate(row_fields):
                ttk.Label(params, text=label).grid(
                    row=gr, column=col, padx=4, pady=2, sticky=tk.W)
                var = (tk.DoubleVar(value=default)
                       if isinstance(default, float)
                       else tk.IntVar(value=default))
                self._vars[key] = var
                ttk.Entry(params, textvariable=var, width=10).grid(
                    row=gr + 1, column=col, padx=4, pady=2)

        # Check-buttons in column 4 (one per grid row)
        self._vars["pocket"] = tk.BooleanVar(value=False)
        ttk.Checkbutton(params, text="Pocket Fill",
                        variable=self._vars["pocket"]).grid(
            row=0, column=4, padx=6, sticky=tk.W)
        self._vars["pocket_spiral"] = tk.BooleanVar(value=False)
        ttk.Checkbutton(params, text="Spiral Fill",
                        variable=self._vars["pocket_spiral"]).grid(
            row=1, column=4, padx=6, sticky=tk.W)
        self._vars["invert"] = tk.BooleanVar(value=True)
        ttk.Checkbutton(params, text="Invert Image",
                        variable=self._vars["invert"]).grid(
            row=2, column=4, padx=6, sticky=tk.W)
        self._vars["outside_only"] = tk.BooleanVar(value=False)
        ttk.Checkbutton(params, text="Outside Only",
                        variable=self._vars["outside_only"]).grid(
            row=3, column=4, padx=6, sticky=tk.W)
        self._vars["thin_line_single_side"] = tk.BooleanVar(value=True)
        ttk.Checkbutton(params, text="Single-Side Thin Lines",
                        variable=self._vars["thin_line_single_side"]).grid(
            row=4, column=4, padx=6, sticky=tk.W)

        # Generate + Stop buttons stacked in column 5
        btn_frame = ttk.Frame(params)
        btn_frame.grid(row=0, column=5, rowspan=6, padx=10, pady=4, sticky=tk.NSEW)
        self._btn_generate = ttk.Button(
            btn_frame, text="🔄  Generate", command=self._generate)
        self._btn_generate.pack(fill=tk.X, pady=(0, 6))
        self._btn_stop = ttk.Button(
            btn_frame, text="⏹  Stop", command=self._stop_generation,
            state=tk.DISABLED)
        self._btn_stop.pack(fill=tk.X)

    # ------------------------------------------------------------------
    # Actions
    # ------------------------------------------------------------------

    def _open_file(self):
        filetypes = [
            ("All supported", "*.svg *.png *.jpg *.jpeg *.bmp *.tiff *.tif"),
            ("SVG files", "*.svg"),
            ("Image files", "*.png *.jpg *.jpeg *.bmp *.tiff *.tif"),
            ("All files", "*.*"),
        ]
        path = filedialog.askopenfilename(title="Open Image / SVG", filetypes=filetypes)
        if not path:
            return

        self._filepath = path
        self.title(f"SVG/Image → G-code — {os.path.basename(path)}")

        try:
            self._process_image()
            self._draw_image_preview()
        except Exception as exc:
            messagebox.showerror("Error", f"Failed to load image:\n{exc}")

    def _process_image(self):
        threshold = int(self._vars["threshold"].get())
        invert = bool(self._vars["invert"].get())
        self._image_data = load_and_process(
            self._filepath,
            threshold=threshold,
            invert=invert,
            simplify_epsilon=1.5,
        )

    def _draw_image_preview(self):
        if self._image_data is None:
            return

        binary = self._image_data.binary
        pil = Image.fromarray(binary).convert("RGB")

        # Fit to canvas
        self.update_idletasks()
        cw = max(self.canvas_img.winfo_width(), 200)
        ch = max(self.canvas_img.winfo_height(), 200)
        pil.thumbnail((cw, ch), Image.LANCZOS)

        self._photo_image = ImageTk.PhotoImage(pil)
        self.canvas_img.delete("all")
        self.canvas_img.create_image(cw // 2, ch // 2, image=self._photo_image)

    def _generate(self):
        if self._image_data is None:
            messagebox.showwarning("No image", "Please open an image first.")
            return

        self._cancel_event.clear()
        self._btn_generate.config(state=tk.DISABLED)
        self._btn_stop.config(state=tk.NORMAL)

        def _worker():
            try:
                self._set_status("Processing image…", busy=True)
                self._process_image()
                self.after(0, self._draw_image_preview)

                self._set_status("Generating G-code…", busy=True)
                settings = self._build_settings()
                self._gcode = generate_gcode(
                    self._image_data, settings,
                    cancel_event=self._cancel_event,
                )

                self._set_status("Building preview…", busy=True)
                self.after(0, lambda: self._draw_toolpath(settings))
                self.after(0, self._show_gcode_preview)

                lines = self._gcode.count("\n")
                self._set_status(f"Done — {lines} lines of G-code", busy=False)
                self.after(0, lambda: messagebox.showinfo(
                    "Done",
                    f"G-code generated: {lines} lines.\n"
                    f"Use File → Save G-code to export.",
                ))
            except GenerationCancelled:
                self._set_status("Cancelled", busy=False)
            except Exception as exc:
                self._set_status(f"Error: {exc}", busy=False)
                self.after(0, lambda: messagebox.showerror(
                    "Error", f"G-code generation failed:\n{exc}"
                ))
            finally:
                self.after(0, lambda: self._btn_generate.config(state=tk.NORMAL))
                self.after(0, lambda: self._btn_stop.config(state=tk.DISABLED))

        threading.Thread(target=_worker, daemon=True).start()

    def _stop_generation(self):
        self._cancel_event.set()
        self._set_status("Cancelling…", busy=False)

    def _build_settings(self) -> GCodeSettings:
        step_over_pct = float(self._vars["step_over"].get())
        return GCodeSettings(
            work_width=float(self._vars["work_width"].get()),
            work_height=float(self._vars["work_height"].get()),
            cut_depth=float(self._vars["cut_depth"].get()),
            step_down=float(self._vars["step_down"].get()),
            tool_diameter=float(self._vars["tool_diameter"].get()),
            step_over=step_over_pct / 100.0,
            feed_rate=float(self._vars["feed_rate"].get()),
            plunge_rate=float(self._vars["plunge_rate"].get()),
            spindle_speed=int(self._vars["spindle_speed"].get()),
            safe_z=float(self._vars["safe_z"].get()),
            pocket=bool(self._vars["pocket"].get()),
            pocket_spiral=bool(self._vars["pocket_spiral"].get()),
            outside_only=bool(self._vars["outside_only"].get()),
            rotation_angle=float(self._vars["rotation_angle"].get()),
            tab_count=int(self._vars["tab_count"].get()),
            tab_width=float(self._vars["tab_width"].get()),
            tab_height=float(self._vars["tab_height"].get()),
            thin_line_single_side=bool(self._vars["thin_line_single_side"].get()),
            thin_line_threshold=float(self._vars["thin_line_threshold"].get()),
            contour_offset=float(self._vars["contour_offset"].get()),
        )

    def _draw_toolpath(self, settings: GCodeSettings):
        paths = get_toolpath_preview(self._image_data, settings)

        self.update_idletasks()
        cw = max(self.canvas_tp.winfo_width(), 200)
        ch = max(self.canvas_tp.winfo_height(), 200)

        mid_cx = cw / 2
        mid_cy = ch / 2

        margin = 20
        avail_w = cw - 2 * margin
        avail_h = ch - 2 * margin

        sx = avail_w / settings.work_width
        sy = avail_h / settings.work_height
        scale = min(sx, sy)

        self.canvas_tp.delete("all")

        # Draw work-piece boundary
        bx = mid_cx - (settings.work_width * scale) / 2
        by = mid_cy - (settings.work_height * scale) / 2
        bw = settings.work_width * scale
        bh = settings.work_height * scale
        half_bw = bw / 2
        half_bh = bh / 2

        points = np.array([[-half_bw, -half_bh], [half_bw, -half_bh], [half_bw, half_bh], [-half_bw, half_bh]])
        rotated_points = _rotate_points(points, -settings.rotation_angle)
        rotated_points[:, 0] += mid_cx
        rotated_points[:, 1] += mid_cy

        self.canvas_tp.create_polygon(rotated_points.tolist(), fill="#ffffff", outline="#888", width=1)

        # Draw toolpaths
        for path in paths:
            if len(path) < 2:
                continue
            coords = []
            for x, y in path:
                cx =  x * scale + mid_cx
                cy =  margin*2 + (settings.work_height - y) * scale - mid_cy  # flip Y for screen 
                coords.extend([cx, cy])
            self.canvas_tp.create_line(*coords, fill="#0066cc", width=1)
    def _show_gcode_preview(self):
        self.gcode_text.config(state=tk.NORMAL)
        self.gcode_text.delete("1.0", tk.END)
        if self._gcode:
            # Show first 5000 chars + note if truncated
            preview = self._gcode[:5000]
            if len(self._gcode) > 5000:
                preview += f"\n\n... ({len(self._gcode)} chars total, truncated in preview) ..."
            self.gcode_text.insert("1.0", preview)
        self.gcode_text.config(state=tk.DISABLED)

    def _save_gcode(self):
        if not self._gcode:
            messagebox.showwarning("Nothing to save", "Generate G-code first.")
            return

        path = filedialog.asksaveasfilename(
            title="Save G-code",
            defaultextension=".nc",
            filetypes=[
                ("G-code files", "*.nc *.gcode *.ngc *.tap"),
                ("All files", "*.*"),
            ],
        )
        if not path:
            return

        with open(path, "w", encoding="utf-8") as f:
            f.write(self._gcode)

        messagebox.showinfo("Saved", f"G-code saved to:\n{path}")
