"""
ArUco 6x6_250 Workspace Localizer Application.

Live camera GUI (Tkinter controls + OpenCV detection & overlay) for:
- Detecting 4 fixed reference tags (DICT_6X6_250) and 1 movable target tag
- Adjusting tag physical size (cm), edge-to-edge distance (mm), zero reference corner,
  and per-tag Bottom-Left (BL) corner XYZ coordinates (mm)
- Computing the target tag's (X, Y, Z) position in mm and checking whether it lies
  within the defined square region (works with all 4 or any 3 detected corner tags)

Usage:
    python main.py                  # Live webcam + Tkinter control panel
    python main.py --demo           # Start with synthetic 3D perspective demo scene
    python main.py --source img.png # Run on an image or video file
    python main.py --cv-only        # Pure OpenCV window without Tkinter controls
"""

from __future__ import annotations

import argparse
import sys
import tkinter as tk
from pathlib import Path
from tkinter import filedialog, messagebox, ttk
from typing import Dict, Optional

import cv2
import numpy as np
from PIL import Image, ImageTk

from aruco_localizer import CameraIntrinsics, LocalizationResult, WorkspaceLocalizer
from config import CORNER_ORDER, DEFAULT_CONFIG_PATH, WorkspaceConfig
from tag_generator import build_synthetic_workspace_image, export_workspace_tags


def _open_camera_capture(camera_index: int) -> Optional[cv2.VideoCapture]:
    """Open webcam safely, preferring DirectShow on Windows for fast startup."""
    backends = [cv2.CAP_DSHOW, cv2.CAP_ANY] if sys.platform.startswith("win") else [cv2.CAP_ANY]
    for backend in backends:
        cap = cv2.VideoCapture(int(camera_index), backend)
        if cap.isOpened():
            return cap
        cap.release()
    return None


def _run_cv_only(source: Optional[str], config_path: Path, demo: bool) -> None:
    """Lightweight pure-OpenCV viewer loop using saved JSON settings."""
    cfg = WorkspaceConfig.load(config_path)
    calib_path = Path(config_path).parent / cfg.calibration_file
    intrinsics = CameraIntrinsics.from_calibration_file(calib_path)
    localizer = WorkspaceLocalizer(cfg, intrinsics=intrinsics)

    cap: Optional[cv2.VideoCapture] = None
    static_frame: Optional[np.ndarray] = None

    if demo:
        static_frame, K_demo = build_synthetic_workspace_image(cfg)
        localizer.set_intrinsics(CameraIntrinsics(K_demo, None, is_calibrated=False, image_size=(1280, 960)))
    elif source:
        src_path = Path(source)
        if src_path.suffix.lower() in (".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff"):
            static_frame = cv2.imread(str(src_path))
        else:
            cap = cv2.VideoCapture(source)
    else:
        cap = _open_camera_capture(cfg.camera_index)

    if cap is None and static_frame is None:
        raise RuntimeError(f"Could not open camera index {cfg.camera_index} or source {source!r}.")

    win_name = "ArUco 6x6 Workspace (Q=Quit)"
    try:
        while True:
            if static_frame is not None:
                frame = static_frame.copy()
            else:
                assert cap is not None
                ok, frame = cap.read()
                if not ok:
                    if source:
                        cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
                    continue

            result = localizer.process_frame(frame)
            vis = localizer.draw_overlay(frame, result)
            cv2.imshow(win_name, vis)
            key = cv2.waitKey(20) & 0xFF
            if key in (ord("q"), ord("Q"), 27):
                break
    finally:
        if cap is not None:
            cap.release()
        cv2.destroyAllWindows()


class WorkspaceApp:
    """Unified Tkinter control panel + live OpenCV annotated camera feed."""

    def __init__(
        self,
        root: tk.Tk,
        config_path: Path = DEFAULT_CONFIG_PATH,
        source: Optional[str] = None,
        demo: bool = False,
    ) -> None:
        self.root = root
        self.config_path = Path(config_path)
        self.config = WorkspaceConfig.load(self.config_path)

        calib_path = self.config_path.parent / self.config.calibration_file
        self.file_intrinsics = CameraIntrinsics.from_calibration_file(calib_path)
        self.localizer = WorkspaceLocalizer(self.config, intrinsics=self.file_intrinsics)

        self.cap: Optional[cv2.VideoCapture] = None
        self.static_frame: Optional[np.ndarray] = None
        self.source_mode: str = "camera"
        self.popout_cv_window = tk.BooleanVar(value=False)
        self._photo_ref: Optional[ImageTk.PhotoImage] = None
        self._demo_target_uv = [175.0, 175.0]  # movable target in synthetic demo mode

        self.root.title("ArUco 6x6_250 Workspace Localizer (mm)")
        self.root.geometry("1360x820")
        self.root.minsize(1060, 680)
        self.root.protocol("WM_DELETE_WINDOW", self._on_close)

        self._build_variables()
        self._build_ui()
        self._sync_vars_from_config()

        if demo:
            self._load_synthetic_demo()
        elif source:
            self._open_file_source(source)
        else:
            self._connect_camera(self.config.camera_index)

        self._schedule_next_frame()

    def _build_variables(self) -> None:
        self.var_camera_idx = tk.StringVar()
        self.var_tag_size_cm = tk.StringVar()
        self.var_tag_size_mm_lbl = tk.StringVar()
        self.var_edge_dist_mm = tk.StringVar()
        self.var_step_mm_lbl = tk.StringVar()
        self.var_distance_mode = tk.StringVar()
        self.var_pose_mode = tk.StringVar()
        self.var_hfov_deg = tk.StringVar()
        self.var_axis_aligned = tk.BooleanVar(value=True)
        self.var_auto_corners = tk.BooleanVar(value=True)
        self.var_zero_ref = tk.StringVar()
        self.var_origin_x = tk.StringVar()
        self.var_origin_y = tk.StringVar()
        self.var_origin_z = tk.StringVar()
        self.var_target_id = tk.StringVar()

        self.var_corner_ids: Dict[str, tk.StringVar] = {}
        self.var_corner_xyz: Dict[str, list[tk.StringVar]] = {}
        self.var_corner_status: Dict[str, tk.StringVar] = {}
        for cname in CORNER_ORDER:
            self.var_corner_ids[cname] = tk.StringVar()
            self.var_corner_xyz[cname] = [tk.StringVar(), tk.StringVar(), tk.StringVar()]
            self.var_corner_status[cname] = tk.StringVar(value="--")

        # Live target readout variables
        self.var_calib_status = tk.StringVar()
        self.var_refs_status = tk.StringVar(value="Detected Refs: 0/4")
        self.var_inside_badge = tk.StringVar(value="WAITING FOR TAGS")
        self.var_target_bl_xyz = tk.StringVar(value="X: -- mm   Y: -- mm   Z: -- mm")
        self.var_target_ctr_xyz = tk.StringVar(value="X: -- mm   Y: -- mm   Z: -- mm")
        self.var_target_details = tk.StringVar(value="Method: -- | Err: --")
        self.var_status_msg = tk.StringVar(value="Ready.")

    def _build_ui(self) -> None:
        outer = ttk.PanedWindow(self.root, orient=tk.HORIZONTAL)
        outer.pack(fill=tk.BOTH, expand=True, padx=6, pady=6)

        # Left Pane: Video Canvas + Source Info
        left = ttk.Frame(outer)
        outer.add(left, weight=3)

        self.video_label = ttk.Label(
            left,
            text="Initializing camera feed...",
            anchor="center",
            background="#16161a",
            foreground="#d8d8e0",
        )
        self.video_label.pack(fill=tk.BOTH, expand=True)

        bottom_bar = ttk.Frame(left)
        bottom_bar.pack(fill=tk.X, pady=(6, 0))
        ttk.Label(bottom_bar, textvariable=self.var_status_msg).pack(side=tk.LEFT)
        ttk.Checkbutton(
            bottom_bar,
            text="Pop out OpenCV window",
            variable=self.popout_cv_window,
            command=self._on_popout_toggle,
        ).pack(side=tk.RIGHT)

        # Right Pane: Scrollable Controls
        right_container = ttk.Frame(outer, width=450)
        outer.add(right_container, weight=1)

        canvas = tk.Canvas(right_container, highlightthickness=0, width=445)
        scrollbar = ttk.Scrollbar(right_container, orient=tk.VERTICAL, command=canvas.yview)
        ctrl = ttk.Frame(canvas, padding=6)
        ctrl.bind(
            "<Configure>",
            lambda _e: canvas.configure(scrollregion=canvas.bbox("all")),
        )
        canvas.create_window((0, 0), window=ctrl, anchor="nw")
        canvas.configure(yscrollcommand=scrollbar.set)
        canvas.pack(side=tk.LEFT, fill=tk.BOTH, expand=True)
        scrollbar.pack(side=tk.RIGHT, fill=tk.Y)

        # --- Section 1: Camera / Source ---
        sec_cam = ttk.LabelFrame(ctrl, text="1. Camera & Solver", padding=8)
        sec_cam.pack(fill=tk.X, pady=(0, 8))

        row = ttk.Frame(sec_cam)
        row.pack(fill=tk.X, pady=2)
        ttk.Label(row, text="Camera Index:").pack(side=tk.LEFT)
        ttk.Entry(row, textvariable=self.var_camera_idx, width=5).pack(side=tk.LEFT, padx=4)
        ttk.Button(row, text="Connect", command=self._on_connect_camera).pack(side=tk.LEFT, padx=2)
        ttk.Button(row, text="Open Image", command=self._on_open_image).pack(side=tk.LEFT, padx=2)
        ttk.Button(row, text="Synthetic Demo", command=self._load_synthetic_demo).pack(side=tk.LEFT, padx=2)

        row2 = ttk.Frame(sec_cam)
        row2.pack(fill=tk.X, pady=2)
        ttk.Label(row2, text="Pose Mode:").pack(side=tk.LEFT)
        cb_pose = ttk.Combobox(
            row2,
            textvariable=self.var_pose_mode,
            values=["auto", "planar_homography", "pnp_3d"],
            state="readonly",
            width=18,
        )
        cb_pose.pack(side=tk.LEFT, padx=4)
        cb_pose.bind("<<ComboboxSelected>>", lambda _e: self._apply_inputs())
        ttk.Label(row2, text="HFOV(deg):").pack(side=tk.LEFT, padx=(6, 2))
        e_fov = ttk.Entry(row2, textvariable=self.var_hfov_deg, width=6)
        e_fov.pack(side=tk.LEFT)
        e_fov.bind("<Return>", lambda _e: self._apply_inputs())

        row3 = ttk.Frame(sec_cam)
        row3.pack(fill=tk.X, pady=2)
        ttk.Checkbutton(
            row3,
            text="Reference tags aligned with workspace X/Y",
            variable=self.var_axis_aligned,
            command=self._apply_inputs,
        ).pack(side=tk.LEFT)
        ttk.Label(sec_cam, textvariable=self.var_calib_status, foreground="#555555").pack(anchor="w")

        # --- Section 2: Adjustable Tag Size & Distance ---
        sec_geom = ttk.LabelFrame(ctrl, text="2. Tag Size (cm) & Corner Spacing (mm)", padding=8)
        sec_geom.pack(fill=tk.X, pady=(0, 8))

        g1 = ttk.Frame(sec_geom)
        g1.pack(fill=tk.X, pady=2)
        ttk.Label(g1, text="Tag Size (cm):", width=18).pack(side=tk.LEFT)
        e_size = ttk.Entry(g1, textvariable=self.var_tag_size_cm, width=9)
        e_size.pack(side=tk.LEFT)
        e_size.bind("<Return>", lambda _e: self._apply_inputs())
        ttk.Label(g1, textvariable=self.var_tag_size_mm_lbl, foreground="#2060a0").pack(side=tk.LEFT, padx=8)

        self.scale_tag_size = ttk.Scale(
            sec_geom,
            from_=1.0,
            to=15.0,
            orient=tk.HORIZONTAL,
            command=self._on_size_slider,
        )
        self.scale_tag_size.pack(fill=tk.X, pady=(0, 4))

        g2 = ttk.Frame(sec_geom)
        g2.pack(fill=tk.X, pady=2)
        ttk.Label(g2, text="Tag Distance (mm):", width=18).pack(side=tk.LEFT)
        e_dist = ttk.Entry(g2, textvariable=self.var_edge_dist_mm, width=9)
        e_dist.pack(side=tk.LEFT)
        e_dist.bind("<Return>", lambda _e: self._apply_inputs())
        ttk.Label(g2, textvariable=self.var_step_mm_lbl, foreground="#2060a0").pack(side=tk.LEFT, padx=8)

        self.scale_edge_dist = ttk.Scale(
            sec_geom,
            from_=50.0,
            to=600.0,
            orient=tk.HORIZONTAL,
            command=self._on_dist_slider,
        )
        self.scale_edge_dist.pack(fill=tk.X, pady=(0, 4))

        g3 = ttk.Frame(sec_geom)
        g3.pack(fill=tk.X, pady=2)
        ttk.Label(g3, text="Distance Meaning:", width=18).pack(side=tk.LEFT)
        cb_dm = ttk.Combobox(
            g3,
            textvariable=self.var_distance_mode,
            values=["edge_to_edge", "corner_to_corner", "outer_to_outer"],
            state="readonly",
            width=18,
        )
        cb_dm.pack(side=tk.LEFT)
        cb_dm.bind("<<ComboboxSelected>>", lambda _e: self._apply_inputs())

        g4 = ttk.Frame(sec_geom)
        g4.pack(fill=tk.X, pady=(4, 0))
        ttk.Label(g4, text="Target Tag ID:", width=18).pack(side=tk.LEFT)
        e_tid = ttk.Entry(g4, textvariable=self.var_target_id, width=7)
        e_tid.pack(side=tk.LEFT)
        e_tid.bind("<Return>", lambda _e: self._apply_inputs())
        ttk.Label(g4, text="(DICT_6X6_250)").pack(side=tk.LEFT, padx=6)

        # --- Section 3: Reference Tags & Adjustable XYZ Coordinates (mm) ---
        sec_refs = ttk.LabelFrame(ctrl, text="3. Reference Tags — BL Corner XYZ (mm)", padding=8)
        sec_refs.pack(fill=tk.X, pady=(0, 8))

        r_mode = ttk.Frame(sec_refs)
        r_mode.pack(fill=tk.X, pady=2)
        ttk.Checkbutton(
            r_mode,
            text="Auto-compute square from distance & Zero Ref",
            variable=self.var_auto_corners,
            command=self._on_auto_mode_toggle,
        ).pack(side=tk.LEFT)

        r_zero = ttk.Frame(sec_refs)
        r_zero.pack(fill=tk.X, pady=3)
        ttk.Label(r_zero, text="Zero Ref Tag:").pack(side=tk.LEFT)
        cb_zr = ttk.Combobox(
            r_zero,
            textvariable=self.var_zero_ref,
            values=list(CORNER_ORDER),
            state="readonly",
            width=5,
        )
        cb_zr.pack(side=tk.LEFT, padx=4)
        cb_zr.bind("<<ComboboxSelected>>", lambda _e: self._on_zero_ref_selected())
        ttk.Button(r_zero, text="Set (0,0,0)", command=self._on_zero_ref_selected).pack(side=tk.LEFT, padx=4)

        r_off = ttk.Frame(sec_refs)
        r_off.pack(fill=tk.X, pady=2)
        ttk.Label(r_off, text="Origin Offset (mm):").pack(side=tk.LEFT)
        for lbl, var in [("X", self.var_origin_x), ("Y", self.var_origin_y), ("Z", self.var_origin_z)]:
            ttk.Label(r_off, text=lbl).pack(side=tk.LEFT, padx=(6, 1))
            ent = ttk.Entry(r_off, textvariable=var, width=6)
            ent.pack(side=tk.LEFT)
            ent.bind("<Return>", lambda _e: self._apply_inputs())

        # Table of 4 reference tags
        tbl = ttk.Frame(sec_refs)
        tbl.pack(fill=tk.X, pady=(6, 2))
        for col, hdr in enumerate(["Tag", "ID", "X (mm)", "Y (mm)", "Z (mm)", "State"]):
            ttk.Label(tbl, text=hdr, font=("Segoe UI", 8, "bold")).grid(row=0, column=col, padx=3, sticky="w")

        self.xyz_entries: Dict[str, list[ttk.Entry]] = {}
        for row_idx, cname in enumerate(CORNER_ORDER, start=1):
            ttk.Label(tbl, text=cname, width=4).grid(row=row_idx, column=0, padx=3, pady=2, sticky="w")
            e_id = ttk.Entry(tbl, textvariable=self.var_corner_ids[cname], width=4)
            e_id.grid(row=row_idx, column=1, padx=3, pady=2)
            e_id.bind("<Return>", lambda _e: self._apply_inputs())

            row_entries = []
            for axis_i in range(3):
                ent = ttk.Entry(tbl, textvariable=self.var_corner_xyz[cname][axis_i], width=8)
                ent.grid(row=row_idx, column=2 + axis_i, padx=2, pady=2)
                ent.bind("<Return>", lambda _e: self._apply_inputs())
                row_entries.append(ent)
            self.xyz_entries[cname] = row_entries

            ttk.Label(tbl, textvariable=self.var_corner_status[cname], width=7).grid(
                row=row_idx, column=5, padx=3, pady=2, sticky="w"
            )

        # --- Section 4: Live Target Localization Output ---
        sec_out = ttk.LabelFrame(ctrl, text="4. Target Tag Position (mm)", padding=8)
        sec_out.pack(fill=tk.X, pady=(0, 8))

        ttk.Label(sec_out, textvariable=self.var_refs_status).pack(anchor="w")
        self.lbl_inside = ttk.Label(
            sec_out,
            textvariable=self.var_inside_badge,
            font=("Segoe UI", 11, "bold"),
            foreground="#007a33",
        )
        self.lbl_inside.pack(anchor="w", pady=(2, 4))

        ttk.Label(sec_out, text="BL Corner (Reference):", font=("Segoe UI", 9, "bold")).pack(anchor="w")
        ttk.Label(sec_out, textvariable=self.var_target_bl_xyz, font=("Consolas", 10)).pack(anchor="w", pady=(0, 4))

        ttk.Label(sec_out, text="Tag Center:", font=("Segoe UI", 9, "bold")).pack(anchor="w")
        ttk.Label(sec_out, textvariable=self.var_target_ctr_xyz, font=("Consolas", 9)).pack(anchor="w", pady=(0, 4))

        ttk.Label(sec_out, textvariable=self.var_target_details, foreground="#444444").pack(anchor="w")

        # --- Section 5: Actions ---
        sec_act = ttk.Frame(ctrl)
        sec_act.pack(fill=tk.X, pady=4)
        ttk.Button(sec_act, text="Apply", command=self._apply_inputs).pack(side=tk.LEFT, padx=2)
        ttk.Button(sec_act, text="Save JSON", command=self._on_save_config).pack(side=tk.LEFT, padx=2)
        ttk.Button(sec_act, text="Export Tags", command=self._on_export_tags).pack(side=tk.LEFT, padx=2)
        ttk.Button(sec_act, text="Reset Defaults", command=self._on_reset_defaults).pack(side=tk.LEFT, padx=2)

    def _sync_vars_from_config(self, update_sliders: bool = True) -> None:
        self._suppress_slider_callbacks = True
        try:
            c = self.config
            self.var_camera_idx.set(str(c.camera_index))
            self.var_tag_size_cm.set(f"{c.tag_size_cm:.2f}")
            self.var_tag_size_mm_lbl.set(f"(= {c.tag_size_mm:.1f} mm)")
            self.var_edge_dist_mm.set(f"{c.edge_distance_mm:.1f}")
            self.var_step_mm_lbl.set(f"(BL step: {c.bl_step_mm:.1f} mm)")
            self.var_distance_mode.set(c.distance_mode)
            self.var_pose_mode.set(c.pose_mode)
            self.var_hfov_deg.set(f"{c.camera_hfov_deg:.1f}")
            self.var_axis_aligned.set(c.ref_tags_axis_aligned)
            self.var_auto_corners.set(c.auto_compute_corners)
            self.var_zero_ref.set(c.zero_ref_corner)
            self.var_origin_x.set(f"{c.origin_offset_mm[0]:.1f}")
            self.var_origin_y.set(f"{c.origin_offset_mm[1]:.1f}")
            self.var_origin_z.set(f"{c.origin_offset_mm[2]:.1f}")
            self.var_target_id.set(str(c.target_id))

            if update_sliders:
                self.scale_tag_size.set(np.clip(c.tag_size_cm, 1.0, 15.0))
                self.scale_edge_dist.set(np.clip(c.edge_distance_mm, 50.0, 600.0))

            for cname in CORNER_ORDER:
                self.var_corner_ids[cname].set(str(c.corner_ids[cname]))
                xyz = c.corner_xyz_mm[cname]
                for i in range(3):
                    self.var_corner_xyz[cname][i].set(f"{xyz[i]:.1f}")
                state = "disabled" if c.auto_compute_corners else "normal"
                for ent in self.xyz_entries[cname]:
                    ent.configure(state=state)

            if self.file_intrinsics is not None and self.file_intrinsics.is_calibrated:
                self.var_calib_status.set(f"Calibration: Loaded ({self.config.calibration_file})")
            else:
                self.var_calib_status.set("Calibration: None (planar 2D or HFOV 3D)")
        finally:
            self._suppress_slider_callbacks = False

    def _on_size_slider(self, val: str) -> None:
        if getattr(self, "_suppress_slider_callbacks", False):
            return
        self.var_tag_size_cm.set(f"{float(val):.2f}")
        self._apply_inputs(update_sliders=False)

    def _on_dist_slider(self, val: str) -> None:
        if getattr(self, "_suppress_slider_callbacks", False):
            return
        self.var_edge_dist_mm.set(f"{float(val):.1f}")
        self._apply_inputs(update_sliders=False)

    def _on_auto_mode_toggle(self) -> None:
        self._apply_inputs()

    def _on_zero_ref_selected(self) -> None:
        try:
            self._apply_inputs(rezero_to=self.var_zero_ref.get())
        except Exception as exc:
            messagebox.showerror("Invalid Configuration", str(exc))

    def _apply_inputs(self, rezero_to: Optional[str] = None, update_sliders: bool = True) -> None:
        try:
            new_corner_ids = {k: int(self.var_corner_ids[k].get()) for k in CORNER_ORDER}
            new_corner_xyz = {
                k: [float(self.var_corner_xyz[k][i].get()) for i in range(3)]
                for k in CORNER_ORDER
            }
            new_cfg = WorkspaceConfig(
                camera_index=int(self.var_camera_idx.get()),
                tag_size_cm=float(self.var_tag_size_cm.get()),
                edge_distance_mm=float(self.var_edge_dist_mm.get()),
                distance_mode=self.var_distance_mode.get(),
                corner_ids=new_corner_ids,
                target_id=int(self.var_target_id.get()),
                zero_ref_corner=self.var_zero_ref.get(),
                origin_offset_mm=[
                    float(self.var_origin_x.get()),
                    float(self.var_origin_y.get()),
                    float(self.var_origin_z.get()),
                ],
                auto_compute_corners=self.var_auto_corners.get(),
                corner_xyz_mm=new_corner_xyz,
                pose_mode=self.var_pose_mode.get(),
                camera_hfov_deg=float(self.var_hfov_deg.get()),
                ref_tags_axis_aligned=self.var_axis_aligned.get(),
                calibration_file=self.config.calibration_file,
            )
            if rezero_to is not None:
                new_cfg.shift_zero_reference(rezero_to)
            self.config = new_cfg
            self.localizer.update_config(self.config)
            self._sync_vars_from_config(update_sliders=update_sliders)

            if self.source_mode == "demo":
                self._refresh_demo_frame()
            self.var_status_msg.set("Settings applied.")
        except Exception as exc:
            self.var_status_msg.set(f"Input error: {exc}")

    def _on_save_config(self) -> None:
        self._apply_inputs()
        saved_path = self.config.save(self.config_path)
        self.var_status_msg.set(f"Saved config to {saved_path.name}")

    def _on_export_tags(self) -> None:
        self._apply_inputs()
        out_dir = self.config_path.parent / "printable_tags"
        saved = export_workspace_tags(self.config, out_dir)
        self.var_status_msg.set(f"Exported {len(saved)} PNG tags to {out_dir.name}/")
        messagebox.showinfo(
            "Tags Exported",
            f"Saved {len(saved)} printable DICT_6X6_250 tags ({self.config.tag_size_cm:.2f} cm) to:\n{out_dir}",
        )

    def _on_reset_defaults(self) -> None:
        self.config = WorkspaceConfig()
        self.localizer.update_config(self.config)
        self._sync_vars_from_config()
        if self.source_mode == "demo":
            self._refresh_demo_frame()
        self.var_status_msg.set("Reset to hardcoded defaults (not yet saved to JSON).")

    def _release_capture(self) -> None:
        if self.cap is not None:
            self.cap.release()
            self.cap = None

    def _connect_camera(self, index: int) -> None:
        self._release_capture()
        self.static_frame = None
        cap = _open_camera_capture(index)
        if cap is not None:
            self.cap = cap
            self.source_mode = "camera"
            self.localizer.set_intrinsics(self.file_intrinsics)
            self.var_status_msg.set(f"Connected to camera {index}.")
        else:
            self.source_mode = "disconnected"
            self.var_status_msg.set(
                f"No camera found at index {index}. Click 'Synthetic Demo' or 'Open Image'."
            )

    def _on_connect_camera(self) -> None:
        try:
            idx = int(self.var_camera_idx.get())
            self.config.camera_index = idx
            self._connect_camera(idx)
        except ValueError:
            messagebox.showerror("Camera Error", "Camera index must be an integer.")

    def _open_file_source(self, source: str) -> None:
        self._release_capture()
        p = Path(source)
        if p.suffix.lower() in (".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff"):
            img = cv2.imread(str(p))
            if img is None:
                messagebox.showerror("Open Image", f"Could not load image: {p}")
                return
            self.static_frame = img
            self.source_mode = "image"
            self.localizer.set_intrinsics(self.file_intrinsics)
            self.var_status_msg.set(f"Loaded image: {p.name}")
        else:
            cap = cv2.VideoCapture(str(p))
            if not cap.isOpened():
                messagebox.showerror("Open Video", f"Could not open video: {p}")
                return
            self.cap = cap
            self.static_frame = None
            self.source_mode = "video"
            self.localizer.set_intrinsics(self.file_intrinsics)
            self.var_status_msg.set(f"Playing video: {p.name}")

    def _on_open_image(self) -> None:
        path = filedialog.askopenfilename(
            title="Select Image or Video",
            filetypes=[("Media", "*.png *.jpg *.jpeg *.bmp *.mp4 *.avi *.mov"), ("All", "*.*")],
        )
        if path:
            self._open_file_source(path)

    def _refresh_demo_frame(self) -> None:
        pts = np.array([self.config.corner_xyz_mm[k] for k in CORNER_ORDER], dtype=float)
        center = pts.mean(axis=0)
        frame, K_demo = build_synthetic_workspace_image(
            self.config,
            target_bl_mm=(float(center[0] - self.config.tag_size_mm / 2.0), float(center[1] - self.config.tag_size_mm / 2.0), float(center[2])),
            tilt_deg=22.0,
        )
        self.static_frame = frame
        if self.file_intrinsics is None:
            self.localizer.set_intrinsics(
                CameraIntrinsics(K_demo, None, is_calibrated=False, image_size=(frame.shape[1], frame.shape[0]))
            )

    def _load_synthetic_demo(self) -> None:
        self._release_capture()
        self.source_mode = "demo"
        self._refresh_demo_frame()
        self.var_status_msg.set("Showing synthetic 22-deg perspective demo scene.")

    def _on_popout_toggle(self) -> None:
        if not self.popout_cv_window.get():
            try:
                cv2.destroyWindow("ArUco 6x6 Workspace Live")
            except cv2.error:
                pass

    def _update_readouts(self, result: LocalizationResult) -> None:
        for cname in CORNER_ORDER:
            self.var_corner_status[cname].set(
                "OK" if cname in result.detected_ref_corners else "MISS"
            )
        self.var_refs_status.set(
            f"Detected Refs: {len(result.detected_ref_corners)}/4 ({', '.join(result.detected_ref_corners) or 'none'})"
        )

        if result.status == "OK" and result.target_bl_mm is not None and result.target_center_mm is not None:
            bx, by, bz = result.target_bl_mm
            cx, cy, cz = result.target_center_mm
            self.var_target_bl_xyz.set(f"X: {bx:7.1f}   Y: {by:7.1f}   Z: {bz:7.1f} mm")
            self.var_target_ctr_xyz.set(f"X: {cx:7.1f}   Y: {cy:7.1f}   Z: {cz:7.1f} mm")
            if result.inside_square:
                sub = "clear interior" if result.inside_clear_interior else "near corner edge"
                self.var_inside_badge.set(f"INSIDE SQUARE ({sub})")
                self.lbl_inside.configure(foreground="#007a33")
            else:
                self.var_inside_badge.set("OUTSIDE SQUARE")
                self.lbl_inside.configure(foreground="#cc4400")
            clr = f"{result.edge_clearance_mm:+.1f} mm" if result.edge_clearance_mm is not None else "--"
            err = f"{result.reprojection_error_mm:.2f} mm" if result.reprojection_error_mm is not None else "--"
            self.var_target_details.set(f"Method: {result.method_used} | Edge dist: {clr} | Err: {err}")
        elif result.status == "NO_TARGET":
            self.var_inside_badge.set("TARGET TAG NOT DETECTED")
            self.lbl_inside.configure(foreground="#b36b00")
            self.var_target_bl_xyz.set("X: -- mm   Y: -- mm   Z: -- mm")
            self.var_target_ctr_xyz.set("X: -- mm   Y: -- mm   Z: -- mm")
            err = f"{result.reprojection_error_mm:.2f} mm" if result.reprojection_error_mm is not None else "--"
            self.var_target_details.set(f"Method: {result.method_used} | Err: {err}")
        else:
            self.var_inside_badge.set(f"NEED >= 3 REF TAGS ({len(result.detected_ref_corners)}/4)")
            self.lbl_inside.configure(foreground="#aa2222")
            self.var_target_bl_xyz.set("X: -- mm   Y: -- mm   Z: -- mm")
            self.var_target_ctr_xyz.set("X: -- mm   Y: -- mm   Z: -- mm")
            self.var_target_details.set("Waiting for at least 3 corner reference tags...")

    def _schedule_next_frame(self) -> None:
        self._process_tick()
        self.root.after(25, self._schedule_next_frame)

    def _process_tick(self) -> None:
        frame: Optional[np.ndarray] = None
        if self.static_frame is not None:
            frame = self.static_frame.copy()
        elif self.cap is not None:
            ok, grabbed = self.cap.read()
            if ok:
                frame = grabbed
            elif self.source_mode == "video":
                self.cap.set(cv2.CAP_PROP_POS_FRAMES, 0)

        if frame is None:
            if self.source_mode == "disconnected":
                self._photo_ref = None
                self.video_label.configure(
                    image="",
                    text=(
                        f"No webcam detected at camera index {self.config.camera_index}.\n\n"
                        "Click 'Synthetic Demo' on the right to preview immediately,\n"
                        "click 'Open Image' to load a photo/video,\n"
                        "or change Camera Index and click 'Connect'."
                    ),
                )
            return

        result = self.localizer.process_frame(frame)
        self._update_readouts(result)
        vis = self.localizer.draw_overlay(frame, result)

        if self.popout_cv_window.get():
            cv2.imshow("ArUco 6x6 Workspace Live", vis)
            cv2.waitKey(1)

        # Fit frame neatly inside Tkinter video label
        lw = max(320, self.video_label.winfo_width())
        lh = max(240, self.video_label.winfo_height())
        vh, vw = vis.shape[:2]
        scale = min(lw / vw, lh / vh)
        disp_w = max(1, int(vw * scale))
        disp_h = max(1, int(vh * scale))
        rgb = cv2.cvtColor(cv2.resize(vis, (disp_w, disp_h), interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2RGB)
        photo = ImageTk.PhotoImage(image=Image.fromarray(rgb))
        self._photo_ref = photo
        self.video_label.configure(image=photo, text="")

    def _on_close(self) -> None:
        self._release_capture()
        try:
            cv2.destroyAllWindows()
        except cv2.error:
            pass
        self.root.destroy()


def main() -> None:
    parser = argparse.ArgumentParser(description="ArUco 6x6_250 Workspace Localizer")
    parser.add_argument("--config", default=str(DEFAULT_CONFIG_PATH), help="Path to workspace_config.json")
    parser.add_argument("--source", default=None, help="Optional image or video file path")
    parser.add_argument("--demo", action="store_true", help="Launch with synthetic 3D workspace scene")
    parser.add_argument("--cv-only", action="store_true", help="Use pure OpenCV window without Tkinter GUI")
    args = parser.parse_args()

    if args.cv_only:
        _run_cv_only(args.source, Path(args.config), args.demo)
        return

    root = tk.Tk()
    WorkspaceApp(root, config_path=Path(args.config), source=args.source, demo=args.demo)
    root.mainloop()


if __name__ == "__main__":
    main()
