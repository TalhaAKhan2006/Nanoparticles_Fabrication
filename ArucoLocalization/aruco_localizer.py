"""
ArUco 6x6_250 Workspace Localizer
=================================
Single-file OpenCV + Tkinter program that detects 4 positioning ArUco tags
(DICT_6X6_250; still works when only 3 are visible) as spatial references
and reports the 3D (X, Y, Z) coordinates of an object tag in centimeters (cm).

Tag sizes are hardcoded right below (not stored in config.json). Camera
calibration / lens distortion is loaded from `calibration.yaml`, and all
4 positioning tag XYZ coordinates are dynamically editable via the separate
Tkinter `Config Controls` window or by editing `config.json`.
"""

from __future__ import annotations

import argparse
import copy
import json
import time
import tkinter as tk
from dataclasses import dataclass
from pathlib import Path
from tkinter import ttk
from typing import Dict, List, Optional, Tuple

import cv2
import numpy as np
import yaml

# =============================================================================
# HARDCODED TAG & CAMERA SETTINGS (edit tag sizes directly here)
# =============================================================================
ARUCO_DICT_ID = cv2.aruco.DICT_6X6_250

POSITIONING_TAG_SIZE_CM: float = 4.3  # Side length of the 4 reference tags (cm)
OBJECT_TAG_SIZE_CM: float = 3.4       # Side length of the object tag (cm)

POSITIONING_TAG_IDS: Tuple[int, ...] = (0, 1, 2, 3)
OBJECT_TAG_ID: int = 4
REFERENCE_CORNER: str = "BL"          # "TL" | "TR" | "BR" | "BL"

DEFAULT_TAG_XYZ_CM: Dict[str, List[float]] = {
    "0": [0.0, 0.0, 0.0],
    "1": [25.0, 0.0, 0.0],
    "2": [25.0, 25.0, 0.0],
    "3": [0.0, 25.0, 0.0],
}

CAMERA_INDEX: int = 3
CAMERA_HFOV_DEG: float = 65.0
FRAME_WIDTH: int = 640
FRAME_HEIGHT: int = 480
CALIBRATION_FILE: Optional[str] = "calibration.yaml"
CALIB_RESOLUTION: List[int] = [640, 480]
UNDISTORT_FRAME: bool = True
POSE_MODE: str = "3d_pnp"             # "3d_pnp" | "planar"

DEFAULT_CONFIG_PATH: Path = Path(__file__).resolve().parent / "config.json"

# =============================================================================
# CONSTANTS & CONFIG HELPERS
# =============================================================================
TAG_KEYS: Tuple[str, ...] = tuple(str(tid) for tid in POSITIONING_TAG_IDS)
TAG_CORNER_INDEX: Dict[str, int] = {"TL": 0, "TR": 1, "BR": 2, "BL": 3}

MAIN_WINDOW = "ArUco 6x6_250 Workspace"


def default_config_dict() -> dict:
    """Build the default configuration dictionary saved to config.json."""
    return {
        "camera_index": CAMERA_INDEX,
        "camera_hfov_deg": CAMERA_HFOV_DEG,
        "frame_width": FRAME_WIDTH,
        "frame_height": FRAME_HEIGHT,
        "calibration_file": CALIBRATION_FILE,
        "calib_resolution": list(CALIB_RESOLUTION),
        "undistort_frame": UNDISTORT_FRAME,
        "pose_mode": POSE_MODE,
        "tag_xyz_cm": copy.deepcopy(DEFAULT_TAG_XYZ_CM),
    }


def sanitize_config(raw: dict) -> dict:
    """Validate and normalize config.json fields."""
    cfg = copy.deepcopy(default_config_dict())
    if raw:
        for key in cfg:
            if key in raw:
                cfg[key] = copy.deepcopy(raw[key])

    cfg["camera_index"] = int(cfg["camera_index"])
    cfg["camera_hfov_deg"] = float(np.clip(float(cfg["camera_hfov_deg"]), 20.0, 150.0))
    cfg["frame_width"] = max(320, int(cfg["frame_width"]))
    cfg["frame_height"] = max(240, int(cfg["frame_height"]))
    cfg["calibration_file"] = str(cfg["calibration_file"]) if cfg["calibration_file"] else None
    calib_res = cfg.get("calib_resolution") or list(CALIB_RESOLUTION)
    cfg["calib_resolution"] = [max(1, int(calib_res[0])), max(1, int(calib_res[1]))]
    cfg["undistort_frame"] = bool(cfg["undistort_frame"])

    if cfg["pose_mode"] not in ("3d_pnp", "planar"):
        raise ValueError("pose_mode must be '3d_pnp' or 'planar'")

    clean_xyz: Dict[str, List[float]] = {}
    raw_xyz = cfg.get("tag_xyz_cm") or {}
    for k in TAG_KEYS:
        vals = raw_xyz.get(k, DEFAULT_TAG_XYZ_CM[k])
        if len(vals) < 3:
            raise ValueError(f"Tag {k} must have 3 coordinates [x, y, z].")
        clean_xyz[k] = [round(float(vals[0]), 4), round(float(vals[1]), 4), round(float(vals[2]), 4)]
    cfg["tag_xyz_cm"] = clean_xyz
    return cfg


def resolve_calibration_path(cfg: dict, config_path: Path = DEFAULT_CONFIG_PATH) -> Optional[Path]:
    """Resolve calibration_file relative to config.json's folder."""
    calib_file = cfg.get("calibration_file")
    if not calib_file:
        return None
    p = Path(calib_file)
    if not p.is_absolute():
        p = config_path.resolve().parent / p
    return p


def load_calibration_yaml(calib_path: Optional[Path]) -> Optional[dict]:
    """Load camera_matrix and dist_coeff from calibration.yaml if present."""
    if calib_path is None or not calib_path.exists():
        return None
    data = yaml.safe_load(calib_path.read_text(encoding="utf-8"))
    if not isinstance(data, dict) or "camera_matrix" not in data:
        return None
    K = np.asarray(data["camera_matrix"], dtype=np.float64).reshape(3, 3)
    raw_dist = data.get("dist_coeff", data.get("dist_coeffs"))
    dist = np.asarray(raw_dist, dtype=np.float64).ravel() if raw_dist is not None else np.zeros(5, dtype=np.float64)
    return {
        "path": str(calib_path),
        "name": calib_path.name,
        "camera_matrix": K,
        "dist_coeffs": dist,
        "reprojection_error": data.get("reprojection_error"),
    }


class ConfigManager:
    """Manages config.json and calibration.yaml persistence + dynamic live reload."""

    def __init__(self, path: Path = DEFAULT_CONFIG_PATH) -> None:
        self.path = Path(path)
        self.last_mtime_ns: int = 0
        self.calib_mtime_ns: int = 0
        self.calib_data: Optional[dict] = None
        self.status_message: str = ""
        self.status_until: float = 0.0

        if not self.path.exists():
            self.cfg = sanitize_config(default_config_dict())
            self.save()
        else:
            raw = json.loads(self.path.read_text(encoding="utf-8"))
            self.cfg = sanitize_config(raw)
            self.last_mtime_ns = self.path.stat().st_mtime_ns
            if self.cfg != raw:
                self.save()
        self._reload_calibration(quiet=True)

    def _reload_calibration(self, quiet: bool = False) -> bool:
        calib_path = resolve_calibration_path(self.cfg, self.path)
        if calib_path is None or not calib_path.exists():
            changed = self.calib_data is not None
            self.calib_data = None
            self.calib_mtime_ns = 0
            return changed
        try:
            mtime = calib_path.stat().st_mtime_ns
            if self.calib_data is not None and mtime == self.calib_mtime_ns and self.calib_data["path"] == str(calib_path):
                return False
            loaded = load_calibration_yaml(calib_path)
            self.calib_data = loaded
            self.calib_mtime_ns = mtime
            if not quiet and loaded is not None:
                self.set_status(f"Loaded {calib_path.name}")
            return True
        except (OSError, yaml.YAMLError, ValueError) as exc:
            self.set_status(f"Calibration error: {exc}", duration_s=3.0)
            return False

    def set_status(self, message: str, duration_s: float = 2.5) -> None:
        self.status_message = message
        self.status_until = time.monotonic() + duration_s

    def save(self) -> None:
        self.cfg = sanitize_config(self.cfg)
        text = json.dumps(self.cfg, indent=2) + "\n"
        tmp = self.path.with_suffix(".json.tmp")
        tmp.write_text(text, encoding="utf-8")
        tmp.replace(self.path)
        self.last_mtime_ns = self.path.stat().st_mtime_ns
        self.set_status(f"Saved {self.path.name}")

    def poll_reload(self) -> bool:
        """Reload config.json or calibration.yaml if modified externally on disk."""
        updated = False
        if self.path.exists():
            try:
                mtime_ns = self.path.stat().st_mtime_ns
                if mtime_ns != self.last_mtime_ns:
                    raw = json.loads(self.path.read_text(encoding="utf-8"))
                    new_cfg = sanitize_config(raw)
                    self.cfg = new_cfg
                    self.last_mtime_ns = mtime_ns
                    if new_cfg != raw:
                        self.save()
                    self.set_status(f"Reloaded {self.path.name}")
                    updated = True
            except (OSError, json.JSONDecodeError, ValueError) as exc:
                self.set_status(f"config.json error: {exc}", duration_s=3.0)

        if self._reload_calibration(quiet=False):
            updated = True
        return updated


# =============================================================================
# GEOMETRY & LOCALIZATION
# =============================================================================
@dataclass
class LocalizationResult:
    detected_pos_corners: Dict[str, np.ndarray]  # tag key -> (4, 2) image corners
    object_corners_px: Optional[np.ndarray]      # (4, 2) image corners
    object_target_px: Optional[np.ndarray]       # (2,) pixel center
    object_xyz_cm: Optional[np.ndarray]          # (3,) cm
    object_yaw_deg: Optional[float]
    reproj_error_px: Optional[float]
    rvec_cw: Optional[np.ndarray]
    tvec_cw: Optional[np.ndarray]
    homography_img_to_plane: Optional[np.ndarray]
    camera_matrix: np.ndarray
    dist_coeffs: np.ndarray
    processed_frame: Optional[np.ndarray] = None
    calib_source: str = "HFOV"
    undistorted: bool = False

    @property
    def object_xyz_meters(self) -> Optional[np.ndarray]:
        """Convenience conversion (meters) for future AL5D inverse kinematics."""
        if self.object_xyz_cm is None:
            return None
        return self.object_xyz_cm / 100.0


def build_reference_basis(
    tag_xyz_cm: Dict[str, List[float]],
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, Dict[str, np.ndarray]]:
    """
    Build an orthonormal right-handed frame (u_x, u_y, u_z) from the 4 reference
    tag coordinates and return (origin, u_x, u_y, u_z, pts_dict).
    """
    pts = {k: np.asarray(tag_xyz_cm[k], dtype=np.float64) for k in TAG_KEYS}
    p0, p1, p2, p3 = (pts[k] for k in TAG_KEYS)

    v_x = p1 - p0
    if np.linalg.norm(v_x) < 1e-6:
        v_x = p2 - p3
    if np.linalg.norm(v_x) < 1e-6:
        v_x = np.array([1.0, 0.0, 0.0], dtype=np.float64)

    u_x = v_x / np.linalg.norm(v_x)

    # Pick a non-collinear second vector to span the reference plane
    v_y = p3 - p0
    v_y_orth = v_y - np.dot(v_y, u_x) * u_x
    if np.linalg.norm(v_y_orth) < 1e-6:
        v_y = p2 - p0
        v_y_orth = v_y - np.dot(v_y, u_x) * u_x
    if np.linalg.norm(v_y_orth) < 1e-6:
        fallback = np.array([0.0, 1.0, 0.0]) if abs(u_x[1]) < 0.9 else np.array([0.0, 0.0, 1.0])
        v_y_orth = fallback - np.dot(fallback, u_x) * u_x

    u_y = v_y_orth / np.linalg.norm(v_y_orth)
    u_z = np.cross(u_x, u_y)
    u_z /= np.linalg.norm(u_z)
    return p0, u_x, u_y, u_z, pts


def tag_corner_offsets_2d(tag_size_cm: float, reference_corner: str) -> np.ndarray:
    """
    Return (4, 2) offsets (dx, dy) in an upright tag's plane for OpenCV corners
    [0:TL, 1:TR, 2:BR, 3:BL] relative to the chosen reference corner.
    """
    s = float(tag_size_cm)
    base = np.array([
        [0.0, s],   # 0: TL
        [s,   s],   # 1: TR
        [s,   0.0], # 2: BR
        [0.0, 0.0], # 3: BL
    ], dtype=np.float64)
    return base - base[TAG_CORNER_INDEX[reference_corner]]


def camera_intrinsics(
    cfg: dict,
    frame_shape: Tuple[int, ...],
    calib_data: Optional[dict] = None,
) -> Tuple[np.ndarray, np.ndarray, str]:
    """Return (K, dist, source_label) from calibration.yaml or HFOV fallback."""
    h, w = frame_shape[:2]
    if calib_data is None and cfg.get("calibration_file"):
        calib_data = load_calibration_yaml(resolve_calibration_path(cfg))

    if calib_data is not None:
        K = calib_data["camera_matrix"].copy()
        cw, ch = cfg.get("calib_resolution", CALIB_RESOLUTION)
        if w != cw or h != ch:
            K[0, 0] *= w / float(cw)
            K[0, 2] *= w / float(cw)
            K[1, 1] *= h / float(ch)
            K[1, 2] *= h / float(ch)
        dist = calib_data["dist_coeffs"].copy()
        return K, dist, calib_data["name"]

    hfov_rad = np.deg2rad(float(cfg["camera_hfov_deg"]))
    fx = (w / 2.0) / np.tan(hfov_rad / 2.0)
    K = np.array([
        [fx,  0.0, w / 2.0],
        [0.0, fx,  h / 2.0],
        [0.0, 0.0, 1.0],
    ], dtype=np.float64)
    return K, np.zeros(5, dtype=np.float64), "HFOV"


class WorkspaceLocalizer:
    """Detects DICT_6X6_250 reference + object tags and solves object XYZ in cm."""

    def __init__(self) -> None:
        self.dictionary = cv2.aruco.getPredefinedDictionary(ARUCO_DICT_ID)
        params = cv2.aruco.DetectorParameters()
        params.cornerRefinementMethod = cv2.aruco.CORNER_REFINE_APRILTAG
        self.detector = cv2.aruco.ArucoDetector(self.dictionary, params)
        self._undist_cache_key: Optional[tuple] = None
        self._undist_maps: Optional[Tuple[np.ndarray, np.ndarray, np.ndarray]] = None

    def _prepare_frame(
        self, frame: np.ndarray, cfg: dict, calib_data: Optional[dict]
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray, str, bool]:
        """Apply cached lens undistortion when enabled and calibration has distortion."""
        K_raw, dist_raw, calib_src = camera_intrinsics(cfg, frame.shape, calib_data)
        has_dist = bool(np.any(np.abs(dist_raw) > 1e-9))

        if cfg.get("undistort_frame", True) and has_dist:
            h, w = frame.shape[:2]
            key = (w, h, tuple(np.round(K_raw.ravel(), 8)), tuple(np.round(dist_raw.ravel(), 8)))
            if key != self._undist_cache_key or self._undist_maps is None:
                new_K, _ = cv2.getOptimalNewCameraMatrix(K_raw, dist_raw, (w, h), 0.0, (w, h))
                map1, map2 = cv2.initUndistortRectifyMap(
                    K_raw, dist_raw, None, new_K, (w, h), cv2.CV_32FC1
                )
                self._undist_cache_key = key
                self._undist_maps = (new_K, map1, map2)
            new_K, map1, map2 = self._undist_maps
            work_frame = cv2.remap(frame, map1, map2, cv2.INTER_LINEAR)
            return work_frame, new_K, np.zeros(5, dtype=np.float64), calib_src, True

        return frame, K_raw, dist_raw, calib_src, False

    def detect_and_localize(
        self, frame: np.ndarray, cfg: dict, calib_data: Optional[dict] = None
    ) -> LocalizationResult:
        work_frame, K, dist, calib_src, undistorted = self._prepare_frame(frame, cfg, calib_data)
        gray = cv2.cvtColor(work_frame, cv2.COLOR_BGR2GRAY) if work_frame.ndim == 3 else work_frame
        corners_list, ids, _ = self.detector.detectMarkers(gray)
        has_dist = bool(np.any(np.abs(dist) > 1e-9))

        detected_pos: Dict[str, np.ndarray] = {}
        obj_corners_px: Optional[np.ndarray] = None

        if ids is not None:
            flat_ids = np.asarray(ids).reshape(-1)
            for idx, marker_id in enumerate(flat_ids):
                pts = np.asarray(corners_list[idx], dtype=np.float64).reshape(4, 2)
                mid = int(marker_id)
                if str(mid) in TAG_KEYS:
                    detected_pos[str(mid)] = pts
                elif mid == OBJECT_TAG_ID:
                    obj_corners_px = pts

        if len(detected_pos) < 3:
            return LocalizationResult(
                detected_pos_corners=detected_pos,
                object_corners_px=obj_corners_px,
                object_target_px=None,
                object_xyz_cm=None,
                object_yaw_deg=None,
                reproj_error_px=None,
                rvec_cw=None,
                tvec_cw=None,
                homography_img_to_plane=None,
                camera_matrix=K,
                dist_coeffs=dist,
                processed_frame=work_frame,
                calib_source=calib_src,
                undistorted=undistorted,
            )

        origin_pt, u_x, u_y, u_z, pts_3d = build_reference_basis(cfg["tag_xyz_cm"])
        ref_idx = TAG_CORNER_INDEX[REFERENCE_CORNER]

        world_pts: List[np.ndarray] = []
        plane_pts_2d: List[np.ndarray] = []
        img_pts: List[np.ndarray] = []

        if len(detected_pos) == 4:
            # All 4 reference tags visible: use the 4 reference corners directly (works for any 4 XYZ points)
            for key in TAG_KEYS:
                p3 = pts_3d[key]
                world_pts.append(p3)
                delta = p3 - origin_pt
                plane_pts_2d.append([np.dot(delta, u_x), np.dot(delta, u_y)])
                img_pts.append(detected_pos[key][ref_idx])
            img_pts_arr = np.asarray(img_pts, dtype=np.float64)
        else:
            # 3 reference tags visible: expand each tag's 4 corners using hardcoded tag size
            pos_offsets_2d = tag_corner_offsets_2d(POSITIONING_TAG_SIZE_CM, REFERENCE_CORNER)
            for key in TAG_KEYS:
                if key not in detected_pos:
                    continue
                ref_world = pts_3d[key]
                img_pts.append(detected_pos[key])
                for dx, dy in pos_offsets_2d:
                    p3 = ref_world + dx * u_x + dy * u_y
                    world_pts.append(p3)
                    delta = p3 - origin_pt
                    plane_pts_2d.append([np.dot(delta, u_x), np.dot(delta, u_y)])
            img_pts_arr = np.vstack(img_pts).astype(np.float64)

        world_pts_arr = np.asarray(world_pts, dtype=np.float64)
        plane_pts_arr = np.asarray(plane_pts_2d, dtype=np.float64)

        planar_img_pts = (
            cv2.undistortPoints(img_pts_arr.reshape(-1, 1, 2), K, dist, P=K).reshape(-1, 2)
            if has_dist
            else img_pts_arr
        )
        H_img_to_plane, _ = cv2.findHomography(planar_img_pts, plane_pts_arr)

        rvec_cw: Optional[np.ndarray] = None
        tvec_cw: Optional[np.ndarray] = None
        reproj_err: Optional[float] = None

        ok_w, rvecs_w, tvecs_w, _ = cv2.solvePnPGeneric(
            world_pts_arr, img_pts_arr, K, dist, flags=cv2.SOLVEPNP_SQPNP
        )
        if ok_w and len(rvecs_w) > 0:
            best_idx = 0
            for i in range(len(rvecs_w)):
                R_cand, _ = cv2.Rodrigues(rvecs_w[i])
                t_cand = tvecs_w[i].reshape(3)
                cam_pts = (R_cand @ world_pts_arr.T).T + t_cand
                if np.all(cam_pts[:, 2] > 0):
                    best_idx = i
                    break
            rvec_cw = rvecs_w[best_idx].copy()
            tvec_cw = tvecs_w[best_idx].copy()
            rvec_cw, tvec_cw = cv2.solvePnPRefineLM(
                world_pts_arr, img_pts_arr, K, dist, rvec_cw, tvec_cw
            )
            proj_w, _ = cv2.projectPoints(world_pts_arr, rvec_cw, tvec_cw, K, dist)
            reproj_err = float(np.mean(np.linalg.norm(proj_w.reshape(-1, 2) - img_pts_arr, axis=1)))

        obj_xyz_cm: Optional[np.ndarray] = None
        obj_target_px: Optional[np.ndarray] = None
        obj_yaw_deg: Optional[float] = None

        if obj_corners_px is not None:
            if cfg["pose_mode"] == "3d_pnp" and rvec_cw is not None and tvec_cw is not None:
                obj_xyz_cm, obj_yaw_deg, obj_target_px = self._solve_object_3d(
                    obj_corners_px, K, dist, rvec_cw, tvec_cw, u_x, u_y, u_z
                )
            elif H_img_to_plane is not None:
                obj_pts_planar = (
                    cv2.undistortPoints(obj_corners_px.reshape(-1, 1, 2), K, dist, P=K).reshape(4, 2)
                    if has_dist
                    else obj_corners_px
                )
                obj_xyz_cm, obj_yaw_deg, obj_target_px = self._solve_object_planar(
                    obj_pts_planar, H_img_to_plane, origin_pt, u_x, u_y, pts_3d,
                    raw_corners_px=obj_corners_px if has_dist else None,
                )

        return LocalizationResult(
            detected_pos_corners=detected_pos,
            object_corners_px=obj_corners_px,
            object_target_px=obj_target_px,
            object_xyz_cm=obj_xyz_cm,
            object_yaw_deg=obj_yaw_deg,
            reproj_error_px=reproj_err,
            rvec_cw=rvec_cw,
            tvec_cw=tvec_cw,
            homography_img_to_plane=H_img_to_plane,
            camera_matrix=K,
            dist_coeffs=dist,
            processed_frame=work_frame,
            calib_source=calib_src,
            undistorted=undistorted,
        )

    def _solve_object_3d(
        self,
        obj_corners_px: np.ndarray,
        K: np.ndarray,
        dist: np.ndarray,
        rvec_cw: np.ndarray,
        tvec_cw: np.ndarray,
        u_x: np.ndarray,
        u_y: np.ndarray,
        u_z: np.ndarray,
    ) -> Tuple[Optional[np.ndarray], Optional[float], Optional[np.ndarray]]:
        half = float(OBJECT_TAG_SIZE_CM) / 2.0
        obj_local = np.array([
            [-half,  half, 0.0],
            [ half,  half, 0.0],
            [ half, -half, 0.0],
            [-half, -half, 0.0],
        ], dtype=np.float64)

        ok, rvecs_o, tvecs_o, errs_o = cv2.solvePnPGeneric(
            obj_local, obj_corners_px, K, dist, flags=cv2.SOLVEPNP_IPPE_SQUARE
        )
        if not ok or len(rvecs_o) == 0:
            return None, None, None

        R_cw, _ = cv2.Rodrigues(rvec_cw)
        t_cw = tvec_cw.reshape(3)
        ws_normal_cam = R_cw @ u_z

        best_i = 0
        if len(rvecs_o) > 1:
            errs = np.asarray(errs_o).reshape(-1)
            if errs[1] <= max(errs[0] * 3.0, errs[0] + 0.5):
                scores = []
                for i in range(len(rvecs_o)):
                    if tvecs_o[i].reshape(3)[2] <= 0:
                        scores.append(-1e9)
                        continue
                    R_cand, _ = cv2.Rodrigues(rvecs_o[i])
                    scores.append(abs(float(np.dot(R_cand[:, 2], ws_normal_cam))))
                best_i = int(np.argmax(scores))

        R_co, _ = cv2.Rodrigues(rvecs_o[best_i])
        t_co = tvecs_o[best_i].reshape(3)
        pt_world = R_cw.T @ (t_co - t_cw)

        obj_x_world = R_cw.T @ R_co[:, 0]
        yaw_deg = float(np.rad2deg(np.arctan2(np.dot(obj_x_world, u_y), np.dot(obj_x_world, u_x))))

        proj_pt, _ = cv2.projectPoints(np.zeros((1, 3), dtype=np.float64), rvecs_o[best_i], tvecs_o[best_i], K, dist)
        return pt_world, yaw_deg, proj_pt.reshape(2)

    def _solve_object_planar(
        self,
        obj_corners_px: np.ndarray,
        H_img_to_plane: np.ndarray,
        origin_pt: np.ndarray,
        u_x: np.ndarray,
        u_y: np.ndarray,
        pts_3d: Dict[str, np.ndarray],
        raw_corners_px: Optional[np.ndarray] = None,
    ) -> Tuple[np.ndarray, float, np.ndarray]:
        mapped = cv2.perspectiveTransform(
            obj_corners_px.reshape(-1, 1, 2), H_img_to_plane
        ).reshape(4, 2)
        xy_local = mapped.mean(axis=0)

        A_rows = []
        Z_vals = []
        for k in TAG_KEYS:
            d = pts_3d[k] - origin_pt
            A_rows.append([np.dot(d, u_x), np.dot(d, u_y), 1.0])
            Z_vals.append(pts_3d[k][2])
        plane_coef, _, _, _ = np.linalg.lstsq(np.asarray(A_rows), np.asarray(Z_vals), rcond=None)

        pt_world = origin_pt + xy_local[0] * u_x + xy_local[1] * u_y
        pt_world[2] = float(plane_coef[0] * xy_local[0] + plane_coef[1] * xy_local[1] + plane_coef[2])

        vec_x = mapped[1] - mapped[0]
        yaw_deg = float(np.rad2deg(np.arctan2(vec_x[1], vec_x[0])))

        if raw_corners_px is not None:
            target_px = raw_corners_px.mean(axis=0)
        else:
            try:
                H_inv = np.linalg.inv(H_img_to_plane)
                target_px = cv2.perspectiveTransform(xy_local.reshape(1, 1, 2), H_inv).reshape(2)
            except np.linalg.LinAlgError:
                target_px = obj_corners_px.mean(axis=0)
        return pt_world, yaw_deg, target_px


# =============================================================================
# OPENCV CAMERA OVERLAY (clean view — XYZ editing is in Tkinter Config Controls)
# =============================================================================
def draw_overlay(
    frame: np.ndarray,
    cfg: dict,
    result: LocalizationResult,
    status_msg: str,
) -> np.ndarray:
    """Render reference tag markers, object tag position, and live XYZ HUD."""
    base_frame = result.processed_frame if result.processed_frame is not None else frame
    vis = base_frame.copy()
    h, w = vis.shape[:2]
    compact = w < 900
    ref_idx = TAG_CORNER_INDEX[REFERENCE_CORNER]
    tag_font = 0.45 if compact else 0.55

    # 1. Positioning reference tags
    for key in TAG_KEYS:
        if key not in result.detected_pos_corners:
            continue
        pts_i = np.round(result.detected_pos_corners[key]).astype(np.int32)
        cv2.polylines(vis, [pts_i.reshape(-1, 1, 2)], True, (255, 200, 0), 2, cv2.LINE_AA)
        ref_px = (int(pts_i[ref_idx][0]), int(pts_i[ref_idx][1]))
        cv2.circle(vis, ref_px, 5, (0, 0, 255), -1, cv2.LINE_AA)
        cv2.circle(vis, ref_px, 7, (255, 255, 255), 1, cv2.LINE_AA)
        cv2.putText(
            vis, f"Ref {key}", (int(pts_i[0][0]), int(max(16, pts_i[0][1] - 6))),
            cv2.FONT_HERSHEY_SIMPLEX, tag_font, (255, 220, 40), 1 if compact else 2, cv2.LINE_AA,
        )

    # 2. Object tag highlight
    if result.object_corners_px is not None:
        opts = np.round(result.object_corners_px).astype(np.int32)
        color = (0, 255, 0) if result.object_xyz_cm is not None else (0, 165, 255)
        cv2.polylines(vis, [opts.reshape(-1, 1, 2)], True, color, 2 if compact else 3, cv2.LINE_AA)
        if result.object_target_px is not None:
            cx, cy = np.round(result.object_target_px).astype(np.int32)
            cv2.drawMarker(vis, (int(cx), int(cy)), (0, 255, 255), cv2.MARKER_CROSS, 14 if compact else 18, 2, cv2.LINE_AA)
        label = f"OBJ({OBJECT_TAG_ID})"
        if result.object_xyz_cm is not None:
            x, y, z = result.object_xyz_cm
            label += f" [{x:.1f},{y:.1f},{z:.1f}]cm"
        cv2.putText(
            vis, label, (int(opts[0][0]), int(max(16, opts[0][1] - 8))),
            cv2.FONT_HERSHEY_SIMPLEX, tag_font, color, 1 if compact else 2, cv2.LINE_AA,
        )

    # 3. Compact status HUD
    hud_lines: List[Tuple[str, Tuple[int, int, int]]] = []
    n_vis = len(result.detected_pos_corners)
    vis_names = ",".join([k for k in TAG_KEYS if k in result.detected_pos_corners]) or "none"
    pos_color = (80, 255, 120) if n_vis >= 3 else (80, 120, 255)
    undist_txt = "Undist ON" if result.undistorted else "Undist OFF"
    hud_lines.append((
        f"Ref Tags: {n_vis}/4 ({vis_names}) | {cfg['pose_mode']} | {result.calib_source} ({undist_txt})",
        pos_color,
    ))
    hud_lines.append((
        f"Tag Sizes: Pos={POSITIONING_TAG_SIZE_CM:.1f}cm  Obj={OBJECT_TAG_SIZE_CM:.1f}cm  Ref={REFERENCE_CORNER}",
        (225, 225, 225),
    ))
    for k in TAG_KEYS:
        c = cfg["tag_xyz_cm"][k]
        hud_lines.append((f"Tag {k}: [{c[0]:7.2f}, {c[1]:7.2f}, {c[2]:7.2f}] cm", (200, 200, 200)))

    if result.object_xyz_cm is not None:
        x, y, z = result.object_xyz_cm
        hud_lines.append((f"OBJ ({OBJECT_TAG_ID}) XYZ: X={x:.2f}  Y={y:.2f}  Z={z:.2f} cm", (80, 255, 120)))
        hud_lines.append((
            f"  Yaw={result.object_yaw_deg:.1f}deg  AL5D(m)=({x/100:.3f}, {y/100:.3f}, {z/100:.3f})",
            (220, 255, 220),
        ))
    elif result.object_corners_px is not None:
        hud_lines.append((f"OBJ ({OBJECT_TAG_ID}) seen - need >=3 reference tags", (60, 175, 255)))
    else:
        hud_lines.append((f"OBJ ({OBJECT_TAG_ID}): not detected", (170, 170, 170)))

    if status_msg:
        hud_lines.append((f"Status: {status_msg}", (120, 255, 255)))

    font_scale = 0.37 if compact else 0.48
    line_h = 15 if compact else 20
    panel_h = (10 if compact else 16) + line_h * len(hud_lines)
    panel_w = min(w - 16, 405 if compact else 560)
    overlay = vis.copy()
    cv2.rectangle(overlay, (8, 8), (8 + panel_w, 8 + panel_h), (18, 18, 22), -1)
    cv2.addWeighted(overlay, 0.68, vis, 0.32, 0, vis)
    y0 = 20 if compact else 28
    for i, (text, clr) in enumerate(hud_lines):
        cv2.putText(vis, text, (14, y0 + i * line_h), cv2.FONT_HERSHEY_SIMPLEX, font_scale, clr, 1, cv2.LINE_AA)

    footer = "Keys: M:Mode (3D/Planar) | D:Undistort | P:Print | Q:Quit"
    cv2.rectangle(vis, (0, h - 24), (w, h), (18, 18, 22), -1)
    cv2.putText(vis, footer, (10, h - 7), cv2.FONT_HERSHEY_SIMPLEX, 0.38 if compact else 0.44, (210, 210, 210), 1, cv2.LINE_AA)
    return vis


# =============================================================================
# TKINTER NUMERIC CONFIG CONTROLS WINDOW
# =============================================================================
class ConfigControlWindow:
    """Separate Tkinter GUI for entering exact XYZ coordinates for all 4 positioning tags."""

    def __init__(self, manager: ConfigManager) -> None:
        self.manager = manager
        self.closed = False
        self.root = tk.Tk()
        self.root.title("Config Controls")
        self.root.resizable(False, False)
        self.root.protocol("WM_DELETE_WINDOW", self._on_close)

        self.entries: Dict[str, List[ttk.Entry]] = {}
        self.vars: Dict[str, List[tk.StringVar]] = {}
        self.pose_var = tk.StringVar(value=manager.cfg["pose_mode"])
        self.undist_var = tk.BooleanVar(value=manager.cfg["undistort_frame"])
        self.msg_var = tk.StringVar(value="Edit coordinates and click Apply & Save")

        self._build_ui()
        self.sync_from_config(force=True)

    def _build_ui(self) -> None:
        frame = ttk.Frame(self.root, padding=12)
        frame.grid(row=0, column=0, sticky="nsew")

        ttk.Label(
            frame,
            text="Reference Tag Coordinates (cm)",
            font=("Segoe UI", 10, "bold"),
        ).grid(row=0, column=0, columnspan=4, sticky="w", pady=(0, 2))

        ttk.Label(
            frame,
            text=f"Hardcoded Tag Sizes: Pos = {POSITIONING_TAG_SIZE_CM} cm | Obj ({OBJECT_TAG_ID}) = {OBJECT_TAG_SIZE_CM} cm",
            foreground="#555555",
        ).grid(row=1, column=0, columnspan=4, sticky="w", pady=(0, 8))

        headers = ("Tag", "X (cm)", "Y (cm)", "Z (cm)")
        for col, title in enumerate(headers):
            ttk.Label(frame, text=title, font=("Segoe UI", 9, "bold")).grid(
                row=2, column=col, padx=4, pady=(0, 4)
            )

        for r_idx, key in enumerate(TAG_KEYS, start=3):
            ttk.Label(frame, text=f"Tag {key}", width=8).grid(row=r_idx, column=0, padx=4, pady=3, sticky="w")
            row_vars: List[tk.StringVar] = []
            row_entries: List[ttk.Entry] = []
            for axis in range(3):
                var = tk.StringVar()
                ent = ttk.Entry(frame, textvariable=var, width=10, justify="right")
                ent.grid(row=r_idx, column=axis + 1, padx=4, pady=3)
                ent.bind("<Return>", lambda _e: self.apply_and_save())
                row_vars.append(var)
                row_entries.append(ent)
            self.vars[key] = row_vars
            self.entries[key] = row_entries

        opts = ttk.Frame(frame)
        opts.grid(row=7, column=0, columnspan=4, sticky="w", pady=(8, 6))
        ttk.Label(opts, text="Mode:").pack(side="left", padx=(0, 6))
        ttk.Radiobutton(opts, text="3D PnP", value="3d_pnp", variable=self.pose_var, command=self.apply_and_save).pack(side="left", padx=(0, 8))
        ttk.Radiobutton(opts, text="Planar", value="planar", variable=self.pose_var, command=self.apply_and_save).pack(side="left", padx=(0, 12))
        ttk.Checkbutton(opts, text="Undistort", variable=self.undist_var, command=self.apply_and_save).pack(side="left")

        btns = ttk.Frame(frame)
        btns.grid(row=8, column=0, columnspan=4, sticky="ew", pady=(4, 4))
        ttk.Button(btns, text="Apply & Save", command=self.apply_and_save).pack(side="left", padx=(0, 6))
        ttk.Button(btns, text="Reload JSON", command=self.reload_from_disk).pack(side="left")

        self.status_lbl = ttk.Label(frame, textvariable=self.msg_var, foreground="#006633")
        self.status_lbl.grid(row=9, column=0, columnspan=4, sticky="w", pady=(4, 0))

    def _on_close(self) -> None:
        self.closed = True

    def is_editing_entry(self) -> bool:
        try:
            return isinstance(self.root.focus_get(), ttk.Entry)
        except KeyError:
            return False

    def sync_from_config(self, force: bool = False) -> None:
        if self.closed:
            return
        if not force and self.is_editing_entry():
            return
        cfg = self.manager.cfg
        for key in TAG_KEYS:
            coords = cfg["tag_xyz_cm"][key]
            for axis in range(3):
                self.vars[key][axis].set(f"{coords[axis]:.2f}")
        self.pose_var.set(cfg["pose_mode"])
        self.undist_var.set(cfg["undistort_frame"])

    def apply_and_save(self) -> bool:
        new_xyz: Dict[str, List[float]] = {}
        try:
            for key in TAG_KEYS:
                new_xyz[key] = [float(self.vars[key][axis].get().strip()) for axis in range(3)]
        except ValueError:
            self.status_lbl.configure(foreground="#b00020")
            self.msg_var.set("Invalid number — enter numeric cm values.")
            return False

        self.manager.cfg["tag_xyz_cm"] = new_xyz
        self.manager.cfg["pose_mode"] = self.pose_var.get()
        self.manager.cfg["undistort_frame"] = bool(self.undist_var.get())
        self.manager.save()
        self.sync_from_config(force=True)
        self.status_lbl.configure(foreground="#006633")
        self.msg_var.set(f"Saved to {self.manager.path.name}")
        return True

    def reload_from_disk(self) -> None:
        self.manager.last_mtime_ns = 0
        if self.manager.poll_reload():
            self.sync_from_config(force=True)
            self.status_lbl.configure(foreground="#006633")
            self.msg_var.set(f"Reloaded {self.manager.path.name}")

    def update(self) -> None:
        if not self.closed:
            self.root.update_idletasks()
            self.root.update()

    def destroy(self) -> None:
        try:
            self.root.destroy()
        except tk.TclError:
            pass


# =============================================================================
# SYNTHETIC DEMO RENDERER (for --demo preview without a physical webcam)
# =============================================================================
def apply_forward_distortion(
    pinhole_frame: np.ndarray, K: np.ndarray, dist: np.ndarray
) -> np.ndarray:
    """Apply camera distortion (K, dist) to a pinhole-rendered frame for realistic demo testing."""
    if not np.any(np.abs(dist) > 1e-9):
        return pinhole_frame
    h, w = pinhole_frame.shape[:2]
    ys, xs = np.mgrid[0:h, 0:w].astype(np.float32)
    pts = np.stack([xs, ys], axis=-1).reshape(-1, 1, 2)
    src_pts = cv2.undistortPoints(pts, K, dist, P=K).reshape(h, w, 2)
    return cv2.remap(pinhole_frame, src_pts[..., 0], src_pts[..., 1], cv2.INTER_LINEAR, borderValue=(210, 205, 198))


def render_demo_frame(
    cfg: dict,
    t_sec: float,
    hide_tag3: bool = False,
    width: Optional[int] = None,
    height: Optional[int] = None,
    calib_data: Optional[dict] = None,
) -> np.ndarray:
    """Render a synthetic 3D scene using the configured reference tag coordinates."""
    w = int(width or cfg["frame_width"])
    h = int(height or cfg["frame_height"])
    frame = np.full((h, w, 3), (210, 205, 198), dtype=np.uint8)
    K, dist, _ = camera_intrinsics(cfg, (h, w), calib_data)
    zero_dist = np.zeros(5, dtype=np.float64)
    _, u_x, u_y, u_z, pts_3d = build_reference_basis(cfg["tag_xyz_cm"])

    all_pts = np.array(list(pts_3d.values()), dtype=np.float64)
    center = all_pts.mean(axis=0)
    span = max(float(np.ptp(all_pts[:, 0])), float(np.ptp(all_pts[:, 1])), 15.0)
    cam_pos = center - 1.15 * span * u_y + 1.95 * span * u_z
    z_cam = center - cam_pos
    z_cam /= np.linalg.norm(z_cam)
    x_cam = np.cross(z_cam, u_y)
    x_cam /= np.linalg.norm(x_cam)
    y_cam = np.cross(z_cam, x_cam)
    R_cw = np.column_stack([x_cam, y_cam, z_cam]).T
    t_cw = -R_cw @ cam_pos
    rvec_cw, _ = cv2.Rodrigues(R_cw)

    dictionary = cv2.aruco.getPredefinedDictionary(ARUCO_DICT_ID)

    def warp_tag(marker_id: int, tag_pts_3d: np.ndarray) -> None:
        tag_px = 200
        pad = 24
        card = np.full((tag_px + 2 * pad, tag_px + 2 * pad, 3), 255, dtype=np.uint8)
        m = cv2.aruco.generateImageMarker(dictionary, marker_id, tag_px)
        card[pad:pad + tag_px, pad:pad + tag_px] = cv2.cvtColor(m, cv2.COLOR_GRAY2BGR)
        src = np.array([
            [pad - 0.5, pad - 0.5],
            [pad + tag_px - 0.5, pad - 0.5],
            [pad + tag_px - 0.5, pad + tag_px - 0.5],
            [pad - 0.5, pad + tag_px - 0.5],
        ], dtype=np.float32)
        dst, _ = cv2.projectPoints(tag_pts_3d, rvec_cw, t_cw, K, zero_dist)
        dst = dst.reshape(4, 2).astype(np.float32)
        H_warp = cv2.getPerspectiveTransform(src, dst)
        warped = cv2.warpPerspective(card, H_warp, (w, h), borderMode=cv2.BORDER_CONSTANT, borderValue=(0, 0, 0))
        card_mask = np.full(card.shape[:2], 255, dtype=np.uint8)
        warped_mask = cv2.warpPerspective(card_mask, H_warp, (w, h), flags=cv2.INTER_NEAREST)
        frame[warped_mask > 0] = warped[warped_mask > 0]

    pos_off = tag_corner_offsets_2d(POSITIONING_TAG_SIZE_CM, REFERENCE_CORNER)
    for key in TAG_KEYS:
        if hide_tag3 and key == TAG_KEYS[-1]:
            continue
        tag_pts = np.array([pts_3d[key] + dx * u_x + dy * u_y for dx, dy in pos_off])
        warp_tag(int(key), tag_pts)

    # Moving, slightly elevated object tag near the center of the reference tags
    obj_c = center + 0.22 * span * np.cos(t_sec * 0.8) * u_x + 0.22 * span * np.sin(t_sec * 0.8) * u_y + (2.0 + 1.5 * np.sin(t_sec * 1.1)) * u_z
    yaw = 0.4 * np.sin(t_sec * 0.6)
    ox = np.cos(yaw) * u_x + np.sin(yaw) * u_y
    oy = -np.sin(yaw) * u_x + np.cos(yaw) * u_y
    half = OBJECT_TAG_SIZE_CM / 2.0
    obj_pts = np.array([
        obj_c - half * ox + half * oy,
        obj_c + half * ox + half * oy,
        obj_c + half * ox - half * oy,
        obj_c - half * ox - half * oy,
    ])
    warp_tag(OBJECT_TAG_ID, obj_pts)
    return apply_forward_distortion(frame, K, dist)


# =============================================================================
# CAMERA & MAIN LOOP
# =============================================================================
def open_camera(index: int, width: int, height: int) -> cv2.VideoCapture:
    cap = cv2.VideoCapture(index)
    if not cap.isOpened():
        cap = cv2.VideoCapture(index, cv2.CAP_DSHOW)
    if cap.isOpened():
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, width)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, height)
    return cap


def handle_hotkey(
    key: int,
    manager: ConfigManager,
    gui: Optional[ConfigControlWindow],
    result: Optional[LocalizationResult],
    hide_tag3_demo: bool,
) -> Tuple[bool, bool]:
    """Handle OpenCV window view hotkeys. Returns (should_quit, hide_tag3_demo)."""
    if key in (ord("q"), ord("Q"), 27):
        return True, hide_tag3_demo

    ch = chr(key).lower() if 0 <= key < 256 else ""
    if ch == "m":
        manager.cfg["pose_mode"] = "planar" if manager.cfg["pose_mode"] == "3d_pnp" else "3d_pnp"
        manager.save()
        if gui:
            gui.sync_from_config(force=True)
    elif ch == "d":
        manager.cfg["undistort_frame"] = not manager.cfg["undistort_frame"]
        manager.save()
        if gui:
            gui.sync_from_config(force=True)
    elif ch == "t":
        hide_tag3_demo = not hide_tag3_demo
    elif ch == "p":
        print("\n--- Current ArUco Localization ---")
        print(f"Reference Tags (cm): {manager.cfg['tag_xyz_cm']}")
        if result is not None and result.object_xyz_cm is not None:
            x, y, z = result.object_xyz_cm
            print(f"Object Tag ({OBJECT_TAG_ID}): X={x:.3f} cm, Y={y:.3f} cm, Z={z:.3f} cm "
                  f"| AL5D (m): [{x/100:.4f}, {y/100:.4f}, {z/100:.4f}]")
        else:
            print("Object Tag: not localized")
    return False, hide_tag3_demo


def main() -> None:
    parser = argparse.ArgumentParser(description="Single-file ArUco 6x6_250 Workspace Localizer")
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG_PATH, help="Path to config.json")
    parser.add_argument("--camera", type=int, default=None, help="Override camera_index from config.json")
    parser.add_argument("--source", type=str, default=None, help="Optional image/video file instead of webcam")
    parser.add_argument("--demo", action="store_true", help="Run synthetic 3D demo scene (press T to toggle 3 vs 4 tags)")
    args = parser.parse_args()

    manager = ConfigManager(args.config)
    if args.camera is not None:
        manager.cfg["camera_index"] = args.camera
        manager.save()

    localizer = WorkspaceLocalizer()

    is_image = False
    static_frame: Optional[np.ndarray] = None
    cap: Optional[cv2.VideoCapture] = None

    if not args.demo:
        if args.source:
            src = Path(args.source)
            if src.suffix.lower() in (".png", ".jpg", ".jpeg", ".bmp", ".webp"):
                static_frame = cv2.imread(str(src))
                if static_frame is None:
                    raise RuntimeError(f"Could not read image: {src}")
                is_image = True
            else:
                cap = cv2.VideoCapture(str(src))
                if not cap.isOpened():
                    raise RuntimeError(f"Could not open video source: {src}")
        else:
            cap = open_camera(
                manager.cfg["camera_index"],
                manager.cfg["frame_width"],
                manager.cfg["frame_height"],
            )
            if not cap.isOpened():
                raise RuntimeError(
                    f"Could not open camera {manager.cfg['camera_index']}. "
                    "Check camera connection or pass --demo / --source <path>."
                )

    cv2.namedWindow(MAIN_WINDOW, cv2.WINDOW_NORMAL)
    gui = ConfigControlWindow(manager)

    hide_tag3_demo = False
    t0 = time.monotonic()

    try:
        while not gui.closed:
            if manager.poll_reload():
                gui.sync_from_config()

            if args.demo:
                frame = render_demo_frame(
                    manager.cfg, time.monotonic() - t0, hide_tag3=hide_tag3_demo, calib_data=manager.calib_data
                )
            elif is_image:
                frame = static_frame.copy()
            else:
                assert cap is not None
                ok, frame = cap.read()
                if not ok:
                    if args.source:
                        cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
                        continue
                    break

            result = localizer.detect_and_localize(frame, manager.cfg, calib_data=manager.calib_data)
            status = manager.status_message if time.monotonic() < manager.status_until else ""
            vis = draw_overlay(frame, manager.cfg, result, status)
            cv2.imshow(MAIN_WINDOW, vis)

            gui.update()
            key = cv2.waitKey(15) & 0xFF
            if key != 255:
                quit_now, hide_tag3_demo = handle_hotkey(key, manager, gui, result, hide_tag3_demo)
                if quit_now:
                    break
    finally:
        if cap is not None:
            cap.release()
        gui.destroy()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
