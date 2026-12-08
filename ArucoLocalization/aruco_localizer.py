"""
ArUco 6x6_250 Workspace Localizer
=================================
Single-file OpenCV program that detects 4 positioning ArUco tags (DICT_6X6_250)
defining a square workspace (still works when only 3 positioning tags are visible)
and locates an object tag placed inside the region in centimeters (cm).

All geometry, tag sizes, corner-to-corner distance, and XYZ coordinates are
stored in `config.json`, dynamically hot-reloaded on file edits, and adjustable
live via OpenCV controls for future integration with the Lynxmotion AL5D arm.
"""

from __future__ import annotations

import argparse
import copy
import json
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import cv2
import numpy as np
import yaml

# =============================================================================
# EASY CONFIGURATION VARIABLES (defaults written to config.json on first run)
# =============================================================================
ARUCO_DICT_ID = cv2.aruco.DICT_6X6_250

POSITIONING_TAG_SIZE_CM: float = 5.0        # Side length of positioning tags (cm)
OBJECT_TAG_SIZE_CM: float = 5.0             # Side length of the object tag (cm)
CORNER_TO_CORNER_DISTANCE_CM: float = 25.0  # Reference-corner to reference-corner distance (cm)

POSITIONING_TAG_IDS: Dict[str, int] = {
    "BL": 0,  # Bottom-Left corner tag
    "BR": 1,  # Bottom-Right corner tag (+X)
    "TR": 2,  # Top-Right corner tag (+X, +Y)
    "TL": 3,  # Top-Left corner tag (+Y)
}
OBJECT_TAG_ID: int = 4

REFERENCE_CORNER: str = "BL"                # "TL" | "TR" | "BR" | "BL"
OBJECT_TARGET_POINT: str = "center"         # "center" | "reference_corner"

ORIGIN_CORNER: str = "BL"
ORIGIN_XYZ_CM: List[float] = [0.0, 0.0, 0.0]

CAMERA_INDEX: int = 1
CAMERA_HFOV_DEG: float = 65.0
FRAME_WIDTH: int = 640
FRAME_HEIGHT: int = 480
CALIBRATION_FILE: Optional[str] = "calibration.yaml"
CALIB_RESOLUTION: List[int] = [640, 480]
UNDISTORT_FRAME: bool = True
POSE_MODE: str = "3d_pnp"                   # "3d_pnp" | "planar"

DEFAULT_CONFIG_PATH: Path = Path(__file__).resolve().parent / "config.json"

# =============================================================================
# CONSTANTS & HELPERS
# =============================================================================
CORNER_NAMES: Tuple[str, ...] = ("BL", "BR", "TR", "TL")
TAG_CORNER_INDEX: Dict[str, int] = {"TL": 0, "TR": 1, "BR": 2, "BL": 3}

MAIN_WINDOW = "ArUco 6x6_250 Workspace"
CTRL_WINDOW = "Config Controls"


def compute_square_corners_cm(
    distance_cm: float,
    origin_xyz_cm: List[float],
    origin_corner: str = "BL",
) -> Dict[str, List[float]]:
    """Compute [X, Y, Z] coordinates (cm) for all 4 corners of the square."""
    if origin_corner not in CORNER_NAMES:
        raise ValueError(f"origin_corner must be one of {CORNER_NAMES}")
    d = float(distance_cm)
    base = {
        "BL": np.array([0.0, 0.0, 0.0]),
        "BR": np.array([d, 0.0, 0.0]),
        "TR": np.array([d, d, 0.0]),
        "TL": np.array([0.0, d, 0.0]),
    }
    anchor = base[origin_corner]
    origin = np.asarray(origin_xyz_cm, dtype=float).reshape(3)
    return {
        name: [round(float(v), 4) for v in (pt - anchor + origin)]
        for name, pt in base.items()
    }


def default_config_dict() -> dict:
    """Build the default configuration dictionary from top-of-file variables."""
    return {
        "camera_index": CAMERA_INDEX,
        "camera_hfov_deg": CAMERA_HFOV_DEG,
        "frame_width": FRAME_WIDTH,
        "frame_height": FRAME_HEIGHT,
        "calibration_file": CALIBRATION_FILE,
        "calib_resolution": list(CALIB_RESOLUTION),
        "undistort_frame": UNDISTORT_FRAME,
        "positioning_tag_size_cm": POSITIONING_TAG_SIZE_CM,
        "object_tag_size_cm": OBJECT_TAG_SIZE_CM,
        "corner_to_corner_distance_cm": CORNER_TO_CORNER_DISTANCE_CM,
        "positioning_tag_ids": dict(POSITIONING_TAG_IDS),
        "object_tag_id": OBJECT_TAG_ID,
        "reference_corner": REFERENCE_CORNER,
        "object_target_point": OBJECT_TARGET_POINT,
        "pose_mode": POSE_MODE,
        "auto_square_coords": True,
        "origin_corner": ORIGIN_CORNER,
        "origin_xyz_cm": list(ORIGIN_XYZ_CM),
        "corner_xyz_cm": compute_square_corners_cm(
            CORNER_TO_CORNER_DISTANCE_CM, ORIGIN_XYZ_CM, ORIGIN_CORNER
        ),
        "camera_matrix": None,
        "dist_coeffs": None,
    }


def sanitize_config(raw: dict, previous: Optional[dict] = None) -> dict:
    """Validate and synchronize configuration fields and derived corner XYZs."""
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
    calib_res = cfg.get("calib_resolution") or [640, 480]
    cfg["calib_resolution"] = [max(1, int(calib_res[0])), max(1, int(calib_res[1]))]
    cfg["undistort_frame"] = bool(cfg["undistort_frame"])
    cfg["positioning_tag_size_cm"] = max(0.2, float(cfg["positioning_tag_size_cm"]))
    cfg["object_tag_size_cm"] = max(0.2, float(cfg["object_tag_size_cm"]))
    cfg["corner_to_corner_distance_cm"] = max(0.5, float(cfg["corner_to_corner_distance_cm"]))

    ids = cfg["positioning_tag_ids"]
    cfg["positioning_tag_ids"] = {k: int(ids[k]) for k in CORNER_NAMES}
    cfg["object_tag_id"] = int(cfg["object_tag_id"])
    all_ids = list(cfg["positioning_tag_ids"].values()) + [cfg["object_tag_id"]]
    if len(set(all_ids)) != len(all_ids):
        raise ValueError("Positioning tag IDs and object tag ID must all be unique.")

    if cfg["reference_corner"] not in TAG_CORNER_INDEX:
        raise ValueError(f"reference_corner must be one of {tuple(TAG_CORNER_INDEX)}")
    if cfg["object_target_point"] not in ("center", "reference_corner"):
        raise ValueError("object_target_point must be 'center' or 'reference_corner'")
    if cfg["pose_mode"] not in ("3d_pnp", "planar"):
        raise ValueError("pose_mode must be '3d_pnp' or 'planar'")
    if cfg["origin_corner"] not in CORNER_NAMES:
        raise ValueError(f"origin_corner must be one of {CORNER_NAMES}")

    cfg["origin_xyz_cm"] = [round(float(v), 4) for v in cfg["origin_xyz_cm"][:3]]
    while len(cfg["origin_xyz_cm"]) < 3:
        cfg["origin_xyz_cm"].append(0.0)

    cfg["auto_square_coords"] = bool(cfg["auto_square_coords"])
    cfg["corner_xyz_cm"] = {
        k: [round(float(v), 4) for v in cfg["corner_xyz_cm"][k][:3]]
        for k in CORNER_NAMES
    }

    # If the user manually edited corner_xyz_cm in config.json while keeping
    # distance/origin unchanged, preserve their custom XYZ coordinates.
    if previous is not None and cfg["auto_square_coords"]:
        corners_changed = cfg["corner_xyz_cm"] != previous["corner_xyz_cm"]
        square_params_unchanged = (
            cfg["corner_to_corner_distance_cm"] == previous["corner_to_corner_distance_cm"]
            and cfg["origin_xyz_cm"] == previous["origin_xyz_cm"]
            and cfg["origin_corner"] == previous["origin_corner"]
            and previous["auto_square_coords"]
        )
        if corners_changed and square_params_unchanged:
            cfg["auto_square_coords"] = False

    if cfg["auto_square_coords"]:
        cfg["corner_xyz_cm"] = compute_square_corners_cm(
            cfg["corner_to_corner_distance_cm"],
            cfg["origin_xyz_cm"],
            cfg["origin_corner"],
        )

    return cfg


def resolve_calibration_path(cfg: dict, config_path: Path = DEFAULT_CONFIG_PATH) -> Optional[Path]:
    """Resolve calibration_file relative to config.json (or script directory)."""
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
        self.dirty: bool = False
        self.last_edit_time: float = 0.0
        self.status_message: str = ""
        self.status_until: float = 0.0

        if not self.path.exists():
            self.cfg = sanitize_config(default_config_dict())
            self.save(force=True)
        else:
            raw = json.loads(self.path.read_text(encoding="utf-8"))
            self.cfg = sanitize_config(raw)
            self.last_mtime_ns = self.path.stat().st_mtime_ns
            # Rewrite normalized defaults if new keys were added
            if self.cfg != raw:
                self.save(force=True)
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

    def mark_dirty(self) -> None:
        self.dirty = True
        self.last_edit_time = time.monotonic()

    def save(self, force: bool = False) -> bool:
        if not force and not self.dirty:
            return False
        self.cfg = sanitize_config(self.cfg)
        text = json.dumps(self.cfg, indent=2) + "\n"
        tmp = self.path.with_suffix(".json.tmp")
        tmp.write_text(text, encoding="utf-8")
        tmp.replace(self.path)
        self.last_mtime_ns = self.path.stat().st_mtime_ns
        self.dirty = False
        self.set_status(f"Saved {self.path.name}")
        return True

    def maybe_autosave(self, debounce_s: float = 0.25) -> bool:
        if self.dirty and (time.monotonic() - self.last_edit_time) >= debounce_s:
            return self.save(force=True)
        return False

    def poll_reload(self) -> bool:
        """Reload config.json or calibration.yaml if modified on disk."""
        updated = False
        if not self.dirty and self.path.exists():
            try:
                mtime_ns = self.path.stat().st_mtime_ns
                if mtime_ns != self.last_mtime_ns:
                    raw = json.loads(self.path.read_text(encoding="utf-8"))
                    new_cfg = sanitize_config(raw, previous=self.cfg)
                    self.cfg = new_cfg
                    self.last_mtime_ns = mtime_ns
                    if new_cfg != raw:
                        self.save(force=True)
                    self.set_status(f"Reloaded {self.path.name}")
                    updated = True
            except (OSError, json.JSONDecodeError, ValueError) as exc:
                self.set_status(f"config.json error: {exc}", duration_s=3.0)

        if self._reload_calibration(quiet=False):
            updated = True
        return updated


# =============================================================================
# WORKSPACE GEOMETRY & LOCALIZATION
# =============================================================================
@dataclass
class LocalizationResult:
    detected_pos_corners: Dict[str, np.ndarray]  # name -> (4, 2) image corners
    object_corners_px: Optional[np.ndarray]      # (4, 2) image corners
    object_target_px: Optional[np.ndarray]       # (2,) pixel location
    object_xyz_cm: Optional[np.ndarray]          # (3,) cm
    object_uv: Optional[Tuple[float, float]]     # normalized square coords
    in_square: Optional[bool]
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


def build_workspace_basis(
    corner_xyz_cm: Dict[str, List[float]],
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """
    Build an orthonormal right-handed frame (u_x, u_y, u_z) for the workspace
    and return (origin_bl, u_x, u_y, u_z, corners_3d_dict).
    """
    pts = {k: np.asarray(corner_xyz_cm[k], dtype=np.float64) for k in CORNER_NAMES}
    w_bl, w_br, w_tr, w_tl = pts["BL"], pts["BR"], pts["TR"], pts["TL"]

    v_x = w_br - w_bl
    if np.linalg.norm(v_x) < 1e-6:
        v_x = w_tr - w_tl
    v_y = w_tl - w_bl
    if np.linalg.norm(v_y) < 1e-6:
        v_y = w_tr - w_br

    u_x = v_x / np.linalg.norm(v_x)
    v_y_orth = v_y - np.dot(v_y, u_x) * u_x
    u_y = v_y_orth / np.linalg.norm(v_y_orth)
    u_z = np.cross(u_x, u_y)
    u_z /= np.linalg.norm(u_z)
    return w_bl, u_x, u_y, u_z, pts


def tag_corner_offsets_2d(tag_size_cm: float, reference_corner: str) -> np.ndarray:
    """
    Return (4, 2) offsets (dx, dy) in the tag's upright plane for OpenCV corners
    [0:TL, 1:TR, 2:BR, 3:BL] relative to the chosen reference corner.
    """
    s = float(tag_size_cm)
    base = np.array([
        [0.0, s],   # 0: TL
        [s,   s],   # 1: TR
        [s,   0.0], # 2: BR
        [0.0, 0.0], # 3: BL
    ], dtype=np.float64)
    ref_xy = base[TAG_CORNER_INDEX[reference_corner]]
    return base - ref_xy


def camera_intrinsics(
    cfg: dict,
    frame_shape: Tuple[int, ...],
    calib_data: Optional[dict] = None,
) -> Tuple[np.ndarray, np.ndarray, str]:
    """
    Return (K, dist, source_label) using:
    1) explicit camera_matrix/dist_coeffs in config.json,
    2) calibration.yaml (auto-scaled if frame size differs from calib_resolution), or
    3) fallback pinhole estimate from camera_hfov_deg.
    """
    h, w = frame_shape[:2]
    if calib_data is None and cfg.get("calibration_file"):
        calib_data = load_calibration_yaml(resolve_calibration_path(cfg))

    source_label = "HFOV"
    if cfg.get("camera_matrix") is not None:
        K = np.asarray(cfg["camera_matrix"], dtype=np.float64).reshape(3, 3).copy()
        source_label = "config.json"
    elif calib_data is not None:
        K = calib_data["camera_matrix"].copy()
        cw, ch = cfg.get("calib_resolution", [640, 480])
        if w != cw or h != ch:
            K[0, 0] *= w / float(cw)
            K[0, 2] *= w / float(cw)
            K[1, 1] *= h / float(ch)
            K[1, 2] *= h / float(ch)
        source_label = calib_data["name"]
    else:
        hfov_rad = np.deg2rad(float(cfg["camera_hfov_deg"]))
        fx = (w / 2.0) / np.tan(hfov_rad / 2.0)
        K = np.array([
            [fx,  0.0, w / 2.0],
            [0.0, fx,  h / 2.0],
            [0.0, 0.0, 1.0],
        ], dtype=np.float64)

    if cfg.get("dist_coeffs") is not None:
        dist = np.asarray(cfg["dist_coeffs"], dtype=np.float64).ravel().copy()
    elif calib_data is not None and cfg.get("camera_matrix") is None:
        dist = calib_data["dist_coeffs"].copy()
    else:
        dist = np.zeros(5, dtype=np.float64)

    return K, dist, source_label


def compute_square_uv(
    point_world_cm: np.ndarray,
    corners_3d: Dict[str, np.ndarray],
    u_x: np.ndarray,
    u_y: np.ndarray,
) -> Tuple[float, float]:
    """Compute normalized (u, v) coordinates inside the square spanned by BL->BR and BL->TL."""
    w_bl = corners_3d["BL"]
    e_x = corners_3d["BR"] - w_bl
    e_y = corners_3d["TL"] - w_bl
    delta = point_world_cm - w_bl

    A = np.array([
        [np.dot(e_x, u_x), np.dot(e_y, u_x)],
        [np.dot(e_x, u_y), np.dot(e_y, u_y)],
    ], dtype=np.float64)
    b = np.array([np.dot(delta, u_x), np.dot(delta, u_y)], dtype=np.float64)
    uv = np.linalg.solve(A, b)
    return float(uv[0]), float(uv[1])


class WorkspaceLocalizer:
    """Detects DICT_6X6_250 positioning + object tags and solves object XYZ in cm."""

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

        id_to_pos_name = {int(v): k for k, v in cfg["positioning_tag_ids"].items()}
        obj_id = int(cfg["object_tag_id"])

        detected_pos: Dict[str, np.ndarray] = {}
        obj_corners_px: Optional[np.ndarray] = None

        if ids is not None:
            flat_ids = np.asarray(ids).reshape(-1)
            for idx, marker_id in enumerate(flat_ids):
                pts = np.asarray(corners_list[idx], dtype=np.float64).reshape(4, 2)
                mid = int(marker_id)
                if mid in id_to_pos_name:
                    detected_pos[id_to_pos_name[mid]] = pts
                elif mid == obj_id:
                    obj_corners_px = pts

        if len(detected_pos) < 3:
            return LocalizationResult(
                detected_pos_corners=detected_pos,
                object_corners_px=obj_corners_px,
                object_target_px=None,
                object_xyz_cm=None,
                object_uv=None,
                in_square=None,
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

        w_bl, u_x, u_y, u_z, corners_3d = build_workspace_basis(cfg["corner_xyz_cm"])
        pos_offsets_2d = tag_corner_offsets_2d(
            cfg["positioning_tag_size_cm"], cfg["reference_corner"]
        )

        world_pts: List[np.ndarray] = []
        plane_pts_2d: List[np.ndarray] = []
        img_pts: List[np.ndarray] = []

        for name in CORNER_NAMES:
            if name not in detected_pos:
                continue
            ref_world = corners_3d[name]
            img_pts.append(detected_pos[name])
            for dx, dy in pos_offsets_2d:
                p3 = ref_world + dx * u_x + dy * u_y
                world_pts.append(p3)
                delta = p3 - w_bl
                plane_pts_2d.append([np.dot(delta, u_x), np.dot(delta, u_y)])

        world_pts_arr = np.asarray(world_pts, dtype=np.float64)
        plane_pts_arr = np.asarray(plane_pts_2d, dtype=np.float64)
        img_pts_arr = np.vstack(img_pts).astype(np.float64)

        # Planar homography always operates on distortion-free pinhole coordinates
        planar_img_pts = (
            cv2.undistortPoints(img_pts_arr.reshape(-1, 1, 2), K, dist, P=K).reshape(-1, 2)
            if has_dist
            else img_pts_arr
        )
        H_img_to_plane, _ = cv2.findHomography(planar_img_pts, plane_pts_arr)

        # 3D workspace pose (world cm -> camera cm) via SQPNP + LM refinement
        rvec_cw: Optional[np.ndarray] = None
        tvec_cw: Optional[np.ndarray] = None
        reproj_err: Optional[float] = None

        ok_w, rvecs_w, tvecs_w, errs_w = cv2.solvePnPGeneric(
            world_pts_arr, img_pts_arr, K, dist, flags=cv2.SOLVEPNP_SQPNP
        )
        if ok_w and len(rvecs_w) > 0:
            # Prefer a solution in front of the camera whose plane normal faces the camera
            best_idx = 0
            for i in range(len(rvecs_w)):
                R_cand, _ = cv2.Rodrigues(rvecs_w[i])
                t_cand = tvecs_w[i].reshape(3)
                centroid_cam = R_cand @ world_pts_arr.mean(axis=0) + t_cand
                normal_cam = R_cand @ u_z
                if centroid_cam[2] > 0 and normal_cam[2] < 0:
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
        obj_uv: Optional[Tuple[float, float]] = None
        in_square: Optional[bool] = None
        obj_yaw_deg: Optional[float] = None

        if obj_corners_px is not None:
            if cfg["pose_mode"] == "3d_pnp" and rvec_cw is not None and tvec_cw is not None:
                obj_xyz_cm, obj_yaw_deg, obj_target_px = self._solve_object_3d(
                    obj_corners_px, cfg, K, dist, rvec_cw, tvec_cw, u_x, u_y, u_z
                )
            elif H_img_to_plane is not None:
                obj_pts_planar = (
                    cv2.undistortPoints(obj_corners_px.reshape(-1, 1, 2), K, dist, P=K).reshape(4, 2)
                    if has_dist
                    else obj_corners_px
                )
                obj_xyz_cm, obj_yaw_deg, obj_target_px = self._solve_object_planar(
                    obj_pts_planar, cfg, H_img_to_plane, w_bl, u_x, u_y, corners_3d,
                    raw_corners_px=obj_corners_px if has_dist else None,
                )

            if obj_xyz_cm is not None:
                obj_uv = compute_square_uv(obj_xyz_cm, corners_3d, u_x, u_y)
                in_square = (0.0 <= obj_uv[0] <= 1.0) and (0.0 <= obj_uv[1] <= 1.0)

        return LocalizationResult(
            detected_pos_corners=detected_pos,
            object_corners_px=obj_corners_px,
            object_target_px=obj_target_px,
            object_xyz_cm=obj_xyz_cm,
            object_uv=obj_uv,
            in_square=in_square,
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
        cfg: dict,
        K: np.ndarray,
        dist: np.ndarray,
        rvec_cw: np.ndarray,
        tvec_cw: np.ndarray,
        u_x: np.ndarray,
        u_y: np.ndarray,
        u_z: np.ndarray,
    ) -> Tuple[Optional[np.ndarray], Optional[float], Optional[np.ndarray]]:
        half = float(cfg["object_tag_size_cm"]) / 2.0
        obj_local = np.array([
            [-half,  half, 0.0],  # 0: TL
            [ half,  half, 0.0],  # 1: TR
            [ half, -half, 0.0],  # 2: BR
            [-half, -half, 0.0],  # 3: BL
        ], dtype=np.float64)

        ok, rvecs_o, tvecs_o, errs_o = cv2.solvePnPGeneric(
            obj_local, obj_corners_px, K, dist, flags=cv2.SOLVEPNP_IPPE_SQUARE
        )
        if not ok or len(rvecs_o) == 0:
            return None, None, None

        R_cw, _ = cv2.Rodrigues(rvec_cw)
        t_cw = tvec_cw.reshape(3)
        ws_normal_cam = R_cw @ u_z

        # Pick IPPE branch consistent with workspace surface orientation when errors are close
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
                    scores.append(float(np.dot(R_cand[:, 2], ws_normal_cam)))
                best_i = int(np.argmax(scores))

        R_co, _ = cv2.Rodrigues(rvecs_o[best_i])
        t_co = tvecs_o[best_i].reshape(3)

        if cfg["object_target_point"] == "reference_corner":
            local_pt = obj_local[TAG_CORNER_INDEX[cfg["reference_corner"]]]
        else:
            local_pt = np.zeros(3, dtype=np.float64)

        pt_cam = R_co @ local_pt + t_co
        pt_world = R_cw.T @ (pt_cam - t_cw)

        # Yaw of object tag +X axis in the workspace (u_x, u_y) plane
        obj_x_world = R_cw.T @ R_co[:, 0]
        yaw_deg = float(np.rad2deg(np.arctan2(np.dot(obj_x_world, u_y), np.dot(obj_x_world, u_x))))

        proj_pt, _ = cv2.projectPoints(local_pt.reshape(1, 3), rvecs_o[best_i], tvecs_o[best_i], K, dist)
        target_px = proj_pt.reshape(2)
        return pt_world, yaw_deg, target_px

    def _solve_object_planar(
        self,
        obj_corners_px: np.ndarray,
        cfg: dict,
        H_img_to_plane: np.ndarray,
        w_bl: np.ndarray,
        u_x: np.ndarray,
        u_y: np.ndarray,
        corners_3d: Dict[str, np.ndarray],
        raw_corners_px: Optional[np.ndarray] = None,
    ) -> Tuple[np.ndarray, float, np.ndarray]:
        mapped = cv2.perspectiveTransform(
            obj_corners_px.reshape(-1, 1, 2), H_img_to_plane
        ).reshape(4, 2)

        if cfg["object_target_point"] == "reference_corner":
            xy_local = mapped[TAG_CORNER_INDEX[cfg["reference_corner"]]]
        else:
            # Average the 4 homography-rectified corners to avoid perspective center bias
            xy_local = mapped.mean(axis=0)

        # Fit plane Z(x, y) across the 4 configured corner_xyz_cm points
        A_rows = []
        Z_vals = []
        for k in CORNER_NAMES:
            d = corners_3d[k] - w_bl
            A_rows.append([np.dot(d, u_x), np.dot(d, u_y), 1.0])
            Z_vals.append(corners_3d[k][2])
        plane_coef, _, _, _ = np.linalg.lstsq(np.asarray(A_rows), np.asarray(Z_vals), rcond=None)

        pt_world = w_bl + xy_local[0] * u_x + xy_local[1] * u_y
        pt_world[2] = float(plane_coef[0] * xy_local[0] + plane_coef[1] * xy_local[1] + plane_coef[2])

        vec_x = mapped[1] - mapped[0]  # TL -> TR along tag +X
        yaw_deg = float(np.rad2deg(np.arctan2(vec_x[1], vec_x[0])))

        display_corners = raw_corners_px if raw_corners_px is not None else obj_corners_px
        if cfg["object_target_point"] == "reference_corner":
            target_px = display_corners[TAG_CORNER_INDEX[cfg["reference_corner"]]]
        elif raw_corners_px is not None:
            target_px = display_corners.mean(axis=0)
        else:
            try:
                H_inv = np.linalg.inv(H_img_to_plane)
                target_px = cv2.perspectiveTransform(
                    xy_local.reshape(1, 1, 2), H_inv
                ).reshape(2)
            except np.linalg.LinAlgError:
                target_px = display_corners.mean(axis=0)
        return pt_world, yaw_deg, target_px


# =============================================================================
# DRAWING / VISUALIZATION
# =============================================================================
def project_world_points(
    pts_3d: np.ndarray,
    result: LocalizationResult,
    w_bl: np.ndarray,
    u_x: np.ndarray,
    u_y: np.ndarray,
) -> Optional[np.ndarray]:
    """Project 3D world points (cm) into 2D image pixels using PnP or planar Homography."""
    pts_3d = np.asarray(pts_3d, dtype=np.float64).reshape(-1, 3)
    if result.rvec_cw is not None and result.tvec_cw is not None:
        proj, _ = cv2.projectPoints(
            pts_3d, result.rvec_cw, result.tvec_cw, result.camera_matrix, result.dist_coeffs
        )
        return proj.reshape(-1, 2)
    if result.homography_img_to_plane is not None:
        try:
            H_inv = np.linalg.inv(result.homography_img_to_plane)
        except np.linalg.LinAlgError:
            return None
        local_2d = np.array(
            [[np.dot(p - w_bl, u_x), np.dot(p - w_bl, u_y)] for p in pts_3d], dtype=np.float64
        )
        proj = cv2.perspectiveTransform(local_2d.reshape(-1, 1, 2), H_inv)
        return proj.reshape(-1, 2)
    return None


def draw_overlay(
    frame: np.ndarray,
    cfg: dict,
    result: LocalizationResult,
    selected_target: str,
    step_cm: float,
    status_msg: str,
) -> np.ndarray:
    """Render square boundary, tag detections, axes, and live XYZ HUD."""
    base_frame = result.processed_frame if result.processed_frame is not None else frame
    vis = base_frame.copy()
    h, w = vis.shape[:2]
    compact = w < 900
    ref_idx = TAG_CORNER_INDEX[cfg["reference_corner"]]

    # 1. Projected square workspace boundary & subtle grid (even when 1 tag is occluded)
    if len(result.detected_pos_corners) >= 3:
        w_bl, u_x, u_y, u_z, corners_3d = build_workspace_basis(cfg["corner_xyz_cm"])
        sq_3d = np.array([corners_3d[k] for k in CORNER_NAMES], dtype=np.float64)
        sq_px = project_world_points(sq_3d, result, w_bl, u_x, u_y)
        if sq_px is not None:
            pts_i = np.round(sq_px).astype(np.int32).reshape(-1, 1, 2)
            cv2.polylines(vis, [pts_i], True, (0, 220, 120), 2, cv2.LINE_AA)

            # 4x4 internal grid lines
            for t in (0.25, 0.5, 0.75):
                g1 = corners_3d["BL"] + t * (corners_3d["BR"] - corners_3d["BL"])
                g2 = corners_3d["TL"] + t * (corners_3d["TR"] - corners_3d["TL"])
                g3 = corners_3d["BL"] + t * (corners_3d["TL"] - corners_3d["BL"])
                g4 = corners_3d["BR"] + t * (corners_3d["TR"] - corners_3d["BR"])
                gpx = project_world_points(np.array([g1, g2, g3, g4]), result, w_bl, u_x, u_y)
                if gpx is not None:
                    gp = np.round(gpx).astype(np.int32)
                    cv2.line(vis, tuple(gp[0]), tuple(gp[1]), (0, 130, 75), 1, cv2.LINE_AA)
                    cv2.line(vis, tuple(gp[2]), tuple(gp[3]), (0, 130, 75), 1, cv2.LINE_AA)

            # Draw X, Y, Z axes at origin corner (length = 6 cm)
            if result.rvec_cw is not None and result.tvec_cw is not None:
                o_pt = corners_3d[cfg["origin_corner"]]
                ax_len = min(6.0, cfg["corner_to_corner_distance_cm"] * 0.4)
                ax_pts = np.array([o_pt, o_pt + ax_len * u_x, o_pt + ax_len * u_y, o_pt + ax_len * u_z])
                ax_px = project_world_points(ax_pts, result, w_bl, u_x, u_y)
                if ax_px is not None:
                    ap = np.round(ax_px).astype(np.int32)
                    cv2.line(vis, tuple(ap[0]), tuple(ap[1]), (0, 0, 255), 2, cv2.LINE_AA)   # X: Red
                    cv2.line(vis, tuple(ap[0]), tuple(ap[2]), (0, 255, 0), 2, cv2.LINE_AA)   # Y: Green
                    cv2.line(vis, tuple(ap[0]), tuple(ap[3]), (255, 120, 0), 2, cv2.LINE_AA) # Z: Blue

    # 2. Detected positioning corner tags
    tag_font = 0.45 if compact else 0.55
    for name in CORNER_NAMES:
        if name not in result.detected_pos_corners:
            continue
        pts = result.detected_pos_corners[name]
        pts_i = np.round(pts).astype(np.int32)
        cv2.polylines(vis, [pts_i.reshape(-1, 1, 2)], True, (255, 200, 0), 2, cv2.LINE_AA)
        ref_px = (int(pts_i[ref_idx][0]), int(pts_i[ref_idx][1]))
        cv2.circle(vis, ref_px, 5, (0, 0, 255), -1, cv2.LINE_AA)
        cv2.circle(vis, ref_px, 7, (255, 255, 255), 1, cv2.LINE_AA)
        tag_id = cfg["positioning_tag_ids"][name]
        cv2.putText(
            vis, f"{name}({tag_id})", (int(pts_i[0][0]), int(max(16, pts_i[0][1] - 6))),
            cv2.FONT_HERSHEY_SIMPLEX, tag_font, (255, 220, 40), 2 if not compact else 1, cv2.LINE_AA,
        )

    # 3. Object tag highlight
    if result.object_corners_px is not None:
        opts = np.round(result.object_corners_px).astype(np.int32)
        color = (0, 255, 0) if result.in_square else (0, 165, 255)
        cv2.polylines(vis, [opts.reshape(-1, 1, 2)], True, color, 2 if compact else 3, cv2.LINE_AA)
        if result.object_target_px is not None:
            cx, cy = np.round(result.object_target_px).astype(np.int32)
            cv2.drawMarker(vis, (int(cx), int(cy)), (0, 255, 255), cv2.MARKER_CROSS, 14 if compact else 18, 2, cv2.LINE_AA)
        label = f"OBJ({cfg['object_tag_id']})"
        if result.object_xyz_cm is not None:
            x, y, z = result.object_xyz_cm
            label += f" [{x:.1f},{y:.1f},{z:.1f}]cm"
        cv2.putText(
            vis, label, (int(opts[0][0]), int(max(16, opts[0][1] - 8))),
            cv2.FONT_HERSHEY_SIMPLEX, tag_font, color, 2 if not compact else 1, cv2.LINE_AA,
        )

    # 4. HUD Panel (auto-scales for 640x480 and 1280x720+)
    hud_lines: List[Tuple[str, Tuple[int, int, int]]] = []
    n_vis = len(result.detected_pos_corners)
    vis_names = ",".join([k for k in CORNER_NAMES if k in result.detected_pos_corners]) or "none"
    pos_color = (80, 255, 120) if n_vis >= 3 else (80, 120, 255)
    undist_txt = "Undist ON" if result.undistorted else "Undist OFF"
    hud_lines.append((
        f"Pos: {n_vis}/4 ({vis_names}) | {cfg['pose_mode']} | {result.calib_source} ({undist_txt})",
        pos_color,
    ))
    hud_lines.append((
        f"PosTag:{cfg['positioning_tag_size_cm']:.1f}cm  ObjTag:{cfg['object_tag_size_cm']:.1f}cm  "
        f"Dist:{cfg['corner_to_corner_distance_cm']:.1f}cm  Ref:{cfg['reference_corner']}",
        (235, 235, 235),
    ))
    auto_str = "AUTO" if cfg["auto_square_coords"] else "CUSTOM"
    hud_lines.append((
        f"Edit [{selected_target}] ({auto_str}, step {step_cm:.1f}cm) Orig({cfg['origin_corner']}):{cfg['origin_xyz_cm']}",
        (180, 225, 255),
    ))
    for k in CORNER_NAMES:
        c = cfg["corner_xyz_cm"][k]
        mark = ">" if selected_target == k else " "
        clr = (80, 255, 255) if selected_target == k else (200, 200, 200)
        hud_lines.append((f"{mark}{k}({cfg['positioning_tag_ids'][k]}): [{c[0]:6.2f}, {c[1]:6.2f}, {c[2]:6.2f}] cm", clr))

    if result.object_xyz_cm is not None:
        x, y, z = result.object_xyz_cm
        u, v = result.object_uv
        bounds_txt = "IN SQUARE" if result.in_square else "OUTSIDE"
        b_clr = (80, 255, 120) if result.in_square else (60, 175, 255)
        hud_lines.append((
            f"OBJ({cfg['object_tag_id']}) XYZ: X={x:.2f} Y={y:.2f} Z={z:.2f} cm [{bounds_txt}]",
            b_clr,
        ))
        hud_lines.append((
            f"  UV=({u:.2f},{v:.2f}) Yaw={result.object_yaw_deg:.1f}deg AL5D(m)=({x/100:.3f},{y/100:.3f},{z/100:.3f})",
            (220, 255, 220),
        ))
    elif result.object_corners_px is not None:
        hud_lines.append(("OBJ detected - need >=3 positioning tags", (60, 175, 255)))
    else:
        hud_lines.append((f"OBJ ({cfg['object_tag_id']}): not detected", (170, 170, 170)))

    if status_msg:
        hud_lines.append((f"Status: {status_msg}", (120, 255, 255)))

    font_scale = 0.36 if compact else 0.47
    line_h = 14 if compact else 20
    panel_h = (10 if compact else 18) + line_h * len(hud_lines)
    panel_w = min(w - 16, 415 if compact else 610)
    overlay = vis.copy()
    cv2.rectangle(overlay, (8, 8), (8 + panel_w, 8 + panel_h), (18, 18, 22), -1)
    cv2.addWeighted(overlay, 0.68, vis, 0.32, 0, vis)
    y0 = 20 if compact else 28
    for i, (text, clr) in enumerate(hud_lines):
        cv2.putText(vis, text, (14, y0 + i * line_h), cv2.FONT_HERSHEY_SIMPLEX, font_scale, clr, 1, cv2.LINE_AA)

    if compact:
        cv2.rectangle(vis, (0, h - 34), (w, h), (18, 18, 22), -1)
        cv2.putText(
            vis, "Keys: [0]Orig [1-4]BL/BR/TR/TL | J/L:X I/K:Y U/O:Z | [/]:Step",
            (8, h - 20), cv2.FONT_HERSHEY_SIMPLEX, 0.35, (210, 210, 210), 1, cv2.LINE_AA,
        )
        cv2.putText(
            vis, "M:Mode | D:Undist | C:Auto | P:Print | S:Save | Q:Quit",
            (8, h - 6), cv2.FONT_HERSHEY_SIMPLEX, 0.35, (210, 210, 210), 1, cv2.LINE_AA,
        )
    else:
        footer = "Keys: [0]Orig [1-4]BL/BR/TR/TL | J/L:X I/K:Y U/O:Z | [/]:Step | M:Mode | D:Undist | C:Auto | P:Print | S:Save | Q:Quit"
        cv2.rectangle(vis, (0, h - 26), (w, h), (18, 18, 22), -1)
        cv2.putText(vis, footer, (10, h - 8), cv2.FONT_HERSHEY_SIMPLEX, 0.41, (210, 210, 210), 1, cv2.LINE_AA)
    return vis


# =============================================================================
# OPENCV TRACKBARS
# =============================================================================
class TrackbarBridge:
    """Two-way sync between OpenCV trackbars and ConfigManager."""

    def __init__(self, manager: ConfigManager) -> None:
        self.manager = manager
        self.syncing = False

    def setup(self) -> None:
        cv2.namedWindow(CTRL_WINDOW, cv2.WINDOW_AUTOSIZE)
        banner = np.full((34, 460, 3), 26, dtype=np.uint8)
        cv2.putText(
            banner, "Adjust sizes, distance & origin -> auto-saves config.json",
            (10, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.44, (220, 220, 220), 1, cv2.LINE_AA,
        )
        cv2.imshow(CTRL_WINDOW, banner)

        self.syncing = True
        try:
            cv2.createTrackbar("Pos Tag (mm)", CTRL_WINDOW, 50, 250, self._on_change)
            cv2.createTrackbar("Obj Tag (mm)", CTRL_WINDOW, 50, 250, self._on_change)
            cv2.createTrackbar("Dist (mm)", CTRL_WINDOW, 250, 1000, self._on_change)
            cv2.createTrackbar("Origin X (mm)", CTRL_WINDOW, 500, 1000, self._on_change)
            cv2.createTrackbar("Origin Y (mm)", CTRL_WINDOW, 500, 1000, self._on_change)
            cv2.createTrackbar("Origin Z (mm)", CTRL_WINDOW, 500, 1000, self._on_change)
            cv2.createTrackbar("Cam HFOV", CTRL_WINDOW, 65, 120, self._on_change)
        finally:
            self.syncing = False
        self.sync_from_config()

    def sync_from_config(self) -> None:
        cfg = self.manager.cfg
        self.syncing = True
        try:
            cv2.setTrackbarPos("Pos Tag (mm)", CTRL_WINDOW, int(np.clip(round(cfg["positioning_tag_size_cm"] * 10), 2, 250)))
            cv2.setTrackbarPos("Obj Tag (mm)", CTRL_WINDOW, int(np.clip(round(cfg["object_tag_size_cm"] * 10), 2, 250)))
            cv2.setTrackbarPos("Dist (mm)", CTRL_WINDOW, int(np.clip(round(cfg["corner_to_corner_distance_cm"] * 10), 5, 1000)))
            ox, oy, oz = cfg["origin_xyz_cm"]
            cv2.setTrackbarPos("Origin X (mm)", CTRL_WINDOW, int(np.clip(round(ox * 10 + 500), 0, 1000)))
            cv2.setTrackbarPos("Origin Y (mm)", CTRL_WINDOW, int(np.clip(round(oy * 10 + 500), 0, 1000)))
            cv2.setTrackbarPos("Origin Z (mm)", CTRL_WINDOW, int(np.clip(round(oz * 10 + 500), 0, 1000)))
            cv2.setTrackbarPos("Cam HFOV", CTRL_WINDOW, int(np.clip(round(cfg["camera_hfov_deg"]), 20, 120)))
        finally:
            self.syncing = False

    def _on_change(self, _val: int) -> None:
        if self.syncing:
            return
        cfg = self.manager.cfg
        cfg["positioning_tag_size_cm"] = max(0.2, cv2.getTrackbarPos("Pos Tag (mm)", CTRL_WINDOW) / 10.0)
        cfg["object_tag_size_cm"] = max(0.2, cv2.getTrackbarPos("Obj Tag (mm)", CTRL_WINDOW) / 10.0)
        cfg["corner_to_corner_distance_cm"] = max(0.5, cv2.getTrackbarPos("Dist (mm)", CTRL_WINDOW) / 10.0)
        cfg["origin_xyz_cm"] = [
            round((cv2.getTrackbarPos("Origin X (mm)", CTRL_WINDOW) - 500) / 10.0, 2),
            round((cv2.getTrackbarPos("Origin Y (mm)", CTRL_WINDOW) - 500) / 10.0, 2),
            round((cv2.getTrackbarPos("Origin Z (mm)", CTRL_WINDOW) - 500) / 10.0, 2),
        ]
        cfg["camera_hfov_deg"] = float(max(20, cv2.getTrackbarPos("Cam HFOV", CTRL_WINDOW)))
        if cfg["auto_square_coords"]:
            cfg["corner_xyz_cm"] = compute_square_corners_cm(
                cfg["corner_to_corner_distance_cm"], cfg["origin_xyz_cm"], cfg["origin_corner"]
            )
        self.manager.mark_dirty()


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
    # Map distorted destination pixels back to undistorted source pixels
    src_pts = cv2.undistortPoints(pts, K, dist, P=K).reshape(h, w, 2)
    return cv2.remap(pinhole_frame, src_pts[..., 0], src_pts[..., 1], cv2.INTER_LINEAR, borderValue=(210, 205, 198))


def render_demo_frame(
    cfg: dict,
    t_sec: float,
    hide_tl: bool = False,
    width: Optional[int] = None,
    height: Optional[int] = None,
    calib_data: Optional[dict] = None,
) -> np.ndarray:
    """Render a synthetic 3D scene using the configured sizes, coordinates, and camera model."""
    w = int(width or cfg["frame_width"])
    h = int(height or cfg["frame_height"])
    frame = np.full((h, w, 3), (210, 205, 198), dtype=np.uint8)
    K, dist, _ = camera_intrinsics(cfg, (h, w), calib_data)
    zero_dist = np.zeros(5, dtype=np.float64)
    w_bl, u_x, u_y, u_z, corners_3d = build_workspace_basis(cfg["corner_xyz_cm"])

    center = 0.25 * sum(corners_3d.values())
    d_cm = cfg["corner_to_corner_distance_cm"]
    cam_pos = center - 1.15 * d_cm * u_y + 1.95 * d_cm * u_z
    z_cam = center - cam_pos
    z_cam /= np.linalg.norm(z_cam)
    x_cam = np.cross(z_cam, u_y)
    x_cam /= np.linalg.norm(x_cam)
    y_cam = np.cross(z_cam, x_cam)
    R_cw = np.column_stack([x_cam, y_cam, z_cam]).T
    t_cw = -R_cw @ cam_pos
    rvec_cw, _ = cv2.Rodrigues(R_cw)

    dictionary = cv2.aruco.getPredefinedDictionary(ARUCO_DICT_ID)

    def warp_tag(marker_id: int, pts_3d: np.ndarray) -> None:
        tag_px = 200
        pad = 24
        card = np.full((tag_px + 2 * pad, tag_px + 2 * pad, 3), 255, dtype=np.uint8)
        m = cv2.aruco.generateImageMarker(dictionary, marker_id, tag_px)
        card[pad:pad + tag_px, pad:pad + tag_px] = cv2.cvtColor(m, cv2.COLOR_GRAY2BGR)
        src = np.array([[pad - 0.5, pad - 0.5], [pad + tag_px - 0.5, pad - 0.5],
                        [pad + tag_px - 0.5, pad + tag_px - 0.5], [pad - 0.5, pad + tag_px - 0.5]], dtype=np.float32)
        dst, _ = cv2.projectPoints(pts_3d, rvec_cw, t_cw, K, zero_dist)
        dst = dst.reshape(4, 2).astype(np.float32)
        H_warp = cv2.getPerspectiveTransform(src, dst)
        warped = cv2.warpPerspective(card, H_warp, (w, h), borderMode=cv2.BORDER_CONSTANT, borderValue=(0, 0, 0))
        card_mask = np.full(card.shape[:2], 255, dtype=np.uint8)
        warped_mask = cv2.warpPerspective(card_mask, H_warp, (w, h), flags=cv2.INTER_NEAREST)
        frame[warped_mask > 0] = warped[warped_mask > 0]

    pos_off = tag_corner_offsets_2d(cfg["positioning_tag_size_cm"], cfg["reference_corner"])
    for name in CORNER_NAMES:
        if hide_tl and name == "TL":
            continue
        pts_3d = np.array([corners_3d[name] + dx * u_x + dy * u_y for dx, dy in pos_off])
        warp_tag(cfg["positioning_tag_ids"][name], pts_3d)

    # Moving, slightly elevated object tag inside the square
    s_obj = cfg["object_tag_size_cm"]
    u_pos = 0.5 + 0.25 * np.cos(t_sec * 0.8)
    v_pos = 0.5 + 0.25 * np.sin(t_sec * 0.8)
    z_lift = 2.0 + 1.5 * np.sin(t_sec * 1.1)
    obj_c = corners_3d["BL"] + u_pos * (corners_3d["BR"] - corners_3d["BL"]) + v_pos * (corners_3d["TL"] - corners_3d["BL"]) + z_lift * u_z
    yaw = 0.4 * np.sin(t_sec * 0.6)
    ox = np.cos(yaw) * u_x + np.sin(yaw) * u_y
    oy = -np.sin(yaw) * u_x + np.cos(yaw) * u_y
    half = s_obj / 2.0
    obj_pts = np.array([
        obj_c - half * ox + half * oy,
        obj_c + half * ox + half * oy,
        obj_c + half * ox - half * oy,
        obj_c - half * ox - half * oy,
    ])
    warp_tag(cfg["object_tag_id"], obj_pts)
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
    bridge: Optional[TrackbarBridge],
    result: Optional[LocalizationResult],
    selected_target: str,
    step_cm: float,
    hide_tl_demo: bool,
) -> Tuple[bool, str, float, bool]:
    """Handle keyboard interactions. Returns (should_quit, selected_target, step_cm, hide_tl_demo)."""
    if key in (ord("q"), ord("Q"), 27):
        return True, selected_target, step_cm, hide_tl_demo

    cfg = manager.cfg
    ch = chr(key).lower() if 0 <= key < 256 else ""

    if ch == "0":
        selected_target = "ORIGIN"
    elif ch == "1":
        selected_target = "BL"
    elif ch == "2":
        selected_target = "BR"
    elif ch == "3":
        selected_target = "TR"
    elif ch == "4":
        selected_target = "TL"
    elif ch == "[":
        step_cm = max(0.1, round(step_cm / 2.0, 2))
    elif ch == "]":
        step_cm = min(10.0, round(step_cm * 2.0, 2))
    elif ch == "m":
        cfg["pose_mode"] = "planar" if cfg["pose_mode"] == "3d_pnp" else "3d_pnp"
        manager.save(force=True)
    elif ch == "d":
        cfg["undistort_frame"] = not cfg["undistort_frame"]
        manager.save(force=True)
    elif ch == "c":
        cfg["auto_square_coords"] = not cfg["auto_square_coords"]
        manager.save(force=True)
        if bridge:
            bridge.sync_from_config()
    elif ch == "t":
        hide_tl_demo = not hide_tl_demo
    elif ch in ("s", " "):
        manager.save(force=True)
    elif ch == "p":
        print("\n--- Current ArUco Workspace ---")
        print(f"Corners (cm): {cfg['corner_xyz_cm']}")
        if result is not None and result.object_xyz_cm is not None:
            x, y, z = result.object_xyz_cm
            print(f"Object Tag ({cfg['object_tag_id']}): X={x:.3f} cm, Y={y:.3f} cm, Z={z:.3f} cm "
                  f"| AL5D (m): [{x/100:.4f}, {y/100:.4f}, {z/100:.4f}] | in_square={result.in_square}")
        else:
            print("Object Tag: not localized")
    elif ch in ("j", "l", "i", "k", "u", "o"):
        axis = {"j": 0, "l": 0, "i": 1, "k": 1, "u": 2, "o": 2}[ch]
        sign = {"j": -1.0, "l": 1.0, "i": 1.0, "k": -1.0, "u": 1.0, "o": -1.0}[ch]
        delta = sign * step_cm
        if selected_target == "ORIGIN":
            cfg["auto_square_coords"] = True
            cfg["origin_xyz_cm"][axis] = round(cfg["origin_xyz_cm"][axis] + delta, 4)
            cfg["corner_xyz_cm"] = compute_square_corners_cm(
                cfg["corner_to_corner_distance_cm"], cfg["origin_xyz_cm"], cfg["origin_corner"]
            )
        else:
            cfg["auto_square_coords"] = False
            cfg["corner_xyz_cm"][selected_target][axis] = round(
                cfg["corner_xyz_cm"][selected_target][axis] + delta, 4
            )
        manager.mark_dirty()
        if bridge:
            bridge.sync_from_config()

    return False, selected_target, step_cm, hide_tl_demo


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
        manager.save(force=True)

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
    bridge = TrackbarBridge(manager)
    bridge.setup()

    selected_target = "ORIGIN"
    step_cm = 0.5
    hide_tl_demo = False
    t0 = time.monotonic()

    try:
        while True:
            if manager.poll_reload():
                bridge.sync_from_config()
            manager.maybe_autosave()

            if args.demo:
                frame = render_demo_frame(
                    manager.cfg, time.monotonic() - t0, hide_tl=hide_tl_demo, calib_data=manager.calib_data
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
            vis = draw_overlay(frame, manager.cfg, result, selected_target, step_cm, status)
            cv2.imshow(MAIN_WINDOW, vis)

            key = cv2.waitKey(15) & 0xFF
            if key != 255:
                quit_now, selected_target, step_cm, hide_tl_demo = handle_hotkey(
                    key, manager, bridge, result, selected_target, step_cm, hide_tl_demo
                )
                if quit_now:
                    break
    finally:
        manager.save(force=False)
        if cap is not None:
            cap.release()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
