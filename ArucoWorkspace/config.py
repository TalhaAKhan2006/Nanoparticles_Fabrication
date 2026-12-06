"""
Workspace configuration for ArUco 6x6_250 localization (all measurements in mm).

You can either:
1. Hardcode values directly in the DEFAULT_* constants below, OR
2. Adjust settings live in the GUI (`main.py`), which saves to `workspace_config.json`.

Coordinate Convention:
- Each tag's reference point is its Bottom-Left (BL) corner (OpenCV corner index 3).
- All coordinates and distances are in millimeters (mm).
- Tag size can be adjusted in centimeters (cm) and is converted to mm (`tag_size_cm * 10.0`).
- Later, setting the 4 reference tag BL corners to physical coordinates measured in the
  AL5D robot base frame (mm) makes localized target coordinates directly usable by AL5D IK.
"""

from __future__ import annotations

import copy
import json
from dataclasses import dataclass, field, asdict
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np

# =============================================================================
# HARDCODED DEFAULT SETTINGS (edit here if you want hardcoded defaults)
# =============================================================================
CORNER_ORDER: Tuple[str, ...] = ("BL", "BR", "TR", "TL")

DEFAULT_CAMERA_INDEX: int = 0
DEFAULT_ARUCO_DICT: str = "DICT_6X6_250"
DEFAULT_TAG_SIZE_CM: float = 5.0          # Physical tag side length in cm (5.0 cm = 50.0 mm)
DEFAULT_EDGE_DISTANCE_MM: float = 300.0   # 30 cm edge-to-edge distance between adjacent tags
DEFAULT_DISTANCE_MODE: str = "edge_to_edge"  # "edge_to_edge" | "corner_to_corner" | "outer_to_outer"

DEFAULT_CORNER_IDS: Dict[str, int] = {
    "BL": 0,  # Bottom-Left corner tag (default zero reference)
    "BR": 1,  # Bottom-Right corner tag (+X)
    "TR": 2,  # Top-Right corner tag (+X, +Y)
    "TL": 3,  # Top-Left corner tag (+Y)
}
DEFAULT_TARGET_ID: int = 4

DEFAULT_ZERO_REF_CORNER: str = "BL"
DEFAULT_ORIGIN_OFFSET_MM: List[float] = [0.0, 0.0, 0.0]
DEFAULT_AUTO_COMPUTE_CORNERS: bool = True

# Default hardcoded XYZ coordinates (mm) for each reference tag's Bottom-Left corner.
# With 5.0 cm (50 mm) tags and 300 mm edge-to-edge gap, BL-to-BL step = 350.0 mm.
DEFAULT_CORNER_XYZ_MM: Dict[str, List[float]] = {
    "BL": [0.0, 0.0, 0.0],
    "BR": [350.0, 0.0, 0.0],
    "TR": [350.0, 350.0, 0.0],
    "TL": [0.0, 350.0, 0.0],
}

DEFAULT_POSE_MODE: str = "auto"  # "auto" | "planar_homography" | "pnp_3d"
DEFAULT_CAMERA_HFOV_DEG: float = 65.0
DEFAULT_CONFIG_PATH: Path = Path(__file__).resolve().parent / "workspace_config.json"
DEFAULT_CALIBRATION_PATH: Path = Path(__file__).resolve().parent / "camera_calibration.json"


def compute_bl_step_mm(
    edge_distance_mm: float,
    tag_size_mm: float,
    distance_mode: str = "edge_to_edge",
) -> float:
    """
    Compute the spacing (mm) between adjacent tags' Bottom-Left (BL) reference corners.

    - edge_to_edge: clear gap between facing tag edges = edge_distance_mm
                    => BL-to-BL step = edge_distance_mm + tag_size_mm
    - corner_to_corner: BL-to-BL distance = edge_distance_mm
    - outer_to_outer: outer edge of tag A to outer edge of tag B = edge_distance_mm
                      => BL-to-BL step = edge_distance_mm - tag_size_mm
    """
    if distance_mode == "edge_to_edge":
        return float(edge_distance_mm) + float(tag_size_mm)
    if distance_mode == "corner_to_corner":
        return float(edge_distance_mm)
    if distance_mode == "outer_to_outer":
        return float(edge_distance_mm) - float(tag_size_mm)
    raise ValueError(f"Unsupported distance_mode: {distance_mode!r}")


def compute_square_corner_xyz_mm(
    tag_size_cm: float,
    edge_distance_mm: float,
    zero_ref_corner: str = "BL",
    origin_offset_mm: Tuple[float, float, float] | List[float] = (0.0, 0.0, 0.0),
    distance_mode: str = "edge_to_edge",
) -> Dict[str, List[float]]:
    """
    Generate the 4 reference tags' BL-corner [X, Y, Z] coordinates (mm) for a square layout.
    """
    if zero_ref_corner not in CORNER_ORDER:
        raise ValueError(f"zero_ref_corner must be one of {CORNER_ORDER}, got {zero_ref_corner!r}")

    tag_size_mm = float(tag_size_cm) * 10.0
    step = compute_bl_step_mm(edge_distance_mm, tag_size_mm, distance_mode)

    base_coords = {
        "BL": np.array([0.0, 0.0, 0.0], dtype=float),
        "BR": np.array([step, 0.0, 0.0], dtype=float),
        "TR": np.array([step, step, 0.0], dtype=float),
        "TL": np.array([0.0, step, 0.0], dtype=float),
    }

    zero_pt = base_coords[zero_ref_corner]
    offset = np.asarray(origin_offset_mm, dtype=float).reshape(3)

    return {
        name: [round(float(v), 4) for v in (coord - zero_pt + offset)]
        for name, coord in base_coords.items()
    }


@dataclass
class WorkspaceConfig:
    camera_index: int = DEFAULT_CAMERA_INDEX
    aruco_dict: str = DEFAULT_ARUCO_DICT
    tag_size_cm: float = DEFAULT_TAG_SIZE_CM
    edge_distance_mm: float = DEFAULT_EDGE_DISTANCE_MM
    distance_mode: str = DEFAULT_DISTANCE_MODE
    corner_ids: Dict[str, int] = field(default_factory=lambda: copy.deepcopy(DEFAULT_CORNER_IDS))
    target_id: int = DEFAULT_TARGET_ID
    zero_ref_corner: str = DEFAULT_ZERO_REF_CORNER
    origin_offset_mm: List[float] = field(default_factory=lambda: list(DEFAULT_ORIGIN_OFFSET_MM))
    auto_compute_corners: bool = DEFAULT_AUTO_COMPUTE_CORNERS
    corner_xyz_mm: Dict[str, List[float]] = field(
        default_factory=lambda: copy.deepcopy(DEFAULT_CORNER_XYZ_MM)
    )
    pose_mode: str = DEFAULT_POSE_MODE
    camera_hfov_deg: float = DEFAULT_CAMERA_HFOV_DEG
    ref_tags_axis_aligned: bool = True
    calibration_file: str = str(DEFAULT_CALIBRATION_PATH.name)

    def __post_init__(self) -> None:
        self.validate_and_sync()

    @property
    def tag_size_mm(self) -> float:
        return float(self.tag_size_cm) * 10.0

    @property
    def bl_step_mm(self) -> float:
        return compute_bl_step_mm(
            self.edge_distance_mm,
            self.tag_size_mm,
            self.distance_mode,
        )

    def validate_and_sync(self) -> None:
        self.tag_size_cm = float(self.tag_size_cm)
        if self.tag_size_cm <= 0.0:
            raise ValueError("tag_size_cm must be > 0")

        self.edge_distance_mm = float(self.edge_distance_mm)
        if self.bl_step_mm <= 0.0:
            raise ValueError(
                f"Resulting corner-to-corner spacing ({self.bl_step_mm:.2f} mm) must be > 0"
            )

        if self.zero_ref_corner not in CORNER_ORDER:
            raise ValueError(f"zero_ref_corner must be one of {CORNER_ORDER}")

        if self.pose_mode not in ("auto", "planar_homography", "pnp_3d"):
            raise ValueError(f"Invalid pose_mode: {self.pose_mode!r}")

        self.camera_index = int(self.camera_index)
        self.target_id = int(self.target_id)
        self.camera_hfov_deg = float(self.camera_hfov_deg)
        self.origin_offset_mm = [float(v) for v in self.origin_offset_mm[:3]]
        while len(self.origin_offset_mm) < 3:
            self.origin_offset_mm.append(0.0)

        self.corner_ids = {k: int(self.corner_ids[k]) for k in CORNER_ORDER}
        all_ids = list(self.corner_ids.values()) + [self.target_id]
        if len(set(all_ids)) != len(all_ids):
            raise ValueError("All 4 reference tag IDs and the target tag ID must be unique.")

        if self.auto_compute_corners:
            self.corner_xyz_mm = compute_square_corner_xyz_mm(
                tag_size_cm=self.tag_size_cm,
                edge_distance_mm=self.edge_distance_mm,
                zero_ref_corner=self.zero_ref_corner,
                origin_offset_mm=self.origin_offset_mm,
                distance_mode=self.distance_mode,
            )
        else:
            self.corner_xyz_mm = {
                k: [float(v) for v in self.corner_xyz_mm[k][:3]]
                for k in CORNER_ORDER
            }

    def shift_zero_reference(self, corner_name: str) -> None:
        """
        Shift all 4 reference coordinates in Custom XYZ mode so `corner_name` becomes (0, 0, 0) mm,
        or update `zero_ref_corner` in Auto mode.
        """
        if corner_name not in CORNER_ORDER:
            raise ValueError(f"corner_name must be one of {CORNER_ORDER}")
        self.zero_ref_corner = corner_name
        if self.auto_compute_corners:
            self.origin_offset_mm = [0.0, 0.0, 0.0]
            self.validate_and_sync()
        else:
            anchor = np.array(self.corner_xyz_mm[corner_name], dtype=float)
            for k in CORNER_ORDER:
                shifted = np.array(self.corner_xyz_mm[k], dtype=float) - anchor
                self.corner_xyz_mm[k] = [round(float(v), 4) for v in shifted]

    def to_dict(self) -> dict:
        return asdict(self)

    def save(self, path: str | Path = DEFAULT_CONFIG_PATH) -> Path:
        self.validate_and_sync()
        out_path = Path(path)
        out_path.write_text(json.dumps(self.to_dict(), indent=2), encoding="utf-8")
        return out_path

    @classmethod
    def load(cls, path: str | Path = DEFAULT_CONFIG_PATH) -> "WorkspaceConfig":
        cfg_path = Path(path)
        if not cfg_path.exists():
            cfg = cls()
            cfg.save(cfg_path)
            return cfg
        data = json.loads(cfg_path.read_text(encoding="utf-8"))
        defaults = cls().to_dict()
        defaults.update(data)
        return cls(**defaults)
