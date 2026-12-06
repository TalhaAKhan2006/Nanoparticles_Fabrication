"""
Printable ArUco DICT_6X6_250 tag generator & annotated workspace sheet builder.

Generates individual high-DPI PNG tag sheets (with a quiet white border, a clear
Bottom-Left (BL) corner reference dot outside the quiet zone, and TOP indicator)
for the 4 corner tags and 1 target tag, sized according to `tag_size_cm` at 300 DPI.
"""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Dict, Iterable, Optional, Tuple

import cv2
import numpy as np

from config import WorkspaceConfig


ARUCO_DICT = cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_6X6_250)


def render_annotated_marker(
    tag_id: int,
    tag_size_cm: float,
    role_label: str = "",
    dpi: int = 300,
    margin_cm: float = 1.5,
) -> np.ndarray:
    """
    Render a printable ArUco 6x6_250 tag at physical scale (`tag_size_cm` at `dpi`).
    Adds a white quiet-zone margin, corner cut tick marks, and a BL reference marker
    outside the ArUco black border so detection is unaffected.
    """
    px_per_cm = dpi / 2.54
    tag_px = max(120, int(round(tag_size_cm * px_per_cm)))
    margin_px = max(60, int(round(margin_cm * px_per_cm)))

    canvas_h = tag_px + 2 * margin_px
    canvas_w = tag_px + 2 * margin_px
    canvas = np.full((canvas_h, canvas_w, 3), 255, dtype=np.uint8)

    marker_gray = cv2.aruco.generateImageMarker(ARUCO_DICT, int(tag_id), tag_px)
    marker_bgr = cv2.cvtColor(marker_gray, cv2.COLOR_GRAY2BGR)
    canvas[margin_px : margin_px + tag_px, margin_px : margin_px + tag_px] = marker_bgr

    # Draw subtle corner registration ticks OUTSIDE the quiet zone
    quiet_gap = max(14, margin_px // 4)
    tick_len = max(12, margin_px // 4)
    x0, y0 = margin_px, margin_px
    x1, y1 = margin_px + tag_px, margin_px + tag_px

    # Bottom-Left (BL) corner highlight outside quiet zone (red circle + arrow to BL corner)
    bl_x, bl_y = x0, y1
    cv2.circle(canvas, (bl_x - quiet_gap, bl_y + quiet_gap), 8, (0, 0, 220), -1)
    cv2.line(
        canvas,
        (bl_x - quiet_gap + 6, bl_y + quiet_gap - 6),
        (bl_x - 4, bl_y + 4),
        (0, 0, 220),
        2,
    )
    cv2.putText(
        canvas,
        "BL (Ref)",
        (max(6, bl_x - margin_px + 8), min(canvas_h - 10, bl_y + quiet_gap + 28)),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.55,
        (0, 0, 200),
        2,
        cv2.LINE_AA,
    )

    # Top label and dimensions (kept outside the quiet zone!)
    header = f"ID {tag_id} ({role_label})" if role_label else f"ID {tag_id}"
    cv2.putText(
        canvas,
        f"{header} | {tag_size_cm:.2f} cm ({tag_size_cm * 10.0:.1f} mm)",
        (max(8, x0 - 15), max(28, y0 - quiet_gap - 12)),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.55,
        (40, 40, 40),
        2,
        cv2.LINE_AA,
    )
    cv2.putText(
        canvas,
        "TOP ^",
        (x0 + tag_px // 2 - 30, max(50, y0 - quiet_gap + 14)),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.5,
        (80, 80, 80),
        1,
        cv2.LINE_AA,
    )

    # Tiny outer corner crop marks (far outside quiet zone)
    for cx, cy, sx, sy in [
        (x0 - quiet_gap, y0 - quiet_gap, -1, -1),
        (x1 + quiet_gap, y0 - quiet_gap, 1, -1),
        (x1 + quiet_gap, y1 + quiet_gap, 1, 1),
    ]:
        cv2.line(canvas, (cx, cy), (cx + sx * tick_len, cy), (180, 180, 180), 1)
        cv2.line(canvas, (cx, cy), (cx, cy + sy * tick_len), (180, 180, 180), 1)

    return canvas


def export_workspace_tags(
    config: WorkspaceConfig,
    output_dir: str | Path,
    dpi: int = 300,
) -> Dict[str, Path]:
    """Export individual printable PNG files for all 4 corner tags and the target tag."""
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)

    saved: Dict[str, Path] = {}
    for corner_name, tag_id in config.corner_ids.items():
        img = render_annotated_marker(
            tag_id=tag_id,
            tag_size_cm=config.tag_size_cm,
            role_label=f"Corner {corner_name}",
            dpi=dpi,
        )
        file_path = out / f"tag_{tag_id}_corner_{corner_name}_{config.tag_size_cm:.1f}cm.png"
        cv2.imwrite(str(file_path), img)
        saved[corner_name] = file_path

    target_img = render_annotated_marker(
        tag_id=config.target_id,
        tag_size_cm=config.tag_size_cm,
        role_label="Target",
        dpi=dpi,
    )
    target_path = out / f"tag_{config.target_id}_target_{config.tag_size_cm:.1f}cm.png"
    cv2.imwrite(str(target_path), target_img)
    saved["TARGET"] = target_path
    return saved


def build_synthetic_workspace_image(
    config: WorkspaceConfig,
    target_bl_mm: Tuple[float, float, float] = (175.0, 175.0, 0.0),
    visible_corners: Iterable[str] = ("BL", "BR", "TR", "TL"),
    include_target: bool = True,
    image_size: Tuple[int, int] = (1280, 960),
    tilt_deg: float = 20.0,
    tag_rotations_deg: Optional[Dict[str, float]] = None,
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Generate a realistic perspective camera image of the 4 reference tags + target tag
    for offline testing without needing a physical webcam.

    Returns `(bgr_image, camera_matrix_K)`.
    """
    w, h = image_size
    f = float(w) * 0.9
    K = np.array([[f, 0.0, w / 2.0], [0.0, f, h / 2.0], [0.0, 0.0, 1.0]], dtype=np.float64)

    # Workspace span in XY (mm)
    pts = np.array([config.corner_xyz_mm[k] for k in ("BL", "BR", "TR", "TL")], dtype=float)
    center = pts.mean(axis=0)
    span = max(
        float(np.linalg.norm(pts[1] - pts[0])),
        float(np.linalg.norm(pts[3] - pts[0])),
        config.tag_size_mm * 3.0,
    )

    # Camera looking down at workspace center with optional perspective tilt
    tilt = np.deg2rad(tilt_deg)
    # World-to-camera rotation: camera +X = world +X, camera +Y = -world +Y tilted, camera +Z = into table
    R_base = np.array([[1.0, 0.0, 0.0], [0.0, -1.0, 0.0], [0.0, 0.0, -1.0]], dtype=np.float64)
    R_tilt = np.array(
        [
            [1.0, 0.0, 0.0],
            [0.0, np.cos(tilt), -np.sin(tilt)],
            [0.0, np.sin(tilt), np.cos(tilt)],
        ],
        dtype=np.float64,
    )
    R_wc = R_tilt @ R_base
    # Place camera ~1.8 * span away from workspace center along camera -Z
    cam_pos_w = center - R_wc.T @ np.array([0.0, 0.0, span * 2.1])
    t_wc = (-R_wc @ cam_pos_w).reshape(3, 1)
    rvec, _ = cv2.Rodrigues(R_wc)

    # Start with neutral tabletop background
    bg = np.full((h, w, 3), 232, dtype=np.uint8)

    def warp_tag_onto_bg(tag_id: int, bl_world: np.ndarray, yaw_deg: float = 0.0) -> None:
        s = config.tag_size_mm
        # Pad white quiet zone around the marker (in mm, e.g. 20% border)
        pad = s * 0.25
        marker_res = 220
        pad_px = int(round(marker_res * (pad / s)))
        tile_px = marker_res + 2 * pad_px
        tile = np.full((tile_px, tile_px, 3), 255, dtype=np.uint8)
        m = cv2.aruco.generateImageMarker(ARUCO_DICT, int(tag_id), marker_res)
        tile[pad_px : pad_px + marker_res, pad_px : pad_px + marker_res] = cv2.cvtColor(
            m, cv2.COLOR_GRAY2BGR
        )

        # Map exact outer black border corners of the marker inside `tile`
        # rotated by yaw_deg around the BL corner (x0, y0, z0)
        x0, y0, z0 = bl_world
        m_start = float(pad_px)
        m_end = float(pad_px + marker_res - 1)
        th = np.deg2rad(yaw_deg)
        c_th, s_th = np.cos(th), np.sin(th)
        local_offsets = np.array(
            [
                [0.0, s],   # TL (corner 0)
                [s, s],     # TR (corner 1)
                [s, 0.0],   # BR (corner 2)
                [0.0, 0.0], # BL (corner 3)
            ],
            dtype=np.float64,
        )
        marker_world = np.zeros((4, 3), dtype=np.float64)
        for idx, (lx, ly) in enumerate(local_offsets):
            marker_world[idx, 0] = x0 + (lx * c_th - ly * s_th)
            marker_world[idx, 1] = y0 + (lx * s_th + ly * c_th)
            marker_world[idx, 2] = z0
        proj, _ = cv2.projectPoints(marker_world, rvec, t_wc, K, None)
        dst_pts = proj.reshape(4, 2).astype(np.float32)
        src_pts = np.array(
            [
                [m_start, m_start],
                [m_end, m_start],
                [m_end, m_end],
                [m_start, m_end],
            ],
            dtype=np.float32,
        )
        M = cv2.getPerspectiveTransform(src_pts, dst_pts)
        warped = cv2.warpPerspective(
            tile, M, (w, h), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT
        )
        tile_bounds = np.array(
            [[0, 0], [tile_px - 1, 0], [tile_px - 1, tile_px - 1], [0, tile_px - 1]],
            dtype=np.float32,
        ).reshape(-1, 1, 2)
        warped_bounds = cv2.perspectiveTransform(tile_bounds, M).reshape(4, 2)
        mask = np.zeros((h, w), dtype=np.uint8)
        cv2.fillConvexPoly(mask, np.round(warped_bounds).astype(np.int32), 255)
        bg[mask == 255] = warped[mask == 255]

    rotations = tag_rotations_deg or {}
    visible_set = set(visible_corners)
    for cname in ("BL", "BR", "TR", "TL"):
        if cname in visible_set:
            warp_tag_onto_bg(
                config.corner_ids[cname],
                np.array(config.corner_xyz_mm[cname], dtype=float),
                yaw_deg=float(rotations.get(cname, 0.0)),
            )

    if include_target:
        warp_tag_onto_bg(
            config.target_id,
            np.array(target_bl_mm, dtype=float),
            yaw_deg=float(rotations.get("TARGET", 0.0)),
        )

    return bg, K


def main() -> None:
    parser = argparse.ArgumentParser(description="Export printable DICT_6X6_250 workspace tags.")
    parser.add_argument(
        "--out",
        default=str(Path(__file__).resolve().parent / "printable_tags"),
        help="Output folder for PNG tags",
    )
    parser.add_argument("--dpi", type=int, default=300, help="Print DPI (default: 300)")
    args = parser.parse_args()

    cfg = WorkspaceConfig.load()
    saved = export_workspace_tags(cfg, args.out, dpi=args.dpi)
    print(f"Exported {len(saved)} tags ({cfg.tag_size_cm:.2f} cm / {cfg.tag_size_mm:.1f} mm) to {args.out}:")
    for role, path in saved.items():
        print(f"  {role:6s} -> {path}")


if __name__ == "__main__":
    main()
