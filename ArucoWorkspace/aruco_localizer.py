"""
ArUco DICT_6X6_250 workspace localization engine.

Detects the 4 reference corner tags and 1 movable target tag from a camera frame,
tracks each tag's Bottom-Left (BL) corner (OpenCV corner index 3) in millimeters (mm),
and computes the target tag's (X, Y, Z) mm coordinates + inside-square status whenever
at least 3 of the 4 reference tags are visible.

Supports two pose backends:
1. Planar Homography (`planar_homography`): Requires zero camera calibration.
   Uses 4-tag or 3-tag correspondences (expanding to 12/16 corners when reference
   tags are axis-aligned for full perspective accuracy even with only 3 tags).
2. 3D PnP (`pnp_3d`): Uses calibrated (or FOV-estimated) camera intrinsics +
   `tag_size_mm` to estimate full 3D `(X, Y, Z)` coordinates including height above
   the workspace plane, and handles non-coplanar 3D reference coordinates.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import cv2
import numpy as np

from config import CORNER_ORDER, WorkspaceConfig


BL_CORNER_INDEX = 3  # OpenCV ArUco order: 0=TL, 1=TR, 2=BR, 3=BL


@dataclass
class CameraIntrinsics:
    camera_matrix: np.ndarray
    dist_coeffs: Optional[np.ndarray]
    is_calibrated: bool = False
    image_size: Optional[Tuple[int, int]] = None

    @classmethod
    def from_calibration_file(cls, path: str | Path) -> Optional["CameraIntrinsics"]:
        calib_path = Path(path)
        if not calib_path.exists():
            return None
        data = json.loads(calib_path.read_text(encoding="utf-8"))
        K = np.array(data["camera_matrix"], dtype=np.float64)
        dist = np.array(data["dist_coeffs"], dtype=np.float64) if "dist_coeffs" in data else None
        size = tuple(data["image_size"]) if "image_size" in data else None
        return cls(camera_matrix=K, dist_coeffs=dist, is_calibrated=True, image_size=size)

    @classmethod
    def approximate(cls, width: int, height: int, hfov_deg: float = 65.0) -> "CameraIntrinsics":
        fov_rad = np.deg2rad(np.clip(hfov_deg, 20.0, 140.0))
        f = (float(width) / 2.0) / np.tan(fov_rad / 2.0)
        K = np.array(
            [
                [f, 0.0, width / 2.0],
                [0.0, f, height / 2.0],
                [0.0, 0.0, 1.0],
            ],
            dtype=np.float64,
        )
        return cls(
            camera_matrix=K,
            dist_coeffs=None,
            is_calibrated=False,
            image_size=(width, height),
        )


@dataclass
class LocalizationResult:
    status: str  # "OK" | "NEED_MORE_REFS" | "NO_TARGET"
    method_used: str
    detected_tag_ids: List[int]
    detected_ref_corners: List[str]
    missing_ref_corners: List[str]
    target_detected: bool
    target_bl_mm: Optional[np.ndarray] = None
    target_center_mm: Optional[np.ndarray] = None
    target_plane_uv_mm: Optional[Tuple[float, float]] = None
    inside_square: Optional[bool] = None
    inside_clear_interior: Optional[bool] = None
    edge_clearance_mm: Optional[float] = None
    reprojection_error_mm: Optional[float] = None
    projected_workspace_quad_px: Optional[np.ndarray] = None  # (4, 2) BL, BR, TR, TL
    target_bl_px: Optional[np.ndarray] = None
    ref_bl_px: Dict[str, np.ndarray] = field(default_factory=dict)
    extra_tag_ids: List[int] = field(default_factory=list)
    detected_tags: Dict[int, np.ndarray] = field(default_factory=dict)

    @property
    def target_bl_meters(self) -> Optional[np.ndarray]:
        """Convenience property returning target BL (X, Y, Z) in meters for AL5D_IK.py."""
        if self.target_bl_mm is None:
            return None
        return self.target_bl_mm / 1000.0


@dataclass
class _PlaneBasis:
    origin_3d: np.ndarray
    e_u: np.ndarray
    e_v: np.ndarray
    e_n: np.ndarray
    corner_uv: Dict[str, np.ndarray]
    corner_w: Dict[str, float]
    max_nonplanar_mm: float
    quad_uv: np.ndarray


def _normalize(v: np.ndarray) -> np.ndarray:
    norm = float(np.linalg.norm(v))
    if norm < 1e-9:
        raise ValueError("Degenerate vector with zero length while building workspace basis.")
    return v / norm


def _build_plane_basis(corner_xyz_mm: Dict[str, List[float]]) -> _PlaneBasis:
    """
    Construct a right-handed orthonormal basis (origin_3d, e_u, e_v, e_n)
    from the 4 configured reference points [BL, BR, TR, TL] in mm.
    """
    pts = {k: np.asarray(corner_xyz_mm[k], dtype=np.float64) for k in CORNER_ORDER}
    origin_3d = pts["BL"]

    pts_arr = np.array([pts[k] for k in CORNER_ORDER], dtype=np.float64)
    centered = pts_arr - pts_arr.mean(axis=0)
    _, _, vt = np.linalg.svd(centered, full_matrices=False)
    e_n = _normalize(vt[-1])

    v_x_raw = 0.5 * ((pts["BR"] - pts["BL"]) + (pts["TR"] - pts["TL"]))
    v_y_raw = 0.5 * ((pts["TL"] - pts["BL"]) + (pts["TR"] - pts["BR"]))

    # Ensure e_n points in the right-handed direction of (v_x x v_y)
    cross_xy = np.cross(v_x_raw, v_y_raw)
    if np.linalg.norm(cross_xy) < 1e-6:
        raise ValueError("Reference corner coordinates are collinear; cannot define a square region.")
    if np.dot(e_n, cross_xy) < 0.0:
        e_n = -e_n

    # Project v_x_raw onto the best-fit plane
    v_x_proj = v_x_raw - np.dot(v_x_raw, e_n) * e_n
    e_u = _normalize(v_x_proj)
    e_v = _normalize(np.cross(e_n, e_u))

    corner_uv: Dict[str, np.ndarray] = {}
    corner_w: Dict[str, float] = {}
    for k in CORNER_ORDER:
        rel = pts[k] - origin_3d
        corner_uv[k] = np.array([np.dot(rel, e_u), np.dot(rel, e_v)], dtype=np.float64)
        corner_w[k] = float(np.dot(rel, e_n))

    max_nonplanar = max(abs(w) for w in corner_w.values())
    quad_uv = np.array([corner_uv[k] for k in CORNER_ORDER], dtype=np.float32)

    return _PlaneBasis(
        origin_3d=origin_3d,
        e_u=e_u,
        e_v=e_v,
        e_n=e_n,
        corner_uv=corner_uv,
        corner_w=corner_w,
        max_nonplanar_mm=max_nonplanar,
        quad_uv=quad_uv,
    )


def _solve_kabsch_rigid(src_pts: np.ndarray, dst_pts: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """
    Find rigid transform (R, t) such that dst_pts ≈ R @ src_pts + t (all (N, 3)).
    """
    src_mean = src_pts.mean(axis=0)
    dst_mean = dst_pts.mean(axis=0)
    src_c = src_pts - src_mean
    dst_c = dst_pts - dst_mean

    H = src_c.T @ dst_c
    U, _, Vt = np.linalg.svd(H)
    R = Vt.T @ U.T
    if np.linalg.det(R) < 0.0:
        Vt[-1, :] *= -1.0
        R = Vt.T @ U.T
    t = dst_mean - R @ src_mean
    return R, t


def _marker_object_points_centered(tag_size_mm: float) -> np.ndarray:
    """Square corners matching OpenCV ArUco order (TL, TR, BR, BL) centered at (0, 0, 0)."""
    half = float(tag_size_mm) / 2.0
    return np.array(
        [
            [-half, half, 0.0],
            [half, half, 0.0],
            [half, -half, 0.0],
            [-half, -half, 0.0],
        ],
        dtype=np.float32,
    )


class WorkspaceLocalizer:
    """Detects DICT_6X6_250 tags and localizes the target tag in workspace mm coordinates."""

    def __init__(
        self,
        config: WorkspaceConfig,
        intrinsics: Optional[CameraIntrinsics] = None,
    ) -> None:
        self.config = config
        self.intrinsics = intrinsics
        self._dictionary = cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_6X6_250)
        self._detector_params = cv2.aruco.DetectorParameters()
        self._detector_params.cornerRefinementMethod = cv2.aruco.CORNER_REFINE_SUBPIX
        self._detector_params.cornerRefinementWinSize = 5
        self._detector = cv2.aruco.ArucoDetector(self._dictionary, self._detector_params)

    def update_config(self, config: WorkspaceConfig) -> None:
        self.config = config

    def set_intrinsics(self, intrinsics: Optional[CameraIntrinsics]) -> None:
        self.intrinsics = intrinsics

    def detect_tags(self, frame_bgr: np.ndarray) -> Dict[int, np.ndarray]:
        """Detect all DICT_6X6_250 tags in `frame_bgr` -> {id: (4, 2) float64 corners}."""
        gray = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2GRAY) if frame_bgr.ndim == 3 else frame_bgr
        corners, ids, _ = self._detector.detectMarkers(gray)
        detected: Dict[int, np.ndarray] = {}
        if ids is None or len(corners) == 0:
            return detected
        for tag_id, tag_corners in zip(ids.flatten().tolist(), corners):
            detected[int(tag_id)] = np.asarray(tag_corners, dtype=np.float64).reshape(4, 2)
        return detected

    def _get_intrinsics(self, frame_shape: Tuple[int, ...]) -> CameraIntrinsics:
        h, w = frame_shape[:2]
        if self.intrinsics is not None:
            if self.intrinsics.is_calibrated or self.intrinsics.image_size == (w, h):
                return self.intrinsics
        return CameraIntrinsics.approximate(w, h, self.config.camera_hfov_deg)

    def _check_axis_alignment_planar(
        self,
        H_bl: np.ndarray,
        detected_tags: Dict[int, np.ndarray],
        ref_names: List[str],
        tag_size_mm: float,
    ) -> bool:
        """
        Verify whether detected reference tags have their local (BL->BR, BL->TL) edges
        aligned with workspace (+e_u, +e_v) within tolerance.
        """
        if not self.config.ref_tags_axis_aligned:
            return False

        for name in ref_names:
            c = detected_tags[self.config.corner_ids[name]]
            pts_px = np.array([c[3], c[2], c[0]], dtype=np.float64).reshape(-1, 1, 2)
            pts_ws = cv2.perspectiveTransform(pts_px, H_bl).reshape(3, 2)
            vx = pts_ws[1] - pts_ws[0]
            vy = pts_ws[2] - pts_ws[0]
            lx = float(np.linalg.norm(vx))
            ly = float(np.linalg.norm(vy))
            if not (0.45 * tag_size_mm <= lx <= 1.85 * tag_size_mm):
                return False
            if not (0.45 * tag_size_mm <= ly <= 1.85 * tag_size_mm):
                return False
            # Angle within ~31 deg of (1, 0) and (0, 1) before perspective refinement
            if vx[0] / lx < 0.85 or vy[1] / ly < 0.85:
                return False
        return True

    def _solve_planar_homography(
        self,
        detected_tags: Dict[int, np.ndarray],
        ref_names: List[str],
        basis: _PlaneBasis,
    ) -> Tuple[np.ndarray, float, str]:
        """
        Compute image-px -> workspace-uv homography from 3 or 4 detected reference tags.
        Returns `(H_img_to_ws, reprojection_err_mm, method_label)`.
        """
        s = self.config.tag_size_mm
        bl_img = np.array(
            [detected_tags[self.config.corner_ids[k]][BL_CORNER_INDEX] for k in ref_names],
            dtype=np.float64,
        )
        bl_ws = np.array([basis.corner_uv[k] for k in ref_names], dtype=np.float64)

        if len(ref_names) == 4:
            H_bl, _ = cv2.findHomography(bl_img, bl_ws, method=0)
            bl_method = "planar_homography_4pt"
        else:
            A = cv2.getAffineTransform(bl_img.astype(np.float32), bl_ws.astype(np.float32))
            H_bl = np.vstack([A, [0.0, 0.0, 1.0]]).astype(np.float64)
            bl_method = "planar_affine_3pt"

        if H_bl is None:
            raise ValueError("Failed to compute initial planar mapping from reference corners.")

        def calc_err_mm(H_mat: np.ndarray) -> float:
            pred = cv2.perspectiveTransform(bl_img.reshape(-1, 1, 2), H_mat).reshape(-1, 2)
            return float(np.mean(np.linalg.norm(pred - bl_ws, axis=1)))

        err_bl = calc_err_mm(H_bl)
        H = H_bl
        method_label = bl_method

        # When tags are axis-aligned, use all 4 corners per tag (12 pts for 3 tags, 16 pts for 4)
        # so even 3 detected tags yield a full projective homography!
        if self._check_axis_alignment_planar(H_bl, detected_tags, ref_names, s):
            all_img: List[np.ndarray] = []
            all_ws: List[np.ndarray] = []
            for k in ref_names:
                c = detected_tags[self.config.corner_ids[k]]
                u0, v0 = basis.corner_uv[k]
                # Order: TL(0), TR(1), BR(2), BL(3)
                all_img.extend([c[0], c[1], c[2], c[3]])
                all_ws.extend(
                    [
                        [u0, v0 + s],
                        [u0 + s, v0 + s],
                        [u0 + s, v0],
                        [u0, v0],
                    ]
                )
            all_img_arr = np.asarray(all_img, dtype=np.float64)
            all_ws_arr = np.asarray(all_ws, dtype=np.float64)
            H_full, _ = cv2.findHomography(all_img_arr, all_ws_arr, method=0)
            if H_full is not None:
                pred_all = cv2.perspectiveTransform(all_img_arr.reshape(-1, 1, 2), H_full).reshape(-1, 2)
                err_all = float(np.mean(np.linalg.norm(pred_all - all_ws_arr, axis=1)))
                if err_all <= max(err_bl * 2.5 + 3.0, 6.0):
                    H = H_full
                    err_bl = err_all
                    method_label = f"planar_homography_{len(ref_names)}tags"

        return H, err_bl, method_label

    def _solve_pnp_world_to_cam(
        self,
        detected_tags: Dict[int, np.ndarray],
        ref_names: List[str],
        basis: _PlaneBasis,
        intrinsics: CameraIntrinsics,
    ) -> Tuple[np.ndarray, np.ndarray, float, str]:
        """
        Estimate world-to-camera transform `(R_wc, t_wc)` in mm.
        Supports both axis-aligned multi-corner PnP (12/16 points) and Kabsch 3D alignment.
        """
        s = self.config.tag_size_mm
        K = intrinsics.camera_matrix
        dist = intrinsics.dist_coeffs
        pts_3d_map = {k: np.asarray(self.config.corner_xyz_mm[k], dtype=np.float64) for k in CORNER_ORDER}

        # First compute Kabsch rigid alignment from per-tag IPPE_SQUARE poses (always works!)
        obj_sq = _marker_object_points_centered(s)
        cam_bl_list: List[np.ndarray] = []
        world_bl_list: List[np.ndarray] = []
        img_bl_list: List[np.ndarray] = []
        for k in ref_names:
            c = detected_tags[self.config.corner_ids[k]].astype(np.float64)
            ok, rvec_t, tvec_t = cv2.solvePnP(obj_sq, c, K, dist, flags=cv2.SOLVEPNP_IPPE_SQUARE)
            if not ok:
                continue
            R_tc, _ = cv2.Rodrigues(rvec_t)
            bl_cam = R_tc @ np.array([-s / 2.0, -s / 2.0, 0.0], dtype=np.float64) + tvec_t.flatten()
            cam_bl_list.append(bl_cam)
            world_bl_list.append(pts_3d_map[k])
            img_bl_list.append(c[BL_CORNER_INDEX])

        if len(cam_bl_list) < 3:
            raise ValueError("Could not solve PnP for at least 3 reference tags.")

        cam_bl_arr = np.array(cam_bl_list, dtype=np.float64)
        world_bl_arr = np.array(world_bl_list, dtype=np.float64)
        img_bl_arr = np.array(img_bl_list, dtype=np.float64)
        R_wc, t_wc = _solve_kabsch_rigid(world_bl_arr, cam_bl_arr)
        if len(world_bl_arr) >= 4:
            r_k, _ = cv2.Rodrigues(R_wc)
            r_ref, t_ref = cv2.solvePnPRefineLM(
                world_bl_arr,
                img_bl_arr,
                K,
                dist,
                r_k.astype(np.float64),
                t_wc.reshape(3, 1).astype(np.float64),
            )
            R_ref, _ = cv2.Rodrigues(r_ref)
            if np.trace(R_ref @ R_wc.T) > 2.0:
                R_wc, t_wc = R_ref, t_ref.flatten()
        err_kabsch = float(
            np.mean(np.linalg.norm(((R_wc @ world_bl_arr.T).T + t_wc) - cam_bl_arr, axis=1))
        )
        method_label = f"pnp_kabsch_{len(ref_names)}tags"
        err_mm = err_kabsch

        # If axis-aligned, refine using all 4*M corners with SQPNP + ITERATIVE
        if self.config.ref_tags_axis_aligned:
            obj_all: List[np.ndarray] = []
            img_all: List[np.ndarray] = []
            for k in ref_names:
                c = detected_tags[self.config.corner_ids[k]]
                p0 = pts_3d_map[k]
                obj_all.extend(
                    [
                        p0 + s * basis.e_v,                  # TL (0)
                        p0 + s * basis.e_u + s * basis.e_v,  # TR (1)
                        p0 + s * basis.e_u,                  # BR (2)
                        p0,                                  # BL (3)
                    ]
                )
                img_all.extend([c[0], c[1], c[2], c[3]])

            obj_arr = np.asarray(obj_all, dtype=np.float64)
            img_arr = np.asarray(img_all, dtype=np.float64)
            ok_sq, r_sq, t_sq = cv2.solvePnP(obj_arr, img_arr, K, dist, flags=cv2.SOLVEPNP_SQPNP)
            if ok_sq:
                ok_it, r_it, t_it = cv2.solvePnP(
                    obj_arr,
                    img_arr,
                    K,
                    dist,
                    rvec=r_sq,
                    tvec=t_sq,
                    useExtrinsicGuess=True,
                    flags=cv2.SOLVEPNP_ITERATIVE,
                )
                r_best = r_it if ok_it else r_sq
                t_best = t_it if ok_it else t_sq
                R_cand, _ = cv2.Rodrigues(r_best)
                t_cand = t_best.flatten()
                err_cand = float(
                    np.mean(np.linalg.norm(((R_cand @ world_bl_arr.T).T + t_cand) - cam_bl_arr, axis=1))
                )
                # Accept multi-corner SQPNP only if consistent with Kabsch BL alignment
                if np.trace(R_cand @ R_wc.T) > 1.5 and err_cand <= max(err_kabsch * 1.5 + 1.0, 5.0):
                    R_wc, t_wc = R_cand, t_cand
                    err_mm = err_cand
                    method_label = f"pnp_3d_{len(ref_names)}tags"

        return R_wc, t_wc, err_mm, method_label

    def _estimate_target_3d_pose(
        self,
        target_corners: np.ndarray,
        R_wc: np.ndarray,
        t_wc: np.ndarray,
        basis: _PlaneBasis,
        intrinsics: CameraIntrinsics,
    ) -> Tuple[np.ndarray, np.ndarray]:
        """
        Estimate target tag BL corner and center in world mm coordinates using IPPE_SQUARE,
        disambiguating planar pose candidates using the workspace plane normal.
        """
        s = self.config.tag_size_mm
        obj_sq = _marker_object_points_centered(s)
        n_sol, rvecs, tvecs, errs = cv2.solvePnPGeneric(
            obj_sq,
            target_corners.astype(np.float64),
            intrinsics.camera_matrix,
            intrinsics.dist_coeffs,
            flags=cv2.SOLVEPNP_IPPE_SQUARE,
        )
        if n_sol == 0:
            raise ValueError("solvePnPGeneric failed on target tag.")

        best_idx = 0
        if n_sol >= 2:
            errs_flat = np.asarray(errs, dtype=np.float64).flatten()
            # If the second solution also has reasonable reprojection error, prefer the one
            # whose tag +Z normal aligns best with the workspace plane normal `e_n`.
            if errs_flat[1] <= max(errs_flat[0] * 3.0, 2.5):
                best_dot = -2.0
                for idx in range(n_sol):
                    R_tc, _ = cv2.Rodrigues(rvecs[idx])
                    z_world = R_wc.T @ R_tc[:, 2]
                    dot_n = float(np.dot(z_world, basis.e_n))
                    if dot_n > best_dot:
                        best_dot = dot_n
                        best_idx = idx

        R_tc, _ = cv2.Rodrigues(rvecs[best_idx])
        t_tc = np.asarray(tvecs[best_idx], dtype=np.float64).flatten()

        p_bl_cam = R_tc @ np.array([-s / 2.0, -s / 2.0, 0.0], dtype=np.float64) + t_tc
        p_center_cam = t_tc

        p_bl_world = R_wc.T @ (p_bl_cam - t_wc)
        p_center_world = R_wc.T @ (p_center_cam - t_wc)
        return p_bl_world, p_center_world

    def _evaluate_region_membership(
        self,
        target_uv: Tuple[float, float],
        basis: _PlaneBasis,
    ) -> Tuple[bool, bool, float]:
        """
        Check whether target's BL corner lies inside the quadrilateral formed by the 4
        reference tags' BL corners, and whether its footprint lies in the clear interior.
        """
        u, v = float(target_uv[0]), float(target_uv[1])
        signed_dist = float(cv2.pointPolygonTest(basis.quad_uv, (u, v), True))
        inside_square = signed_dist >= -1e-3

        # Clear interior check when workspace is near-rectangular with positive spans
        s = self.config.tag_size_mm
        u_vals = [basis.corner_uv[k][0] for k in CORNER_ORDER]
        v_vals = [basis.corner_uv[k][1] for k in CORNER_ORDER]
        u_min, u_max = min(u_vals), max(u_vals)
        v_min, v_max = min(v_vals), max(v_vals)

        # In standard square layout, corner tags occupy [u_min, u_min+s] and [u_max, u_max+s].
        # A target tag of size s fits inside the open clear region when its BL corner lies in
        # [u_min + s, u_max - s] (Wait: u_max is the BL corner of BR/TR, so right edge of clear
        # space is u_max, meaning target TR is at u + s <= u_max -> u <= u_max - s!).
        inside_clear = (
            (u >= u_min + s - 1e-3)
            and (u <= u_max - s + 1e-3)
            and (v >= v_min + s - 1e-3)
            and (v <= v_max - s + 1e-3)
        )
        return inside_square, inside_clear, signed_dist

    def process_frame(self, frame_bgr: np.ndarray) -> LocalizationResult:
        """Detect tags in `frame_bgr` and compute workspace localization."""
        detected_tags = self.detect_tags(frame_bgr)
        detected_ids = sorted(detected_tags.keys())

        ref_bl_px: Dict[str, np.ndarray] = {}
        detected_refs: List[str] = []
        missing_refs: List[str] = []

        for cname in CORNER_ORDER:
            tid = self.config.corner_ids[cname]
            if tid in detected_tags:
                detected_refs.append(cname)
                ref_bl_px[cname] = detected_tags[tid][BL_CORNER_INDEX].copy()
            else:
                missing_refs.append(cname)

        known_ids = set(self.config.corner_ids.values()) | {self.config.target_id}
        extra_ids = [tid for tid in detected_ids if tid not in known_ids]

        target_id = self.config.target_id
        target_detected = target_id in detected_tags
        target_bl_px = (
            detected_tags[target_id][BL_CORNER_INDEX].copy() if target_detected else None
        )

        if len(detected_refs) < 3:
            return LocalizationResult(
                status="NEED_MORE_REFS",
                method_used="none",
                detected_tag_ids=detected_ids,
                detected_ref_corners=detected_refs,
                missing_ref_corners=missing_refs,
                target_detected=target_detected,
                target_bl_px=target_bl_px,
                ref_bl_px=ref_bl_px,
                extra_tag_ids=extra_ids,
                detected_tags=detected_tags,
            )

        basis = _build_plane_basis(self.config.corner_xyz_mm)
        intrinsics = self._get_intrinsics(frame_bgr.shape)

        # Select backend
        pose_mode = self.config.pose_mode
        if pose_mode == "auto":
            if basis.max_nonplanar_mm > 2.0 or intrinsics.is_calibrated:
                backend = "pnp_3d"
            else:
                backend = "planar_homography"
        else:
            backend = pose_mode

        p_bl_mm: Optional[np.ndarray] = None
        p_center_mm: Optional[np.ndarray] = None
        u_bl: Optional[float] = None
        v_bl: Optional[float] = None

        if backend == "planar_homography":
            H, err_mm, method_label = self._solve_planar_homography(
                detected_tags, detected_refs, basis
            )
            H_inv = np.linalg.pinv(H)
            quad_px = cv2.perspectiveTransform(
                basis.quad_uv.astype(np.float64).reshape(-1, 1, 2), H_inv
            ).reshape(4, 2)

            if target_detected:
                c_t = detected_tags[target_id]
                t_bl_px = c_t[BL_CORNER_INDEX]
                t_center_px = c_t.mean(axis=0)
                pts_ws = cv2.perspectiveTransform(
                    np.array([t_bl_px, t_center_px], dtype=np.float64).reshape(-1, 1, 2), H
                ).reshape(2, 2)

                u_bl = float(pts_ws[0][0])
                v_bl = float(pts_ws[0][1])
                u_c, v_c = float(pts_ws[1][0]), float(pts_ws[1][1])
                p_bl_mm = basis.origin_3d + u_bl * basis.e_u + v_bl * basis.e_v
                p_center_mm = basis.origin_3d + u_c * basis.e_u + v_c * basis.e_v
        else:
            R_wc, t_wc, err_mm, method_label = self._solve_pnp_world_to_cam(
                detected_tags, detected_refs, basis, intrinsics
            )
            rvec_wc, _ = cv2.Rodrigues(R_wc)
            quad_world = np.array(
                [self.config.corner_xyz_mm[k] for k in CORNER_ORDER], dtype=np.float64
            )
            quad_px_proj, _ = cv2.projectPoints(
                quad_world, rvec_wc, t_wc.reshape(3, 1), intrinsics.camera_matrix, intrinsics.dist_coeffs
            )
            quad_px = quad_px_proj.reshape(4, 2)

            if target_detected:
                p_bl_mm, p_center_mm = self._estimate_target_3d_pose(
                    detected_tags[target_id], R_wc, t_wc, basis, intrinsics
                )
                rel = p_bl_mm - basis.origin_3d
                u_bl = float(np.dot(rel, basis.e_u))
                v_bl = float(np.dot(rel, basis.e_v))

        if not target_detected or u_bl is None or v_bl is None:
            return LocalizationResult(
                status="NO_TARGET",
                method_used=method_label,
                detected_tag_ids=detected_ids,
                detected_ref_corners=detected_refs,
                missing_ref_corners=missing_refs,
                target_detected=target_detected,
                reprojection_error_mm=err_mm,
                projected_workspace_quad_px=quad_px,
                target_bl_px=target_bl_px,
                ref_bl_px=ref_bl_px,
                extra_tag_ids=extra_ids,
                detected_tags=detected_tags,
            )

        inside_sq, inside_clear, clearance = self._evaluate_region_membership((u_bl, v_bl), basis)
        return LocalizationResult(
            status="OK",
            method_used=method_label,
            detected_tag_ids=detected_ids,
            detected_ref_corners=detected_refs,
            missing_ref_corners=missing_refs,
            target_detected=True,
            target_bl_mm=p_bl_mm,
            target_center_mm=p_center_mm,
            target_plane_uv_mm=(u_bl, v_bl),
            inside_square=inside_sq,
            inside_clear_interior=inside_clear,
            edge_clearance_mm=clearance,
            reprojection_error_mm=err_mm,
            projected_workspace_quad_px=quad_px,
            target_bl_px=target_bl_px,
            ref_bl_px=ref_bl_px,
            extra_tag_ids=extra_ids,
            detected_tags=detected_tags,
        )

    def draw_overlay(
        self,
        frame_bgr: np.ndarray,
        result: LocalizationResult,
        detected_tags: Optional[Dict[int, np.ndarray]] = None,
    ) -> np.ndarray:
        """Render rich workspace, reference BL corner, and target coordinate overlays onto a frame."""
        vis = frame_bgr.copy()
        if detected_tags is None:
            detected_tags = result.detected_tags or self.detect_tags(frame_bgr)

        # Draw subtle outlines for all detected ArUco tags
        for tid, corners in detected_tags.items():
            pts = np.round(corners).astype(np.int32).reshape(-1, 1, 2)
            if tid == self.config.target_id:
                color = (0, 220, 255)
            elif tid in self.config.corner_ids.values():
                color = (0, 220, 80)
            else:
                color = (160, 160, 160)
            cv2.polylines(vis, [pts], isClosed=True, color=color, thickness=2, lineType=cv2.LINE_AA)

        # Draw workspace quadrilateral if >= 3 reference tags are visible
        if result.projected_workspace_quad_px is not None:
            quad_int = np.round(result.projected_workspace_quad_px).astype(np.int32)
            all_four = len(result.detected_ref_corners) == 4
            poly_color = (0, 210, 80) if all_four else (0, 200, 255)
            for i in range(4):
                p1 = tuple(quad_int[i])
                p2 = tuple(quad_int[(i + 1) % 4])
                if all_four:
                    cv2.line(vis, p1, p2, poly_color, 2, cv2.LINE_AA)
                else:
                    _draw_dashed_line(vis, p1, p2, poly_color, 2)

            # Label missing corner as [EST] when running on 3 tags
            for idx, cname in enumerate(CORNER_ORDER):
                if cname in result.missing_ref_corners:
                    pt = tuple(quad_int[idx])
                    cv2.circle(vis, pt, 7, (0, 180, 255), 2, cv2.LINE_AA)
                    cv2.putText(
                        vis,
                        f"{cname} [EST]",
                        (pt[0] + 10, pt[1] - 8),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.5,
                        (0, 180, 255),
                        2,
                        cv2.LINE_AA,
                    )

        # Highlight each detected reference tag's BL corner & XYZ mm coordinates
        for cname in result.detected_ref_corners:
            pt_px = result.ref_bl_px[cname]
            px, py = int(round(pt_px[0])), int(round(pt_px[1]))
            xyz = self.config.corner_xyz_mm[cname]
            tid = self.config.corner_ids[cname]
            is_zero = cname == self.config.zero_ref_corner and np.allclose(xyz, 0.0)
            dot_color = (255, 80, 255) if is_zero else (0, 255, 100)
            cv2.circle(vis, (px, py), 7, dot_color, -1, cv2.LINE_AA)
            cv2.circle(vis, (px, py), 10, (255, 255, 255), 1, cv2.LINE_AA)

            tag_text = f"{cname}(#{tid}) [{xyz[0]:.0f},{xyz[1]:.0f},{xyz[2]:.0f}]mm"
            _put_label(vis, tag_text, (px + 10, py + 18), bg_color=(20, 40, 20), text_color=dot_color)

        # Highlight target tag BL corner & computed XYZ mm
        if result.target_detected and result.target_bl_px is not None:
            tx, ty = int(round(result.target_bl_px[0])), int(round(result.target_bl_px[1]))
            if result.inside_square is True:
                t_color = (0, 255, 255)
            elif result.inside_square is False:
                t_color = (0, 100, 255)
            else:
                t_color = (200, 200, 200)

            cv2.circle(vis, (tx, ty), 8, t_color, -1, cv2.LINE_AA)
            cv2.drawMarker(vis, (tx, ty), (0, 0, 0), cv2.MARKER_CROSS, 14, 1, cv2.LINE_AA)

            if result.target_bl_mm is not None:
                x, y, z = result.target_bl_mm
                badge = "INSIDE" if result.inside_square else "OUTSIDE"
                txt = f"Target #{self.config.target_id} [{badge}] ({x:.1f}, {y:.1f}, {z:.1f}) mm"
                _put_label(
                    vis,
                    txt,
                    (tx + 12, max(28, ty - 12)),
                    bg_color=(25, 25, 45),
                    text_color=t_color,
                )
            else:
                _put_label(
                    vis,
                    f"Target #{self.config.target_id} (waiting for >=3 ref tags)",
                    (tx + 12, max(28, ty - 12)),
                    bg_color=(40, 25, 25),
                    text_color=(180, 180, 255),
                )

        # Top HUD status bar
        h, w = vis.shape[:2]
        cv2.rectangle(vis, (0, 0), (w, 34), (20, 20, 24), -1)
        refs_str = f"Refs: {len(result.detected_ref_corners)}/4 ({','.join(result.detected_ref_corners) or '-'})"
        size_str = f"Tag: {self.config.tag_size_cm:.2f}cm ({self.config.tag_size_mm:.1f}mm)"
        dist_str = f"EdgeDist: {self.config.edge_distance_mm:.1f}mm"
        err_str = (
            f"Err: {result.reprojection_error_mm:.2f}mm"
            if result.reprojection_error_mm is not None
            else "Err: --"
        )
        hud = f"{refs_str} | {size_str} | {dist_str} | {result.method_used} | {err_str}"
        cv2.putText(
            vis,
            hud,
            (10, 23),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.52,
            (235, 235, 240),
            1,
            cv2.LINE_AA,
        )
        return vis


def _draw_dashed_line(
    img: np.ndarray,
    pt1: Tuple[int, int],
    pt2: Tuple[int, int],
    color: Tuple[int, int, int],
    thickness: int = 2,
    dash_len: int = 12,
) -> None:
    p1 = np.array(pt1, dtype=float)
    p2 = np.array(pt2, dtype=float)
    dist = float(np.linalg.norm(p2 - p1))
    if dist < 1.0:
        return
    steps = max(1, int(dist // dash_len))
    for i in range(0, steps, 2):
        a = p1 + (p2 - p1) * (i / steps)
        b = p1 + (p2 - p1) * (min(i + 1, steps) / steps)
        cv2.line(img, tuple(np.round(a).astype(int)), tuple(np.round(b).astype(int)), color, thickness, cv2.LINE_AA)


def _put_label(
    img: np.ndarray,
    text: str,
    org: Tuple[int, int],
    bg_color: Tuple[int, int, int] = (20, 20, 20),
    text_color: Tuple[int, int, int] = (255, 255, 255),
) -> None:
    font = cv2.FONT_HERSHEY_SIMPLEX
    scale = 0.48
    thick = 1
    (tw, th), baseline = cv2.getTextSize(text, font, scale, thick)
    h, w = img.shape[:2]
    x = int(np.clip(org[0], 4, max(4, w - tw - 10)))
    y = int(np.clip(org[1], th + 6, max(th + 6, h - 6)))
    cv2.rectangle(img, (x - 4, y - th - 4), (x + tw + 4, y + baseline + 2), bg_color, -1)
    cv2.putText(img, text, (x, y), font, scale, text_color, thick, cv2.LINE_AA)
