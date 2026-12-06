"""
Automated test suite for ArucoWorkspace configuration, tag generation,
4-tag & 3-tag localization (2D planar homography + 3D PnP), and GUI wiring.
"""

from __future__ import annotations

import tempfile
import tkinter as tk
import unittest
from pathlib import Path

import cv2
import numpy as np

from aruco_localizer import CameraIntrinsics, WorkspaceLocalizer
from config import WorkspaceConfig
from main import WorkspaceApp
from tag_generator import build_synthetic_workspace_image, export_workspace_tags


class TestWorkspaceConfig(unittest.TestCase):
    def test_defaults_and_mm_units(self) -> None:
        cfg = WorkspaceConfig()
        self.assertAlmostEqual(cfg.tag_size_cm, 5.0)
        self.assertAlmostEqual(cfg.tag_size_mm, 50.0)
        self.assertAlmostEqual(cfg.edge_distance_mm, 300.0)
        self.assertAlmostEqual(cfg.bl_step_mm, 350.0)
        self.assertEqual(cfg.corner_xyz_mm["BL"], [0.0, 0.0, 0.0])
        self.assertEqual(cfg.corner_xyz_mm["BR"], [350.0, 0.0, 0.0])
        self.assertEqual(cfg.corner_xyz_mm["TR"], [350.0, 350.0, 0.0])
        self.assertEqual(cfg.corner_xyz_mm["TL"], [0.0, 350.0, 0.0])

    def test_adjustable_size_distance_and_zero_ref(self) -> None:
        cfg = WorkspaceConfig(tag_size_cm=8.0, edge_distance_mm=200.0, zero_ref_corner="TR")
        self.assertAlmostEqual(cfg.tag_size_mm, 80.0)
        self.assertAlmostEqual(cfg.bl_step_mm, 280.0)
        self.assertEqual(cfg.corner_xyz_mm["TR"], [0.0, 0.0, 0.0])
        self.assertEqual(cfg.corner_xyz_mm["BL"], [-280.0, -280.0, 0.0])

        cfg_c2c = WorkspaceConfig(tag_size_cm=5.0, edge_distance_mm=300.0, distance_mode="corner_to_corner")
        self.assertAlmostEqual(cfg_c2c.bl_step_mm, 300.0)
        self.assertEqual(cfg_c2c.corner_xyz_mm["BR"], [300.0, 0.0, 0.0])

    def test_custom_hardcoded_xyz_and_json_roundtrip(self) -> None:
        custom = {
            "BL": [120.0, -175.0, 10.0],
            "BR": [470.0, -175.0, 12.0],
            "TR": [470.0, 175.0, 15.0],
            "TL": [120.0, 175.0, 13.0],
        }
        cfg = WorkspaceConfig(auto_compute_corners=False, corner_xyz_mm=custom)
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp) / "ws.json"
            cfg.save(p)
            loaded = WorkspaceConfig.load(p)
            self.assertFalse(loaded.auto_compute_corners)
            self.assertEqual(loaded.corner_xyz_mm, custom)
            loaded.shift_zero_reference("BL")
            self.assertEqual(loaded.corner_xyz_mm["BL"], [0.0, 0.0, 0.0])
            self.assertEqual(loaded.corner_xyz_mm["TR"], [350.0, 350.0, 5.0])


class TestArucoLocalization(unittest.TestCase):
    def test_four_tags_planar_inside_and_outside(self) -> None:
        cfg = WorkspaceConfig(tag_size_cm=5.0, edge_distance_mm=300.0, pose_mode="planar_homography")
        localizer = WorkspaceLocalizer(cfg)

        # Target inside clear region at (140, 210, 0) mm
        target_true = np.array([140.0, 210.0, 0.0])
        img_in, _ = build_synthetic_workspace_image(cfg, target_bl_mm=tuple(target_true), tilt_deg=25.0)
        res_in = localizer.process_frame(img_in)
        self.assertEqual(res_in.status, "OK")
        self.assertEqual(len(res_in.detected_ref_corners), 4)
        self.assertTrue(res_in.inside_square)
        self.assertTrue(res_in.inside_clear_interior)
        err_in = float(np.linalg.norm(res_in.target_bl_mm - target_true))
        self.assertLess(err_in, 1.5, f"Planar 4-tag error too high: {err_in:.3f} mm")
        # Also verify meters helper for AL5D compatibility
        np.testing.assert_allclose(res_in.target_bl_meters, res_in.target_bl_mm / 1000.0)

        # Target outside square region at (-70, 160, 0) mm
        target_out = np.array([-70.0, 160.0, 0.0])
        img_out, _ = build_synthetic_workspace_image(cfg, target_bl_mm=tuple(target_out), tilt_deg=20.0)
        res_out = localizer.process_frame(img_out)
        self.assertEqual(res_out.status, "OK")
        self.assertFalse(res_out.inside_square)
        err_out = float(np.linalg.norm(res_out.target_bl_mm - target_out))
        self.assertLess(err_out, 2.0, f"Planar outside error too high: {err_out:.3f} mm")

        # Overlay rendering sanity check
        vis = localizer.draw_overlay(img_in, res_in)
        self.assertEqual(vis.shape, img_in.shape)

    def test_three_tags_localization_for_each_missing_corner(self) -> None:
        cfg = WorkspaceConfig(tag_size_cm=6.0, edge_distance_mm=240.0, pose_mode="planar_homography")
        localizer = WorkspaceLocalizer(cfg)
        target_true = np.array([180.0, 110.0, 0.0])

        for missing in ("BL", "BR", "TR", "TL"):
            visible = [c for c in ("BL", "BR", "TR", "TL") if c != missing]
            img, _ = build_synthetic_workspace_image(
                cfg,
                target_bl_mm=tuple(target_true),
                visible_corners=visible,
                tilt_deg=25.0,
            )
            res = localizer.process_frame(img)
            self.assertEqual(res.status, "OK", f"Failed with missing={missing}")
            self.assertEqual(res.missing_ref_corners, [missing])
            self.assertTrue(res.inside_square)
            err = float(np.linalg.norm(res.target_bl_mm - target_true))
            self.assertLess(err, 2.0, f"3-tag error (missing {missing}) too high: {err:.3f} mm")

    def test_need_more_refs_and_no_target(self) -> None:
        cfg = WorkspaceConfig()
        localizer = WorkspaceLocalizer(cfg)

        img_two, _ = build_synthetic_workspace_image(cfg, visible_corners=("BL", "BR"))
        res_two = localizer.process_frame(img_two)
        self.assertEqual(res_two.status, "NEED_MORE_REFS")
        self.assertEqual(len(res_two.detected_ref_corners), 2)

        img_no_t, _ = build_synthetic_workspace_image(cfg, include_target=False)
        res_no_t = localizer.process_frame(img_no_t)
        self.assertEqual(res_no_t.status, "NO_TARGET")
        self.assertIsNotNone(res_no_t.projected_workspace_quad_px)

    def test_3d_pnp_with_elevated_target_and_custom_al5d_frame(self) -> None:
        # Simulate workspace anchored in AL5D-like frame (mm) with target raised by Z = +35 mm
        cfg = WorkspaceConfig(
            tag_size_cm=5.0,
            edge_distance_mm=300.0,
            origin_offset_mm=[100.0, -175.0, 15.0],
            pose_mode="pnp_3d",
        )
        target_true = np.array([240.0, 20.0, 50.0])  # 35 mm above the Z=15 mm workspace plane
        img, K = build_synthetic_workspace_image(
            cfg,
            target_bl_mm=tuple(target_true),
            visible_corners=("BL", "BR", "TL"),  # Also test 3D PnP with 3 tags!
            tilt_deg=28.0,
        )
        intrinsics = CameraIntrinsics(K, None, is_calibrated=True, image_size=(1280, 960))
        localizer = WorkspaceLocalizer(cfg, intrinsics=intrinsics)
        res = localizer.process_frame(img)

        self.assertEqual(res.status, "OK")
        self.assertTrue(res.inside_square)
        err = float(np.linalg.norm(res.target_bl_mm - target_true))
        self.assertLess(err, 3.0, f"3D PnP error too high: {err:.3f} mm (got {res.target_bl_mm})")

    def test_rotated_reference_tags_fallback(self) -> None:
        # Rotate two reference tags around their BL corners; both planar & 3D PnP should stay accurate
        rotations = {"BR": 35.0, "TL": -25.0, "TARGET": 40.0}
        target_true = np.array([195.0, 145.0, 0.0])

        cfg_planar = WorkspaceConfig(pose_mode="planar_homography")
        img, K = build_synthetic_workspace_image(
            cfg_planar,
            target_bl_mm=tuple(target_true),
            tilt_deg=18.0,
            tag_rotations_deg=rotations,
        )
        res_p = WorkspaceLocalizer(cfg_planar).process_frame(img)
        self.assertEqual(res_p.status, "OK")
        self.assertEqual(res_p.method_used, "planar_homography_4pt")
        err_p = float(np.linalg.norm(res_p.target_bl_mm - target_true))
        self.assertLess(err_p, 1.5, f"Rotated planar error too high: {err_p:.3f} mm")

        cfg_3d = WorkspaceConfig(pose_mode="pnp_3d")
        intr = CameraIntrinsics(K, None, is_calibrated=True, image_size=(1280, 960))
        res_3d = WorkspaceLocalizer(cfg_3d, intrinsics=intr).process_frame(img)
        self.assertEqual(res_3d.status, "OK")
        self.assertEqual(res_3d.method_used, "pnp_kabsch_4tags")
        err_xy = float(np.linalg.norm(res_3d.target_bl_mm[:2] - target_true[:2]))
        err_3d = float(np.linalg.norm(res_3d.target_bl_mm - target_true))
        self.assertLess(err_xy, 1.5, f"Rotated 3D Kabsch XY error too high: {err_xy:.3f} mm")
        self.assertLess(err_3d, 4.0, f"Rotated 3D Kabsch 3D error too high: {err_3d:.3f} mm")


class TestTagGeneratorAndGUI(unittest.TestCase):
    def test_export_printable_tags_detectable(self) -> None:
        cfg = WorkspaceConfig(tag_size_cm=4.5)
        localizer = WorkspaceLocalizer(cfg)
        with tempfile.TemporaryDirectory() as tmp:
            saved = export_workspace_tags(cfg, tmp, dpi=150)
            self.assertEqual(set(saved.keys()), {"BL", "BR", "TR", "TL", "TARGET"})
            expected_ids = {
                "BL": cfg.corner_ids["BL"],
                "BR": cfg.corner_ids["BR"],
                "TR": cfg.corner_ids["TR"],
                "TL": cfg.corner_ids["TL"],
                "TARGET": cfg.target_id,
            }
            for role, path in saved.items():
                img = cv2.imread(str(path))
                self.assertIsNotNone(img)
                det = localizer.detect_tags(img)
                self.assertIn(expected_ids[role], det)

    def test_gui_smoke_demo_mode(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            cfg_path = Path(tmp) / "workspace_config.json"
            root = tk.Tk()
            root.withdraw()
            try:
                app = WorkspaceApp(root, config_path=cfg_path, demo=True)
                app._process_tick()
                self.assertEqual(app.var_inside_badge.get()[:13], "INSIDE SQUARE")

                # Adjust tag size in cm & edge distance in mm programmatically
                app.var_tag_size_cm.set("6.0")
                app.var_edge_dist_mm.set("250.0")
                app._apply_inputs()
                self.assertAlmostEqual(app.config.tag_size_mm, 60.0)
                self.assertAlmostEqual(app.config.bl_step_mm, 310.0)

                app._on_zero_ref_selected()
                app._on_save_config()
                self.assertTrue(cfg_path.exists())
            finally:
                app._release_capture()
                root.destroy()


if __name__ == "__main__":
    unittest.main(verbosity=2)
