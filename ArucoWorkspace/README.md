# ArUco 6x6_250 Workspace Localizer

Camera-based workspace localization for detecting **4 corner reference tags** and **1 movable target tag** from the OpenCV `DICT_6X6_250` library, reporting target coordinates in **millimeters (mm)** for future integration with the **Lynxmotion AL5D** arm (`Kinematics/`).

---

## Folder Contents

- **`main.py`** — Live camera + Tkinter control window (with `--demo`, `--source`, and `--cv-only` options).
- **`aruco_localizer.py`** — Detection and localization engine (`WorkspaceLocalizer`), supporting both zero-calibration **Planar Homography** and **3D PnP** (`pnp_3d`).
- **`config.py`** & **`workspace_config.json`** — Hardcoded defaults + persistent JSON settings.
- **`tag_generator.py`** — Exports 300 DPI printable PNGs for IDs `0–4` (`DICT_6X6_250`) with a red **BL (Ref)** dot outside the quiet zone.
- **`calibrate_camera.py`** — Optional chessboard camera calibration tool (`camera_calibration.json`) for full 3D `(X, Y, Z)` millimeter height tracking.
- **`test_localizer.py`** — Automated unit and synthetic-camera verification tests.

---

## Coordinate & Geometry Conventions

- **Reference Point on Every Tag**: The **Bottom-Left (BL)** corner of the printed tag (OpenCV ArUco corner index `3`).
- **Units**:
  - Tag side length is adjustable in **cm** (default `5.0 cm` = `50.0 mm`).
  - All workspace distances, corner coordinates, and localized target outputs are in **millimeters (mm)**.
- **Default Square Layout (`30 cm` = `300 mm` edge-to-edge gap)**:
  - `BL` (Tag ID `0`, Zero Reference): `(0.0, 0.0, 0.0) mm`
  - `BR` (Tag ID `1`): `(350.0, 0.0, 0.0) mm`
  - `TR` (Tag ID `2`): `(350.0, 350.0, 0.0) mm`
  - `TL` (Tag ID `3`): `(0.0, 350.0, 0.0) mm`
  - `Target` (Tag ID `4`): placed anywhere inside (or near) the square region.
- **3-Tag Occlusion Support**: Whenever **3 or 4** of the reference tags are visible, the localizer maps the square region and computes the target tag's `(X, Y, Z)` coordinates in mm.

---

## Quick Start

Run the live camera + control panel from `ArucoWorkspace/`:

```bash
python main.py
```

### Useful Modes

```bash
# Preview immediately without a webcam using a synthetic 3D scene
python main.py --demo

# Run on a photo or recorded video
python main.py --source path/to/frame.png

# Pure OpenCV window (no Tkinter panel)
python main.py --cv-only

# Export printable DICT_6X6_250 tags at the configured size (cm)
python tag_generator.py

# Optional: calibrate your camera with a 9x6 chessboard for 3D height (Z)
python calibrate_camera.py --camera 0 --cols 9 --rows 6 --square-mm 25.0

# Run automated verification tests
python -m unittest test_localizer.py -v
```

---

## Future Integration with `Kinematics/AL5D_IK.py`

When you are ready to connect this to the AL5D arm:

1. Switch to **Custom XYZ** in the GUI (or edit `DEFAULT_CORNER_XYZ_MM` in `config.py`) and enter the physical `(X, Y, Z)` coordinates in **mm** of each reference tag's BL corner measured in the AL5D base frame.
2. Call `WorkspaceLocalizer.process_frame(frame)` and read `result.target_bl_mm` (mm) or `result.target_bl_meters` (meters, ready for `Kinematics/AL5D_IK.py`'s `solve(p_goal, pitch_goal)`).
