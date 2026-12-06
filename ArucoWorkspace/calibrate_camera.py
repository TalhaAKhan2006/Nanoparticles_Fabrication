"""
Optional chessboard camera calibration utility for 3D PnP accuracy.

Captures chessboard snapshots from a webcam (or loads calibration images from a folder)
and writes `camera_calibration.json`, which `ArucoWorkspace/main.py` automatically loads
for 3D `(X, Y, Z)` millimeter pose estimation (`pnp_3d` mode).

Usage:
    python calibrate_camera.py --camera 0 --cols 9 --rows 6 --square-mm 25.0
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import List, Tuple

import cv2
import numpy as np

from config import DEFAULT_CALIBRATION_PATH


def calibrate_from_frames(
    frames: List[np.ndarray],
    board_size: Tuple[int, int] = (9, 6),
    square_mm: float = 25.0,
) -> dict:
    """Compute camera intrinsics from a list of BGR images containing a chessboard."""
    cols, rows = board_size
    objp = np.zeros((rows * cols, 3), np.float32)
    objp[:, :2] = np.mgrid[0:cols, 0:rows].T.reshape(-1, 2) * float(square_mm)

    objpoints = []
    imgpoints = []
    img_shape = None
    criteria = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 30, 0.001)

    for frame in frames:
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY) if frame.ndim == 3 else frame
        img_shape = (gray.shape[1], gray.shape[0])
        found, corners = cv2.findChessboardCorners(gray, (cols, rows), None)
        if found:
            refined = cv2.cornerSubPix(gray, corners, (11, 11), (-1, -1), criteria)
            objpoints.append(objp)
            imgpoints.append(refined)

    if len(objpoints) < 5 or img_shape is None:
        raise ValueError(
            f"Need at least 5 valid chessboard detections, found {len(objpoints)}."
        )

    rms, K, dist, _, _ = cv2.calibrateCamera(objpoints, imgpoints, img_shape, None, None)
    return {
        "image_size": [int(img_shape[0]), int(img_shape[1])],
        "rms_reprojection_error_px": float(rms),
        "num_frames_used": len(objpoints),
        "camera_matrix": K.tolist(),
        "dist_coeffs": dist.tolist(),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Chessboard camera calibrator for ArucoWorkspace.")
    parser.add_argument("--camera", type=int, default=0, help="Camera index (default: 0)")
    parser.add_argument("--cols", type=int, default=9, help="Inner chessboard columns (default: 9)")
    parser.add_argument("--rows", type=int, default=6, help="Inner chessboard rows (default: 6)")
    parser.add_argument("--square-mm", type=float, default=25.0, help="Square size in mm (default: 25.0)")
    parser.add_argument("--out", default=str(DEFAULT_CALIBRATION_PATH), help="Output JSON path")
    args = parser.parse_args()

    cap = cv2.VideoCapture(args.camera)
    if not cap.isOpened():
        raise RuntimeError(f"Could not open camera index {args.camera}.")

    captured: List[np.ndarray] = []
    board = (args.cols, args.rows)
    print("Chessboard Calibration Controls:")
    print("  [SPACE] Capture frame when chessboard corners are highlighted")
    print("  [C]     Run calibration (need >= 5 captured frames)")
    print("  [Q]     Quit without saving")

    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                continue
            vis = frame.copy()
            gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
            found, corners = cv2.findChessboardCorners(gray, board, None)
            if found:
                cv2.drawChessboardCorners(vis, board, corners, found)

            cv2.putText(
                vis,
                f"Captured: {len(captured)} | Chessboard: {'FOUND' if found else 'not found'} | SPACE=capture C=calibrate Q=quit",
                (12, 28),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.55,
                (0, 255, 0) if found else (0, 180, 255),
                2,
                cv2.LINE_AA,
            )
            cv2.imshow("Camera Calibration", vis)
            key = cv2.waitKey(1) & 0xFF
            if key == ord(" ") and found:
                captured.append(frame.copy())
                print(f"Captured frame {len(captured)}")
            elif key in (ord("c"), ord("C")):
                if len(captured) < 5:
                    print(f"Need at least 5 frames (currently {len(captured)}).")
                    continue
                data = calibrate_from_frames(captured, board_size=board, square_mm=args.square_mm)
                Path(args.out).write_text(json.dumps(data, indent=2), encoding="utf-8")
                print(f"Saved calibration to {args.out} (RMS error: {data['rms_reprojection_error_px']:.4f} px)")
                break
            elif key in (ord("q"), ord("Q"), 27):
                break
    finally:
        cap.release()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
