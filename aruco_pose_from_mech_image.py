import cv2
import numpy as np
import argparse
import math

# -------------------------
# 配置区：按你的工程保持一致
# -------------------------
VALID_MARKER_IDS = list(range(4))  # 仅 0~3

ARUCO_DICT = cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_4X4_50)

CAMERA_MATRIX = np.array([[1818.77, 0, 626.282],
                          [0, 1819.39, 515.309],
                          [0, 0, 1]], dtype=np.float64)

DIST_COEFFS = np.array([0.0, 0.0, 0.0, 0.0, 0.0],
                       dtype=np.float64)


def euler_from_rotmat_xyz(R_mat: np.ndarray) -> np.ndarray:
    """返回 XYZ 内旋欧拉角，单位 deg，范围归一到 [-180,180)."""
    sy = np.sqrt(R_mat[0, 0]**2 + R_mat[1, 0]**2)
    singular = sy < 1e-6
    if not singular:
        x = np.arctan2(R_mat[2, 1], R_mat[2, 2])
        y = np.arctan2(-R_mat[2, 0], sy)
        z = np.arctan2(R_mat[1, 0], R_mat[0, 0])
    else:
        x = np.arctan2(-R_mat[1, 2], R_mat[1, 1])
        y = np.arctan2(-R_mat[2, 0], sy)
        z = 0.0
    e = np.array([x, y, z]) * 180.0 / np.pi
    e = (e + 180.0) % 360.0 - 180.0
    return e


def calc_reproj_error(obj_pts, img_pts, rvec, tvec, K, dist) -> float:
    proj, _ = cv2.projectPoints(obj_pts, rvec, tvec, K, dist)
    proj = proj.reshape(-1, 2)
    err = np.linalg.norm(proj - img_pts, axis=1)
    return float(np.mean(err))


def solve_pnp_best(obj_pts, img_pts, K, dist):
    """同时尝试 IPPE_SQUARE 和 ITERATIVE，选平均重投影误差最小的解。"""
    candidates = []

    # IPPE_SQUARE
    try:
        ok, r, t = cv2.solvePnP(obj_pts, img_pts, K, dist, flags=cv2.SOLVEPNP_IPPE_SQUARE)
        if ok:
            err = calc_reproj_error(obj_pts, img_pts, r, t, K, dist)
            candidates.append((err, r, t, "IPPE_SQ"))
    except Exception:
        pass

    # ITERATIVE
    try:
        ok, r, t = cv2.solvePnP(obj_pts, img_pts, K, dist, flags=cv2.SOLVEPNP_ITERATIVE)
        if ok:
            err = calc_reproj_error(obj_pts, img_pts, r, t, K, dist)
            candidates.append((err, r, t, "ITER"))
    except Exception:
        pass

    if not candidates:
        return False, None, None, None, None

    err, rvec, tvec, method = min(candidates, key=lambda x: x[0])
    return True, rvec, tvec, err, method


def estimate_aruco_pose_from_image(image_bgr: np.ndarray, marker_length_m: float, debug=False):
    """
    输入单张图，输出 ArUco 位姿（Marker->Camera / M->C）
    marker_length_m: marker 边长（米），必须由外部传入以保证单位一致
    """
    if marker_length_m <= 0:
        raise ValueError("marker_length_m must be > 0")

    gray = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2GRAY)

    # 检测 marker
    try:
        detector_params = cv2.aruco.DetectorParameters()
        detector = cv2.aruco.ArucoDetector(ARUCO_DICT, detector_params)
        corners, ids, _ = detector.detectMarkers(gray)
    except Exception:
        detector_params = cv2.aruco.DetectorParameters_create()
        corners, ids, _ = cv2.aruco.detectMarkers(gray, ARUCO_DICT, parameters=detector_params)

    if ids is None or len(ids) == 0:
        return []

    ids = ids.flatten()
    results = []

    # 目标点（以 marker 中心为原点、Z=0 平面）
    L = float(marker_length_m)
    obj_pts = np.array([
        [-L/2,  L/2, 0],  # TL
        [ L/2,  L/2, 0],  # TR
        [ L/2, -L/2, 0],  # BR
        [-L/2, -L/2, 0],  # BL
    ], dtype=np.float64)

    for i, marker_id in enumerate(ids):
        marker_id = int(marker_id)
        if marker_id not in VALID_MARKER_IDS:
            continue

        img_pts = corners[i].reshape(4, 2).astype(np.float64)

        ok, rvec, tvec, reproj_err, method = solve_pnp_best(
            obj_pts, img_pts, CAMERA_MATRIX, DIST_COEFFS
        )
        if not ok:
            continue

        R, _ = cv2.Rodrigues(rvec)
        euler_xyz = euler_from_rotmat_xyz(R)
        t = tvec.flatten()

        results.append({
            "id": marker_id,
            "t_m": (float(t[0]), float(t[1]), float(t[2])),
            "euler_xyz_deg": (float(euler_xyz[0]), float(euler_xyz[1]), float(euler_xyz[2])),
            "reproj_err_px": float(reproj_err),
            "method": method,
        })

        if debug:
            print(f"[DEBUG] ID={marker_id} method={method} reproj={reproj_err:.2f}px rvec={rvec.ravel()} tvec={t}")

    # 按 ID 排序，输出稳定
    results.sort(key=lambda d: d["id"])
    return results


def main():
    parser = argparse.ArgumentParser(description="Input one image, output ArUco (Marker->Camera) pose(s)")
    parser.add_argument("image", type=str, help="Image path (png/jpg/...)")
    parser.add_argument("--markersize", type=float, required=True,
                        help="Marker side length in meters (e.g. 0.015)")
    parser.add_argument("--debug", action="store_true", help="Print more debug info")
    args = parser.parse_args()

    img = cv2.imread(args.image, cv2.IMREAD_COLOR)
    if img is None:
        raise FileNotFoundError(f"Cannot read image: {args.image}")

    poses = estimate_aruco_pose_from_image(img, marker_length_m=args.markersize, debug=args.debug)

    if not poses:
        print("No valid ArUco markers detected (IDs allowed: 0~3).")
        return

    print(f"Detected {len(poses)} marker(s). Output is Marker->Camera (M->C).")
    for p in poses:
        x, y, z = p["t_m"]
        rx, ry, rz = p["euler_xyz_deg"]
        print(f"{x:.6f},{y:.6f},{z:.6f},{rx:.3f},{ry:.3f},{rz:.3f}")


if __name__ == "__main__":
    main()
