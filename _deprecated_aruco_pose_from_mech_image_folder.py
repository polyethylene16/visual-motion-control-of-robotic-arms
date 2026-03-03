import cv2
import numpy as np
import argparse
import os
import glob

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
    输入单张图，输出 ArUco 位姿列表（Marker->Camera / M->C）
    marker_length_m: marker 边长（米）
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
            print(f"[DEBUG] ID={marker_id} method={method} reproj={reproj_err:.2f}px tvec={t}")

    results.sort(key=lambda d: d["id"])
    return results


def list_images(folder: str):
    exts = ("*.png", "*.jpg", "*.jpeg", "*.bmp", "*.tif", "*.tiff")
    paths = []
    for e in exts:
        paths.extend(glob.glob(os.path.join(folder, e)))
    paths.sort()
    return paths


def folder_poses_as_array(
    folder: str,
    marker_length_m: float,
    debug: bool = False,
    choose: str = "first",          # "first" 或 "min_reproj"
    keep_missing: bool = False,     # True 则缺失用 nan 行占位，保证与图片数量对齐
):
    """
    返回:
      poses: np.ndarray, shape (N, 6), dtype float64
    其中每行: [x,y,z,rx,ry,rz]  (Marker->Camera / M->C)

    若 keep_missing=False：无 marker 的图片会被跳过，因此 N <= 图片数
    若 keep_missing=True ：无 marker 的图片对应一行 [nan,...,nan]，因此 N == 图片数
    """
    paths = list_images(folder)
    if not paths:
        raise FileNotFoundError(f"No images found in folder: {folder}")

    rows = []
    for p in paths:
        img = cv2.imread(p, cv2.IMREAD_COLOR)
        if img is None:
            if keep_missing:
                rows.append([np.nan]*6)
            continue

        poses = estimate_aruco_pose_from_image(img, marker_length_m=marker_length_m, debug=debug)

        if not poses:
            if keep_missing:
                rows.append([np.nan]*6)
            continue

        if choose == "first":
            best = poses[0]  # 按 id 排序后的第一个
        elif choose == "min_reproj":
            best = min(poses, key=lambda d: d["reproj_err_px"])
        else:
            raise ValueError("choose must be 'first' or 'min_reproj'")

        x, y, z = best["t_m"]
        rx, ry, rz = best["euler_xyz_deg"]
        rows.append([x, y, z, rx, ry, rz])

    if not rows:
        return np.zeros((0, 6), dtype=np.float64)

    return np.asarray(rows, dtype=np.float64)


def main():
    parser = argparse.ArgumentParser(description="Input a folder, output a 2D array Nx6: [x,y,z,rx,ry,rz]")
    parser.add_argument("folder", type=str, help="Folder path containing images")
    parser.add_argument("--markersize", type=float, required=True,
                        help="Marker side length in meters (e.g. 0.015)")
    parser.add_argument("--debug", action="store_true", help="Print more debug info")
    parser.add_argument("--choose", type=str, default="first", choices=["first", "min_reproj"],
                        help="If multiple markers detected, choose which one to export")
    parser.add_argument("--keep-missing", action="store_true",
                        help="Keep placeholder rows (nan) for images without valid marker")
    args = parser.parse_args()

    arr = folder_poses_as_array(
        args.folder,
        marker_length_m=args.markersize,
        debug=args.debug,
        choose=args.choose,
        keep_missing=args.keep_missing,
    )

    # 按要求格式化打印：xyz 6位小数，角度 3位小数
    for row in arr:
        x, y, z, rx, ry, rz = row.tolist()

        def fmt6(v):
            return "nan" if np.isnan(v) else f"{v:.6f}"

        def fmt3(v):
            return "nan" if np.isnan(v) else f"{v:.3f}"

        line = f"[{fmt6(x)}, {fmt6(y)}, {fmt6(z)}, {fmt3(rx)}, {fmt3(ry)}, {fmt3(rz)}]"
        print(line)
    # 需要保存的话：
    # np.save("poses.npy", arr)


if __name__ == "__main__":
    main()
