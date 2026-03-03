import cv2
import numpy as np
import argparse
import os
import glob

# -------------------------
# 配置区
# -------------------------
MARKER_SIZE_M_BY_ID = {
    0: 0.10,   # 10 cm
    1: 0.015,  # 1.5 cm
    2: 0.04,   # 4 cm
}
VALID_MARKER_IDS = sorted(MARKER_SIZE_M_BY_ID.keys())

ARUCO_DICT = cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_4X4_50)

CAMERA_MATRIX = np.array([[1818.77, 0, 626.282],
                          [0, 1819.39, 515.309],
                          [0, 0, 1]], dtype=np.float64)

DIST_COEFFS = np.array([0.0, 0.0, 0.0, 0.0, 0.0], dtype=np.float64)


def euler_from_rotmat_xyz(R_mat: np.ndarray) -> np.ndarray:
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
    candidates = []

    try:
        ok, r, t = cv2.solvePnP(obj_pts, img_pts, K, dist, flags=cv2.SOLVEPNP_IPPE_SQUARE)
        if ok:
            err = calc_reproj_error(obj_pts, img_pts, r, t, K, dist)
            candidates.append((err, r, t, "IPPE_SQ"))
    except Exception:
        pass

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


def detect_markers(image_bgr: np.ndarray):
    gray = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2GRAY)
    try:
        detector_params = cv2.aruco.DetectorParameters()
        detector = cv2.aruco.ArucoDetector(ARUCO_DICT, detector_params)
        corners, ids, _ = detector.detectMarkers(gray)
    except Exception:
        detector_params = cv2.aruco.DetectorParameters_create()
        corners, ids, _ = cv2.aruco.detectMarkers(gray, ARUCO_DICT, parameters=detector_params)
    return corners, ids


def estimate_pose_for_id(image_bgr: np.ndarray, target_id: int, debug=False):
    """
    返回 (ok, row6)
      row6: np.array([x,y,z,rx,ry,rz]) 或 nan 占位
    若同一张图里 target_id 出现多次：取 reproj_err 最小的那个
    """
    corners, ids = detect_markers(image_bgr)
    if ids is None or len(ids) == 0:
        return False, np.full((6,), np.nan, dtype=np.float64)

    ids = ids.flatten().astype(int)
    idxs = np.where(ids == int(target_id))[0]
    if idxs.size == 0:
        return False, np.full((6,), np.nan, dtype=np.float64)

    L = float(MARKER_SIZE_M_BY_ID[target_id])
    obj_pts = np.array([
        [-L/2,  L/2, 0],
        [ L/2,  L/2, 0],
        [ L/2, -L/2, 0],
        [-L/2, -L/2, 0],
    ], dtype=np.float64)

    best = None  # (reproj_err, rvec, tvec, method)
    for i in idxs:
        img_pts = corners[i].reshape(4, 2).astype(np.float64)
        ok, rvec, tvec, reproj_err, method = solve_pnp_best(obj_pts, img_pts, CAMERA_MATRIX, DIST_COEFFS)
        if not ok:
            continue
        cand = (reproj_err, rvec, tvec, method)
        if best is None or cand[0] < best[0]:
            best = cand

    if best is None:
        return False, np.full((6,), np.nan, dtype=np.float64)

    reproj_err, rvec, tvec, method = best
    R, _ = cv2.Rodrigues(rvec)
    euler_xyz = euler_from_rotmat_xyz(R)
    t = tvec.flatten()

    if debug:
        print(f"[DEBUG] ID={target_id} size={L}m method={method} reproj={reproj_err:.2f}px t={t}")

    row = np.array([t[0], t[1], t[2], euler_xyz[0], euler_xyz[1], euler_xyz[2]], dtype=np.float64)
    return True, row


def list_images(folder: str):
    exts = ("*.png", "*.jpg", "*.jpeg", "*.bmp", "*.tif", "*.tiff")
    paths = []
    for e in exts:
        paths.extend(glob.glob(os.path.join(folder, e)))
    paths.sort()
    return paths


def print_id_array(id_val: int, arr: np.ndarray):
    """
    arr: (N,6)
    xyz 6位小数，角度3位小数
    """
    print(f"\nID={id_val} array (N={arr.shape[0]}):")
    print("[")
    for row in arr:
        x, y, z, rx, ry, rz = row.tolist()

        def fmt6(v): return "nan" if np.isnan(v) else f"{v:.6f}"
        def fmt3(v): return "nan" if np.isnan(v) else f"{v:.3f}"

        print(f"  [{fmt6(x)}, {fmt6(y)}, {fmt6(z)}, {fmt3(rx)}, {fmt3(ry)}, {fmt3(rz)}],")
    print("]")


def main():
    parser = argparse.ArgumentParser(description="Group outputs by ArUco ID: one 2D array per ID")
    parser.add_argument("folder", type=str, help="Folder path containing images")
    parser.add_argument("--debug", action="store_true", help="Print more debug info")
    args = parser.parse_args()

    paths = list_images(args.folder)
    if not paths:
        raise FileNotFoundError(f"No images found in folder: {args.folder}")

    # 收集：每个ID一个list，保证长度==图片数量（缺失用nan占位）
    rows_by_id = {mid: [] for mid in VALID_MARKER_IDS}

    for p in paths:
        img = cv2.imread(p, cv2.IMREAD_COLOR)
        if img is None:
            # 图片读不到，也占位，保证对齐
            for mid in VALID_MARKER_IDS:
                rows_by_id[mid].append([np.nan]*6)
            continue

        for mid in VALID_MARKER_IDS:
            _, row6 = estimate_pose_for_id(img, mid, debug=args.debug)
            rows_by_id[mid].append(row6.tolist())

    # 转成 numpy 并打印
    for mid in VALID_MARKER_IDS:
        arr = np.asarray(rows_by_id[mid], dtype=np.float64)
        print_id_array(mid, arr)


if __name__ == "__main__":
    main()
