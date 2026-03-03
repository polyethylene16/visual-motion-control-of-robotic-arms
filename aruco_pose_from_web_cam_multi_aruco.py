"""
ArUco检测 + 机械臂TCP位姿采集（RTSP版）
功能：
1. 检测ArUco码，计算并显示 Marker->Camera (M->C) 位姿
2. 实时获取机械臂TCP位姿并显示
3. 按s同步保存：
   - aruco_pose_id0.txt（ID0 10cm marker）
   - aruco_pose_id1.txt（ID1 1.5cm marker）
   - aruco_pose_id2.txt（ID2 4cm marker）
   - robot_tcp.txt（机械臂位姿）
   - images/文件夹下的原始相机图片
4. 按c清空保存的位姿文件和图片文件夹
5. 按r重新连接机械臂
"""

import os
import sys

# ========== 环境变量设置（必须在最开头，import jkrc之前）==========
SDK_PATH = '/home/nvidia/Downloads/HD/jaka-python-sdk'

# 设置 LD_LIBRARY_PATH（动态库路径）
ld_path = os.environ.get('LD_LIBRARY_PATH', '')
if SDK_PATH not in ld_path:
    os.environ['LD_LIBRARY_PATH'] = SDK_PATH + ':' + ld_path
    os.execv(sys.executable, [sys.executable] + sys.argv)

# 设置 PYTHONPATH（Python模块路径）
if SDK_PATH not in sys.path:
    sys.path.insert(0, SDK_PATH)
# =============================================================================

import cv2
import numpy as np
import argparse
import traceback
import math
import jkrc
from collections import deque
from datetime import datetime
import shutil

# ========== 核心优化：ARM64/4K专属加速 ==========
cv2.setNumThreads(1)
cv2.setUseOptimized(True)

# =========================
# 参数解析
# =========================
parser = argparse.ArgumentParser(description='ArUco检测 + 机械臂TCP位姿采集（RTSP版）')
parser.add_argument('--no-kalman', action='store_true', help='关闭角点卡尔曼滤波（默认开启）')
parser.add_argument('--rtsp-url', type=str, default='rtsp://admin:@192.168.1.10:554/stream1', help='RTSP流地址')
parser.add_argument('--robot-ip', type=str, default='192.168.1.106', help='机械臂IP地址')
parser.add_argument('--debug', action='store_true', help='输出更多调试信息')
parser.add_argument('--image-dir', type=str, default='web_images', help='图片保存目录')
args = parser.parse_args()

USE_KALMAN = not args.no_kalman
RTSP_URL = args.rtsp_url
ROBOT_IP = args.robot_ip
DEBUG = args.debug
IMAGE_DIR = args.image_dir

# ========== ArUco Marker配置 ==========
# ID 0: 10cm marker
# ID 1: 1.5cm marker  
# ID 2: 4cm marker
VALID_MARKER_IDS = [0, 1, 2]
MARKER_LENGTHS = {
    0: 0.10,   # 10cm
    1: 0.015,  # 1.5cm
    2: 0.04,   # 4cm
}

# 位姿保存文件名
POSE_FILES = {
    0: "aruco_pose_id0.txt",  # 10cm marker
    1: "aruco_pose_id1.txt",  # 1.5cm marker
    2: "aruco_pose_id2.txt",  # 4cm marker
}
ROBOT_TCP_FILE = "robot_tcp.txt"

# 可视化参数
CORNER_RADIUS = 3
LINE_THICKNESS = 2
FONT_SCALE_SMALL = 0.8
FONT_SCALE_MID = 1.0
FONT = cv2.FONT_HERSHEY_SIMPLEX

# ArUco
ARUCO_DICT = cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_4X4_50)

# 相机内参
CAMERA_MATRIX = np.array([[1320.71, 0, 1558.95],
                          [0, 1174.18, 1008.01],
                          [0, 0, 1]], dtype=np.float64)
DIST_COEFFS = np.array([-0.00801857, -0.0341903, 0.000328345, 0.000181473, 0.0105042], dtype=np.float64)

# 角点卡尔曼参数
KF_STATE_DIM = 8
KF_MEASURE_DIM = 8
KF_Q = np.eye(KF_STATE_DIM, dtype=np.float32) * 0.1
KF_R = np.eye(KF_MEASURE_DIM, dtype=np.float32) * 0.05
KF_P_INIT = np.eye(KF_STATE_DIM, dtype=np.float32) * 1.0

# 缓存
marker_kf_cache = {}
marker_rot_cache = {}
marker_pose_cache = {}
marker_velocity_cache = {}
marker_anomaly_cache = {}

LOST_THRESHOLD = 30

# ========== Gating阈值 ==========
REPROJ_ERR_WARN_PX = 8.0
REPROJ_ERR_MAX_PX = 20.0

ANGLE_JUMP_WARN_DEG = 15.0
ANGLE_JUMP_MAX_DEG = 40.0

TRANS_JUMP_WARN_M = 0.03
TRANS_JUMP_MAX_M = 0.12

MOTION_THRESHOLD_MULTIPLIER = 2.0
ANOMALY_CONFIRM_FRAMES = 3

ROT_SLERP_ALPHA_NORMAL = 0.35
ROT_SLERP_ALPHA_CAUTIOUS = 0.15
TRANS_EMA_ALPHA_NORMAL = 0.40
TRANS_EMA_ALPHA_CAUTIOUS = 0.15

VELOCITY_WINDOW_SIZE = 5

# 位姿保存相关
first_save = True
saved_poses_count = {0: 0, 1: 0, 2: 0}  # 每个ID单独计数
saved_images_count = 0  # 保存的图片数量

# 机械臂全局对象
robot = None
robot_connected = False

# =========================
# 图片保存相关函数
# =========================
def ensure_image_dir():
    """确保图片保存目录存在"""
    if not os.path.exists(IMAGE_DIR):
        os.makedirs(IMAGE_DIR)
        print(f"📁 创建图片保存目录: {IMAGE_DIR}")

def save_image(frame):
    """保存原始相机图片"""
    global saved_images_count
    
    ensure_image_dir()
    
    # 生成文件名：序号_时间戳.png
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")[:-3]  # 精确到毫秒
    filename = f"{saved_images_count:04d}_{timestamp}.png"
    filepath = os.path.join(IMAGE_DIR, filename)
    
    try:
        cv2.imwrite(filepath, frame)
        saved_images_count += 1
        print(f"📷 保存图片: {filepath}")
        return True, filename
    except Exception as e:
        print(f"⚠️  保存图片失败: {str(e)}")
        return False, None

def clear_images():
    """清空图片文件夹"""
    global saved_images_count
    
    try:
        if os.path.exists(IMAGE_DIR):
            shutil.rmtree(IMAGE_DIR)
            os.makedirs(IMAGE_DIR)
            print(f"📁 已清空图片目录: {IMAGE_DIR}")
        saved_images_count = 0
    except Exception as e:
        print(f"⚠️  清空图片目录失败: {str(e)}")

# =========================
# 机械臂相关函数
# =========================
def connect_robot():
    """连接机械臂"""
    global robot, robot_connected
    try:
        robot = jkrc.RC(ROBOT_IP)
        ret = robot.login()
        if ret[0] == 0:
            robot_connected = True
            print(f"✅ 机械臂连接成功: {ROBOT_IP}")
            return True
        else:
            robot_connected = False
            print(f"⚠️  机械臂登录失败，错误码: {ret}")
            return False
    except Exception as e:
        robot_connected = False
        print(f"⚠️  机械臂连接异常: {str(e)}")
        return False

def disconnect_robot():
    """断开机械臂连接"""
    global robot, robot_connected
    if robot is not None:
        try:
            robot.logout()
            print("✅ 机械臂已断开连接")
        except:
            pass
    robot_connected = False

def get_robot_tcp_pose():
    """
    获取机械臂末端位姿
    返回: (x, y, z, rx, ry, rz) 单位：米、度
          如果获取失败返回 None
    """
    global robot, robot_connected
    if not robot_connected or robot is None:
        return None
    
    try:
        ret = robot.get_tcp_position()
        if ret[0] == 0:
            tcp_data = ret[1]
            x = tcp_data[0] / 1000.0
            y = tcp_data[1] / 1000.0
            z = tcp_data[2] / 1000.0
            rx = np.degrees(tcp_data[3])
            ry = np.degrees(tcp_data[4])
            rz = np.degrees(tcp_data[5])
            return (x, y, z, rx, ry, rz)
        else:
            return None
    except Exception as e:
        if DEBUG:
            print(f"⚠️  获取机械臂位姿异常: {str(e)}")
        return None

# =========================
# 几何工具
# =========================
def euler_from_rotmat_xyz(R_mat):
    """返回 XYZ 内旋欧拉角，单位 deg。"""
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
    e = np.array([x, y, z]) * 180 / np.pi
    e = (e + 180) % 360 - 180
    return e

# =========================
# 四元数工具
# =========================
def rotmat_to_quat(R):
    tr = np.trace(R)
    if tr > 0:
        S = math.sqrt(tr + 1.0) * 2
        w = 0.25 * S
        x = (R[2, 1] - R[1, 2]) / S
        y = (R[0, 2] - R[2, 0]) / S
        z = (R[1, 0] - R[0, 1]) / S
    else:
        if (R[0, 0] > R[1, 1]) and (R[0, 0] > R[2, 2]):
            S = math.sqrt(1.0 + R[0, 0] - R[1, 1] - R[2, 2]) * 2
            w = (R[2, 1] - R[1, 2]) / S
            x = 0.25 * S
            y = (R[0, 1] + R[1, 0]) / S
            z = (R[0, 2] + R[2, 0]) / S
        elif R[1, 1] > R[2, 2]:
            S = math.sqrt(1.0 + R[1, 1] - R[0, 0] - R[2, 2]) * 2
            w = (R[0, 2] - R[2, 0]) / S
            x = (R[0, 1] + R[1, 0]) / S
            y = 0.25 * S
            z = (R[1, 2] + R[2, 1]) / S
        else:
            S = math.sqrt(1.0 + R[2, 2] - R[0, 0] - R[1, 1]) * 2
            w = (R[1, 0] - R[0, 1]) / S
            x = (R[0, 2] + R[2, 0]) / S
            y = (R[1, 2] + R[2, 1]) / S
            z = 0.25 * S
    q = np.array([w, x, y, z], dtype=np.float64)
    return q / np.linalg.norm(q)

def quat_to_rotmat(q):
    w, x, y, z = q
    R = np.array([
        [1 - 2*(y*y + z*z),     2*(x*y - z*w),     2*(x*z + y*w)],
        [    2*(x*y + z*w), 1 - 2*(x*x + z*z),     2*(y*z - x*w)],
        [    2*(x*z - y*w),     2*(y*z + x*w), 1 - 2*(x*x + y*y)]
    ], dtype=np.float64)
    return R

def quat_slerp(q0, q1, t):
    dot = float(np.dot(q0, q1))
    if dot < 0.0:
        q1 = -q1
        dot = -dot
    dot = min(1.0, max(-1.0, dot))

    if dot > 0.9995:
        q = q0 + t * (q1 - q0)
        return q / np.linalg.norm(q)

    theta_0 = math.acos(dot)
    sin_theta_0 = math.sin(theta_0)
    theta = theta_0 * t
    sin_theta = math.sin(theta)
    s0 = math.cos(theta) - dot * sin_theta / sin_theta_0
    s1 = sin_theta / sin_theta_0
    q = (s0 * q0) + (s1 * q1)
    return q / np.linalg.norm(q)

def rotation_angle_deg(Ra, Rb):
    R = Ra.T @ Rb
    cosv = (np.trace(R) - 1.0) / 2.0
    cosv = min(1.0, max(-1.0, float(cosv)))
    return math.degrees(math.acos(cosv))

# =========================
# 速度估计
# =========================
def estimate_velocity(marker_id, t_new):
    if marker_id not in marker_velocity_cache:
        marker_velocity_cache[marker_id] = deque(maxlen=VELOCITY_WINDOW_SIZE)
    
    history = marker_velocity_cache[marker_id]
    
    if len(history) > 0:
        t_prev = history[-1]
        velocity = np.linalg.norm(t_new - t_prev)
    else:
        velocity = 0.0
    
    history.append(t_new.copy())
    
    if len(history) >= 2:
        velocities = [np.linalg.norm(history[i] - history[i-1]) for i in range(1, len(history))]
        return np.mean(velocities)
    return velocity

def is_in_motion(marker_id):
    if marker_id not in marker_velocity_cache:
        return False
    history = marker_velocity_cache[marker_id]
    if len(history) < 2:
        return False
    
    velocities = [np.linalg.norm(history[i] - history[i-1]) for i in range(1, len(history))]
    avg_velocity = np.mean(velocities)
    
    return avg_velocity > 0.005

# =========================
# 异常帧管理
# =========================
def update_anomaly_count(marker_id, is_anomaly):
    if marker_id not in marker_anomaly_cache:
        marker_anomaly_cache[marker_id] = 0
    
    if is_anomaly:
        marker_anomaly_cache[marker_id] += 1
    else:
        marker_anomaly_cache[marker_id] = 0
    
    return marker_anomaly_cache[marker_id] >= ANOMALY_CONFIRM_FRAMES

# =========================
# 角点卡尔曼
# =========================
def init_kalman_filter(init_corners):
    kf = cv2.KalmanFilter(KF_STATE_DIM, KF_MEASURE_DIM)
    kf.transitionMatrix = np.eye(KF_STATE_DIM, dtype=np.float32)
    kf.measurementMatrix = np.eye(KF_MEASURE_DIM, dtype=np.float32)
    kf.processNoiseCov = KF_Q.copy()
    kf.measurementNoiseCov = KF_R.copy()
    kf.errorCovPost = KF_P_INIT.copy()
    init_state = init_corners.flatten().astype(np.float32).reshape(-1, 1)
    kf.statePost = init_state
    return kf

def apply_kalman_filter(kf, measure_corners):
    kf.predict()
    measurement = measure_corners.flatten().astype(np.float32).reshape(-1, 1)
    kf.correct(measurement)
    filtered_corners = kf.statePost.flatten().astype(np.float64).reshape(4, 2)
    return filtered_corners

# =========================
# 重投影误差
# =========================
def calc_reproj_error(obj_pts, img_pts, rvec, tvec, K, dist):
    proj, _ = cv2.projectPoints(obj_pts, rvec, tvec, K, dist)
    proj = proj.reshape(-1, 2)
    err = np.linalg.norm(proj - img_pts, axis=1)
    return float(np.mean(err))

# =========================
# PnP
# =========================
def solve_pnp_best(obj_pts, img_pts, K, dist, use_guess=False, rvec_guess=None, tvec_guess=None):
    candidates = []

    try:
        if use_guess:
            ok, r, t = cv2.solvePnP(
                obj_pts, img_pts, K, dist,
                rvec=rvec_guess, tvec=tvec_guess,
                useExtrinsicGuess=True,
                flags=cv2.SOLVEPNP_IPPE_SQUARE
            )
        else:
            ok, r, t = cv2.solvePnP(
                obj_pts, img_pts, K, dist,
                flags=cv2.SOLVEPNP_IPPE_SQUARE
            )
        if ok:
            err = calc_reproj_error(obj_pts, img_pts, r, t, K, dist)
            candidates.append((err, r, t, "IPPE_SQ"))
    except Exception:
        pass

    try:
        if use_guess:
            ok, r, t = cv2.solvePnP(
                obj_pts, img_pts, K, dist,
                rvec=rvec_guess, tvec=tvec_guess,
                useExtrinsicGuess=True,
                flags=cv2.SOLVEPNP_ITERATIVE
            )
        else:
            ok, r, t = cv2.solvePnP(
                obj_pts, img_pts, K, dist,
                flags=cv2.SOLVEPNP_ITERATIVE
            )
        if ok:
            err = calc_reproj_error(obj_pts, img_pts, r, t, K, dist)
            candidates.append((err, r, t, "ITER"))
    except Exception:
        pass

    if not candidates:
        return False, None, None, None, None

    err, rvec, tvec, method = min(candidates, key=lambda x: x[0])
    return True, rvec, tvec, err, method

# =========================
# ArUco检测（支持不同尺寸marker）
# =========================
def detect_aruco(frame):
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
    gray_clahe = clahe.apply(gray)
    gray_blur = cv2.GaussianBlur(gray_clahe, (3, 3), 0)

    gray_denoised = cv2.medianBlur(gray_blur, 3)
    laplacian = cv2.Laplacian(gray_denoised, cv2.CV_64F)
    gray_edges = cv2.convertScaleAbs(laplacian)
    gray_final = cv2.addWeighted(gray_denoised, 0.7, gray_edges, 0.3, 0)
    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (3, 3))
    gray_morph = cv2.morphologyEx(gray_final, cv2.MORPH_OPEN, kernel)
    gray_morph = cv2.morphologyEx(gray_morph, cv2.MORPH_CLOSE, kernel)

    try:
        detector_params = cv2.aruco.DetectorParameters()
        detector = cv2.aruco.ArucoDetector(ARUCO_DICT, detector_params)
        corners, ids, _ = detector.detectMarkers(gray_morph)
    except Exception:
        detector_params = cv2.aruco.DetectorParameters_create()
        corners, ids, _ = cv2.aruco.detectMarkers(gray_morph, ARUCO_DICT, parameters=detector_params)

    result = {}
    detected_ids = []

    if ids is None or len(ids) == 0:
        for mid in list(marker_kf_cache.keys()):
            marker_kf_cache[mid]["lost_count"] += 1
            if marker_kf_cache[mid]["lost_count"] > LOST_THRESHOLD:
                marker_kf_cache.pop(mid, None)
                marker_pose_cache.pop(mid, None)
                marker_rot_cache.pop(mid, None)
                marker_velocity_cache.pop(mid, None)
                marker_anomaly_cache.pop(mid, None)
        return result

    ids = ids.flatten()
    valid_mask = np.isin(ids, VALID_MARKER_IDS)
    if not np.any(valid_mask):
        return result

    valid_ids = ids[valid_mask]
    valid_corners = [corners[i] for i in np.where(valid_mask)[0]]
    unique_ids, unique_indices = np.unique(valid_ids, return_index=True)
    valid_corners = [valid_corners[i] for i in unique_indices]

    for i, marker_id in enumerate(unique_ids):
        marker_id = int(marker_id)
        raw_corners = valid_corners[i].reshape(4, 2)
        detected_ids.append(marker_id)

        # 根据marker ID获取对应的尺寸
        marker_length = MARKER_LENGTHS.get(marker_id, 0.10)
        
        # 构建该marker的3D点
        obj_pts = np.array([
            [-marker_length/2,  marker_length/2, 0],
            [ marker_length/2,  marker_length/2, 0],
            [ marker_length/2, -marker_length/2, 0],
            [-marker_length/2, -marker_length/2, 0],
        ], dtype=np.float64)

        filtered_corners = raw_corners.copy()
        if USE_KALMAN:
            if marker_id not in marker_kf_cache:
                marker_kf_cache[marker_id] = {"kf": init_kalman_filter(raw_corners), "lost_count": 0}
            else:
                marker_kf_cache[marker_id]["lost_count"] = 0
                filtered_corners = apply_kalman_filter(marker_kf_cache[marker_id]["kf"], raw_corners)

        corners_subpix = filtered_corners.astype(np.float32).reshape(-1, 1, 2)
        cv2.cornerSubPix(
            gray_blur,
            corners_subpix,
            winSize=(5, 5),
            zeroZone=(-1, -1),
            criteria=(cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 30, 0.001)
        )
        refined_corners = corners_subpix.reshape(4, 2).astype(np.float64)

        use_guess = False
        rvec_guess = None
        tvec_guess = None
        if marker_id in marker_pose_cache:
            rvec_guess = marker_pose_cache[marker_id]["rvec_m2c"].copy()
            tvec_guess = marker_pose_cache[marker_id]["tvec_m2c"].copy()
            use_guess = True

        ok, rvec_m2c, tvec_m2c, reproj_err, method = solve_pnp_best(
            obj_pts, refined_corners, CAMERA_MATRIX, DIST_COEFFS,
            use_guess=use_guess, rvec_guess=rvec_guess, tvec_guess=tvec_guess
        )
        if not ok:
            continue

        if (marker_id not in marker_pose_cache) and (reproj_err > REPROJ_ERR_MAX_PX):
            if DEBUG:
                print(f"🧯 ID {marker_id} 首帧reproj过大: {reproj_err:.2f}px -> 丢弃")
            continue

        R_m2c, _ = cv2.Rodrigues(rvec_m2c)
        t_m2c = tvec_m2c.flatten()

        anomaly_level = "NORMAL"
        warn_reasons = []
        reject_reasons = []
        
        in_motion = is_in_motion(marker_id)
        thresh_mult = MOTION_THRESHOLD_MULTIPLIER if in_motion else 1.0

        if reproj_err > REPROJ_ERR_MAX_PX * thresh_mult:
            anomaly_level = "REJECT"
            reject_reasons.append(f"reproj={reproj_err:.1f}px")
        elif reproj_err > REPROJ_ERR_WARN_PX * thresh_mult:
            anomaly_level = "WARN"
            warn_reasons.append(f"reproj={reproj_err:.1f}px")

        if marker_id in marker_pose_cache:
            R_prev, _ = cv2.Rodrigues(marker_pose_cache[marker_id]["rvec_m2c"])
            t_prev = marker_pose_cache[marker_id]["tvec_m2c"].flatten()

            ang_jump = rotation_angle_deg(R_prev, R_m2c)
            trans_jump = float(np.linalg.norm(t_m2c - t_prev))

            if ang_jump > ANGLE_JUMP_MAX_DEG * thresh_mult:
                anomaly_level = "REJECT"
                reject_reasons.append(f"ang={ang_jump:.1f}°")
            elif ang_jump > ANGLE_JUMP_WARN_DEG * thresh_mult and anomaly_level != "REJECT":
                anomaly_level = "WARN"
                warn_reasons.append(f"ang={ang_jump:.1f}°")

            if trans_jump > TRANS_JUMP_MAX_M * thresh_mult:
                anomaly_level = "REJECT"
                reject_reasons.append(f"trans={trans_jump*1000:.0f}mm")
            elif trans_jump > TRANS_JUMP_WARN_M * thresh_mult and anomaly_level != "REJECT":
                anomaly_level = "WARN"
                warn_reasons.append(f"trans={trans_jump*1000:.0f}mm")

        is_anomaly = (anomaly_level == "REJECT")
        should_hold = update_anomaly_count(marker_id, is_anomaly) and (marker_id in marker_pose_cache)

        if should_hold:
            if DEBUG:
                print(f"🧯 ID {marker_id} 连续异常: {', '.join(reject_reasons)} -> HOLD_LAST")
            rvec_m2c = marker_pose_cache[marker_id]["rvec_m2c"].copy()
            tvec_m2c = marker_pose_cache[marker_id]["tvec_m2c"].copy()
            reproj_err = marker_pose_cache[marker_id]["reproj_err"]
            R_m2c, _ = cv2.Rodrigues(rvec_m2c)
            t_m2c = tvec_m2c.flatten()
            method = "HOLD"
        else:
            estimate_velocity(marker_id, t_m2c)

        if anomaly_level == "WARN" and not should_hold:
            rot_alpha = ROT_SLERP_ALPHA_CAUTIOUS
            trans_alpha = TRANS_EMA_ALPHA_CAUTIOUS
            if DEBUG:
                print(f"⚠️  ID {marker_id} 警告: {', '.join(warn_reasons)} -> 保守滤波")
        else:
            rot_alpha = ROT_SLERP_ALPHA_NORMAL
            trans_alpha = TRANS_EMA_ALPHA_NORMAL

        q_new = rotmat_to_quat(R_m2c)

        if marker_id not in marker_rot_cache:
            marker_rot_cache[marker_id] = {"q": q_new.copy()}
            q_filt = q_new.copy()
        else:
            q_prev = marker_rot_cache[marker_id]["q"]
            q_filt = quat_slerp(q_prev, q_new, rot_alpha)
            marker_rot_cache[marker_id]["q"] = q_filt

        R_filt = quat_to_rotmat(q_filt)
        rvec_m2c, _ = cv2.Rodrigues(R_filt)

        if marker_id in marker_pose_cache:
            t_prev_f = marker_pose_cache[marker_id].get("t_filt", t_m2c)
        else:
            t_prev_f = t_m2c
        t_filt = (1.0 - trans_alpha) * t_prev_f + trans_alpha * t_m2c
        tvec_m2c = t_filt.reshape(3, 1)

        if should_hold:
            status_tag = "HOLD"
        elif anomaly_level == "WARN":
            status_tag = f"{method}!"
        else:
            status_tag = method

        marker_pose_cache[marker_id] = {
            "rvec_m2c": rvec_m2c.copy(),
            "tvec_m2c": tvec_m2c.copy(),
            "t_filt": t_filt.copy(),
            "reproj_err": reproj_err,
            "method": status_tag
        }

        euler_m2c_xyz = euler_from_rotmat_xyz(R_filt)

        result[marker_id] = {
            "raw_corners": raw_corners,
            "filtered_corners": refined_corners,
            "rvec_m2c": rvec_m2c,
            "tvec_m2c": tvec_m2c,
            "R_m2c": R_filt,
            "euler_m2c_xyz": euler_m2c_xyz,
            "reproj_err": reproj_err,
            "method": status_tag,
            "marker_length": marker_length  # 保存marker尺寸信息
        }

    for mid in list(marker_kf_cache.keys()):
        if mid not in detected_ids:
            marker_kf_cache[mid]["lost_count"] += 1
            if marker_kf_cache[mid]["lost_count"] > LOST_THRESHOLD:
                marker_kf_cache.pop(mid, None)
                marker_pose_cache.pop(mid, None)
                marker_rot_cache.pop(mid, None)
                marker_velocity_cache.pop(mid, None)
                marker_anomaly_cache.pop(mid, None)

    return result

# =========================
# 绘制
# =========================
def draw_aruco(frame, aruco_result, robot_pose):
    vis = frame.copy()
    h, w = vis.shape[:2]

    info_y = 40
    
    for marker_id, data in aruco_result.items():
        corners = data["filtered_corners"].astype(int)
        rvec_m2c = data["rvec_m2c"]
        tvec_m2c = data["tvec_m2c"]
        euler_m2c = data["euler_m2c_xyz"]
        reproj = data["reproj_err"]
        method = data.get("method", "")
        marker_length = data.get("marker_length", 0.10)

        if "HOLD" in method:
            box_color = (0, 0, 255)
        elif "!" in method:
            box_color = (0, 165, 255)
        else:
            box_color = (255, 255, 0)

        cv2.polylines(vis, [corners], True, box_color, LINE_THICKNESS)
        for j, (x, y) in enumerate(corners):
            cv2.circle(vis, (x, y), CORNER_RADIUS, (0, 255, 0), -1)
            cv2.putText(vis, str(j+1), (x+6, y-6), FONT, FONT_SCALE_SMALL, (0, 255, 0), LINE_THICKNESS)
        
        center = (int(np.mean(corners[:, 0])), int(np.mean(corners[:, 1])))
        size_cm = marker_length * 100
        cv2.putText(vis, f"ID:{marker_id}({size_cm:.1f}cm)", (center[0]-40, center[1]),
                    FONT, FONT_SCALE_MID, box_color, LINE_THICKNESS)

        cv2.drawFrameAxes(vis, CAMERA_MATRIX, DIST_COEFFS, rvec_m2c, tvec_m2c, marker_length/2, LINE_THICKNESS)

        cv2.putText(vis, f"[ArUco ID{marker_id} {size_cm:.1f}cm] {method} reproj={reproj:.2f}px",
                    (20, info_y), FONT, FONT_SCALE_SMALL, (200, 200, 200), LINE_THICKNESS)
        cv2.putText(vis, f"[M->C] t(m): X:{tvec_m2c[0,0]:.4f} Y:{tvec_m2c[1,0]:.4f} Z:{tvec_m2c[2,0]:.4f}",
                    (20, info_y+30), FONT, FONT_SCALE_SMALL, (255, 0, 0), LINE_THICKNESS)
        cv2.putText(vis, f"[M->C] Euler(XYZ): {euler_m2c[0]:.1f} {euler_m2c[1]:.1f} {euler_m2c[2]:.1f} deg",
                    (20, info_y+60), FONT, FONT_SCALE_SMALL, (255, 0, 0), LINE_THICKNESS)
        
        info_y += 100

    if robot_pose is not None:
        cv2.putText(vis, f"[TCP] t(m): X:{robot_pose[0]:.4f} Y:{robot_pose[1]:.4f} Z:{robot_pose[2]:.4f}",
                    (20, info_y), FONT, FONT_SCALE_SMALL, (0, 255, 255), LINE_THICKNESS)
        cv2.putText(vis, f"[TCP] Euler(XYZ): {robot_pose[3]:.1f} {robot_pose[4]:.1f} {robot_pose[5]:.1f} deg",
                    (20, info_y+30), FONT, FONT_SCALE_SMALL, (0, 255, 255), LINE_THICKNESS)
    else:
        cv2.putText(vis, f"[TCP] t(m): NOT CONNECTED",
                    (20, info_y), FONT, FONT_SCALE_SMALL, (0, 0, 255), LINE_THICKNESS)
        cv2.putText(vis, f"[TCP] Euler(XYZ): --- deg",
                    (20, info_y+30), FONT, FONT_SCALE_SMALL, (0, 0, 255), LINE_THICKNESS)

    kalman_status = "ON" if USE_KALMAN else "OFF"
    conn_status = "Connected" if robot_connected else "Disconnected"
    total_saved = sum(saved_poses_count.values())
    
    cv2.putText(vis, f"Kalman: {kalman_status} | ArUco: {len(aruco_result)} | Robot: {conn_status} | Saved: {total_saved} | Imgs: {saved_images_count}",
                (20, h-50), FONT, FONT_SCALE_MID, (255, 255, 255), LINE_THICKNESS)
    cv2.putText(vis, "s=Save | c=Clear | r=Reconnect | p=Print | q=Quit",
                (20, h-20), FONT, FONT_SCALE_MID, (200, 200, 200), LINE_THICKNESS)
    
    return vis

# =========================
# 多文件保存与清空（CSV格式，逗号分隔）
# =========================
def save_multi_pose_files(aruco_result, robot_pose, frame):
    """
    分别保存每个ArUco码的位姿到对应文件（CSV格式，逗号分隔）：
    - aruco_pose_id0.txt（ID0 10cm marker）
    - aruco_pose_id1.txt（ID1 1.5cm marker）
    - aruco_pose_id2.txt（ID2 4cm marker）
    - robot_tcp.txt（机械臂位姿）
    - images/文件夹下的原始相机图片
    
    格式: x,y,z,rx,ry,rz
    """
    global first_save, saved_poses_count
    
    if not aruco_result:
        print("⚠️  未检测到ArUco码，无法保存")
        return False
    
    if robot_pose is None:
        print("⚠️  无法获取机械臂位姿，无法保存")
        return False
    
    mode = 'w' if first_save else 'a'
    
    try:
        # 保存机械臂位姿（逗号分隔）
        robot_pose_line = f"{robot_pose[0]:.6f},{robot_pose[1]:.6f},{robot_pose[2]:.6f},{robot_pose[3]:.4f},{robot_pose[4]:.4f},{robot_pose[5]:.4f}\n"
        with open(ROBOT_TCP_FILE, mode, encoding='utf-8') as f_robot:
            f_robot.write(robot_pose_line)
        
        # 分别保存每个检测到的ArUco码位姿（逗号分隔）
        saved_ids = []
        for marker_id, data in aruco_result.items():
            if marker_id not in POSE_FILES:
                continue
                
            tvec = data["tvec_m2c"].flatten()
            euler = data["euler_m2c_xyz"]
            marker_length = data.get("marker_length", MARKER_LENGTHS.get(marker_id, 0.10))
            size_cm = marker_length * 100
            
            # 使用逗号分隔
            aruco_pose_line = f"{tvec[0]:.6f},{tvec[1]:.6f},{tvec[2]:.6f},{euler[0]:.4f},{euler[1]:.4f},{euler[2]:.4f}\n"
            
            with open(POSE_FILES[marker_id], mode, encoding='utf-8') as f_aruco:
                f_aruco.write(aruco_pose_line)
            
            saved_poses_count[marker_id] += 1
            saved_ids.append(marker_id)
            
            print(f"📌 ArUco ID{marker_id}({size_cm:.1f}cm) M->C：X={tvec[0]:.4f}, Y={tvec[1]:.4f}, Z={tvec[2]:.4f}, RX={euler[0]:.2f}, RY={euler[1]:.2f}, RZ={euler[2]:.2f}")
        
        # 保存原始相机图片
        save_image(frame)
        
        if first_save:
            first_save = False
            print(f"✅ 首次保存，创建/清空文件（CSV格式，逗号分隔）")
        
        print(f"📌 机械臂TCP：X={robot_pose[0]:.4f}, Y={robot_pose[1]:.4f}, Z={robot_pose[2]:.4f}, RX={robot_pose[3]:.2f}, RY={robot_pose[4]:.2f}, RZ={robot_pose[5]:.2f}")
        print(f"📌 本次保存IDs: {saved_ids} | 累计: ID0={saved_poses_count[0]}, ID1={saved_poses_count[1]}, ID2={saved_poses_count[2]} | 图片: {saved_images_count}")
        
        return True
    except Exception as e:
        print(f"⚠️  保存文件失败：{str(e)}")
        return False

def clear_multi_pose_files():
    """清空所有位姿文件和图片"""
    global saved_poses_count, first_save
    try:
        # 清空所有ArUco位姿文件
        for marker_id, filename in POSE_FILES.items():
            with open(filename, 'w', encoding='utf-8') as f:
                f.write("")
        
        # 清空机械臂位姿文件
        with open(ROBOT_TCP_FILE, 'w', encoding='utf-8') as f:
            f.write("")
        
        # 清空图片文件夹
        clear_images()
        
        saved_poses_count = {0: 0, 1: 0, 2: 0}
        first_save = True
        print(f"✅ 已清空所有位姿文件：{list(POSE_FILES.values())} + {ROBOT_TCP_FILE} + {IMAGE_DIR}/")
    except Exception as e:
        print(f"⚠️  清空文件失败：{str(e)}")

# =========================
# 主循环
# =========================
def main():
    global robot_connected
    
    # 确保图片目录存在
    ensure_image_dir()
    
    # 连接机械臂
    print(f"🤖 正在连接机械臂: {ROBOT_IP}")
    connect_robot()
    
    # 使用RTSP流
    print(f"📹 正在连接RTSP流: {RTSP_URL}")
    cap = cv2.VideoCapture(RTSP_URL)
    
    if not cap.isOpened():
        print(f"❌ 无法打开RTSP流: {RTSP_URL}")
        disconnect_robot()
        return

    # 获取流信息
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    fps = cap.get(cv2.CAP_PROP_FPS)
    
    print("\n🔍 RTSP流初始化成功！")
    print(f"📌 分辨率:{width}x{height} | 帧率:{fps:.1f}fps")
    print(f"📌 Kalman(角点):{USE_KALMAN} | 有效IDs: {VALID_MARKER_IDS}")
    print(f"📌 Marker尺寸: ID0=10cm, ID1=1.5cm, ID2=4cm")
    print(f"📌 图片保存目录: {IMAGE_DIR}/")
    print(f"📌 输出格式: CSV（逗号分隔）: x,y,z,rx,ry,rz")
    print(f"📌 异常检测：警告级/拒绝级阈值 + {ANOMALY_CONFIRM_FRAMES}帧确认机制")
    print("\n📢 操作:")
    print("   q/ESC: 退出")
    print("   s: 保存位姿和原始图片")
    print("   c: 清空保存的位姿文件和图片")
    print("   r: 重新连接机械臂")
    print("   p: 打印当前 M->C 位姿")

    win = "ArUco + Robot TCP (RTSP)"
    cv2.namedWindow(win, cv2.WINDOW_NORMAL)
    cv2.resizeWindow(win, 1280, 720)

    while True:
        ret, frame = cap.read()
        if not ret:
            print("⚠️  读取RTSP流帧失败，尝试重连...")
            cap.release()
            cap = cv2.VideoCapture(RTSP_URL)
            if not cap.isOpened():
                print("❌ RTSP重连失败")
                break
            continue

        # 保存原始帧的副本（在任何处理之前）
        raw_frame = frame.copy()

        try:
            aruco_result = detect_aruco(frame)
        except Exception as e:
            print(f"⚠️  检测出错: {type(e).__name__} - {e}")
            aruco_result = {}

        robot_pose = get_robot_tcp_pose()
        
        vis = draw_aruco(frame, aruco_result, robot_pose)
        cv2.imshow(win, vis)

        key = cv2.waitKey(1) & 0xFF
        if key == ord('q') or key == 27:
            print("📤 退出程序")
            break

        elif key == ord('s'):
            save_multi_pose_files(aruco_result, robot_pose, raw_frame)

        elif key == ord('c'):
            clear_multi_pose_files()

        elif key == ord('r'):
            print("🔄 正在重新连接机械臂...")
            disconnect_robot()
            connect_robot()

        elif key == ord('p'):
            if not aruco_result:
                print("⚠️  未检测到ArUco码")
                continue
            print("\n📊 当前位姿（Marker->Camera / M->C）:")
            for mid, data in aruco_result.items():
                t = data["tvec_m2c"].flatten()
                e = data["euler_m2c_xyz"]
                size_cm = data.get("marker_length", 0.10) * 100
                print(f"=== ID {mid} ({size_cm:.1f}cm) === {data.get('method','')} reproj={data['reproj_err']:.2f}px")
                print(f"  t(m): X={t[0]:.4f}, Y={t[1]:.4f}, Z={t[2]:.4f}")
                print(f"  Euler(XYZ deg): {e[0]:.2f}, {e[1]:.2f}, {e[2]:.2f}")
            if robot_pose:
                print(f"=== 机械臂TCP ===")
                print(f"  t(m): X={robot_pose[0]:.4f}, Y={robot_pose[1]:.4f}, Z={robot_pose[2]:.4f}")
                print(f"  Euler(deg): RX={robot_pose[3]:.2f}, RY={robot_pose[4]:.2f}, RZ={robot_pose[5]:.2f}")

    cap.release()
    cv2.destroyAllWindows()
    disconnect_robot()
    print("✅ 退出完成")

if __name__ == "__main__":
    try:
        main()
    except Exception as e:
        print(f"❌ 程序异常: {type(e).__name__} - {e}")
        traceback.print_exc()
        disconnect_robot()
        sys.exit(1)
