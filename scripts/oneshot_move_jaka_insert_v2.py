#!/usr/bin/env python3
"""
一次性到位运动 | One-Shot Move

检测 ArUco → 计算最终目标位姿 → 一次运动到位。
与 visual_servo.py 的区别：无 gain 缩放、无 SLERP 插值、安全阈值更大。
支持按 i 键进行插入操作：切换到 2 号工具坐标系，沿 z 轴前进指定距离。

工作流：
    1. 实时画面 + ArUco 检测
    2. 按 'r'：记录当前插枪 ArUco 位姿为参考
    3. 按 'm'：计算插枪最终目标（gain=1.0），安全检查后一次到位
    4. 按 't'：记录当前取枪 ArUco 位姿为参考
    5. 按 'l'：计算取枪最终目标（gain=1.0），安全检查后一次到位
    6. 按 'i'：实时读取当前 2 号工具坐标系 TCP，沿局部 z 轴前进 --insert-cm
    7. 按 'o'：实时读取当前 2 号工具坐标系 TCP，沿局部 z 轴后退 --insert-cm（反插入）
    8. 按 'v'：开启/断开磁吸
    9. 按 'k': 归枪点
    10. 按 'h': 归枪插入
    11. 按 'a': 鱼眼相机启动
    11. 运动完成后继续显示画面，可观察残差或再按 'm'/'l' 微调
    12. 按 'q' 退出

用法：
    # 仅计算，不连机械臂
    python scripts/oneshot_move.py --camera hikvision_normal --no-robot

    # 实际运动
    python scripts/oneshot_move.py --camera hikvision_normal

    # 自定义安全阈值
    python scripts/oneshot_move.py --camera hikvision_normal --max-trans 300 --max-rot 45

    # 插入操作
    python scripts/oneshot_move.py --camera hikvision_normal --insert-cm 5

    # 自定义取枪Marker ID
    python scripts/oneshot_move.py --camera hikvision_normal --takegun-marker 3
"""

import argparse
import logging
import os
import sys
import threading
import time
import json
import fcntl
import subprocess

_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _ROOT not in sys.path:
    sys.path.insert(0, _ROOT)

import cv2
import numpy as np

from robovision.cameras import build_camera
from robovision.config.loader import get_config
from robovision.detection.aruco import ArucoDetector
from robovision.geometry.transforms import (
    rotmat_to_euler, rotation_angle_deg,
    pose_to_matrix, matrix_to_pose, compute_new_tool_pose,
    offset_pose_along_tool_axis,
)
from robovision.robot import build_robot
from robovision.robot.base import RobotBase
from robovision.calibration.hand_eye import load_hand_eye_result
from robovision.io.pose_file import load_pose_file, save_pose_file
from robovision.visualization.aruco_overlay import draw_aruco_result_for_display, DISPLAY_MAX_WIDTH, DISPLAY_MAX_HEIGHT
from third_party.robot_driver.robot_driver_interface import CartesianPose

try:
    from scripts.magnet_interface import magnet_control, magnet_close
except ImportError:
    def magnet_control(enabled):
        logger.warning("magnet_interface 不可用，跳过磁吸%s", "吸合" if enabled else "断开")
        return False

    def magnet_close():
        return None


from robovision.robot.tool_coord import (
    ensure_tool_id, get_tcp_pose_in_tool, check_oneshot_safety,
)

logging.basicConfig(level=logging.INFO, format='[%(levelname)s] %(name)s: %(message)s')
logger = logging.getLogger(__name__)

cv2.setNumThreads(1)
cv2.setUseOptimized(True)

DEFAULT_MAX_TRANS_MM = 400.0
DEFAULT_MAX_ROT_DEG = 40.0
DEFAULT_SPEED = 4
MOVE_TIMEOUT = 30.0
INSERT_COORD_SYS = 2
BASE_COORD_SYS = 0
COORD_SWITCH_TIMEOUT = 1.0
COORD_SWITCH_SETTLE_SEC = 0.2
INSERT_TOOL_ID = 2
BASE_TOOL_ID = 0

_FONT = cv2.FONT_HERSHEY_SIMPLEX
_FONT_SCALE = 0.5
_FONT_THICK = 1

POS_1 = [-728.609, 91.052, 112.630, 151.346, 81.922, -24.409] # 归枪点
BACKGUN_DIST = 148

def get_tcp_pose_in_tool_mm(robot, robot_cfg, tool_id, label=None):
    try:
        return tcp_pose_to_mm(get_tcp_pose_in_tool(robot, tool_id, label=label), robot_cfg)
    except Exception as exc:
        logger.debug("读取 tool %s TCP 失败: %s", label or tool_id, exc)
        return None

def aruco_to_matrix(data: dict) -> np.ndarray:
    """ArUco 检测结果 dict → 4x4 齐次矩阵。"""
    T = np.eye(4)
    T[:3, :3] = data['R_m2c']
    T[:3, 3] = data['tvec_m2c'].flatten()
    return T

def compute_pose_error(T_g2b_cur, T_g2b_target):
    """计算当前位姿与目标位姿之间的误差 (trans_mm, rot_deg)。"""
    T_delta = np.linalg.inv(T_g2b_cur) @ T_g2b_target
    trans_err = float(np.linalg.norm(T_delta[:3, 3]))
    rot_err = rotation_angle_deg(np.eye(3), T_delta[:3, :3])
    return trans_err, rot_err

def compute_pose_error_in_frame(T_g2b_cur, T_g2b_ref):
    """计算当前 TCP 相对于参考 TCP 的误差，分解到参考坐标系的 x/y/z 轴。"""
    R_ref = T_g2b_ref[:3, :3]
    t_diff_base = T_g2b_cur[:3, 3] - T_g2b_ref[:3, 3]
    trans_xyz = R_ref.T @ t_diff_base
    trans_norm = float(np.linalg.norm(trans_xyz))
    R_delta = R_ref.T @ T_g2b_cur[:3, :3]
    rot_err = rotation_angle_deg(np.eye(3), R_delta)
    return trans_xyz, trans_norm, rot_err

def put_text(img, text, y, color=(200, 200, 200)):
    """基础文字绘制。"""
    cv2.putText(img, text, (20, y), _FONT, _FONT_SCALE, color, _FONT_THICK)


def should_display_takegun_error(takegun_data):
    """Only show takegun alignment error when the takegun marker is visible."""
    return takegun_data is not None


def build_overlay_text(
    insertgun_marker,
    takegun_marker,
    insertgun_data,
    takegun_data,
    ref_set,
    ref_takegun_set,
    robot_str,
    camera_name,
):
    labels = []
    if insertgun_data is None:
        labels.append(f"Insert ID{insertgun_marker} NOT DETECTED")
    if takegun_data is None:
        labels.append(f"Take ID{takegun_marker} NOT DETECTED")
    ref_str = f"InsertRef:{ref_set} TakeRef:{ref_takegun_set}"
    labels.append(
        f"ONESHOT [{camera_name}] | {ref_str} | {robot_str} | "
        "r=InsRef m=InsAlign t=TakeRef l=TakeAlign b=Back "
        "i=Insert o=Retract 1=ForceIn 3=ForceOut v=Mag "
        "f=TakeHome g=InsertHome u=Lift q=Quit"
    )
    return labels


def tcp_pose_to_mm(tcp_pose, robot_cfg):
    """把 RobotBase TCP 位姿转换为本脚本内部使用的 mm/deg。"""
    if tcp_pose is None:
        return None
    pose = [float(v) for v in tcp_pose]
    unit = getattr(robot_cfg, 'tcp_position_unit', 'mm')
    if unit == 'm':
        pose[:3] = [v * 1000.0 for v in pose[:3]]
    elif unit != 'mm':
        raise ValueError(f"不支持的 TCP 位置单位: {unit}")
    return pose


def get_robot_tcp_pose_mm(robot, robot_cfg):
    try:
        return tcp_pose_to_mm(robot.get_tcp_pose(), robot_cfg)
    except Exception as exc:
        logger.debug("读取 TCP 失败: %s", exc)
        return None


def tcp_pose_mm_to_overlay_m(tcp_pose_mm):
    """共享 overlay 期望位置单位为 m；脚本内部仍使用 mm/deg。"""
    if tcp_pose_mm is None:
        return None
    return [
        float(tcp_pose_mm[0]) / 1000.0,
        float(tcp_pose_mm[1]) / 1000.0,
        float(tcp_pose_mm[2]) / 1000.0,
        *[float(v) for v in tcp_pose_mm[3:]],
    ]


def supports_robot_method(robot, method_name):
    method = getattr(robot, method_name, None)
    if not callable(method):
        return False
    if type(robot).__name__ == "KebaRobot" and method_name in ("set_speed", "set_tool_id"):
        return False

    cls_method = getattr(type(robot), method_name, None)
    if cls_method is None:
        return True

    base_method = getattr(RobotBase, method_name, None)
    return cls_method is not base_method


def ensure_base_tool(robot, tool_id=BASE_COORD_SYS, label=None,
                     timeout=COORD_SWITCH_TIMEOUT,
                     settle_sec=COORD_SWITCH_SETTLE_SEC):
    """切换并等待工具坐标系生效；无反馈的驱动按 no-op 成功处理。"""
    if robot is None:
        return False
    if not hasattr(robot, 'set_tool_id'):
        return True
    try:
        ret = robot.set_tool_id(tool_id)
    except Exception as exc:
        logger.warning("工具坐标系切换到 %s 失败: %s", tool_id, exc)
        return False

    ok = (ret == 0 or ret is True)
    desc = label or str(tool_id)
    if not ok:
        try:
            current_tool_id = robot.get_tool_id() if hasattr(robot, 'get_tool_id') else None
        except Exception:
            current_tool_id = None
        if current_tool_id is None:
            logger.info("机器人声明不支持工具坐标系切换（ret=%s），跳过", ret)
            return True
        logger.warning("工具坐标系设置失败 → %s (%s)", desc, ret)
        return False
    logger.info("工具坐标系设置 → %s", desc)

    if not hasattr(robot, 'get_tool_id'):
        if settle_sec > 0:
            time.sleep(float(settle_sec))
        return True

    deadline = time.time() + float(timeout)
    last_tool_id = None
    while time.time() < deadline:
        try:
            last_tool_id = robot.get_tool_id()
        except Exception as exc:
            logger.debug("读取工具坐标系失败: %s", exc)
            last_tool_id = None
        if last_tool_id is None:
            if settle_sec > 0:
                time.sleep(float(settle_sec))
            return True
        if last_tool_id == tool_id:
            if settle_sec > 0:
                time.sleep(float(settle_sec))
            return True
        time.sleep(0.05)

    logger.warning("工具坐标系切换超时，期望=%s 实际=%s", tool_id, last_tool_id)
    return False

def execute_move(robot, step_pose_6dof, timeout=MOVE_TIMEOUT):
    """封装 CartesianPose 创建 + move_and_wait。"""

    cart = CartesianPose(
        x=step_pose_6dof[0], y=step_pose_6dof[1], z=step_pose_6dof[2],
        rx=step_pose_6dof[3], ry=step_pose_6dof[4], rz=step_pose_6dof[5],
    )

    logger.info("执行运动...")
    ok = robot.move_and_wait(cart, timeout=timeout)
    if ok:
        logger.info("运动完成")
    else:
        logger.warning("运动超时或失败")
    return ok


def execute_keba_force_mode(robot, mode, displace_target=0):
    """执行 KEBA mode_1/mode_3 力控动作。"""
    move_force = getattr(robot, 'move_force', None)
    if not callable(move_force):
        logger.warning("当前机械臂驱动不支持 KEBA 力控模式")
        return False

    logger.info("执行 KEBA 力控模式%d...", int(mode))
    ok = move_force(int(mode), displace_target=int(displace_target))
    if ok:
        logger.info("KEBA 力控模式%d已下发", int(mode))
    else:
        logger.warning("KEBA 力控模式%d下发失败", int(mode))
    return bool(ok)

def detect_raw(gray, aruco_detector, valid_ids, marker_sizes, K, dist):
    """检测：detectMarkers → cornerSubPix → solvePnP(IPPE_SQUARE) + 重投影误差。"""
    corners, ids, _ = aruco_detector.detectMarkers(gray)
    if ids is None:
        return {}

    result = {}
    gray_blur = cv2.GaussianBlur(gray, (3, 3), 0)
    criteria = (cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_MAX_ITER, 30, 0.001)

    for i, mid in enumerate(ids.flatten()):
        mid = int(mid)
        if mid not in valid_ids:
            continue

        c = corners[i].reshape(-1, 1, 2).astype(np.float32)
        cv2.cornerSubPix(gray_blur, c, (5, 5), (-1, -1), criteria)
        img_pts = c.reshape(4, 2).astype(np.float64)

        marker_len = marker_sizes.get(mid, 100.0)
        half = marker_len / 2
        obj_pts = np.array([
            [-half,  half, 0],
            [ half,  half, 0],
            [ half, -half, 0],
            [-half, -half, 0],
        ], dtype=np.float64)
        ok, rvec, tvec = cv2.solvePnP(
            obj_pts, img_pts, K, dist, flags=cv2.SOLVEPNP_IPPE_SQUARE)
        if not ok:
            continue

        proj_pts, _ = cv2.projectPoints(obj_pts, rvec, tvec, K, dist)
        reproj_err = float(np.mean(np.linalg.norm(
            proj_pts.reshape(-1, 2) - img_pts, axis=1)))

        R, _ = cv2.Rodrigues(rvec)
        euler_zyx = rotmat_to_euler(R, order='ZYX')
        result[mid] = {
            'raw_corners': corners[i].reshape(4, 2),
            'filtered_corners': img_pts,
            'rvec_m2c': rvec, 'tvec_m2c': tvec, 'R_m2c': R,
            'euler_m2c_zyx': euler_zyx,
            'reproj_err': reproj_err,
            'method': 'IPPE_SQ', 'status': 'OK',
            'marker_length': marker_len,
        }
    return result

def check_oneshot_safety(trans_mm, rot_deg, max_trans, max_rot):
    """检查一次性运动是否超出安全阈值。"""
    if trans_mm > max_trans:
        return False, (f"平移 {trans_mm:.1f} mm 超过阈值 {max_trans:.1f} mm，"
                       "请手动移近后重试或增大 --max-trans")
    if rot_deg > max_rot:
        return False, (f"旋转 {rot_deg:.2f} deg 超过阈值 {max_rot:.1f} deg，"
                       "请手动调整姿态后重试或增大 --max-rot")
    return True, ""

def parse_args(argv=None):
    parser = argparse.ArgumentParser(description='一次性到位运动（One-Shot Move）')
    parser.add_argument('--camera', type=str, default=None,
                        help='cameras.yaml 中的相机名称')
    parser.add_argument('--hand-eye', type=str, default='data/handeye_eye_in_hand/hand_eye_result.txt',
                        help='手眼标定结果文件（4x4 矩阵）')
    parser.add_argument('--aruco-ref', type=str, default='data/aruco/aruco_pose_ref.txt',
                        help='参考插枪 ArUco 位姿文件')
    parser.add_argument('--aruco-ref-takegun', type=str, default='data/aruco/aruco_pose_ref_takegun.txt',
                        help='参考取枪 ArUco 位姿文件')
    parser.add_argument('--target-marker', type=int, default=2,
                        help='插枪 ArUco Marker ID（默认 2）')
    parser.add_argument('--takegun-marker', type=int, default=0,
                        help='取枪 ArUco Marker ID（默认 3）')
    parser.add_argument('--robot-ip', type=str, default=None,
                        help='机械臂 IP（覆盖 config/robot.yaml）')
    parser.add_argument('--robot-driver', type=str, default=None,
                        choices=['jaka', 'modbus', 'crp', 'keba'],
                        help='机械臂驱动类型')
    parser.add_argument('--no-robot', action='store_true',
                        help='不连接机械臂，仅打印计算结果')
    parser.add_argument('--max-trans', type=float, default=DEFAULT_MAX_TRANS_MM,
                        help=f'最大允许平移 mm（默认 {DEFAULT_MAX_TRANS_MM}）')
    parser.add_argument('--max-rot', type=float, default=DEFAULT_MAX_ROT_DEG,
                        help=f'最大允许旋转 deg（默认 {DEFAULT_MAX_ROT_DEG}）')
    parser.add_argument('--speed', type=int, default=DEFAULT_SPEED,
                        help=f'运动速度 %%（默认 {DEFAULT_SPEED}）')
    parser.add_argument('--raw', action='store_true',
                        help='使用 RAW 检测模式（IPPE_SQUARE，无 Kalman/SLERP 滤波）')
    parser.add_argument('--insert-cm', type=float, default=2,
                        help='按 i 时沿 2 号工具坐标系 z 轴前进距离（cm）')
    parser.add_argument('--move-timeout', type=float, default=MOVE_TIMEOUT,
                        help=f'普通运动等待超时秒数（默认 {MOVE_TIMEOUT}）')
    parser.add_argument('--force-retract-target', type=int, default=70,
                        help='按 3 执行 KEBA mode_3 力控拔枪的目标位移（默认 70）')
    parser.add_argument('--debug', action='store_true')
    return parser.parse_args(argv)

def main():
    args = parse_args()
    if args.debug:
        logging.getLogger().setLevel(logging.DEBUG)

    insert_mm = args.insert_cm * 10.0
    ar_z = 0.0

    putgun_flag = False
    takegun_flag = False

    # 磁吸状态
    magnet_state = False

    cfg = get_config()
    marker_cfg = cfg.get_marker()
    detection_cfg = cfg.get_detection()
    robot_cfg = cfg.get_robot(driver=args.robot_driver)

    # 手眼标定
    T_c2g = load_hand_eye_result(args.hand_eye)
    logger.info("手眼标定加载成功: t=[%.2f, %.2f, %.2f]",
                T_c2g[0, 3], T_c2g[1, 3], T_c2g[2, 3])

    # 参考插枪 ArUco 位姿
    T_aruco2cam_ref = None
    if os.path.isfile(args.aruco_ref):
        ref_pose = load_pose_file(args.aruco_ref)[-1]
        T_aruco2cam_ref = pose_to_matrix(ref_pose)
        logger.info("插枪参考位姿已加载: %s  t=[%.2f, %.2f, %.2f] mm",
                    args.aruco_ref, *ref_pose[:3])
    else:
        logger.info("插枪参考位姿文件不存在，移到参考位置后按 r 键保存")

    # 参考取枪 ArUco 位姿
    T_aruco2cam_ref_takegun = None
    if os.path.isfile(args.aruco_ref_takegun):
        ref_pose_takegun = load_pose_file(args.aruco_ref_takegun)[-1]
        T_aruco2cam_ref_takegun = pose_to_matrix(ref_pose_takegun)
        logger.info("取枪参考位姿已加载: %s  t=[%.2f, %.2f, %.2f] mm",
                    args.aruco_ref_takegun, *ref_pose_takegun[:3])
    else:
        logger.info("取枪参考位姿文件不存在，移到参考位置后按 t 键保存")

    # 参考插枪 TCP
    tcp_ref_path = args.aruco_ref.replace('aruco_pose_ref', 'tcp_ref')
    T_g2b_ref = None
    if os.path.isfile(tcp_ref_path):
        tcp_ref_pose = load_pose_file(tcp_ref_path)[-1]
        T_g2b_ref = pose_to_matrix(tcp_ref_pose)
        logger.info("插枪参考 TCP 已加载: t=[%.2f, %.2f, %.2f] mm", *tcp_ref_pose[:3])

    # 参考取枪 TCP
    tcp_ref_takegun_path = args.aruco_ref_takegun.replace('aruco_pose_ref_takegun', 'tcp_ref_takegun')
    T_g2b_ref_takegun = None
    if os.path.isfile(tcp_ref_takegun_path):
        tcp_ref_takegun_pose = load_pose_file(tcp_ref_takegun_path)[-1]
        T_g2b_ref_takegun = pose_to_matrix(tcp_ref_takegun_pose)
        logger.info("取枪参考 TCP 已加载: t=[%.2f, %.2f, %.2f] mm", *tcp_ref_takegun_pose[:3])

    # 机械臂
    robot = None
    robot_connected = False
    if not args.no_robot:
        if args.robot_ip:
            robot_cfg.ip = args.robot_ip
        robot = build_robot(robot_cfg)
        robot_connected = robot.connect()
        if robot_connected:
            if supports_robot_method(robot, 'set_speed'):
                ret = robot.set_speed(args.speed)
                logger.info("速度设置 → %d%%: %s", args.speed,
                            "OK" if ret == 0 else f"失败({ret})")
            ensure_base_tool(robot, BASE_COORD_SYS, label=f"{BASE_COORD_SYS}(法兰)")
        else:
            logger.warning("机械臂连接失败")
    else:
        logger.info("--no-robot 模式：不连接机械臂，仅计算")

    # 相机与检测器
    camera = build_camera(args.camera, cfg)
    camera.open()
    intrinsics = camera.get_intrinsics()
    K = intrinsics.camera_matrix
    dist = intrinsics.dist_coeffs

    # 检测器初始化
    use_raw = args.raw
    if use_raw:
        dict_name = marker_cfg.dictionary
        aruco_dict = cv2.aruco.getPredefinedDictionary(getattr(cv2.aruco, dict_name))
        aruco_params = cv2.aruco.DetectorParameters()
        aruco_params.cornerRefinementMethod = cv2.aruco.CORNER_REFINE_SUBPIX
        raw_detector = cv2.aruco.ArucoDetector(aruco_dict, aruco_params)
        valid_ids = set(marker_cfg.valid_ids)
        marker_sizes = marker_cfg.marker_sizes
        detector = None
        logger.info("检测模式: RAW (IPPE_SQUARE, 无滤波)")
    else:
        detector = ArucoDetector.from_config(intrinsics, marker_cfg, detection_cfg)
        raw_detector = None
        logger.info("检测模式: ArucoDetector (Kalman + 多方法 PnP)")

    insertgun_marker = args.target_marker  # 插枪Marker ID
    takegun_marker = args.takegun_marker    # 取枪Marker ID
    ref_set = T_aruco2cam_ref is not None
    ref_takegun_set = T_aruco2cam_ref_takegun is not None
    moving = False

    win = f"OneShot [{args.camera}] InsertID={insertgun_marker} TakeID={takegun_marker}"
    cv2.namedWindow(win, cv2.WINDOW_NORMAL)
    cv2.resizeWindow(win, 1280, 720)

    # ——— 后台检测线程 ———
    det_lock = threading.Lock()       # 保护 latest_det / latest_det_frame
    latest_det = {}                   # 最新检测结果
    latest_det_frame = None           # 检测时使用的帧（用于叠加绘制）
    stop_event = threading.Event()

    def _detection_loop():
        nonlocal latest_det, latest_det_frame
        while not stop_event.is_set():
            ok_d, frm = camera.read_frame()
            if not ok_d or frm is None:
                time.sleep(0.005)
                continue
            frm = frm.copy()
            if use_raw:
                gray = cv2.cvtColor(frm, cv2.COLOR_BGR2GRAY) if frm.ndim == 3 else frm
                result = detect_raw(gray, raw_detector, valid_ids, marker_sizes, K, dist)
            else:
                result = detector.detect(frm)
            with det_lock:
                latest_det = result
                latest_det_frame = frm

    det_thread = threading.Thread(target=_detection_loop, daemon=True)
    det_thread.start()
    logger.info("就绪。r=插枪设参考  m=插枪一次到位  t=取枪设参考  l=取枪一次到位  b=回r点  i=插入  o=反插入  v=磁吸开关  q=退出  (检测线程已启动)")

    z_soft_arg, soft_limit_x, soft_limit_y, soft_limit_z, soft_limit_mx, soft_limit_my, soft_limit_mz = 0, 0, 0, 0, 0, 0, 0

    try:
        take_gun_start = 0
        f_first_pose = [0, 0, 0, 0, 0, 0]
        while True:

            with open('/home/nvidia/Downloads/0410_test/cover_pose.json', 'r', encoding='utf-8') as f:
                fcntl.flock(f, fcntl.LOCK_SH)
                f_first_pose = json.load(f)
                fcntl.flock(f, fcntl.LOCK_UN)

            with open('/home/nvidia/Downloads/0410_test/take_gun_start.json', 'r', encoding='utf-8') as f:
                fcntl.flock(f, fcntl.LOCK_SH)
                take_gun_start = json.load(f)
                fcntl.flock(f, fcntl.LOCK_UN)

            # 读实时帧用于显示
            ok, frame = camera.read_frame()
            if not ok or frame is None:
                if cv2.waitKey(10) & 0xFF in (ord('q'), 27):
                    break
                continue

            # 非阻塞获取最新检测结果
            with det_lock:
                aruco_result = latest_det
            insertgun_data = aruco_result.get(insertgun_marker)  # 插枪Marker数据
            takegun_data = aruco_result.get(takegun_marker)      # 取枪Marker数据

            # 获取机械臂 TCP
            tcp = None
            T_g2b_cur = None
            if robot_connected:
                tcp = get_robot_tcp_pose_mm(robot, robot_cfg)
                if tcp is not None:
                    T_g2b_cur = pose_to_matrix(tcp)

            # 先缩放到显示尺寸，再绘制 overlay（避免高分辨率图上文字过小）
            vis = draw_aruco_result_for_display(
                frame, aruco_result, intrinsics,
                robot_pose=tcp_pose_mm_to_overlay_m(tcp),
                use_kalman=False,
                robot_connected=robot_connected,
                max_width=DISPLAY_MAX_WIDTH,
                max_height=DISPLAY_MAX_HEIGHT,
            )
            h_disp, w_disp = vis.shape[:2]
            y = 35 + len(aruco_result) * 58 + 40  # 调整间距以匹配 draw_aruco_result 的布局

            robot_str = "Robot:ON" if robot_connected else ("Robot:OFF(dry)" if args.no_robot else "Robot:OFF")
            overlay_text = build_overlay_text(
                insertgun_marker=insertgun_marker,
                takegun_marker=takegun_marker,
                insertgun_data=insertgun_data,
                takegun_data=takegun_data,
                ref_set=ref_set,
                ref_takegun_set=ref_takegun_set,
                robot_str=robot_str,
                camera_name=args.camera,
            )
            for missing_label in overlay_text[:-1]:
                put_text(vis, missing_label, y, (0, 0, 255))
                y += 28

            # 计算插枪目标和误差
            T_g2b_target = None
            trans_err = None
            rot_err = None
            target_pose = None
            if T_aruco2cam_ref is not None and insertgun_data is not None:
                T_aruco2cam_cur = aruco_to_matrix(insertgun_data)
                if T_g2b_cur is not None:
                    T_g2b_target = compute_new_tool_pose(
                        base_from_tool_old=T_g2b_cur,
                        cam_from_target_old=T_aruco2cam_cur,
                        tool_from_cam=T_c2g,
                        cam_from_target_new=T_aruco2cam_ref,
                    )
                    trans_err, rot_err = compute_pose_error(T_g2b_cur, T_g2b_target)
                    target_pose = matrix_to_pose(T_g2b_target)

            # 计算取枪目标和误差
            T_g2b_target_takegun = None
            trans_err_takegun = None
            rot_err_takegun = None
            target_pose_takegun = None
            if T_aruco2cam_ref_takegun is not None and takegun_data is not None:
                T_aruco2cam_cur_takegun = aruco_to_matrix(takegun_data)
                if T_g2b_cur is not None:
                    T_g2b_target_takegun = compute_new_tool_pose(
                        base_from_tool_old=T_g2b_cur,
                        cam_from_target_old=T_aruco2cam_cur_takegun,
                        tool_from_cam=T_c2g,
                        cam_from_target_new=T_aruco2cam_ref_takegun,
                    )
                    trans_err_takegun, rot_err_takegun = compute_pose_error(T_g2b_cur, T_g2b_target_takegun)
                    target_pose_takegun = matrix_to_pose(T_g2b_target_takegun)

            # 优先用参考 TCP 误差显示（插枪）
            display_trans = trans_err
            display_rot = rot_err
            ref_trans_xyz = None
            if T_g2b_ref is not None and T_g2b_cur is not None:
                ref_trans_xyz, display_trans, display_rot = compute_pose_error_in_frame(T_g2b_cur, T_g2b_ref)

            # 显示插枪误差和目标
            if display_trans is not None:
                if display_trans < 2.0:
                    err_color = (0, 255, 0)
                elif display_trans < 10.0:
                    err_color = (0, 200, 255)
                else:
                    err_color = (0, 0, 255)
                put_text(vis, f"Insert Error: {display_trans:.2f} mm  {display_rot:.2f} deg", y, err_color)
                y += 30
                if ref_trans_xyz is not None:
                    put_text(vis, f"  Insert dX={ref_trans_xyz[0]:+.2f}  dY={ref_trans_xyz[1]:+.2f}  dZ={ref_trans_xyz[2]:+.2f} mm",
                             y, err_color)
                    y += 28

                if target_pose is not None:
                    put_text(vis, f"Insert Target: X={target_pose[0]:.1f} Y={target_pose[1]:.1f} Z={target_pose[2]:.1f}",
                             y, (255, 200, 0))
                    y += 28
                    put_text(vis, f"           Rx={target_pose[3]:.2f} Ry={target_pose[4]:.2f} Rz={target_pose[5]:.2f}",
                             y, (255, 200, 0))
                    y += 30
            elif not ref_set:
                put_text(vis, "Press r at insert ref position to set reference", y, (0, 165, 255))
                y += 30

            # 显示取枪误差和目标
            display_trans_takegun = trans_err_takegun
            display_rot_takegun = rot_err_takegun
            ref_trans_xyz_takegun = None
            if should_display_takegun_error(takegun_data) and T_g2b_ref_takegun is not None and T_g2b_cur is not None:
                ref_trans_xyz_takegun, display_trans_takegun, display_rot_takegun = compute_pose_error_in_frame(T_g2b_cur, T_g2b_ref_takegun)

            if should_display_takegun_error(takegun_data) and display_trans_takegun is not None:
                if display_trans_takegun < 2.0:
                    err_color = (0, 255, 0)
                elif display_trans_takegun < 10.0:
                    err_color = (0, 200, 255)
                else:
                    err_color = (0, 0, 255)
                put_text(vis, f"Take Error: {display_trans_takegun:.2f} mm  {display_rot_takegun:.2f} deg", y, err_color)
                y += 30
                if ref_trans_xyz_takegun is not None:
                    put_text(vis, f"  Take dX={ref_trans_xyz_takegun[0]:+.2f}  dY={ref_trans_xyz_takegun[1]:+.2f}  dZ={ref_trans_xyz_takegun[2]:+.2f} mm",
                             y, err_color)
                    y += 28

                if target_pose_takegun is not None:
                    put_text(vis, f"Take Target: X={target_pose_takegun[0]:.1f} Y={target_pose_takegun[1]:.1f} Z={target_pose_takegun[2]:.1f}",
                             y, (255, 100, 0))
                    y += 28
                    put_text(vis, f"           Rx={target_pose_takegun[3]:.2f} Ry={target_pose_takegun[4]:.2f} Rz={target_pose_takegun[5]:.2f}",
                             y, (255, 100, 0))
                    y += 30
            elif not ref_takegun_set:
                put_text(vis, "Press t at takegun ref position to set reference", y, (0, 165, 255))
                y += 30

            if moving:
                put_text(vis, "MOVING...", y, (0, 100, 255))
                y += 30

            # 状态栏
            put_text(vis, overlay_text[-1], h_disp - 15, (140, 140, 140))

            # 获取ar码估计位姿的z值
            if len(aruco_result) > 0:
                    ar_z = aruco_result[list(aruco_result.keys())[0]]['tvec_m2c'].reshape(3,)[-1]

            # 显示（draw_aruco_result_for_display 已内部缩放）
            cv2.imshow(win, vis)
            key = cv2.waitKey(1) & 0xFF

            if key in (ord('q'), 27):
                break

            elif key == ord('r'):
                # 保存当前插枪 ArUco 检测为参考
                if insertgun_data is None:
                    logger.warning("未检测到插枪 ID%d，无法保存参考", insertgun_marker)
                    continue
                T_aruco2cam_ref = aruco_to_matrix(insertgun_data)
                ref_pose_vec = matrix_to_pose(T_aruco2cam_ref)
                os.makedirs(os.path.dirname(args.aruco_ref) or '.', exist_ok=True)
                save_pose_file(args.aruco_ref, np.array([ref_pose_vec]))
                ref_set = True
                logger.info("插枪参考位姿已保存: t=[%.2f, %.2f, %.2f] mm", *ref_pose_vec[:3])

                if T_g2b_cur is not None:
                    T_g2b_ref = T_g2b_cur
                    save_pose_file(tcp_ref_path, np.array([matrix_to_pose(T_g2b_cur)]))
                    logger.info("插枪参考 TCP 已保存: t=[%.2f, %.2f, %.2f] mm",
                                T_g2b_cur[0, 3], T_g2b_cur[1, 3], T_g2b_cur[2, 3])

            elif key == ord('m'):
                # 设置取枪状态
                takegun_flag = False
                putgun_flag = True

                # 插枪一次到位
                if moving:
                    logger.warning("运动中，请等待完成")
                    continue
                if T_g2b_target is None:
                    logger.warning("无法计算插枪目标（检查参考位姿/ArUco检测/机械臂连接）")
                    continue

                # 直接使用最终目标（gain=1.0，无 SLERP）
                final_pose = matrix_to_pose(T_g2b_target)

                logger.info("插枪一次到位: 平移=%.2f mm, 旋转=%.2f deg", trans_err, rot_err)
                logger.info("  目标 TCP: X=%.2f Y=%.2f Z=%.2f Rx=%.2f Ry=%.2f Rz=%.2f",
                            *final_pose)

                safe, reason = check_oneshot_safety(
                    trans_err, rot_err, args.max_trans, args.max_rot)
                if not safe:
                    logger.warning(reason)
                    continue

                if args.no_robot:
                    logger.info("[DRY RUN] 不执行插枪运动")
                else:
                    moving = True
                    ok = execute_move(robot, final_pose)
                    moving = False
                    if ok:
                        # 运动后读取新 TCP 并计算残差
                        new_tcp = get_robot_tcp_pose_mm(robot, robot_cfg)
                        if new_tcp is not None:
                            T_g2b_after = pose_to_matrix(new_tcp)
                            # 对比目标 TCP 的残差
                            residual_trans, residual_rot = compute_pose_error(
                                T_g2b_after, T_g2b_target)
                            logger.info("插枪运动后残差(vs target): 平移=%.2f mm, 旋转=%.2f deg",
                                        residual_trans, residual_rot)
                            # 对比参考 TCP 的残差（分轴）
                            if T_g2b_ref is not None:
                                ref_xyz, ref_res_t, ref_res_r = compute_pose_error_in_frame(
                                    T_g2b_after, T_g2b_ref)
                                logger.info("插枪运动后残差(vs ref):    平移=%.2f mm, 旋转=%.2f deg",
                                            ref_res_t, ref_res_r)
                                logger.info("  ref 坐标系分轴: dX=%.2f dY=%.2f dZ=%.2f mm",
                                            *ref_xyz)
                            logger.info("  实际 TCP: X=%.2f Y=%.2f Z=%.2f Rx=%.2f Ry=%.2f Rz=%.2f",
                                        *new_tcp)

            elif key == ord('t'):
                # 保存当前取枪 ArUco 检测为参考
                if takegun_data is None:
                    logger.warning("未检测到取枪 ID%d，无法保存参考", takegun_marker)
                    continue
                T_aruco2cam_ref_takegun = aruco_to_matrix(takegun_data)
                ref_pose_takegun_vec = matrix_to_pose(T_aruco2cam_ref_takegun)
                os.makedirs(os.path.dirname(args.aruco_ref_takegun) or '.', exist_ok=True)
                save_pose_file(args.aruco_ref_takegun, np.array([ref_pose_takegun_vec]))
                ref_takegun_set = True
                logger.info("取枪参考位姿已保存: t=[%.2f, %.2f, %.2f] mm", *ref_pose_takegun_vec[:3])

                if T_g2b_cur is not None:
                    T_g2b_ref_takegun = T_g2b_cur
                    save_pose_file(tcp_ref_takegun_path, np.array([matrix_to_pose(T_g2b_cur)]))
                    logger.info("取枪参考 TCP 已保存: t=[%.2f, %.2f, %.2f] mm",
                                T_g2b_cur[0, 3], T_g2b_cur[1, 3], T_g2b_cur[2, 3])

            elif key == ord('l'):
                # 设置取枪状态
                takegun_flag = True
                putgun_flag = False

                # 取枪一次到位
                if moving:
                    logger.warning("运动中，请等待完成")
                    continue
                if T_g2b_target_takegun is None:
                    logger.warning("无法计算取枪目标（检查参考位姿/ArUco检测/机械臂连接）")
                    continue

                # 直接使用最终目标（gain=1.0，无 SLERP）
                final_pose_takegun = matrix_to_pose(T_g2b_target_takegun)

                logger.info("取枪一次到位: 平移=%.2f mm, 旋转=%.2f deg", trans_err_takegun, rot_err_takegun)
                logger.info("  目标 TCP: X=%.2f Y=%.2f Z=%.2f Rx=%.2f Ry=%.2f Rz=%.2f",
                            *final_pose_takegun)

                safe, reason = check_oneshot_safety(
                    trans_err_takegun, rot_err_takegun, args.max_trans, args.max_rot)
                if not safe:
                    logger.warning(reason)
                    continue

                if args.no_robot:
                    logger.info("[DRY RUN] 不执行取枪运动")
                else:
                    moving = True
                    ok = execute_move(robot, final_pose_takegun)
                    moving = False
                    if ok:
                        # 运动后读取新 TCP 并计算残差
                        new_tcp = get_robot_tcp_pose_mm(robot, robot_cfg)
                        if new_tcp is not None:
                            T_g2b_after = pose_to_matrix(new_tcp)
                            # 对比目标 TCP 的残差
                            residual_trans, residual_rot = compute_pose_error(
                                T_g2b_after, T_g2b_target_takegun)
                            logger.info("取枪运动后残差(vs target): 平移=%.2f mm, 旋转=%.2f deg",
                                        residual_trans, residual_rot)
                            # 对比参考 TCP 的残差（分轴）
                            if T_g2b_ref_takegun is not None:
                                ref_xyz, ref_res_t, ref_res_r = compute_pose_error_in_frame(
                                    T_g2b_after, T_g2b_ref_takegun)
                                logger.info("取枪运动后残差(vs ref):    平移=%.2f mm, 旋转=%.2f deg",
                                            ref_res_t, ref_res_r)
                                logger.info("  ref 坐标系分轴: dX=%.2f dY=%.2f dZ=%.2f mm",
                                            *ref_xyz)
                            logger.info("  实际 TCP: X=%.2f Y=%.2f Z=%.2f Rx=%.2f Ry=%.2f Rz=%.2f",
                                        *new_tcp)

            elif key == ord('b'):
                if moving:
                    logger.warning("运动中，请等待完成")
                    continue
                if T_g2b_ref is None:
                    logger.warning("尚未保存 r 点机械臂位置，请先按 r")
                    continue

                back_pose = matrix_to_pose(T_g2b_ref)
                if T_g2b_cur is not None:
                    back_trans_err, back_rot_err = compute_pose_error(T_g2b_cur, T_g2b_ref)
                else:
                    back_trans_err, back_rot_err = 0.0, 0.0

                logger.info("回到 r 点位(坐标系0): 平移=%.2f mm, 旋转=%.2f deg",
                            back_trans_err, back_rot_err)
                logger.info("  目标 TCP: X=%.2f Y=%.2f Z=%.2f Rx=%.2f Ry=%.2f Rz=%.2f",
                            *back_pose)

                safe, reason = check_oneshot_safety(
                    back_trans_err, back_rot_err, args.max_trans, args.max_rot)
                if not safe:
                    logger.warning(reason)
                    continue

                if args.no_robot:
                    logger.info("[DRY RUN] 不执行回 r 点位运动")
                else:
                    if not ensure_base_tool(robot, BASE_COORD_SYS, label=f"{BASE_COORD_SYS}(回r点位坐标系)"):
                        continue
                    moving = True
                    ok = execute_move(robot, back_pose)
                    moving = False
                    if ok:
                        new_tcp = get_robot_tcp_pose_mm(robot, robot_cfg)
                        if new_tcp is not None:
                            logger.info("  回r点位后实际 TCP: X=%.2f Y=%.2f Z=%.2f Rx=%.2f Ry=%.2f Rz=%.2f",
                                        *new_tcp)

            elif key == ord('i'):
                if moving:
                    logger.warning("运动中，请等待完成")
                    continue
                if args.insert_cm <= 0:
                    logger.warning("请通过 --insert-cm 指定插入距离（cm）")
                    continue
                if not robot_connected:
                    logger.warning("机械臂未连接，无法读取当前 TCP位姿，无法执行插入")
                    continue

                # if not ensure_base_tool(robot, BASE_COORD_SYS, label=f"{BASE_COORD_SYS}(插入坐标系)"):
                #     continue

                # current_tool_pose = get_robot_tcp_pose_mm(robot, robot_cfg)
                # if current_tool_pose is None:
                #     logger.warning("无法读取当前 TCP位姿，无法执行插入")
                #     continue

                # # 当前位姿 * Z 轴平移矩阵
                # current_matrix = pose_to_matrix(current_tool_pose)
                # last_z_trans = np.eye(4)
                # if putgun_flag:
                #     last_z_trans[2, 3] = 145
                #     z_soft_arg, soft_limit_x, soft_limit_y, soft_limit_z, soft_limit_mx, soft_limit_my, soft_limit_mz = 40, 50, 50, 50, 50, 50, 50
                # if takegun_flag:
                #     last_z_trans[2, 3] = ar_z
                #     z_soft_arg, soft_limit_x, soft_limit_y, soft_limit_z, soft_limit_mx, soft_limit_my, soft_limit_mz = 20, 30, 30, 30, 30, 30, 30
                # insert_matrix = current_matrix @ last_z_trans
                # insert_pose = matrix_to_pose(insert_matrix)

                # safe, reason = check_oneshot_safety(abs(insert_mm), 0.0, args.max_trans, args.max_rot)
                # if not safe:
                #     logger.warning(reason)
                #     continue

                # logger.info("插入动作: 基于当前实时 TCP，沿工具 z 轴前进 %.2f cm (%.2f mm)",
                #             args.insert_cm, insert_mm)
                # logger.info("  当前 TCP: X=%.2f Y=%.2f Z=%.2f Rx=%.2f Ry=%.2f Rz=%.2f",
                #             *current_tool_pose)
                # logger.info("  目标 TCP: X=%.2f Y=%.2f Z=%.2f Rx=%.2f Ry=%.2f Rz=%.2f",
                #             *insert_pose)

                # if args.no_robot:
                #     logger.info("[DRY RUN] 不执行插入运动")
                # else:
                #     moving = True
                #     ok = execute_move(robot, insert_pose, move_speed=DEFAULT_SPEED)
                #     moving = False

                #     tcp_after_insert = get_robot_tcp_pose_mm(robot, robot_cfg)

                #     if tcp_after_insert is not None:
                #         logger.info("  插入后 TCP: X=%.2f Y=%.2f Z=%.2f Rx=%.2f Ry=%.2f Rz=%.2f",
                #                     *tcp_after_insert)

                #     ensure_base_tool(robot, BASE_COORD_SYS, label=f"{BASE_COORD_SYS}(恢复基准坐标系)")

                # keba
                current_tool_pose = get_tcp_pose_in_tool_mm(
                    robot, robot_cfg, INSERT_TOOL_ID, label=f"tool {INSERT_TOOL_ID}(插入工具)")
                if current_tool_pose is None:
                    logger.warning("无法读取当前 2 号工具坐标系 TCP")
                    continue

                if putgun_flag == True:
                    insert_mm = args.insert_cm * 10.0
                elif takegun_flag == True:
                    insert_mm = ar_z

                insert_pose = offset_pose_along_tool_axis(current_tool_pose, float(insert_mm), axis='z')
                safe, reason = check_oneshot_safety(abs(insert_mm), 0.0, args.max_trans, args.max_rot)
                if not safe:
                    logger.warning(reason)
                    continue

                logger.info("插入动作(坐标系2): 基于当前实时 TCP，沿工具 z 轴前进 %.2f cm (%.2f mm)",
                            args.insert_cm, insert_mm)
                logger.info("  坐标系2当前 TCP: X=%.2f Y=%.2f Z=%.2f Rx=%.2f Ry=%.2f Rz=%.2f",
                            *current_tool_pose)
                logger.info("  坐标系2目标 TCP: X=%.2f Y=%.2f Z=%.2f Rx=%.2f Ry=%.2f Rz=%.2f",
                            *insert_pose)

                if args.no_robot:
                    logger.info("[DRY RUN] 不执行插入运动")
                else:
                    if not ensure_tool_id(robot, INSERT_TOOL_ID, label=f"tool {INSERT_TOOL_ID}(插入工具)"):
                        continue
                    moving = True
                    ok = execute_move(robot, insert_pose, timeout=args.move_timeout)
                    moving = False

                    try:
                        tcp_after_insert = get_robot_tcp_pose_mm(robot, robot_cfg)
                    except Exception:
                        tcp_after_insert = None

                    if tcp_after_insert is not None:
                        logger.info("  插入后坐标系2 TCP: X=%.2f Y=%.2f Z=%.2f Rx=%.2f Ry=%.2f Rz=%.2f",
                                    *tcp_after_insert)

                    ensure_tool_id(robot, BASE_TOOL_ID, label=f"tool {BASE_TOOL_ID}(法兰)")

            elif key == ord('o'):
                if moving:
                    logger.warning("运动中，请等待完成")
                    continue
                if args.insert_cm <= 0:
                    logger.warning("请通过 --insert-cm 指定反插入距离（cm）")
                    continue
                if not robot_connected:
                    logger.warning("机械臂未连接，无法执行反插入操作")
                    continue

                sdk_robot = getattr(robot, '_robot', None)
                if hasattr(sdk_robot, 'collision_recover'):
                    sdk_robot.collision_recover()

                if not ensure_base_tool(robot, BASE_COORD_SYS, label=f"{BASE_COORD_SYS}(反插入坐标系)"):
                    continue

                current_tool_pose = get_robot_tcp_pose_mm(robot, robot_cfg)
                if current_tool_pose is None:
                    logger.warning("无法读取当前 TCP位姿，无法执行反插入")
                    continue

                # 当前位姿 * Z 轴反向平移矩阵
                current_matrix = pose_to_matrix(current_tool_pose)
                last_z_trans = np.eye(4)
                last_z_trans[2, 3] = -insert_mm  # 反向移动
                reverse_insert_matrix = current_matrix @ last_z_trans
                reverse_insert_pose = matrix_to_pose(reverse_insert_matrix)

                safe, reason = check_oneshot_safety(abs(insert_mm), 0.0, args.max_trans, args.max_rot)
                if not safe:
                    logger.warning(reason)
                    continue

                logger.info("反插入动作: 基于当前实时 TCP，沿工具 z 轴后退 %.2f cm (%.2f mm)",
                            args.insert_cm, insert_mm)
                logger.info("  当前 TCP: X=%.2f Y=%.2f Z=%.2f Rx=%.2f Ry=%.2f Rz=%.2f",
                            *current_tool_pose)
                logger.info("  目标 TCP: X=%.2f Y=%.2f Z=%.2f Rx=%.2f Ry=%.2f Rz=%.2f",
                            *reverse_insert_pose)

                if args.no_robot:
                    logger.info("[DRY RUN] 不执行反插入运动")
                else:
                    moving = True
                    ok = execute_move(robot, reverse_insert_pose)
                    moving = False

                    tcp_after_reverse_insert = get_robot_tcp_pose_mm(robot, robot_cfg)

                    if tcp_after_reverse_insert is not None:
                        logger.info("  反插入后 TCP: X=%.2f Y=%.2f Z=%.2f Rx=%.2f Ry=%.2f Rz=%.2f",
                                    *tcp_after_reverse_insert)

                    ensure_base_tool(robot, BASE_COORD_SYS, label=f"{BASE_COORD_SYS}(恢复基准坐标系)")
            elif key == ord('1'):
                if moving:
                    logger.warning("运动中，请等待完成")
                    continue
                if not robot_connected:
                    logger.warning("机械臂未连接，无法执行 KEBA 力控插枪")
                    continue
                if args.no_robot:
                    logger.info("[DRY RUN] 不执行 KEBA 力控插枪")
                    continue

                moving = True
                execute_keba_force_mode(robot, 1)
                moving = False
            elif key == ord('3'):
                if moving:
                    logger.warning("运动中，请等待完成")
                    continue
                if not robot_connected:
                    logger.warning("机械臂未连接，无法执行 KEBA 力控拔枪")
                    continue
                if args.no_robot:
                    logger.info("[DRY RUN] 不执行 KEBA 力控拔枪")
                    continue

                moving = True
                execute_keba_force_mode(
                    robot,
                    3,
                    displace_target=args.force_retract_target,
                )
                moving = False
            elif key == ord('u'):
                if moving:
                    logger.warning("运动中，请等待完成")
                    continue
                if args.insert_cm <= 0:
                    logger.warning("请通过 --insert-cm 指定反插入距离（cm）")
                    continue
                if not robot_connected:
                    logger.warning("机械臂未连接，无法执行反插入操作")
                    continue

                if not ensure_base_tool(robot, BASE_COORD_SYS, label=f"{BASE_COORD_SYS}(抬升坐标系)"):
                    continue

                current_tool_pose = get_robot_tcp_pose_mm(robot, robot_cfg)
                if current_tool_pose is None:
                    logger.warning("无法读取当前 TCP位姿，无法执行反插入")
                    continue

                # 法兰盘绕y轴转2度（抬起）
                cur_rx, cur_ry, cur_rz = current_tool_pose[3], current_tool_pose[4], current_tool_pose[5]
                lifting_mat = pose_to_matrix(pose = [-5, 0, 0, 0, 1, 0])
                current_matrix = pose_to_matrix(current_tool_pose)
                lifted_mat = current_matrix @ lifting_mat
                lifted_pose = matrix_to_pose(lifted_mat)
                print(lifted_pose)

                if args.no_robot:
                    logger.info("[DRY RUN] 不执行法兰抬起运动")
                else:
                    moving = True
                    ok = execute_move(robot, lifted_pose)
                    moving = False
            
                safe, reason = check_oneshot_safety(abs(insert_mm), 0.0, args.max_trans, args.max_rot)
                if not safe:
                    logger.warning(reason)
                    continue

                logger.info("抬升动作: 基于当前实时 TCP，沿工具 z 轴后退 %.2f cm (%.2f mm)",
                            args.insert_cm, insert_mm)
                logger.info("  当前 TCP: X=%.2f Y=%.2f Z=%.2f Rx=%.2f Ry=%.2f Rz=%.2f",
                            *current_tool_pose)
                logger.info("  目标 TCP: X=%.2f Y=%.2f Z=%.2f Rx=%.2f Ry=%.2f Rz=%.2f",
                            *lifted_pose)

                if args.no_robot:
                    logger.info("[DRY RUN] 不执行反插入运动")
                else:
                    moving = True
                    ok = execute_move(robot, lifted_pose)
                    moving = False

                    tcp_after_lift = get_robot_tcp_pose_mm(robot, robot_cfg)

                    if tcp_after_lift is not None:
                        logger.info("  反插入后 TCP: X=%.2f Y=%.2f Z=%.2f Rx=%.2f Ry=%.2f Rz=%.2f",
                                    *tcp_after_lift)

                    ensure_base_tool(robot, BASE_COORD_SYS, label=f"{BASE_COORD_SYS}(恢复基准坐标系)")
            elif key == ord('g'):
                if moving:
                    logger.warning("运动中，请等待完成")
                    continue
                
                first_pose = [143.972,-625.597,272.544,160.1670,-68.9129,-76.0664]

                if args.no_robot:
                    logger.info("[DRY RUN] 不执行回 g 点位运动")
                else:
                    if not ensure_base_tool(robot, BASE_COORD_SYS, label=f"{BASE_COORD_SYS}(回g点位坐标系)"):
                        continue
                    moving = True
                    ok = execute_move(robot, first_pose)
                    moving = False
                    if ok:
                        new_tcp = get_robot_tcp_pose_mm(robot, robot_cfg)
                        if new_tcp is not None:
                            logger.info("  回f点位后实际 TCP: X=%.2f Y=%.2f Z=%.2f Rx=%.2f Ry=%.2f Rz=%.2f",
                                        *new_tcp)
                        # f_first_pose = [0, 0, 0, 0, 0, 0]
                        # with open('/home/nvidia/Downloads/0410_test/cover_pose.json', 'w', encoding='utf-8') as f:
                        #     fcntl.flock(f, fcntl.LOCK_EX)
                        #     json.dump([0, 0, 0, 0, 0, 0], f)
                        #     f.flush()
                        #     os.fsync(f.fileno())
                        #     fcntl.flock(f, fcntl.LOCK_UN)
            elif (key == ord('f') or take_gun_start == 1):
                take_gun_start = 0
                try:
                    with open('/home/nvidia/Downloads/0410_test/take_gun_start.json', 'w', encoding='utf-8') as f:
                        fcntl.flock(f, fcntl.LOCK_EX)
                        json.dump(0, f)
                        f.flush()
                        os.fsync(f.fileno())
                        fcntl.flock(f, fcntl.LOCK_UN)
                except:
                    continue

                if moving:
                    logger.warning("运动中，请等待完成")
                    continue
                
                first_pose = [779.163,-26.174,87.842,175.4801,-71.6582,8.1004]

                if args.no_robot:
                    logger.info("[DRY RUN] 不执行回 f 点位运动")
                else:
                    if not ensure_base_tool(robot, BASE_COORD_SYS, label=f"{BASE_COORD_SYS}(回f点位坐标系)"):
                        continue
                    moving = True
                    ok = execute_move(robot, first_pose)
                    moving = False
                    if ok:
                        new_tcp = get_robot_tcp_pose_mm(robot, robot_cfg)
                        if new_tcp is not None:
                            logger.info("  回f点位后实际 TCP: X=%.2f Y=%.2f Z=%.2f Rx=%.2f Ry=%.2f Rz=%.2f",
                                        *new_tcp)
                        try:
                            with open('/home/nvidia/Downloads/0410_test/pose_start.json', 'w', encoding='utf-8') as f:
                                fcntl.flock(f, fcntl.LOCK_EX)
                                json.dump(1, f)
                                f.flush()
                                os.fsync(f.fileno())
                                fcntl.flock(f, fcntl.LOCK_UN)
                        except:
                            continue
                        
            elif key == ord('k'):
                if moving:
                    logger.warning("运动中，请等待完成")
                    continue
                
                first_pose = POS_1

                if args.no_robot:
                    logger.info("[DRY RUN] 不执行回 k 点位运动")
                else:
                    if not ensure_base_tool(robot, BASE_COORD_SYS, label=f"{BASE_COORD_SYS}(回g点位坐标系)"):
                        continue
                    moving = True
                    ok = execute_move(robot, first_pose)
                    moving = False
                    if ok:
                        new_tcp = get_robot_tcp_pose_mm(robot, robot_cfg)
                        if new_tcp is not None:
                            logger.info("  回g点位后实际 TCP: X=%.2f Y=%.2f Z=%.2f Rx=%.2f Ry=%.2f Rz=%.2f",
                                        *new_tcp)
            elif key == ord('h'):
                if moving:
                    logger.warning("运动中，请等待完成")
                    continue
                if args.insert_cm <= 0:
                    logger.warning("请通过 --insert-cm 指定反插入距离（cm）")
                    continue
                if not robot_connected:
                    logger.warning("机械臂未连接，无法执行反插入操作")
                    continue

                if not ensure_base_tool(robot, BASE_COORD_SYS, label=f"{BASE_COORD_SYS}(归枪插入坐标系)"):
                    continue

                current_tool_pose = get_robot_tcp_pose_mm(robot, robot_cfg)
                if current_tool_pose is None:
                    logger.warning("无法读取当前 TCP位姿，无法执行反插入")
                    continue

                # 当前位姿 * Z 轴反向平移矩阵
                current_matrix = pose_to_matrix(current_tool_pose)
                last_z_trans = np.eye(4)
                last_z_trans[2, 3] = BACKGUN_DIST  # 反向移动
                reverse_insert_matrix = current_matrix @ last_z_trans
                reverse_insert_pose = matrix_to_pose(reverse_insert_matrix)

                safe, reason = check_oneshot_safety(abs(insert_mm), 0.0, args.max_trans, args.max_rot)
                if not safe:
                    logger.warning(reason)
                    continue

                logger.info("反插入动作: 基于当前实时 TCP，沿工具 z 轴后退 %.2f cm (%.2f mm)",
                            args.insert_cm, insert_mm)
                logger.info("  当前 TCP: X=%.2f Y=%.2f Z=%.2f Rx=%.2f Ry=%.2f Rz=%.2f",
                            *current_tool_pose)
                logger.info("  目标 TCP: X=%.2f Y=%.2f Z=%.2f Rx=%.2f Ry=%.2f Rz=%.2f",
                            *reverse_insert_pose)

                if args.no_robot:
                    logger.info("[DRY RUN] 不执行反插入运动")
                else:
                    moving = True
                    ok = execute_move(robot, reverse_insert_pose)
                    moving = False

                    tcp_after_reverse_insert = get_robot_tcp_pose_mm(robot, robot_cfg)

                    if tcp_after_reverse_insert is not None:
                        logger.info("  反插入后 TCP: X=%.2f Y=%.2f Z=%.2f Rx=%.2f Ry=%.2f Rz=%.2f",
                                    *tcp_after_reverse_insert)

                    ensure_base_tool(robot, BASE_COORD_SYS, label=f"{BASE_COORD_SYS}(恢复基准坐标系)")
            elif key == ord('v'):
                # 切换磁吸状态（吸合 ↔ 断开）
                magnet_state = not magnet_state
                logger.info("尝试%s磁吸装置...", "吸合" if magnet_state else "断开")
                # 调用磁吸控制函数
                success = magnet_control(magnet_state)
                if success:
                    logger.info("磁吸装置%s成功", "吸合" if magnet_state else "断开")
                else:
                    logger.error("磁吸装置%s失败", "吸合" if magnet_state else "断开")
                    # 失败时恢复状态标识（避免状态不一致）
                    magnet_state = not magnet_state
            elif key == ord('a'):
                # 鱼眼相机启动 realtime_detect.py 脚本
                logger.info("尝试启动 realtime_detect.py 脚本...")
                try:
                    # 1. 确定脚本路径（根据实际项目结构调整）
                    script_candidates = [
                        os.path.join(_ROOT, "scripts", "realtime_detect.py"),
                        os.path.join(os.path.dirname(__file__), "realtime_detect.py"),
                        "realtime_detect.py"
                    ]
                    script_path = None
                    for candidate in script_candidates:
                        if os.path.exists(candidate):
                            script_path = candidate
                            break
                    
                    if not script_path:
                        raise FileNotFoundError(
                            f"未找到 realtime_detect.py，尝试路径：{script_candidates}"
                        )

                    # 2. 非阻塞启动脚本
                    proc = subprocess.Popen(
                        [sys.executable, script_path],
                        stdout=subprocess.PIPE,
                        stderr=subprocess.PIPE,
                        text=True,
                        cwd=os.path.dirname(script_path),
                        creationflags=subprocess.CREATE_NEW_CONSOLE if sys.platform == "win32" else 0
                    )

                    # 3. 日志反馈
                    logger.info(f"✅ realtime_detect.py 启动成功！进程ID: {proc.pid}")
                    logger.debug(f"脚本路径：{script_path}")

                    # 异步捕获脚本输出
                    def log_subprocess_output(proc):
                        for line in proc.stdout:
                            logger.info(f"[realtime_detect stdout] {line.strip()}")
                        for line in proc.stderr:
                            logger.error(f"[realtime_detect stderr] {line.strip()}")

                    log_thread = threading.Thread(target=log_subprocess_output, args=(proc,), daemon=True)
                    log_thread.start()

                except Exception as e:
                    logger.error(f"❌ 启动 realtime_detect.py 失败：{str(e)}")

    finally:
        stop_event.set()
        det_thread.join(timeout=2.0)
        cv2.destroyAllWindows()
        if camera is not None:
            camera.close()
        if robot is not None:
            robot.disconnect()
        magnet_close()


if __name__ == '__main__':
    main()
