#!/usr/bin/env python3
"""
一次性到位 + 插入/取枪运动 | One-Shot Move with Insert/Extract

取枪基于 ArUco 视觉检测，插枪基于 YOLO+椭圆轮廓检测。

v4.6 新增:
    - 物理合理性校验: PnP 解必须满足轮廓在相机前方、朝向相机、距离合理
    - TCP 旋转校验: 目标 TCP 的 RX/RZ 必须与参考 TCP 一致（RY 因车辆差异不检查）

v4.7 新增:
    - 冷启动多帧缓冲聚类: prior 首次建立时收集 N 帧 PnP 解，按旋转角度聚类，
      多簇时以重投影误差选最优簇，消除双孔椭圆 PnP 的 pitch 局部极小值二义性

工作流 (Workflow):
    1. 按 'r': 记录当前轮廓(Contour)位姿为插枪参考，同步保存法兰坐标系下的参考 TCP
    2. 按 't': 记录当前 ArUco 位姿为取枪参考，同步保存法兰坐标系下的参考 TCP
    3. 按 'm': 基于轮廓检测结果一次运动回插枪基准位
    4. 按 'l': 基于 ArUco 检测结果一次运动回取枪基准位
    5. 按 'i': 切换到工具坐标系，沿工具 z 轴前进（根据当前模式自动适配插枪/取枪距离）
    6. 按 'b': 直接回到按 'r' 时保存的插枪机械臂法兰坐标系位姿
    7. 按 'q' / ESC: 退出

用法 (Usage):
    python scripts/oneshot_move_contour_insert_v4.7.py --camera mecheye --insert-cm-insert 7 --insert-cm-take 12
    python scripts/oneshot_move_contour_insert_v4.7.py --camera mecheye --insert-cm-insert 7 --insert-cm-take 12 --no-robot
"""

import argparse
import logging
import os
import sys
_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _ROOT not in sys.path:
    sys.path.insert(0, _ROOT)
import threading
import time
import fcntl
import json

import cv2
import numpy as np

# --- robovision 核心 ---
from robovision.cameras import build_camera
from robovision.config.loader import get_config
from robovision.detection.aruco import (
    ArucoDetector, build_raw_aruco_detector, detect_raw_frame,
)
from robovision.geometry.transforms import (
    pose_to_matrix, matrix_to_pose, compute_new_tool_pose,
    offset_pose_along_tool_axis, rotmat_to_euler,
)
from robovision.calibration.hand_eye import load_hand_eye_result
from robovision.io.pose_file import load_pose_file, save_pose_file
from robovision.visualization.aruco_overlay import (
    draw_aruco_result_for_display, DISPLAY_MAX_WIDTH, DISPLAY_MAX_HEIGHT,
)
from robovision.servo.core import (
    aruco_to_matrix, compute_pose_error, compute_pose_error_in_frame, execute_move,
)
from robovision.detection.yolo import (YOLOv5, filter_box, clip)
from robovision.detection.contour import (
    extract_candidates, extract_candidates_fallback, pose_estimation
)

# --- 第三方驱动 ---
from crobot_driver_interface import CartesianPose
from scripts.cover_main_bak_run import CoverActionFlow
from gripper_controller import GripperController
from relative_move import load_offset_from_file, compute_distance
from Intergration.FTServo_Linux_main.examples.sms_sts_driver import SMSSTSController

from third_party.force_control_crp import RobotController, BridgeCRobotAdapter


# --- 本地辅助 ---
def check_oneshot_safety(trans_mm, rot_deg, max_trans, max_rot):
    if trans_mm > max_trans:
        return False, (f"平移 {trans_mm:.1f} mm 超过阈值 {max_trans:.1f} mm，请手动移近后重试或增大 --max-trans")
    if rot_deg > max_rot:
        return False, (f"旋转 {rot_deg:.2f} deg 超过阈值 {max_rot:.1f} deg，请手动调整姿态后重试或增大 --max-rot")
    return True, ""

def ensure_tool_id(robot, tool_id, label=None):
    return True

def get_tcp_pose_in_tool(robot, tool_id, label=None):
    return robot.get_tcp_pose()

logging.basicConfig(level=logging.INFO, format='[%(levelname)s] %(name)s: %(message)s')
logger = logging.getLogger(__name__)

cv2.setNumThreads(1)
cv2.setUseOptimized(True)

# ============================================================
# 常量 | Constants
# ============================================================

DEFAULT_MAX_TRANS_MM = 420.0
DEFAULT_MAX_ROT_DEG = 50.0
DEFAULT_SPEED = 100
MOVE_TIMEOUT = 30.0
INSERT_TOOL_ID = 0
BASE_TOOL_ID = 0

_FONT = cv2.FONT_HERSHEY_SIMPLEX
_FONT_SCALE = 0.5
_FONT_THICK = 1
PROMPT_TEXT_COLOR = (255, 255, 255)
_TAKEGUN_OFFSET_FILE = "data/relative_offset_takegun.txt"
_POSES_FILE = "data/relative_poses_takegun.txt"
_CHARGING_OFFSET_FILE = "data/relative_offset_charging.txt"

MARKER_DISPLAY_NAMES = {
    "插枪": "Insert",
    "取枪": "Take",
}

# contour 参数
CENTER_LEFT = [-17.0, 0., 0.]
CENTER_RIGHT = [17.0, 0, 0]
RADIUS = 6.1

# 相机初始化参数
INIT_GAIN = 10
INIT_EXPOSURE = 40000

TARGET_BRIGHTNESS = 100
TOLERANCE = 10


def put_text(img, text, y, color=(200, 200, 200)):
    """在图像上绘制带黑色描边的文本。"""
    cv2.putText(img, text, (20, y), _FONT, _FONT_SCALE, (0, 0, 0), _FONT_THICK + 2)
    cv2.putText(img, text, (20, y), _FONT, _FONT_SCALE, color, _FONT_THICK)


def marker_display_name(marker_type):
    """将内部 marker 类型标识转为英文显示名。"""
    return MARKER_DISPLAY_NAMES.get(marker_type, "Unknown")


def tcp_pose_to_mm(tcp_pose, robot_cfg):
    """将驱动返回的 TCP 位姿转换为脚本内部统一使用的 mm/deg 格式。"""
    if tcp_pose is None:
        return None
    pose = [float(v) for v in tcp_pose]
    unit = getattr(robot_cfg, 'tcp_position_unit', 'mm')
    if unit == 'm':
        pose[:3] = [v * 1000.0 for v in pose[:3]]
    elif unit != 'mm':
        raise ValueError(f"Unsupported TCP position unit: {unit}")
    return pose


def get_robot_tcp_pose_mm(robot, robot_cfg):
    """从机器人读取法兰坐标系 TCP 位姿 (mm/deg)。"""
    try:
        return tcp_pose_to_mm(robot.get_tcp_pose(), robot_cfg)
    except Exception as exc:
        logger.debug("Failed to read TCP: %s", exc)
        return None


def get_tcp_pose_in_tool_mm(robot, robot_cfg, tool_id, label=None):
    """从机器人读取指定工具坐标系 TCP 位姿 (mm/deg)。"""
    try:
        return tcp_pose_to_mm(get_tcp_pose_in_tool(robot, tool_id, label=label), robot_cfg)
    except Exception as exc:
        logger.debug("Failed to read tool %s TCP: %s", label or tool_id, exc)
        return None


def execute_keba_force_mode(robot, mode, displace_target=0):
    """执行 KEBA mode_1 (力控插枪) / mode_3 (力控拔枪) 动作。"""
    move_force = getattr(robot, 'move_force', None)
    if not callable(move_force):
        logger.warning("Current robot driver does not support KEBA force mode")
        return False

    logger.info("Executing KEBA force mode %d...", int(mode))
    ok = move_force(int(mode), displace_target=int(displace_target))
    if ok:
        logger.info("KEBA force mode %d dispatched", int(mode))
    else:
        logger.warning("KEBA force mode %d dispatch failed", int(mode))
    return bool(ok)


def detect_contour_pose(image, yolo_model, intrinsic, dist,
                        conf_thresh=0.5, iou_thresh=0.5,
                        subpix=False, inverse=True,
                        rvec_guess=None, tvec_guess=None,
                        refine_ba=False, ba_loss_scale=2.0):
    """检测椭圆轮廓并估计位姿 (用于插枪), 可选 PnP 初值引导抑制帧间跳变,
    可选光束法平差 (BA) 精炼"""
    result = {}
    try:
        output, img = yolo_model.inference(image)
        outbox = filter_box(output, conf_thresh, iou_thresh)
        logit = np.where(outbox[:, -1] == 0.)

        outbox = outbox[logit]
        clip_result = clip(img, outbox)
        img_crop, top, left, bottom, right = clip_result
        img_crop = cv2.cvtColor(img_crop, cv2.COLOR_BGR2GRAY) if img_crop.ndim == 3 else img_crop
        brightness = np.mean(img_crop.flatten())
        logger.debug(f"ROI当前亮度： {brightness}")

        ellipses = extract_candidates(img_crop)
        if not ellipses or len(ellipses) == 0:
            logger.debug("Contour detection failed (ROI: %s)", f"{left},{top},{right},{bottom}")
            ellipses = extract_candidates_fallback(img_crop)

        if not ellipses or len(ellipses) == 0:

            result[0] = {
                'raw_corners': None,
                'filtered_corners': None,
                'rvec_m2c': None, 'tvec_m2c': None,
                'R_m2c': None,
                'euler_m2c_zyx': None,
                'reproj_err': 0,
                'method': 'CONTOUR_PNP', 'status': 'OK',
                'marker_length': RADIUS * 2,
                'rectangle': [(left, top), (right, bottom)],
                'sample_points': None,
                'ellipses': None,
                'brightness': brightness,
                'ba': None,
            }

        else:
            ellipse_l_c, ellipse_r_c = ellipses[0][0], ellipses[0][1]
            ellipse_l = [
                (ellipse_l_c[0][0] + left, ellipse_l_c[0][1] + top),
                ellipse_l_c[1],
                ellipse_l_c[2]
            ]

            ellipse_r = [
                (ellipse_r_c[0][0] + left, ellipse_r_c[0][1] + top),
                ellipse_r_c[1],
                ellipse_r_c[2]
            ]
            output = pose_estimation(
                image, [ellipse_l, ellipse_r],
                intrinsic, CENTER_LEFT, RADIUS,
                CENTER_RIGHT, RADIUS,
                dist, subpix, inverse,
                rvec_guess=rvec_guess, tvec_guess=tvec_guess,
                refine_ba=refine_ba, ba_loss_scale=ba_loss_scale,
            )

            euler_zyx = rotmat_to_euler(output["rotation_matrix"], order='ZYX')

            result[0] = {
                'raw_corners': output["raw_ellipse"],
                'filtered_corners': output["refined_ellipse"],
                'rvec_m2c': output['rvec'], 'tvec_m2c': output['tvec'],
                'R_m2c': output['rotation_matrix'],
                'euler_m2c_zyx': euler_zyx,
                'reproj_err': output.get('reproj_err', 0),
                'method': 'CONTOUR_PNP', 'status': 'OK',
                'marker_length': RADIUS * 2,
                'rectangle': [(left, top), (right, bottom)],
                'sample_points': output["sample_points"],
                'ellipses': [ellipse_l, ellipse_r],
                'brightness': brightness,
                'ba': output.get('ba', None),
            }

    except:
        logger.error("直流口检测失败")
        return {}

    return result


def adaptive_exposure(exposure, brightness, target=TARGET_BRIGHTNESS):
    """自适应调整曝光时间"""
    error = brightness - target
    abs_error = abs(error)
    base_ratio = target / brightness if brightness > 0 else 1.0

    if abs_error > 100:
        gain = 1.5
    elif abs_error > 50:
        gain = 1.2
    elif abs_error > 20:
        gain = 0.8
    else:
        gain = 0.4

    if error > 0:
        adjust_ratio = 1 - base_ratio
        ratio = 1 - adjust_ratio * gain
    else:
        adjust_ratio = base_ratio - 1
        ratio = 1 + adjust_ratio * gain

    ratio = max(0.8, min(1.2, ratio))

    return exposure * ratio


def rvec_tvec_to_matrix(rvec, tvec):
    """将 rvec/tvec 转为 4x4 齐次矩阵。"""
    T = np.eye(4)
    R, _ = cv2.Rodrigues(rvec.reshape(3, 1))
    T[:3, :3] = R
    T[:3, 3] = tvec.flatten()
    return T


def contour_prior_to_matrix(prior):
    """从 contour prior 状态提取平滑后的 4x4 位姿矩阵。"""
    if not prior.get('valid') or prior['smooth_rvec'] is None:
        return None
    return rvec_tvec_to_matrix(prior['smooth_rvec'], prior['smooth_tvec'])


_CONTOUR_EMA_ALPHA = 0.35
_CONTOUR_MAX_REPROJ = 100.0        # prior 建立后的门限 (px)，contour PnP 正常~63px
_CONTOUR_MAX_LOST_FRAMES = 15      # 连续丢失帧数，超过则重置 prior
_CONTOUR_JUMP_GUARD_MM = 100.0     # 两次连续 'm' 按键之间 trans_err 的最大允许跳变 (mm)

# --- v4.7: PnP 冷启动多帧缓冲聚类 ---
_CONTOUR_INIT_BUFFER_SIZE = 10       # 冷启动时收集的 PnP 帧数
_CONTOUR_CLUSTER_ANGLE_THRESHOLD = np.radians(30)  # rvec 聚类角度阈值 (rad)

# --- 方案B: PnP 解物理合理性校验 ---
_PNP_MIN_Z_MM = 300.0              # 轮廓必须在相机前方 > 300 mm（正常 300~500 mm）
_PNP_MAX_DIST_MM = 800.0           # 轮廓距离上限（正常 ~420 mm，留余量）
_PNP_MIN_FACING_DOT = -0.3         # 轮廓 Z 轴与相机视线 (-Z) 的最小点积
# --- 方案B: TCP 旋转校验 ---
_TCP_ROT_TOLERANCE_DEG = 15.0      # 目标 TCP vs 参考 TCP 的最大允许旋转角度差 (deg)
# 使用旋转矩阵角度差 (与欧拉角表示无关) 作为主校验，避免 gimbal lock 和
# 手眼标定微小误差在不同欧拉角分量间重新分配导致的误报


def _check_pnp_physics(rvec, tvec):
    """检测线程: 验证 PnP 解的物理合理性。返回 (ok: bool, reason: str)"""
    # 1. 轮廓必须在相机前方（Z > _PNP_MIN_Z_MM）
    if tvec[2, 0] < _PNP_MIN_Z_MM:
        return False, f"contour behind camera: tz={tvec[2,0]:.1f} mm"

    # 2. 轮廓距离不能太远
    dist = float(np.linalg.norm(tvec))
    if dist > _PNP_MAX_DIST_MM:
        return False, f"contour too far: dist={dist:.1f} mm"

    # 3. 轮廓 Z 轴应朝向相机（R[:,2] 的 Z 分量应为负）
    R, _ = cv2.Rodrigues(rvec.reshape(3, 1))
    facing = float(R[2, 2])
    if facing > _PNP_MIN_FACING_DOT:
        return False, f"contour facing wrong way: R[2,2]={facing:.3f}"

    return True, ""


def _check_target_rotation(T_g2b_target, T_g2b_ref):
    """主线程: 验证目标 TCP 旋转与参考 TCP 的一致性。

    使用旋转矩阵之间的单一角度差作为主校验，该指标与欧拉角表示方式无关，
    不受 gimbal lock 和手眼标定微小误差在不同欧拉角分量间重新分配的影响。
    RX/RZ 分解仅用于诊断日志，不作为独立判据。

    返回 (ok: bool, reason: str)"""
    R_target = T_g2b_target[:3, :3]
    R_ref = T_g2b_ref[:3, :3]

    # 主校验: 旋转矩阵之间的角度差
    R_diff = R_target.T @ R_ref
    cosv = (np.trace(R_diff) - 1.0) / 2.0
    cosv = float(min(1.0, max(-1.0, cosv)))
    rot_diff_deg = float(np.degrees(np.arccos(cosv)))

    if rot_diff_deg > _TCP_ROT_TOLERANCE_DEG:
        # 附加诊断: 分解到 RX/RZ 帮助定位问题源头
        target_euler = rotmat_to_euler(R_target)
        ref_euler = rotmat_to_euler(R_ref)
        drx = abs(target_euler[0] - ref_euler[0])
        dry = abs(target_euler[1] - ref_euler[1])
        drz = abs(target_euler[2] - ref_euler[2])
        drx = min(drx, 360.0 - drx)
        dry = min(dry, 360.0 - dry)
        drz = min(drz, 360.0 - drz)
        return False, (f"TCP rotation deviation {rot_diff_deg:.1f} deg > {_TCP_ROT_TOLERANCE_DEG} deg"
                       f" (dRX={drx:.1f} dRY={dry:.1f} dRZ={drz:.1f} deg)")

    return True, ""


def _select_best_pnp_cluster(buffer):
    """冷启动: 对缓冲的 PnP 解按旋转角度聚类，以重投影误差选择最优簇。

    buffer: [(rvec, tvec, reproj_err), ...] 每个 rvec/tvec 为 (3,1) ndarray

    返回 (best_rvec, best_tvec, info_str)
    """
    n = len(buffer)
    rvecs = np.array([item[0].flatten() for item in buffer])
    tvecs = np.array([item[1].flatten() for item in buffer])
    reprojs = np.array([item[2] for item in buffer])

    # 计算两两旋转角度矩阵
    angles = np.zeros((n, n))
    for i in range(n):
        Ri, _ = cv2.Rodrigues(rvecs[i].reshape(3, 1))
        for j in range(i + 1, n):
            Rj, _ = cv2.Rodrigues(rvecs[j].reshape(3, 1))
            R_diff = Ri.T @ Rj
            cosv = (np.trace(R_diff) - 1.0) / 2.0
            cosv = max(-1.0, min(1.0, cosv))
            angle = np.arccos(cosv)
            angles[i, j] = angle
            angles[j, i] = angle

    # 贪心聚类
    visited = np.zeros(n, dtype=bool)
    clusters = []
    for i in range(n):
        if visited[i]:
            continue
        cluster = [i]
        visited[i] = True
        for j in range(i + 1, n):
            if not visited[j] and angles[i, j] < _CONTOUR_CLUSTER_ANGLE_THRESHOLD:
                cluster.append(j)
                visited[j] = True
        clusters.append(cluster)

    if len(clusters) == 1:
        idx = clusters[0]
        best_rvec = np.median(rvecs[idx], axis=0).reshape(3, 1)
        best_tvec = np.median(tvecs[idx], axis=0).reshape(3, 1)
        info = (f"single cluster (size={len(idx)}/{n}), "
                f"reproj_avg={np.mean(reprojs[idx]):.1f} px")
        return best_rvec, best_tvec, info

    # 多簇: 以平均重投影误差最小的簇为最优
    best_cluster = min(clusters, key=lambda c: np.mean(reprojs[c]))
    best_rvec = np.median(rvecs[best_cluster], axis=0).reshape(3, 1)
    best_tvec = np.median(tvecs[best_cluster], axis=0).reshape(3, 1)

    cluster_reprojs = [f"C{i}(n={len(c)},reproj={np.mean(reprojs[c]):.1f})"
                       for i, c in enumerate(clusters)]
    info = (f"{len(clusters)} clusters: {', '.join(cluster_reprojs)} -> "
            f"selected cluster {clusters.index(best_cluster)}")
    return best_rvec, best_tvec, info


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description='一次性到位 + 工具坐标系插入 (取枪ArUco + 插枪Contour)')
    parser.add_argument('--camera', type=str, default=None,
                        help='cameras.yaml 中的相机名称')
    parser.add_argument('--hand-eye', type=str, default='data/handeye_eye_in_hand/hand_eye_result.txt',
                        help='手眼标定结果文件（4x4 矩阵）')
    # 插枪: 轮廓参考
    parser.add_argument('--contour-ref', type=str, default='data/contour/contour_pose_ref.txt',
                        help='参考插枪 Contour 位姿文件')
    parser.add_argument('--yolo-model', type=str, default='models/0618.onnx',
                        help="直流充电口检测模型onnx权重")
    parser.add_argument('--subpix', action='store_true', help="开启亚像素优化")
    # 取枪: ArUco 参考
    parser.add_argument('--aruco-ref-takegun', type=str, default='data/aruco/aruco_pose_ref_takegun.txt',
                        help='参考取枪 ArUco 位姿文件')
    parser.add_argument('--takegun-marker', type=int, default=0,
                        help='取枪 ArUco Marker ID')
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
    parser.add_argument('--insert-cm-insert', type=float, default=0,
                        help='插枪时沿工具 z 轴前进距离（cm）')
    parser.add_argument('--insert-cm-take', type=float, default=12,
                        help='取枪时沿工具 z 轴前进距离（cm）')
    parser.add_argument('--out-mm', type=float, default=35,
                        help='拔枪时沿工具 z 轴后退距离（注意：内部会乘以 10 转换为实际移动量）')
    parser.add_argument('--return-gun-up', type=float, default=0.3,
                        help='归枪抬升距离（cm，内部乘以 10 转换为 mm）')
    parser.add_argument('--return-gun-left', type=float, default=0.2,
                        help='归枪左移距离（cm，内部乘以 10 转换为 mm）')
    parser.add_argument('--move-timeout', type=float, default=MOVE_TIMEOUT,
                        help=f'普通运动等待超时秒数（默认 {MOVE_TIMEOUT}）')
    parser.add_argument('--force-retract-target', type=int, default=70,
                        help='按 o 执行 KEBA mode_3 力控拔枪的目标位移（默认 70）')
    parser.add_argument('--raw', action='store_true',
                        help='使用 RAW 检测模式（固定 IPPE_SQUARE，且不使用时序滤波）')
    parser.add_argument('--no-temporal-filter', action='store_true',
                        help='关闭 Kalman 角点滤波和位姿时序平滑（仅影响标准检测模式）')
    parser.add_argument('--no-inverse', action='store_true',
                        help='关闭 contour PnP 左右互换（默认 inverse=True，适用于镜面反射场景）')
    parser.add_argument('--ba', action='store_true',
                        help='启用光束法平差 (Bundle Adjustment) 优化轮廓 PnP 精度')
    parser.add_argument('--ba-loss-scale', type=float, default=2.0,
                        help='BA 鲁棒损失阈值 (px)，默认 2.0')
    parser.add_argument('--debug', action='store_true')
    parser.add_argument('--takegun-offset-file', type=str, default=_TAKEGUN_OFFSET_FILE,
                        help=f'相对位移保存路径（默认 {_TAKEGUN_OFFSET_FILE}）')
    parser.add_argument('--charging-offset-file', type=str, default=_CHARGING_OFFSET_FILE,
                        help=f'相对位移保存路径（默认 {_CHARGING_OFFSET_FILE}）')
    parser.add_argument('--poses-file', type=str, default=_POSES_FILE,
                        help=f'位置1和2保存路径（默认 {_POSES_FILE}）')
    return parser.parse_args(argv)


def main():
    args = parse_args()
    if args.debug:
        logging.getLogger().setLevel(logging.DEBUG)

    insert_offset_mm = args.insert_cm_insert * 10.0
    take_offset_mm = args.insert_cm_take * 10.0
    # retract_offset_mm = args.out_mm * 10

    takegun_offset = None
    # charging_offset = None

    outer_cover_is_opened = False
    already_return_gun = False
    already_take_inner_cover = False
    # 当前模式: "insert" 或 "take"，由 m/l 键设定，影响 i 键的插入距离
    current_mode = None

    cfg = get_config()
    marker_cfg = cfg.get_marker()
    detection_cfg = cfg.get_detection()
    robot_cfg = cfg.get_robot(driver=args.robot_driver)

    T_c2g = load_hand_eye_result(args.hand_eye)
    logger.info("Hand-eye calibration loaded: t=[%.2f, %.2f, %.2f]",
                T_c2g[0, 3], T_c2g[1, 3], T_c2g[2, 3])

    # --- 加载插枪参考位姿 (Contour) ---
    T_contour2cam_ref_insert = None
    if os.path.isfile(args.contour_ref):
        ref_pose = load_pose_file(args.contour_ref)[-1]
        T_contour2cam_ref_insert = pose_to_matrix(ref_pose)
        logger.info("Insert contour ref loaded: %s  t=[%.2f, %.2f, %.2f] mm",
                    args.contour_ref, *ref_pose[:3])
    else:
        logger.info("Insert contour ref file not found; move to insert reference position and press 'r'")

    tcp_ref_path_insert = args.contour_ref.replace('contour_pose_ref', 'tcp_ref')
    T_g2b_ref_insert = None
    if os.path.isfile(tcp_ref_path_insert):
        tcp_ref_pose = load_pose_file(tcp_ref_path_insert)[-1]
        T_g2b_ref_insert = pose_to_matrix(tcp_ref_pose)
        logger.info("Insert ref TCP (tool %d) loaded: t=[%.2f, %.2f, %.2f] mm",
                    BASE_TOOL_ID, *tcp_ref_pose[:3])

    # --- 加载取枪参考位姿 (ArUco) ---
    T_aruco2cam_ref_takegun = None
    if os.path.isfile(args.aruco_ref_takegun):
        ref_pose_take = load_pose_file(args.aruco_ref_takegun)[-1]
        T_aruco2cam_ref_takegun = pose_to_matrix(ref_pose_take)
        logger.info("Take ref pose loaded: %s  t=[%.2f, %.2f, %.2f] mm",
                    args.aruco_ref_takegun, *ref_pose_take[:3])
    else:
        logger.info("Take ref pose file not found; move to take reference position and press 't'")

    tcp_ref_path_takegun = args.aruco_ref_takegun.replace('aruco_pose_ref_takegun', 'tcp_ref_takegun')
    T_g2b_ref_takegun = None
    if os.path.isfile(tcp_ref_path_takegun):
        tcp_ref_pose_take = load_pose_file(tcp_ref_path_takegun)[-1]
        T_g2b_ref_takegun = pose_to_matrix(tcp_ref_pose_take)
        logger.info("Take ref TCP (tool %d) loaded: t=[%.2f, %.2f, %.2f] mm",
                    BASE_TOOL_ID, *tcp_ref_pose_take[:3])

    loaded_offset = load_offset_from_file(args.takegun_offset_file)
    if loaded_offset is not None:
        takegun_offset = loaded_offset

    # charging_offset = load_offset_from_file(args.charging_offset_file)

    # --- 加载 YOLO 模型 (用于插枪轮廓检测) ---
    if not os.path.isfile(args.yolo_model):
        logger.error("YOLO model not found: %s", args.yolo_model)
        sys.exit(1)
    yolo_model = YOLOv5(args.yolo_model)
    logger.info("YOLO model loaded: %s", args.yolo_model)

    # --- 初始化机器人流程壳对象 ---
    flow = CoverActionFlow.__new__(CoverActionFlow)
    flow._connected = False
    flow.gripper = GripperController(port='/dev/ttysWK3', baudrate=115200, slave_id=4)
    with open("scripts/poses_config.json", "r", encoding="utf-8") as f:
        flow.CFG = json.load(f)

    robot = None
    robot_connected = False
    if not args.no_robot:
        crp_ip = args.robot_ip or getattr(robot_cfg, 'ip', None) or '192.168.1.12'
        crp_so_path = getattr(robot_cfg, 'so_path', 'third_party/crp_robot_sdk/libRobotService.so')
        if not os.path.isabs(crp_so_path):
            crp_so_path = os.path.join(_ROOT, crp_so_path)
        bridge_robot = BridgeCRobotAdapter(ip=crp_ip, so_path=crp_so_path)
        robot_connected = bridge_robot.connect()
        if robot_connected:
            flow.arm = bridge_robot
            robot = bridge_robot
            flow.gripper.connect()
            flow._connected = True
            robot.set_speed(args.speed)
            logger.info("Speed set to %d%%: OK", args.speed)
        else:
            logger.warning("Robot connection failed")
    else:
        logger.info("--no-robot mode: no robot connection, calculation only")

    # --- 初始化力控制器 ---
    _force_so = os.path.join(_ROOT, 'third_party', 'force_control_crp', 'libforcecontrol_crp.so')
    force_ctrl = RobotController(so_path=_force_so)
    force_ctrl.load()
    if robot_connected:
        force_ctrl.attach_crp_robot(robot.bridge_robot)
    logger.info("Force controller loaded")

    # --- 初始化相机 ---
    camera = build_camera(args.camera, cfg)
    camera.open()
    intrinsics = camera.get_intrinsics()
    K = intrinsics.camera_matrix
    dist = intrinsics.dist_coeffs

    camera.set_gain(INIT_GAIN)
    camera.set_exposure_time(INIT_EXPOSURE)

    # --- 初始化 ArUco 检测器 (用于取枪) ---
    use_raw = args.raw
    use_temporal_filter = not args.no_temporal_filter
    if use_raw:
        raw_detector = build_raw_aruco_detector(marker_cfg.dictionary)
        valid_ids = set(marker_cfg.valid_ids)
        marker_sizes = marker_cfg.marker_sizes
        detector = None
        logger.info("ArUco detection mode: RAW (IPPE_SQUARE, no filter)")
    else:
        detector = ArucoDetector.from_config(intrinsics, marker_cfg, detection_cfg)
        detector.set_temporal_filter(use_temporal_filter)
        raw_detector = None
        logger.info("ArUco detection mode: ArucoDetector (%s, multi-method PnP)",
                    "temporal filter ON" if use_temporal_filter else "temporal filter OFF")

    takegun_marker_id = args.takegun_marker

    ref_set_insert = T_contour2cam_ref_insert is not None
    ref_set_takegun = T_aruco2cam_ref_takegun is not None
    moving = False

    win = f"OneShotInsert_v4.7 [{args.camera}] TakeID={takegun_marker_id} [ContourInsert+ArUcoTake]"
    cv2.namedWindow(win, cv2.WINDOW_NORMAL)
    cv2.resizeWindow(win, 1280, 720)

    # --- 双路检测线程: ArUco (取枪) + Contour (插枪) ---
    det_lock = threading.Lock()
    latest_aruco = {}
    latest_contour = {}
    latest_det_frame = None
    stop_event = threading.Event()

    def _detection_loop():
        nonlocal latest_aruco, latest_contour, latest_det_frame
        while not stop_event.is_set():
            ok_d, frm = camera.read_frame()
            if not ok_d or frm is None:
                time.sleep(0.005)
                continue
            frm = frm.copy()

            if use_raw:
                gray = cv2.cvtColor(frm, cv2.COLOR_BGR2GRAY) if frm.ndim == 3 else frm
                aruco_result = detect_raw_frame(gray, raw_detector, valid_ids, marker_sizes, K, dist)
            else:
                aruco_result = detector.detect(frm)

            # PnP 初值引导优先级:
            #   1. 参考推算引导 (基于 base_from_target 全局不变量，跨视角一致)
            #   2. EMA 时域平滑先验 (帧间连续性，参考未设置时回退)
            # 参考引导仅在 base_from_target_ref 已知时有效，车辆移动后仍可引导
            # PnP 收敛到正确盆地 (PnP 最终由实际图像数据驱动，引导只是初值)
            with det_lock:
                rv_ref = pnp_guide['rvec'].copy() if pnp_guide['rvec'] is not None else None
                tv_ref = pnp_guide['tvec'].copy() if pnp_guide['tvec'] is not None else None
            if rv_ref is not None and tv_ref is not None:
                rv_g, tv_g = rv_ref, tv_ref
            else:
                rv_g = contour_prior['smooth_rvec'] if contour_prior['smooth_rvec'] is not None else None
                tv_g = contour_prior['smooth_tvec'] if contour_prior['smooth_tvec'] is not None else None
            inverse_contour = not args.no_inverse
            contour_result = detect_contour_pose(frm, yolo_model, K, dist, inverse=inverse_contour, subpix=args.subpix,
                                                  rvec_guess=rv_g, tvec_guess=tv_g,
                                                  refine_ba=args.ba, ba_loss_scale=args.ba_loss_scale)

            # EMA 更新 contour 时域状态（det_lock 保护写）
            if contour_result and 0 in contour_result and contour_result[0].get('R_m2c') is not None:
                rv = contour_result[0]['rvec_m2c']
                tv = contour_result[0]['tvec_m2c']
                reproj = contour_result[0].get('reproj_err', 0)
                if reproj < _CONTOUR_MAX_REPROJ:
                    with det_lock:
                        was_valid = contour_prior['valid']
                        frame_accepted = False
                        if was_valid:
                            ok_phys, phys_reason = _check_pnp_physics(rv, tv)
                            if ok_phys:
                                contour_prior['smooth_rvec'] = (_CONTOUR_EMA_ALPHA * rv +
                                    (1.0 - _CONTOUR_EMA_ALPHA) * contour_prior['smooth_rvec'])
                                contour_prior['smooth_tvec'] = (_CONTOUR_EMA_ALPHA * tv +
                                    (1.0 - _CONTOUR_EMA_ALPHA) * contour_prior['smooth_tvec'])
                                frame_accepted = True
                            else:
                                contour_prior['frames_lost'] += 1
                                if contour_prior['frames_lost'] == 1:
                                    logger.warning("PnP physics check failed (EMA): %s — skipping frame", phys_reason)
                        else:
                            # Prior 初始化: 物理校验 + 参考引导加权种子
                            # v4.7: 无参考引导时使用多帧缓冲 + 聚类检查，
                            #   消除双孔椭圆 PnP 的 pitch 局部极小值二义性
                            ok_phys, phys_reason = _check_pnp_physics(rv, tv)
                            if ok_phys:
                                if rv_ref is not None and tv_ref is not None:
                                    contour_prior['smooth_rvec'] = 0.3 * rv + 0.7 * rv_ref
                                    contour_prior['smooth_tvec'] = 0.3 * tv + 0.7 * tv_ref
                                    contour_prior['valid'] = True
                                    logger.debug("Contour prior initialized with guide (reproj=%.2f px)", reproj)
                                    frame_accepted = True
                                else:
                                    # 冷启动无参考引导: 缓冲多帧后聚类选择最优解
                                    init_buffer.append((rv.copy(), tv.copy(), reproj))
                                    if len(init_buffer) >= _CONTOUR_INIT_BUFFER_SIZE:
                                        best_rvec, best_tvec, cluster_info = _select_best_pnp_cluster(init_buffer)
                                        contour_prior['smooth_rvec'] = best_rvec
                                        contour_prior['smooth_tvec'] = best_tvec
                                        contour_prior['valid'] = True
                                        logger.info("Contour prior initialized from %d-frame buffer: %s",
                                                   len(init_buffer), cluster_info)
                                        init_buffer.clear()
                                        frame_accepted = True
                            else:
                                contour_prior['frames_lost'] += 1
                                if contour_prior['frames_lost'] == 1:
                                    logger.warning("PnP physics check failed: %s — prior NOT established, will retry", phys_reason)
                        if frame_accepted:
                            contour_prior['rvec'] = rv
                            contour_prior['tvec'] = tv
                            contour_prior['frames_lost'] = 0
                else:
                    with det_lock:
                        contour_prior['frames_lost'] += 1
                    if contour_prior['frames_lost'] == 1:
                        logger.warning("Contour reproj too high: %.2f px (max %.0f)", reproj, _CONTOUR_MAX_REPROJ)
                        rect = contour_result[0].get('rectangle')
                        if rect and frm is not None:
                            (left, top), (right, bottom) = rect
                            cv2.imwrite("/tmp/contour_debug_full.jpg", frm)
                            cv2.imwrite("/tmp/contour_debug_crop.jpg", frm[top:bottom, left:right])
                            ellipses = contour_result[0].get('ellipses')
                            if ellipses:
                                dbg = frm[top:bottom, left:right].copy()
                                for e in ellipses:
                                    ec = (int(e[0][0] - left), int(e[0][1] - top))
                                    ea = (int(e[1][0]/2), int(e[1][1]/2))
                                    cv2.ellipse(dbg, ec, ea, e[2], 0, 360, (0,255,0), 2)
                                cv2.imwrite("/tmp/contour_debug_ellipse.jpg", dbg)
                            logger.debug("Debug images saved to /tmp/contour_debug_*.jpg")
            else:
                with det_lock:
                    contour_prior['frames_lost'] += 1
                if contour_prior['frames_lost'] == _CONTOUR_MAX_LOST_FRAMES // 2:
                    roi_info = ""
                    if contour_result and 0 in contour_result:
                        rect = contour_result[0].get('rectangle')
                        if rect and frm is not None:
                            (l, t), (r, b) = rect
                            crop = frm[t:b, l:r].copy()
                            cv2.imwrite("/tmp/contour_debug_crop.jpg", crop)
                            gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY) if crop.ndim == 3 else crop
                            _, binary = cv2.threshold(gray, 180, 255, cv2.THRESH_BINARY_INV)
                            cv2.imwrite("/tmp/contour_debug_binary.jpg", binary)
                            roi_info = " (ROI crop saved to /tmp/contour_debug_*.jpg)"
                    logger.warning("Contour detection lost for %d frames%s",
                                contour_prior['frames_lost'], roi_info)

            with det_lock:
                if contour_prior['frames_lost'] > _CONTOUR_MAX_LOST_FRAMES:
                    if contour_prior['valid']:
                        logger.info("Contour prior reset after %d lost frames", contour_prior['frames_lost'])
                    contour_prior['valid'] = False
                    init_buffer.clear()

            if contour_result and 0 in contour_result:
                brightness = contour_result[0].get("brightness")
                if brightness is not None and (brightness < TARGET_BRIGHTNESS - TOLERANCE or brightness > TARGET_BRIGHTNESS + TOLERANCE):
                    exposure = camera.get_exposure_time()
                    target_exposure = adaptive_exposure(exposure, brightness)
                    camera.set_exposure_time(target_exposure)

            with det_lock:
                latest_aruco = aruco_result
                latest_contour = contour_result
                latest_det_frame = frm

    det_thread = threading.Thread(target=_detection_loop, daemon=True)

    # 轮廓 PnP 时域状态: 必须在线程启动前定义，EMA 平滑 + 初值引导
    contour_prior = {'rvec': None, 'tvec': None, 'smooth_rvec': None, 'smooth_tvec': None,
                     'valid': False, 'frames_lost': 0}

    # v4.7: 冷启动无参考引导时的 PnP 帧缓冲 (det_lock 保护)
    init_buffer = []

    # PnP 参考引导: 基于 base_from_target 全局不变量推算当前位姿下轮廓的期望相机坐标
    pnp_guide = {'rvec': None, 'tvec': None}

    det_thread.start()

    logger.info("Ready: r=InsRef(Contour) t=TakeRef(ArUco) m=InsMove l=TakeMove i=Insert b=Back2InsRef "
                "f=ForceIn o=ForceOut v=Gripper q=Quit (dual-detection thread started)")

    try:
        first_move = 0
        last_valid_trans_err_insert = None  # 跳变守护：记录上一次 'm' 按键的有效 trans_err
        while True:
            with open('Intergration/stereo_camera_calib/yrq/first_move.json', 'r', encoding='utf-8') as f:
                fcntl.flock(f, fcntl.LOCK_SH)
                first_move = json.load(f)
                fcntl.flock(f, fcntl.LOCK_UN)

            ok, frame = camera.read_frame()
            if not ok or frame is None:
                if cv2.waitKey(10) & 0xFF in (ord('q'), 27):
                    break
                continue

            with det_lock:
                aruco_result = latest_aruco
                contour_result = latest_contour

            takegun_data = aruco_result.get(takegun_marker_id) if aruco_result else None
            insertgun_data = contour_result.get(0) if contour_result else None

            takegun_visible = takegun_data is not None
            insertgun_visible = (insertgun_data is not None and insertgun_data.get('R_m2c') is not None)

            tcp = None
            T_g2b_cur = None
            if robot_connected:
                tcp = get_robot_tcp_pose_mm(robot, robot_cfg)
                if tcp is not None:
                    T_g2b_cur = pose_to_matrix(tcp)

            # 基于参考系不变量计算当前视角下轮廓的期望位姿，作为 PnP 初值引导
            if (T_g2b_cur is not None and T_g2b_ref_insert is not None
                    and T_contour2cam_ref_insert is not None):
                base_from_target_ref = T_g2b_ref_insert @ T_c2g @ T_contour2cam_ref_insert
                T_contour2cam_expected = (np.linalg.inv(T_c2g)
                                          @ np.linalg.inv(T_g2b_cur)
                                          @ base_from_target_ref)
                rvec_expected, _ = cv2.Rodrigues(T_contour2cam_expected[:3, :3])
                tvec_expected = T_contour2cam_expected[:3, 3:4]
                with det_lock:
                    pnp_guide['rvec'] = rvec_expected
                    pnp_guide['tvec'] = tvec_expected

            overlay_tcp = None
            if tcp is not None:
                overlay_tcp = [tcp[0] / 1000.0, tcp[1] / 1000.0, tcp[2] / 1000.0, *tcp[3:]]
            vis = draw_aruco_result_for_display(
                frame, aruco_result, intrinsics,
                insertgun_data,
                robot_pose=overlay_tcp,
                use_kalman=(not use_raw and use_temporal_filter),
                robot_connected=robot_connected,
                max_width=DISPLAY_MAX_WIDTH,
                max_height=DISPLAY_MAX_HEIGHT,
            )
            h_disp, w_disp = vis.shape[:2]
            ar_line_count = len(aruco_result) if aruco_result else 0
            y = 35 + ar_line_count * 60 + 40

            # --- 显示插枪 (Contour) 状态 ---
            if not insertgun_visible:
                put_text(vis, "Insert (Contour) NOT DETECTED", y, (0, 0, 255))
                y += 40
            else:
                put_text(vis, "Insert (Contour): DETECTED", y, (0, 255, 0))
                y += 40
                # BA 诊断信息
                ba_info = insertgun_data.get('ba') if insertgun_data else None
                if ba_info is not None:
                    ba_str = (f"  BA: RMSE {ba_info['reproj_err_before']:.1f} -> {ba_info['reproj_rmse']:.1f} px"
                              f"  |  dR={ba_info['delta_rvec_rad']:.4f} rad  dT={ba_info['delta_tvec_mm']:.2f} mm"
                              f"  |  {ba_info['time_ms']:.2f} ms")
                    put_text(vis, ba_str, y, (180, 230, 180))
                    y += 26
                elif args.ba and contour_prior.get('valid'):
                    put_text(vis, "  BA: waiting for valid detection...", y, (150, 150, 150))
                    y += 26

            T_g2b_target_insert = None
            trans_err_insert = None
            rot_err_insert = None
            target_pose_insert = None

            if T_contour2cam_ref_insert is not None and insertgun_visible:
                with det_lock:
                    T_contour2cam_cur = contour_prior_to_matrix(contour_prior)
                if T_contour2cam_cur is not None and T_g2b_cur is not None:
                    T_g2b_target_insert = compute_new_tool_pose(
                        base_from_tool_old=T_g2b_cur,
                        cam_from_target_old=T_contour2cam_cur,
                        tool_from_cam=T_c2g,
                        cam_from_target_new=T_contour2cam_ref_insert,
                    )
                    trans_err_insert, rot_err_insert = compute_pose_error(T_g2b_cur, T_g2b_target_insert)
                    target_pose_insert = matrix_to_pose(T_g2b_target_insert)

                    # 方案B: TCP 旋转校验 — 目标 TCP 的 RX/RZ 必须与参考一致
                    if T_g2b_ref_insert is not None:
                        ok_rot, rot_reason = _check_target_rotation(T_g2b_target_insert, T_g2b_ref_insert)
                        if not ok_rot:
                            logger.warning("TCP rotation check failed: %s — blocking target move, "
                                           "prior stays valid for EMA stabilization", rot_reason)
                            T_g2b_target_insert = None
                            trans_err_insert = None
                            rot_err_insert = None
                            target_pose_insert = None

            display_trans_ins = trans_err_insert
            display_rot_ins = rot_err_insert
            ref_trans_xyz_ins = None
            if T_g2b_ref_insert is not None and T_g2b_cur is not None:
                ref_trans_xyz_ins, display_trans_ins, display_rot_ins = compute_pose_error_in_frame(T_g2b_cur, T_g2b_ref_insert)

            if display_trans_ins is not None:
                if display_trans_ins < 2.0:
                    err_color = (0, 255, 0)
                elif display_trans_ins < 10.0:
                    err_color = (0, 200, 255)
                else:
                    err_color = (0, 0, 255)
                put_text(vis, f"Insert Error: {display_trans_ins:.2f} mm  {display_rot_ins:.2f} deg", y, err_color)
                y += 30
                if ref_trans_xyz_ins is not None:
                    put_text(vis, f"  Insert dX={ref_trans_xyz_ins[0]:+.2f}  dY={ref_trans_xyz_ins[1]:+.2f}  dZ={ref_trans_xyz_ins[2]:+.2f} mm",
                             y, err_color)
                    y += 28

                if target_pose_insert is not None:
                    put_text(vis, f"Insert Target: X={target_pose_insert[0]:.1f} Y={target_pose_insert[1]:.1f} Z={target_pose_insert[2]:.1f}",
                             y, (255, 200, 0))
                    y += 28
                    put_text(vis, f"              Rx={target_pose_insert[3]:.2f} Ry={target_pose_insert[4]:.2f} Rz={target_pose_insert[5]:.2f}",
                             y, (255, 200, 0))
                    y += 30
            elif not ref_set_insert:
                put_text(vis, "Press r at insert ref position to set contour reference", y, PROMPT_TEXT_COLOR)
                y += 30
            y += 10

            # --- 显示取枪 (ArUco) 状态 ---
            if not takegun_visible:
                put_text(vis, f"Take (ArUco) ID{takegun_marker_id} NOT DETECTED", y, (0, 0, 255))
                y += 40
            else:
                put_text(vis, f"Take (ArUco): DETECTED (ID{takegun_marker_id})", y, (0, 255, 0))
                y += 40

            T_g2b_target_takegun = None
            trans_err_takegun = None
            rot_err_takegun = None
            target_pose_takegun = None

            if T_aruco2cam_ref_takegun is not None and takegun_visible:
                T_aruco2cam_cur_take = aruco_to_matrix(takegun_data)
                if T_g2b_cur is not None:
                    T_g2b_target_takegun = compute_new_tool_pose(
                        base_from_tool_old=T_g2b_cur,
                        cam_from_target_old=T_aruco2cam_cur_take,
                        tool_from_cam=T_c2g,
                        cam_from_target_new=T_aruco2cam_ref_takegun,
                    )
                    trans_err_takegun, rot_err_takegun = compute_pose_error(T_g2b_cur, T_g2b_target_takegun)
                    target_pose_takegun = matrix_to_pose(T_g2b_target_takegun)

            display_trans_take = trans_err_takegun
            display_rot_take = rot_err_takegun
            ref_trans_xyz_take = None
            if T_g2b_ref_takegun is not None and T_g2b_cur is not None:
                ref_trans_xyz_take, display_trans_take, display_rot_take = compute_pose_error_in_frame(T_g2b_cur, T_g2b_ref_takegun)

            if display_trans_take is not None:
                if display_trans_take < 2.0:
                    err_color = (0, 255, 0)
                elif display_trans_take < 10.0:
                    err_color = (0, 200, 255)
                else:
                    err_color = (0, 0, 255)
                put_text(vis, f"Take Error: {display_trans_take:.2f} mm  {display_rot_take:.2f} deg", y, err_color)
                y += 30
                if ref_trans_xyz_take is not None:
                    put_text(vis, f"  Take dX={ref_trans_xyz_take[0]:+.2f}  dY={ref_trans_xyz_take[1]:+.2f}  dZ={ref_trans_xyz_take[2]:+.2f} mm",
                             y, err_color)
                    y += 28

                if target_pose_takegun is not None:
                    put_text(vis, f"Take Target: X={target_pose_takegun[0]:.1f} Y={target_pose_takegun[1]:.1f} Z={target_pose_takegun[2]:.1f}",
                             y, (255, 100, 0))
                    y += 28
                    put_text(vis, f"            Rx={target_pose_takegun[3]:.2f} Ry={target_pose_takegun[4]:.2f} Rz={target_pose_takegun[5]:.2f}",
                             y, (255, 100, 0))
                    y += 30
            elif not ref_set_takegun:
                put_text(vis, "Press t at takegun ref position to set ArUco reference", y, PROMPT_TEXT_COLOR)
                y += 30
            y += 10

            mode_str = current_mode if current_mode else "NONE"
            mode_color = (0, 255, 255) if current_mode else (150, 150, 150)
            put_text(vis, f"Mode: {mode_str.upper()} (m=Ins l=Take)", y, mode_color)
            y += 28

            if current_mode == "insert" and args.insert_cm_insert <= 0:
                put_text(vis, "Set --insert-cm-insert > 0 to enable insert action", y, PROMPT_TEXT_COLOR)
                y += 28
            elif current_mode == "take" and args.insert_cm_take <= 0:
                put_text(vis, "Set --insert-cm-take > 0 to enable insert action", y, PROMPT_TEXT_COLOR)
                y += 28
            elif current_mode is not None:
                insert_cm = args.insert_cm_insert if current_mode == "insert" else args.insert_cm_take
                put_text(vis, f"Press i to insert along tool Z ({insert_cm} cm) [{current_mode}]", y, PROMPT_TEXT_COLOR)
                y += 28

            if moving:
                put_text(vis, "MOVING...", y, (0, 100, 255))
                y += 30

            robot_str = "Robot:ON" if robot_connected else ("Robot:OFF(dry)" if args.no_robot else "Robot:OFF")
            ref_str = f"Ref:Insert{'SET' if ref_set_insert else 'NONE'} Take{'SET' if ref_set_takegun else 'NONE'}"
            ba_str = " BA:ON" if args.ba else ""
            status = (f"v4.7 CONTOUR+ARUCO{ba_str} | {ref_str} | {robot_str} | "
                      "r=InsRef t=TakeRef m=InsMove l=TakeMove i=Insert b=Back f=ForceIn o=ForceOut q=Quit")
            put_text(vis, status, h_disp - 15, (140, 140, 140))

            cv2.imshow(win, vis)
            key = cv2.waitKey(1) & 0xFF

            if first_move == 1:
                robot.move_linear(CartesianPose(355.697, -335.04, 182.446, 103.439, -25.092, 37.714))
                first_move = 0
                with open('/home/nvidia/Downloads/HD/HD_0323/Intergration/stereo_camera_calib/yrq/first_move.json', 'w', encoding='utf-8') as f:
                    fcntl.flock(f, fcntl.LOCK_EX)
                    json.dump(0, f)
                    f.flush()
                    os.fsync(f.fileno())
                    fcntl.flock(f, fcntl.LOCK_UN)

            if key in (ord('q'), 27):
                break

            elif key == ord('r'):
                if not insertgun_visible:
                    logger.warning("No contour detected, cannot save insert reference")
                    continue
                # 用 EMA 平滑状态保存稳健参考位姿（det_lock 保护读）
                with det_lock:
                    T_robust = contour_prior_to_matrix(contour_prior)
                if T_robust is None:
                    logger.warning("Contour prior not ready, cannot save insert reference")
                    continue
                T_contour2cam_ref_insert = T_robust
                ref_pose_vec = matrix_to_pose(T_contour2cam_ref_insert)
                os.makedirs(os.path.dirname(args.contour_ref) or '.', exist_ok=True)
                save_pose_file(args.contour_ref, np.array([ref_pose_vec]))
                ref_set_insert = True
                logger.info("Insert contour ref saved (robust median): t=[%.2f, %.2f, %.2f] mm", *ref_pose_vec[:3])

                if T_g2b_cur is not None:
                    T_g2b_ref_insert = T_g2b_cur
                    save_pose_file(tcp_ref_path_insert, np.array([matrix_to_pose(T_g2b_cur)]))
                    logger.info("Insert ref TCP (tool %d) saved: t=[%.2f, %.2f, %.2f] mm",
                                BASE_TOOL_ID, T_g2b_cur[0, 3], T_g2b_cur[1, 3], T_g2b_cur[2, 3])

            elif key == ord('t'):
                if not takegun_visible:
                    logger.warning("Take ArUco ID%d not detected, cannot save take reference", takegun_marker_id)
                    continue
                T_aruco2cam_ref_takegun = aruco_to_matrix(takegun_data)
                ref_pose_vec = matrix_to_pose(T_aruco2cam_ref_takegun)
                os.makedirs(os.path.dirname(args.aruco_ref_takegun) or '.', exist_ok=True)
                save_pose_file(args.aruco_ref_takegun, np.array([ref_pose_vec]))
                ref_set_takegun = True
                logger.info("Take ArUco ref saved: t=[%.2f, %.2f, %.2f] mm", *ref_pose_vec[:3])

                if T_g2b_cur is not None:
                    T_g2b_ref_takegun = T_g2b_cur
                    save_pose_file(tcp_ref_path_takegun, np.array([matrix_to_pose(T_g2b_cur)]))
                    logger.info("Take ref TCP (tool %d) saved: t=[%.2f, %.2f, %.2f] mm",
                                BASE_TOOL_ID, T_g2b_cur[0, 3], T_g2b_cur[1, 3], T_g2b_cur[2, 3])

            elif key == ord('m'):
                current_mode = "insert"
                if moving:
                    logger.warning("Motion in progress, please wait")
                    continue
                if T_g2b_target_insert is None:
                    logger.warning("Cannot compute insert target (check contour ref / detection / robot connection)")
                    continue

                # 跳变守护：若 trans_err 相对上次突变 > _CONTOUR_JUMP_GUARD_MM，拒绝执行并重置 prior
                if (last_valid_trans_err_insert is not None and
                        abs(trans_err_insert - last_valid_trans_err_insert) > _CONTOUR_JUMP_GUARD_MM):
                    logger.warning(
                        "trans_err 跳变 %.1f -> %.1f mm (delta=%.1f mm > guard=%.0f mm)，"
                        "contour prior 可能已污染，自动重置 prior 并跳过本次运动。请等待 prior 重新建立后重试。",
                        last_valid_trans_err_insert, trans_err_insert,
                        abs(trans_err_insert - last_valid_trans_err_insert),
                        _CONTOUR_JUMP_GUARD_MM)
                    with det_lock:
                        contour_prior['valid'] = False
                    init_buffer.clear()
                    continue

                last_valid_trans_err_insert = trans_err_insert

                final_pose = matrix_to_pose(T_g2b_target_insert)
                logger.info("Insert one-shot (contour): trans=%.2f mm, rot=%.2f deg", trans_err_insert, rot_err_insert)
                logger.info("  Target TCP: X=%.2f Y=%.2f Z=%.2f Rx=%.2f Ry=%.2f Rz=%.2f", *final_pose)

                safe, reason = check_oneshot_safety(trans_err_insert, rot_err_insert, args.max_trans, args.max_rot)
                if not safe:
                    logger.warning(reason)
                    continue

                if args.no_robot:
                    logger.info("[DRY RUN] Skip insert one-shot move")
                else:
                    moving = True
                    ok = execute_move(robot, final_pose, timeout=args.move_timeout)
                    moving = False
                    with det_lock:
                        contour_prior['valid'] = False
                    init_buffer.clear()  # 运动后重置 prior，避免跨位姿污染
                    if ok:
                        new_tcp = get_robot_tcp_pose_mm(robot, robot_cfg)
                        if new_tcp is not None:
                            T_g2b_after = pose_to_matrix(new_tcp)
                            residual_trans, residual_rot = compute_pose_error(T_g2b_after, T_g2b_target_insert)
                            logger.info("Insert residual (vs target): trans=%.2f mm, rot=%.2f deg", residual_trans, residual_rot)
                            if T_g2b_ref_insert is not None:
                                ref_xyz, ref_res_t, ref_res_r = compute_pose_error_in_frame(T_g2b_after, T_g2b_ref_insert)
                                logger.info("Insert residual (vs ref):    trans=%.2f mm, rot=%.2f deg", ref_res_t, ref_res_r)
                                logger.info("  ref axes: dX=%.2f dY=%.2f dZ=%.2f mm", *ref_xyz)
                            logger.info("  Actual TCP: X=%.2f Y=%.2f Z=%.2f Rx=%.2f Ry=%.2f Rz=%.2f", *new_tcp)

                    if not already_return_gun:
                        current_tcp = robot.get_tcp_pose()
                        current_matrix = pose_to_matrix(current_tcp)
                        offset_pose = [-4.203, -204.682, -35.227, -4.467, 4.029, -1.981]
                        offset_matrix = pose_to_matrix(offset_pose)
                        target_matrix = current_matrix @ offset_matrix
                        target_pose = matrix_to_pose(target_matrix)
                        with open('scripts/poses_config.json', 'r', encoding='utf-8') as f:
                            data = json.load(f)
                            data["INSERT_BEFORE_TEMPLATE"] = target_pose
                        with open('scripts/poses_config.json', 'w', encoding='utf-8') as f:
                            json.dump(data, f, ensure_ascii=False, indent=4)
                        flow.update_CFG()

            elif key == ord('l'):
                current_mode = "take"
                if moving:
                    logger.warning("Motion in progress, please wait")
                    continue
                if T_g2b_target_takegun is None:
                    logger.warning("Cannot compute take target (check ArUco ref / detection / robot connection)")
                    continue

                final_pose = matrix_to_pose(T_g2b_target_takegun)
                logger.info("Take one-shot (ArUco): trans=%.2f mm, rot=%.2f deg", trans_err_takegun, rot_err_takegun)
                logger.info("  Target TCP: X=%.2f Y=%.2f Z=%.2f Rx=%.2f Ry=%.2f Rz=%.2f", *final_pose)

                safe, reason = check_oneshot_safety(trans_err_takegun, rot_err_takegun, args.max_trans, args.max_rot)
                if not safe:
                    logger.warning(reason)
                    continue

                if args.no_robot:
                    logger.info("[DRY RUN] Skip take one-shot move")
                else:
                    moving = True
                    ok = execute_move(robot, final_pose, timeout=args.move_timeout)
                    moving = False
                    if ok:
                        new_tcp = get_robot_tcp_pose_mm(robot, robot_cfg)
                        if new_tcp is not None:
                            T_g2b_after = pose_to_matrix(new_tcp)
                            residual_trans, residual_rot = compute_pose_error(T_g2b_after, T_g2b_target_takegun)
                            logger.info("Take residual (vs target): trans=%.2f mm, rot=%.2f deg", residual_trans, residual_rot)
                            if T_g2b_ref_takegun is not None:
                                ref_xyz, ref_res_t, ref_res_r = compute_pose_error_in_frame(T_g2b_after, T_g2b_ref_takegun)
                                logger.info("Take residual (vs ref):    trans=%.2f mm, rot=%.2f deg", ref_res_t, ref_res_r)
                                logger.info("  ref axes: dX=%.2f dY=%.2f dZ=%.2f mm", *ref_xyz)
                            logger.info("  Actual TCP: X=%.2f Y=%.2f Z=%.2f Rx=%.2f Ry=%.2f Rz=%.2f", *new_tcp)

            elif key == ord('b'):
                if moving:
                    logger.warning("Motion in progress, please wait")
                    continue
                if T_g2b_ref_insert is None:
                    logger.warning("Insert ref TCP not saved, press r first")
                    continue

                back_pose = matrix_to_pose(T_g2b_ref_insert)
                if T_g2b_cur is not None:
                    back_trans, back_rot = compute_pose_error(T_g2b_cur, T_g2b_ref_insert)
                else:
                    back_trans, back_rot = 0.0, 0.0

                logger.info("Back to insert ref TCP: trans=%.2f mm, rot=%.2f deg", back_trans, back_rot)
                logger.info("  Target TCP: X=%.2f Y=%.2f Z=%.2f Rx=%.2f Ry=%.2f Rz=%.2f", *back_pose)

                safe, reason = check_oneshot_safety(back_trans, back_rot, args.max_trans, args.max_rot)
                if not safe:
                    logger.warning(reason)
                    continue

                if args.no_robot:
                    logger.info("[DRY RUN] Skip back to insert ref")
                else:
                    moving = True
                    ok = execute_move(robot, back_pose, timeout=args.move_timeout)
                    moving = False
                    if ok:
                        new_tcp = get_robot_tcp_pose_mm(robot, robot_cfg)
                        if new_tcp is not None:
                            logger.info("  After back TCP: X=%.2f Y=%.2f Z=%.2f Rx=%.2f Ry=%.2f Rz=%.2f", *new_tcp)

            elif key == ord('i'):
                if moving:
                    logger.warning("Motion in progress, please wait")
                    continue
                if not robot_connected:
                    logger.warning("Robot not connected, cannot read tool TCP")
                    continue
                if current_mode is None:
                    logger.warning("No mode set; press m (insert) or l (take) first to set mode")
                    continue

                if current_mode == "insert":
                    insert_mm = insert_offset_mm
                    insert_cm = args.insert_cm_insert
                else:
                    insert_mm = take_offset_mm
                    insert_cm = args.insert_cm_take

                current_tool_pose = get_tcp_pose_in_tool_mm(
                    robot, robot_cfg, INSERT_TOOL_ID, label=f"tool {INSERT_TOOL_ID}(insert)")
                if current_tool_pose is None:
                    logger.warning("Failed to read tool %d TCP", INSERT_TOOL_ID)
                    continue

                if current_mode == "insert":
                    # 插枪模式: 先移动固定空间偏移, 再沿工具 Z 轴前进
                    offset_pose = [19.606, -119.84, 76.354, 0.021, -0.051, 0.002]  # [X, Y, Z, Rx, Ry, Rz] mm/deg, 手动修改
                    current_matrix = pose_to_matrix(current_tool_pose)
                    offset_matrix = pose_to_matrix(offset_pose)
                    approach_matrix = current_matrix @ offset_matrix
                    approach_pose = matrix_to_pose(approach_matrix)
                    insert_pose = offset_pose_along_tool_axis(approach_pose, float(insert_mm), axis='z')

                    safe, reason = check_oneshot_safety(abs(insert_mm), 0.0, args.max_trans, args.max_rot)
                    if not safe:
                        logger.warning(reason)
                        continue

                    logger.info("Insert [insert]: approach offset -> advance %.2f cm (%.2f mm) along tool Z",
                                insert_cm, insert_mm)
                    logger.info("  Current TCP:  X=%.2f Y=%.2f Z=%.2f Rx=%.2f Ry=%.2f Rz=%.2f", *current_tool_pose)
                    logger.info("  Approach TCP: X=%.2f Y=%.2f Z=%.2f Rx=%.2f Ry=%.2f Rz=%.2f", *approach_pose)
                    logger.info("  Insert TCP:   X=%.2f Y=%.2f Z=%.2f Rx=%.2f Ry=%.2f Rz=%.2f", *insert_pose)

                    if args.no_robot:
                        logger.info("[DRY RUN] Skip insert approach + advance")
                    else:
                        if not ensure_tool_id(robot, INSERT_TOOL_ID, label=f"tool {INSERT_TOOL_ID}(insert)"):
                            continue
                        moving = True
                        ok = execute_move(robot, approach_pose, timeout=args.move_timeout)
                        if ok:
                            logger.info("Approach move complete")
                            ok = execute_move(robot, insert_pose, timeout=args.move_timeout)
                        moving = False
                        if ok:
                            logger.info("Insert advance complete")
                        else:
                            logger.warning("Insert motion failed")

                        try:
                            tcp_after_insert = get_robot_tcp_pose_mm(robot, robot_cfg)
                        except Exception:
                            tcp_after_insert = None

                        if tcp_after_insert is not None:
                            logger.info("  After insert TCP: X=%.2f Y=%.2f Z=%.2f Rx=%.2f Ry=%.2f Rz=%.2f",
                                        *tcp_after_insert)

                        ensure_tool_id(robot, BASE_TOOL_ID, label=f"tool {BASE_TOOL_ID}(flange)")
                else:
                    # 取枪模式: 直接沿工具 Z 轴前进
                    insert_pose = offset_pose_along_tool_axis(current_tool_pose, float(insert_mm), axis='z')
                    safe, reason = check_oneshot_safety(abs(insert_mm), 0.0, args.max_trans, args.max_rot)
                    if not safe:
                        logger.warning(reason)
                        continue

                    logger.info("Insert [take]: advance %.2f cm (%.2f mm) along tool Z-axis", insert_cm, insert_mm)
                    logger.info("  Current TCP: X=%.2f Y=%.2f Z=%.2f Rx=%.2f Ry=%.2f Rz=%.2f", *current_tool_pose)
                    logger.info("  Target TCP:  X=%.2f Y=%.2f Z=%.2f Rx=%.2f Ry=%.2f Rz=%.2f", *insert_pose)

                    if args.no_robot:
                        logger.info("[DRY RUN] Skip %s insert motion", current_mode)
                    else:
                        if not ensure_tool_id(robot, INSERT_TOOL_ID, label=f"tool {INSERT_TOOL_ID}(insert)"):
                            continue
                        moving = True
                        ok = execute_move(robot, insert_pose, timeout=args.move_timeout)
                        moving = False

                        try:
                            tcp_after_insert = get_robot_tcp_pose_mm(robot, robot_cfg)
                        except Exception:
                            tcp_after_insert = None

                        if tcp_after_insert is not None:
                            logger.info("  After %s insert TCP: X=%.2f Y=%.2f Z=%.2f Rx=%.2f Ry=%.2f Rz=%.2f",
                                        current_mode, *tcp_after_insert)

                        ensure_tool_id(robot, BASE_TOOL_ID, label=f"tool {BASE_TOOL_ID}(flange)")

            elif key == ord('f'):
                if moving:
                    logger.warning("Motion in progress, please wait")
                    continue
                if not robot_connected:
                    logger.warning("Robot not connected, cannot execute KEBA force insert")
                    continue
                if args.no_robot:
                    logger.info("[DRY RUN] Skip KEBA force insert")
                    continue
                moving = True
                execute_keba_force_mode(robot, 1)
                moving = False

            elif key == ord('o'):
                if moving:
                    logger.warning("Motion in progress, please wait")
                    continue
                if not robot_connected:
                    logger.warning("Robot not connected, cannot execute KEBA force extract")
                    continue
                if args.no_robot:
                    logger.info("[DRY RUN] Skip KEBA force extract")
                    continue
                moving = True
                execute_keba_force_mode(robot, 3, displace_target=args.force_retract_target)
                moving = False

            elif key == ord('v'):
                flow.gripper.set_speed(15)
                flow.gripper.set_position(32)
                timeout_s = 5.0
                t0 = time.time()
                while True:
                    status = flow.gripper.get_grip_status()
                    if status in (1, 2):
                        logger.info("Gripper action complete (status=%d)", status)
                        break
                    if time.time() - t0 > timeout_s:
                        logger.warning("Gripper action timeout after %.1fs (status=%s)", timeout_s, status)
                        break
                    time.sleep(0.1)
                arm_controller = SMSSTSController("/dev/ttysWK1")
                arm_controller.connect()
                arm_controller.press_trigger()
                arm_controller.disconnect()

            elif key == ord('e'):
                force_ctrl.run_forcecontrol_charge_in()

            elif key == ord('d'):
                force_ctrl.run_ForceControl_OpenCover()

            elif key == ord('s'):
                # 舵机按下 + 力控拔出 + 沿法兰 z 退 60mm + 舵机复位
                arm_controller = SMSSTSController("/dev/ttysWK1")
                arm_controller.connect()
                arm_controller.press_trigger()
                arm_controller.disconnect()

                force_ctrl.run_forcecontrol_charge_out()

                if moving:
                    logger.warning("Motion in progress, please wait")
                    continue
                if not robot_connected:
                    logger.warning("Robot not connected, cannot read tool TCP")
                    continue

                robot.set_speed(100)
                current_tool_pose = get_tcp_pose_in_tool_mm(
                    robot, robot_cfg, INSERT_TOOL_ID, label=f"tool {INSERT_TOOL_ID}(insert)")
                if current_tool_pose is None:
                    logger.warning("Failed to read tool %d TCP", INSERT_TOOL_ID)
                    continue

                retract_mm = -60
                insert_pose = offset_pose_along_tool_axis(current_tool_pose, float(retract_mm), axis='z')
                safe, reason = check_oneshot_safety(abs(retract_mm), 0.0, args.max_trans, args.max_rot)
                if not safe:
                    logger.warning(reason)
                    continue

                logger.info("Take gun: retract %.2f mm along tool Z-axis", retract_mm)
                logger.info("  Current TCP: X=%.2f Y=%.2f Z=%.2f Rx=%.2f Ry=%.2f Rz=%.2f", *current_tool_pose)
                logger.info("  Target TCP:  X=%.2f Y=%.2f Z=%.2f Rx=%.2f Ry=%.2f Rz=%.2f", *insert_pose)

                if args.no_robot:
                    logger.info("[DRY RUN] Skip take-gun retract")
                else:
                    if not ensure_tool_id(robot, INSERT_TOOL_ID, label=f"tool {INSERT_TOOL_ID}(insert)"):
                        continue
                    moving = True
                    ok = execute_move(robot, insert_pose, timeout=args.move_timeout)
                    moving = False

                    try:
                        tcp_after_insert = get_robot_tcp_pose_mm(robot, robot_cfg)
                    except Exception:
                        tcp_after_insert = None

                    if tcp_after_insert is not None:
                        logger.info("  After retract TCP: X=%.2f Y=%.2f Z=%.2f Rx=%.2f Ry=%.2f Rz=%.2f", *tcp_after_insert)

                    ensure_tool_id(robot, BASE_TOOL_ID, label=f"tool {BASE_TOOL_ID}(flange)")

                robot.set_speed(DEFAULT_SPEED)
                arm_controller.connect()
                arm_controller.reset_position()
                arm_controller.disconnect()

            elif key == ord('c'):
                if moving:
                    logger.warning("Motion in progress, please wait")
                    continue
                if not robot_connected:
                    logger.warning("Robot not connected, cannot read tool TCP")
                    continue

                current_tool_pose = get_tcp_pose_in_tool_mm(
                    robot, robot_cfg, INSERT_TOOL_ID, label=f"tool {INSERT_TOOL_ID}(insert)")
                if current_tool_pose is None:
                    logger.warning("Failed to read tool %d TCP", INSERT_TOOL_ID)
                    continue

                before_retract_joint = robot.get_joint_pose()
                retract_pose = offset_pose_along_tool_axis(current_tool_pose, -100.0, axis='z')
                retract_joint = robot.inverse_kinematics(target_pose=retract_pose, initial_joints=before_retract_joint)

                logger.info("Retract 100 mm along tool Z-axis")
                logger.info("  Current TCP: X=%.2f Y=%.2f Z=%.2f Rx=%.2f Ry=%.2f Rz=%.2f", *current_tool_pose)
                logger.info("  Target TCP:  X=%.2f Y=%.2f Z=%.2f Rx=%.2f Ry=%.2f Rz=%.2f", *retract_pose)

                if args.no_robot:
                    logger.info("[DRY RUN] Skip retract (100mm)")
                else:
                    moving = True
                    motion_success = True
                    robot.set_speed(100)
                    ok = execute_move(robot, retract_pose, timeout=args.move_timeout)
                    if ok:
                        logger.info("Retract 100mm complete")
                    else:
                        logger.warning("Retract 100mm failed")
                        motion_success = False
                    moving = False

                    try:
                        tcp_after = get_robot_tcp_pose_mm(robot, robot_cfg)
                    except Exception:
                        tcp_after = None
                    if tcp_after is not None:
                        logger.info("  After retract TCP: X=%.2f Y=%.2f Z=%.2f Rx=%.2f Ry=%.2f Rz=%.2f", *tcp_after)

                    if motion_success:
                        while robot.is_moving():
                            logger.info("Waiting for robot to stop before servo reset...")
                            time.sleep(0.1)
                        logger.info("Auto-trigger servo reset")
                        arm_controller = SMSSTSController("/dev/ttysWK1")
                        arm_controller.connect()
                        arm_controller.reset_position()
                        arm_controller.disconnect()
                    else:
                        logger.warning("Skipping servo reset due to motion failure")
                    robot.set_speed(DEFAULT_SPEED)

                with open('scripts/poses_config.json', 'r', encoding='utf-8') as f:
                    data = json.load(f)
                    data["GUN_HOME2"] = before_retract_joint
                    data["GUN_HOME1"] = retract_joint
                with open('scripts/poses_config.json', 'w', encoding='utf-8') as f:
                    json.dump(data, f, ensure_ascii=False, indent=4)
                flow.update_CFG()

            elif key == ord('w'):
                if moving:
                    logger.warning("Motion in progress, please wait")
                    continue
                if not robot_connected:
                    logger.warning("Robot not connected, cannot read tool TCP")
                    continue

                current_tool_pose = get_tcp_pose_in_tool_mm(
                    robot, robot_cfg, INSERT_TOOL_ID, label=f"tool {INSERT_TOOL_ID}(insert)")
                if current_tool_pose is None:
                    logger.warning("Failed to read tool %d TCP", INSERT_TOOL_ID)
                    continue

                retract_mm = -150
                insert_pose = offset_pose_along_tool_axis(current_tool_pose, float(retract_mm), axis='z')
                safe, reason = check_oneshot_safety(abs(retract_mm), 0.0, args.max_trans, args.max_rot)
                if not safe:
                    logger.warning(reason)
                    continue

                logger.info("Take gun: retract %.2f mm along tool Z-axis", retract_mm)
                logger.info("  Current TCP: X=%.2f Y=%.2f Z=%.2f Rx=%.2f Ry=%.2f Rz=%.2f", *current_tool_pose)
                logger.info("  Target TCP:  X=%.2f Y=%.2f Z=%.2f Rx=%.2f Ry=%.2f Rz=%.2f", *insert_pose)

                if args.no_robot:
                    logger.info("[DRY RUN] Skip take-gun retract")
                else:
                    if not ensure_tool_id(robot, INSERT_TOOL_ID, label=f"tool {INSERT_TOOL_ID}(insert)"):
                        continue
                    moving = True
                    ok = execute_move(robot, insert_pose, timeout=args.move_timeout)
                    moving = False

                    try:
                        tcp_after_insert = get_robot_tcp_pose_mm(robot, robot_cfg)
                    except Exception:
                        tcp_after_insert = None

                    if tcp_after_insert is not None:
                        logger.info("  After retract TCP: X=%.2f Y=%.2f Z=%.2f Rx=%.2f Ry=%.2f Rz=%.2f", *tcp_after_insert)

                    ensure_tool_id(robot, BASE_TOOL_ID, label=f"tool {BASE_TOOL_ID}(flange)")

            elif key == ord('5'):
                current_pose = get_tcp_pose_in_tool_mm(
                    robot, robot_cfg, INSERT_TOOL_ID, label=f"tool {INSERT_TOOL_ID}(insert)")
                if current_pose is None:
                    logger.warning("Failed to read current pose")
                    continue

                current_matrix = pose_to_matrix(current_pose)
                offset_pose = [85.38998138966815, -113.95230931001532, -5.829060832306595, 4.563053297458938, -11.804965761109615, -4.385023510262975]
                offset_matrix = pose_to_matrix(offset_pose)
                target_matrix = current_matrix @ offset_matrix
                target_pose = matrix_to_pose(target_matrix)

                if args.no_robot:
                    logger.info("[DRY RUN] Skip relative offset move + 100mm advance")
                else:
                    moving = True
                    motion_success = True
                    robot.set_speed(100)
                    cart = CartesianPose(
                        x=target_pose[0], y=target_pose[1], z=target_pose[2],
                        rx=target_pose[3], ry=target_pose[4], rz=target_pose[5],
                    )
                    ok = robot.move_and_wait(cart, timeout=args.move_timeout)
                    if ok:
                        logger.info("Relative offset move complete")
                        current_tool_pose = get_robot_tcp_pose_mm(robot, robot_cfg)
                        if current_tool_pose is not None:
                            advance_pose = offset_pose_along_tool_axis(current_tool_pose, 100.0, axis='z')
                            logger.info("Take gun: advance 100 mm along tool Z-axis")
                            logger.info("  Target: X=%.2f Y=%.2f Z=%.2f Rx=%.2f Ry=%.2f Rz=%.2f", *advance_pose)
                            robot.set_speed(100)
                            ok = robot.move_and_wait(CartesianPose(
                                x=advance_pose[0], y=advance_pose[1], z=advance_pose[2],
                                rx=advance_pose[3], ry=advance_pose[4], rz=advance_pose[5],
                            ), timeout=args.move_timeout)
                            if ok:
                                logger.info("Take-gun advance 100mm complete")
                            else:
                                logger.warning("Take-gun advance 100mm failed")
                                motion_success = False
                        else:
                            logger.warning("Failed to read TCP for 100mm advance")
                            motion_success = False
                    else:
                        logger.warning("Relative offset move timed out or failed")
                        motion_success = False
                    moving = False

                    final_pose = get_robot_tcp_pose_mm(robot, robot_cfg)
                    if final_pose is not None:
                        logger.info("  Final: X=%.2f Y=%.2f Z=%.2f mm, Rx=%.2f Ry=%.2f Rz=%.2f deg", *final_pose)

            elif key == ord('a'):
                if moving:
                    logger.warning("Motion in progress, please wait")
                    continue
                if not robot_connected:
                    logger.warning("Robot not connected, cannot read tool TCP")
                    continue
                if takegun_offset is None:
                    logger.warning("No relative offset set; record positions 1 & 2 or load from file first")
                    continue

                current_pose = get_tcp_pose_in_tool_mm(
                    robot, robot_cfg, INSERT_TOOL_ID, label=f"tool {INSERT_TOOL_ID}(insert)")
                if current_pose is None:
                    logger.warning("Failed to read current pose")
                    continue

                current_matrix = pose_to_matrix(current_pose)
                offset_pose = [51.889, -230.636, 292.904, -14.379, 1.694, 0.214]
                offset_matrix = pose_to_matrix(offset_pose)
                target_matrix = current_matrix @ offset_matrix
                target_pose = matrix_to_pose(target_matrix)

                dist_trans, dist_rot = compute_distance(current_pose, target_pose)
                if dist_trans > args.max_trans or dist_rot > args.max_rot:
                    logger.warning("Motion distance too large: trans=%.2f mm (max %.2f), rot=%.2f deg (max %.2f)",
                                   dist_trans, args.max_trans, dist_rot, args.max_rot)
                    response = input("Continue? (y/n): ")
                    if response.lower() != 'y':
                        continue

                logger.info("Applying relative offset:")
                logger.info("  Current:  X=%.2f Y=%.2f Z=%.2f mm, Rx=%.2f Ry=%.2f Rz=%.2f deg", *current_pose)
                logger.info("  Target:   X=%.2f Y=%.2f Z=%.2f mm, Rx=%.2f Ry=%.2f Rz=%.2f deg", *target_pose)

                if args.no_robot:
                    logger.info("[DRY RUN] Skip relative offset move + 123mm advance")
                else:
                    moving = True
                    motion_success = True
                    robot.set_speed(100)
                    cart = CartesianPose(
                        x=target_pose[0], y=target_pose[1], z=target_pose[2],
                        rx=target_pose[3], ry=target_pose[4], rz=target_pose[5],
                    )
                    ok = robot.move_joint_and_wait(cart, speed=10, timeout=args.move_timeout)
                    if ok:
                        logger.info("Relative offset move complete")
                        current_tool_pose = get_robot_tcp_pose_mm(robot, robot_cfg)
                        if current_tool_pose is not None:
                            advance_pose = offset_pose_along_tool_axis(current_tool_pose, 123.0, axis='z')
                            logger.info("Take gun: advance 123 mm along tool Z-axis")
                            logger.info("  Target: X=%.2f Y=%.2f Z=%.2f Rx=%.2f Ry=%.2f Rz=%.2f", *advance_pose)
                            robot.set_speed(30)
                            ok = robot.move_and_wait(CartesianPose(
                                x=advance_pose[0], y=advance_pose[1], z=advance_pose[2],
                                rx=advance_pose[3], ry=advance_pose[4], rz=advance_pose[5],
                            ), timeout=args.move_timeout)
                            if ok:
                                logger.info("Take-gun advance 123mm complete")
                            else:
                                logger.warning("Take-gun advance 123mm failed")
                                motion_success = False
                        else:
                            logger.warning("Failed to read TCP for 123mm advance")
                            motion_success = False
                    else:
                        logger.warning("Relative offset move timed out or failed")
                        motion_success = False
                    moving = False

                    final_pose = get_robot_tcp_pose_mm(robot, robot_cfg)
                    if final_pose is not None:
                        logger.info("  Final: X=%.2f Y=%.2f Z=%.2f mm, Rx=%.2f Ry=%.2f Rz=%.2f deg", *final_pose)

                    robot.set_speed(DEFAULT_SPEED)
                    if motion_success:
                        while robot.is_moving():
                            logger.info("Waiting for robot to stop before gripper action...")
                            time.sleep(0.1)
                        logger.info("Auto-trigger gripper close + servo press")
                        flow.gripper.set_speed(30)
                        flow.gripper.set_force(75)
                        flow.gripper.set_position(32)
                        timeout_s = 5.0
                        t0 = time.time()
                        while True:
                            status = flow.gripper.get_grip_status()
                            if status in (1, 2):
                                logger.info("Gripper action complete (status=%d)", status)
                                break
                            if time.time() - t0 > timeout_s:
                                logger.warning("Gripper action timeout after %.1fs (status=%s)", timeout_s, status)
                                break
                            time.sleep(0.1)
                        arm_controller = SMSSTSController("/dev/ttysWK1")
                        arm_controller.connect()
                        arm_controller.press_trigger()
                        arm_controller.disconnect()
                    else:
                        logger.warning("Skipping gripper+servo due to motion failure")

            elif key == ord('0'):
                if moving:
                    logger.warning("Motion in progress, please wait")
                    continue
                if not robot_connected:
                    logger.warning("Robot not connected, cannot read tool TCP")
                    continue

                current_tool_pose = get_tcp_pose_in_tool_mm(
                    robot, robot_cfg, INSERT_TOOL_ID, label=f"tool {INSERT_TOOL_ID}(insert)")
                if current_tool_pose is None:
                    logger.warning("Failed to read tool %d TCP", INSERT_TOOL_ID)
                    continue

                retract_mm = -120
                insert_pose = offset_pose_along_tool_axis(current_tool_pose, float(retract_mm), axis='z')
                safe, reason = check_oneshot_safety(abs(retract_mm), 0.0, args.max_trans, args.max_rot)
                if not safe:
                    logger.warning(reason)
                    continue

                logger.info("Debug: retract %.2f mm along tool Z-axis", retract_mm)
                logger.info("  Current TCP: X=%.2f Y=%.2f Z=%.2f Rx=%.2f Ry=%.2f Rz=%.2f", *current_tool_pose)
                logger.info("  Target TCP:  X=%.2f Y=%.2f Z=%.2f Rx=%.2f Ry=%.2f Rz=%.2f", *insert_pose)

                if args.no_robot:
                    logger.info("[DRY RUN] Skip retract")
                else:
                    if not ensure_tool_id(robot, INSERT_TOOL_ID, label=f"tool {INSERT_TOOL_ID}(insert)"):
                        continue
                    moving = True
                    ok = execute_move(robot, insert_pose, timeout=args.move_timeout)
                    moving = False

                    try:
                        tcp_after_insert = get_robot_tcp_pose_mm(robot, robot_cfg)
                    except Exception:
                        tcp_after_insert = None

                    if tcp_after_insert is not None:
                        logger.info("  After retract TCP: X=%.2f Y=%.2f Z=%.2f Rx=%.2f Ry=%.2f Rz=%.2f", *tcp_after_insert)

                    ensure_tool_id(robot, BASE_TOOL_ID, label=f"tool {BASE_TOOL_ID}(flange)")

            elif key == ord('n'):
                # 取小盖对准后的相对运动
                current_pose_n = robot.get_tcp_pose()
                current_matrix_n = pose_to_matrix(current_pose_n)
                offset_pose_cover = [-2.515, -153.797, 267.396, -2.225, 7.054, -3.599]
                offset_matrix_n = pose_to_matrix(offset_pose_cover)
                target_matrix_n = current_matrix_n @ offset_matrix_n
                target_pose_n = matrix_to_pose(target_matrix_n)
                take_cover_pose = robot.relative_tool_pose(dz=50, init_pose=target_pose_n).to_list()
                current_joint = robot.get_joint_pose()
                target_joint = robot.inverse_kinematics(target_pose=target_pose_n, initial_joints=current_joint)
                take_cover_joint = robot.inverse_kinematics(target_pose=take_cover_pose, initial_joints=current_joint)
                robot.move_by_joint_list(joints=[target_joint, take_cover_joint], speeds=[25, 15])

                if not already_take_inner_cover:
                    with open('scripts/poses_config.json', 'r', encoding='utf-8') as f:
                        data = json.load(f)
                        data["PUSH_POINT1"] = target_pose_n
                        data["PUSH_POINT2"] = take_cover_pose
                    with open('scripts/poses_config.json', 'w', encoding='utf-8') as f:
                        json.dump(data, f, ensure_ascii=False, indent=4)
                    flow.update_CFG()
                    logger.info('PUSH POINT1 POINT2 已写入json.')

            elif key == ord('1'):
                robot.move_joint([112.196, 99.884, -56.131, 128.446, -5.912, -17.849], speed=40)

            elif key == ord('2'):
                robot.set_speed(100)
                robot.move_linear(CartesianPose(585.525, 300.417, 318.319, 114.3886, -31.4888, 134.5344))

            elif key == ord('4'):
                robot.set_speed(100)
                robot.move_linear(CartesianPose(697.509, -202.016, 184.404, 105.993, -26.083, 27.85))

            elif key == ord('6'):
                robot.move_joint([6.938, -67.507, 83.516, 140.491, 86.041, -90.24])

            elif key == ord('7'):
                robot.move_joint([6.364, -77.978, 58.77, 126.224, 86.605, -90.345])

            elif key == ord('8'):
                # 舵机按下
                arm_controller = SMSSTSController("/dev/ttysWK1")
                arm_controller.connect()
                arm_controller.press_trigger()
                arm_controller.disconnect()

            elif key == ord('9'):
                # 舵机复位
                arm_controller = SMSSTSController("/dev/ttysWK1")
                arm_controller.connect()
                arm_controller.reset_position()
                arm_controller.disconnect()

            elif key == ord('z'):
                robot.move_joint([85.793, 91.365, -66.574, 139.191, -2.617, -18.839], speed=25)

            elif key == ord('g'):
                if not outer_cover_is_opened:
                    flow.run(1)
                else:
                    flow.run(8)

            elif key == ord('h'):
                flow.run(2)
                already_take_inner_cover = True

            elif key == ord('j'):
                flow.run(3)

            elif key == ord('k'):
                flow.run(4)
                already_return_gun = True

            elif key == ord('p'):
                flow.run(7)
                flow.run(6)


    finally:
        stop_event.set()
        det_thread.join(timeout=2.0)
        cv2.destroyAllWindows()

        if camera is not None:
            camera.close()
        if robot_connected:
            flow.disconnect()


if __name__ == '__main__':
    main()
