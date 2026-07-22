#!/usr/bin/env python3
"""
充电枪插入/拔出精简全流程自动化 | Streamlined Insert/Extract Pipeline (v5.0)

基于 v4.7.4 修改而来。将 STATE_2 的 ArUco 插枪对准替换为基于 YOLO+椭圆轮廓
(Contour) 的视觉对准。取枪移动采用固定偏移，不依赖视觉对准。
v5 精简版：移除取枪 ArUco 检测及光照鲁棒线程，仅保留 contour 检测+自适应曝光。

v5.0 变更:
    - STATE_2: ArUco 插枪对准 → Contour (YOLO+椭圆 PnP) 对准
    - 新增 contour PnP 时域平滑 (EMA)、PnP 参考引导、物理合理性校验、TCP 旋转校验
    - 检测线程内置 contour 自适应曝光
    - 移除取枪 ArUco 检测、--lighting-robust 光照鲁棒线程，精简为纯 contour 管线

状态机流程 (State Machine Flow):
    STATE_1  → 移动至对准初始点（当前占位：移动到 INIT_JOINT）
    STATE_2  → 自动多次视觉对准 (插枪 Contour) + 写 INSERT_BEFORE_TEMPLATE
    STATE_3  → 取枪移动（固定偏移，无视觉对准）
    STATE_4  → 固定偏移后沿法兰z前进 + 夹爪闭合（不按舵机）
    STATE_5  → 沿法兰z退出
    STATE_6  → 插枪前运动
    STATE_7  → 力控插枪
    STATE_8  → 力控拔枪
    STATE_9  → 归枪运动
    STATE_10 → 回到 FINAL_POINT

    IDLE → 等待 UDS 触发或手动按键操作
    任何步骤失败或按 'q'/ESC 中止自动流程 → 回到 IDLE

手动按键 (Manual Keys, IDLE 状态下):
    按键 'r': 记录当前 Contour 位姿为插枪参考，同步保存法兰坐标系下的参考 TCP
    按键 'f': 手动启动全流程（等效 UDS 触发）
    按键 'q' / ESC: 退出

用法 (Usage):
    python scripts/oneshot_move_contour_insert_auto_brightness_v5.py --camera mecheye
    python scripts/oneshot_move_contour_insert_auto_brightness_v5.py --camera mecheye --no-robot
"""

import argparse
import logging
import os
import sys
import threading
import time
import fcntl
import json
import socket
import asyncio
from contextlib import contextmanager

_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _ROOT not in sys.path:
    sys.path.insert(0, _ROOT)

from enum import IntEnum

import cv2
import numpy as np

# --- robovision 核心 ---
from robovision.cameras import build_camera
from robovision.config.loader import get_config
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
    compute_pose_error, compute_pose_error_in_frame,
)
from robovision.detection.yolo import (YOLOv5, filter_box, clip)
from robovision.detection.contour import (
    extract_candidates, extract_candidates_fallback, pose_estimation
)

# --- 第三方驱动 ---
from crobot_driver_interface import CartesianPose
from scripts.cover_main_bak_run import CoverActionFlow
from gripper_controller import GripperController
from relative_move import load_offset_from_file

from Intergration.FTServo_Linux_main.examples.sms_sts_driver import SMSSTSController

from third_party.force_control_crp import RobotController, BridgeCRobotAdapter
from voice_prompt import start_loop, stop_loop

# ── Unix Domain Socket 服务（接收外部进程自动化控制信号） ──
SOCK = "/tmp/auto_gun.sock"

async def to_thread(func,/,*args,**kwargs):
    loop = asyncio.get_event_loop()
    return await loop.run_in_executor(None,func,*args,**kwargs)

# ── 自动化状态机 | Auto State Machine ──
class AutoState(IntEnum):
    IDLE = -1
    STATE_1_MOVE_ALIGN_POINT = 1
    STATE_2_ALIGN_INSERT = 2
    STATE_3_TAKE_MOVE = 3
    STATE_4_OFFSET_A = 4
    STATE_5_RETRACT_C = 5
    STATE_6_PRE_INSERT = 6
    STATE_7_FORCE_IN = 7
    STATE_8_FORCE_OUT = 8
    STATE_9_RETURN_GUN = 9
    STATE_10_FINAL_POINT = 10

# ── UDS 触发事件（线程安全） ──
auto_trigger_event = threading.Event()
trigger_count = 0
auto_trigger_time = None
global fullworkflow

def trigger_control(auto_gun: int):
    global trigger_count, auto_trigger_time
    trigger_count += 1
    logger.info("[trigger_control] auto_insert_gun=%s (第%d次)", auto_gun, trigger_count)
    if auto_gun == 1:
        auto_trigger_time = time.time()
        auto_trigger_event.set()
        fullworkflow()

def _socket_server():
    if os.path.exists(SOCK):
        os.unlink(SOCK)
    srv = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
    srv.bind(SOCK)
    srv.listen(1)
    logger.info("[UDS] 监听 %s", SOCK)
    while True:
        conn, _ = srv.accept()
        with conn:
            data = conn.recv(4096)
            if data:
                for line in data.decode().split("\n"):
                    if line.strip():
                        try:
                            payload = json.loads(line)
                            logger.info("[UDS] 收到信号: %s", payload)
                            trigger_control(payload.get("auto_insert_gun", 0))
                        except json.JSONDecodeError:
                            logger.warning("[UDS] 收到无效 JSON: %s", line.strip())


# --- 本地辅助 ---
def check_oneshot_safety(trans_mm, rot_deg, max_trans, max_rot):
    if trans_mm > max_trans:
        return False, (f"平移 {trans_mm:.1f} mm 超过阈值 {max_trans:.1f} mm，请手动移近后重试或增大 --max-trans")
    if rot_deg > max_rot:
        return False, (f"旋转 {rot_deg:.2f} deg 超过阈值 {max_rot:.1f} deg，请手动调整姿态后重试或增大 --max-rot")
    return True, ""


def pick_stable_alignment_context(contexts, max_spread_mm):
    if not contexts:
        return None, None
    ordered = sorted(contexts, key=lambda item: float(item["contour_norm"]))
    spread = float(ordered[-1]["contour_norm"] - ordered[0]["contour_norm"])
    if spread > float(max_spread_mm):
        return None, spread
    return ordered[len(ordered) // 2], spread


def should_finish_alignment(attempt, contour_norm_mm, success_mm=1.0, min_attempts=2):
    return int(attempt) >= int(min_attempts) and float(contour_norm_mm) <= float(success_mm)


def ensure_tool_id(robot, tool_id, label=None):
    return True

def get_tcp_pose_in_tool(robot, tool_id, label=None):
    return robot.get_tcp_pose()


# ============================================================
# contour 辅助函数
# ============================================================

def detect_contour_pose(image, yolo_model, intrinsic, dist,
                        conf_thresh=0.5, iou_thresh=0.5,
                        subpix=False, inverse=True,
                        rvec_guess=None, tvec_guess=None,
                        refine_ba=False, ba_loss_scale=2.0):
    """检测椭圆轮廓并估计位姿 (用于插枪), 可选 PnP 初值引导抑制帧间跳变"""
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
        logger.debug("ROI当前亮度: %s", brightness)

        ellipses = extract_candidates(img_crop)
        if not ellipses or len(ellipses) == 0:
            logger.debug("Contour detection failed (ROI: %s)", f"{left},{top},{right},{bottom}")
            ellipses = extract_candidates_fallback(img_crop)

        if not ellipses or len(ellipses) == 0:
            result[0] = {
                'raw_corners': None, 'filtered_corners': None,
                'rvec_m2c': None, 'tvec_m2c': None,
                'R_m2c': None, 'euler_m2c_zyx': None,
                'reproj_err': 0, 'method': 'CONTOUR_PNP', 'status': 'OK',
                'marker_length': RADIUS * 2,
                'rectangle': [(left, top), (right, bottom)],
                'sample_points': None, 'ellipses': None,
                'brightness': brightness, 'ba': None,
            }
        else:
            ellipse_l_c, ellipse_r_c = ellipses[0][0], ellipses[0][1]
            ellipse_l = [
                (ellipse_l_c[0][0] + left, ellipse_l_c[0][1] + top),
                ellipse_l_c[1], ellipse_l_c[2]
            ]
            ellipse_r = [
                (ellipse_r_c[0][0] + left, ellipse_r_c[0][1] + top),
                ellipse_r_c[1], ellipse_r_c[2]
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

    except Exception:
        logger.error("直流口检测失败")
        return {}

    return result


def adaptive_exposure(exposure, brightness, target=100):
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
    T = np.eye(4)
    R, _ = cv2.Rodrigues(rvec.reshape(3, 1))
    T[:3, :3] = R
    T[:3, 3] = tvec.flatten()
    return T


def contour_prior_to_matrix(prior):
    if not prior.get('valid') or prior['smooth_rvec'] is None:
        return None
    return rvec_tvec_to_matrix(prior['smooth_rvec'], prior['smooth_tvec'])


def _check_pnp_physics(rvec, tvec):
    if tvec[2, 0] < _PNP_MIN_Z_MM:
        return False, f"contour behind camera: tz={tvec[2,0]:.1f} mm"

    dist = float(np.linalg.norm(tvec))
    if dist > _PNP_MAX_DIST_MM:
        return False, f"contour too far: dist={dist:.1f} mm"

    R, _ = cv2.Rodrigues(rvec.reshape(3, 1))
    facing = float(R[2, 2])
    if facing > _PNP_MIN_FACING_DOT:
        return False, f"contour facing wrong way: R[2,2]={facing:.3f}"

    return True, ""


def _check_target_rotation(T_g2b_target, T_g2b_ref):
    R_target = T_g2b_target[:3, :3]
    R_ref = T_g2b_ref[:3, :3]

    R_diff = R_target.T @ R_ref
    cosv = (np.trace(R_diff) - 1.0) / 2.0
    cosv = float(min(1.0, max(-1.0, cosv)))
    rot_diff_deg = float(np.degrees(np.arccos(cosv)))

    if rot_diff_deg > _TCP_ROT_TOLERANCE_DEG:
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


logging.basicConfig(level=logging.INFO, format='[%(levelname)s] %(name)s: %(message)s')
logger = logging.getLogger(__name__)

cv2.setNumThreads(1)
cv2.setUseOptimized(True)

# ============================================================
# 常量 | Constants
# ============================================================

DEFAULT_MAX_TRANS_MM = 420.0
DEFAULT_MAX_ROT_DEG = 50.0
DEFAULT_SPEED = 50
MOVE_TIMEOUT = 30.0
INSERT_TOOL_ID = 0
BASE_TOOL_ID = 0

# 关节角 (deg)
INIT_JOINT = [109.366, 96.041, -61.862, 141.312, 0.516, -61.213]

# 笛卡尔偏移位姿 [x, y, z, rx, ry, rz] (mm/deg)
INSERT_BEFORE_OFFSET_POSE = [-13.386, -33.344, 32.598, 4.157, 6.754, -2.257]
TAKEGUN_OFFSET_POSE = [24.966, -77.474, 282.958, 10.544, 2.743, 0.698]

_FONT = cv2.FONT_HERSHEY_SIMPLEX
_FONT_SCALE = 0.5
_FONT_THICK = 1
PROMPT_TEXT_COLOR = (255, 255, 255)
_TAKEGUN_OFFSET_FILE = "data/relative_offset_takegun.txt"
_POSES_FILE = "data/relative_poses_takegun.txt"
_CHARGING_OFFSET_FILE = "data/relative_offset_charging.txt"

# --- contour 参数 ---
CENTER_LEFT = [-17.0, 0., 0.]
CENTER_RIGHT = [17.0, 0, 0]
RADIUS = 6.1

# 相机初始化参数
INIT_GAIN = 10
INIT_EXPOSURE = 40000

TARGET_BRIGHTNESS = 100
TOLERANCE = 10

# contour PnP 时域状态参数
_CONTOUR_EMA_ALPHA = 0.35
_CONTOUR_MAX_REPROJ = 100.0
_CONTOUR_MAX_LOST_FRAMES = 15
_CONTOUR_JUMP_GUARD_MM = 100.0

# PnP 解物理合理性校验
_PNP_MIN_Z_MM = 300.0
_PNP_MAX_DIST_MM = 800.0
_PNP_MIN_FACING_DOT = -0.3

# TCP 旋转校验
_TCP_ROT_TOLERANCE_DEG = 30.0

# contour debug 保存路径
_CONTOUR_DEBUG_DIR = "/tmp"


# ============================================================
# 细粒度运动分段计时器 | Motion Segment Timer
# ============================================================

class MotionSegmentTimer:
    def __init__(self, robot, robot_cfg, robot_connected, output_dir="data"):
        self._segments = []
        self._robot = robot
        self._robot_cfg = robot_cfg
        self._robot_connected = robot_connected
        self._output_dir = output_dir
        self._step_name = "UNKNOWN"
        self._seg_idx = 0
        self._start_time = time.time()

    def set_step(self, name):
        self._step_name = name
        self._seg_idx = 0

    @staticmethod
    def _format_pose(pose):
        if pose is None:
            return "N/A"
        return "X=%.2f Y=%.2f Z=%.2f Rx=%.2f Ry=%.2f Rz=%.2f" % tuple(pose)

    @staticmethod
    def _pose_csv(pose):
        if pose is None:
            return "N/A"
        return ", ".join("%.2f" % v for v in pose)

    def _read_tcp(self):
        if not self._robot_connected or self._robot is None:
            return None
        try:
            tcp = self._robot.get_tcp_pose()
            if tcp is None:
                return None
            pose = [float(v) for v in tcp]
            unit = getattr(self._robot_cfg, 'tcp_position_unit', 'mm')
            if unit == 'm':
                pose[:3] = [v * 1000.0 for v in pose[:3]]
            elif unit != 'mm':
                raise ValueError(f"Unsupported TCP position unit: {unit}")
            return pose
        except Exception:
            return None

    @contextmanager
    def segment(self, label):
        seg_idx = self._seg_idx + 1
        self._seg_idx = seg_idx
        tcp_before = self._read_tcp()
        logger.info("[计时] %s | #%d %s 开始", self._step_name, seg_idx, label)
        if tcp_before is not None:
            logger.info("[计时]  %s | #%d 位姿(前): %s", self._step_name, seg_idx, self._format_pose(tcp_before))
        t0 = time.time()
        yield
        dt = time.time() - t0
        tcp_after = self._read_tcp()
        logger.info("[计时] %s | #%d %s 完成 耗时=%.3fs", self._step_name, seg_idx, label, dt)
        if tcp_after is not None:
            logger.info("[计时]  %s | #%d 位姿(后): %s", self._step_name, seg_idx, self._format_pose(tcp_after))
        self._segments.append({
            'step': self._step_name, 'idx': seg_idx, 'label': label, 'dt': dt,
            'tcp_before': list(tcp_before) if tcp_before is not None else None,
            'tcp_after': list(tcp_after) if tcp_after is not None else None,
        })

    def export_txt(self, path=None):
        if not self._segments:
            return
        if path is None:
            os.makedirs(self._output_dir, exist_ok=True)
            ts = time.strftime("%Y%m%d_%H%M%S")
            path = os.path.join(self._output_dir, f"timing_log_{ts}.txt")

        total_time = time.time() - self._start_time
        lines = []
        lines.append("=" * 100)
        lines.append("  细粒度运动计时汇总")
        lines.append(f"  工作时间: {time.strftime('%Y-%m-%d %H:%M:%S')}")
        lines.append(f"  总耗时: {total_time:.3f}s")
        lines.append(f"  总运动段数: {len(self._segments)}")
        lines.append("=" * 100)
        lines.append("")

        step_times = {}
        for seg in self._segments:
            sn = seg['step']
            if sn not in step_times:
                step_times[sn] = {'total': 0.0, 'count': 0}
            step_times[sn]['total'] += seg['dt']
            step_times[sn]['count'] += 1

        step_order = list(dict.fromkeys(s['step'] for s in self._segments))
        for sn in step_order:
            info = step_times[sn]
            lines.append("-" * 100)
            lines.append(f"  Step: {sn} | 耗时: {info['total']:.3f}s | {info['count']}段")
            lines.append("-" * 100)
            for seg in self._segments:
                if seg['step'] != sn:
                    continue
                lines.append(f"  #{seg['idx']:<2} {seg['label']:<50} {seg['dt']:.3f}s")
                lines.append(f"      前: {self._pose_csv(seg['tcp_before'])}")
                lines.append(f"      后: {self._pose_csv(seg['tcp_after'])}")

        lines.append("")
        lines.append("=" * 100)
        lines.append("  Step 耗时汇总")
        lines.append("=" * 100)
        for sn in step_order:
            info = step_times[sn]
            lines.append(f"  {sn:<12}: {info['total']:.3f}s ({info['count']}段)")
        lines.append("-" * 100)
        lines.append(f"  {'Total':<12}: {total_time:.3f}s ({len(self._segments)}段)")
        lines.append("=" * 100)

        content = "\n".join(lines)
        with open(path, 'w', encoding='utf-8') as f:
            f.write(content)
        logger.info("[计时] 汇总已导出: %s", path)
        return path


# ============================================================
# 本地辅助函数 | Local Helpers
# ============================================================

def put_text(img, text, y, color=(200, 200, 200)):
    cv2.putText(img, text, (20, y), _FONT, _FONT_SCALE, (0, 0, 0), _FONT_THICK + 2)
    cv2.putText(img, text, (20, y), _FONT, _FONT_SCALE, color, _FONT_THICK)


def tcp_pose_to_mm(tcp_pose, robot_cfg):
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
    try:
        return tcp_pose_to_mm(robot.get_tcp_pose(), robot_cfg)
    except Exception as exc:
        logger.debug("Failed to read TCP: %s", exc)
        return None


def get_tcp_pose_in_tool_mm(robot, robot_cfg, tool_id, label=None):
    try:
        return tcp_pose_to_mm(get_tcp_pose_in_tool(robot, tool_id, label=label), robot_cfg)
    except Exception as exc:
        logger.debug("Failed to read tool %s TCP: %s", label or tool_id, exc)
        return None


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description='充电枪精简全流程自动化 v5.0 (Contour 插枪对准)')
    parser.add_argument('--camera', type=str, default=None,
                        help='cameras.yaml 中的相机名称')
    parser.add_argument('--hand-eye', type=str,
                        default='/home/nvidia/Downloads/HD/HD_0701/data/handeye_eye_in_hand/hand_eye_result_mono.txt',
                        help='手眼标定结果文件（4x4 矩阵）')
    parser.add_argument('--contour-ref', type=str, default='data/contour/contour_pose_ref.txt',
                        help='参考插枪 Contour 位姿文件')
    parser.add_argument('--yolo-model', type=str, default='models/0618.onnx',
                        help="直流充电口检测模型onnx权重")
    parser.add_argument('--subpix', action='store_true', help="开启亚像素优化")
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
    parser.add_argument('--insert-cm-insert', type=float, default=7,
                        help='插枪时沿工具 z 轴前进距离（cm）')
    parser.add_argument('--insert-cm-take', type=float, default=12,
                        help='取枪时沿工具 z 轴前进距离（cm）')
    parser.add_argument('--out-mm', type=float, default=35,
                        help='拔枪时沿工具 z 轴后退距离（内部乘以 10 转换为实际移动量）')
    parser.add_argument('--move-timeout', type=float, default=MOVE_TIMEOUT,
                        help=f'普通运动等待超时秒数（默认 {MOVE_TIMEOUT}）')
    parser.add_argument('--no-inverse', action='store_true',
                        help='关闭 contour PnP 左右互换（默认 inverse=True，适用于镜面反射场景）')
    parser.add_argument('--ba', action='store_true',
                        help='启用光束法平差 (Bundle Adjustment) 优化轮廓 PnP 精度')
    parser.add_argument('--ba-loss-scale', type=float, default=2.0,
                        help='BA 鲁棒损失阈值 (px)，默认 2.0')
    parser.add_argument('--align-min-attempts', type=int, default=3,
                        help='自动对准最少执行次数（默认 3）')
    parser.add_argument('--align-max-attempts', type=int, default=6,
                        help='自动对准最大执行次数（默认 6）')
    parser.add_argument('--align-success-mm', type=float, default=1.0,
                        help='Contour 平移误差成功阈值 mm（默认 1.0）')
    parser.add_argument('--align-settle-s', type=float, default=0.5,
                        help='每次运动后等待画面稳定秒数（默认 0.5）')
    parser.add_argument('--align-stable-samples', type=int, default=5,
                        help='稳定窗口帧数（默认 5）')
    parser.add_argument('--align-stable-timeout-s', type=float, default=5.0,
                        help='等待稳定窗口超时秒数（默认 5.0）')
    parser.add_argument('--align-stable-spread-mm', type=float, default=0.5,
                        help='窗口内误差最大波动 mm（默认 0.5）')
    parser.add_argument('--debug', action='store_true')
    parser.add_argument('--step-mode', action='store_true',
                        help='单步调试模式：每完成一个 step 暂停，按 ENTER 继续下一步')
    parser.add_argument('--debug-start-step', type=int, default=None,
                        help='配合 --step-mode，从指定步骤 N 开始执行（1-10）')
    parser.add_argument('--takegun-offset-file', type=str, default=_TAKEGUN_OFFSET_FILE,
                        help=f'相对位移保存路径（默认 {_TAKEGUN_OFFSET_FILE}）')
    parser.add_argument('--charging-offset-file', type=str, default=_CHARGING_OFFSET_FILE,
                        help=f'相对位移保存路径（默认 {_CHARGING_OFFSET_FILE}）')
    parser.add_argument('--poses-file', type=str, default=_POSES_FILE,
                        help=f'位置1和2保存路径（默认 {_POSES_FILE}）')
    parser.add_argument('--no-need-takegun-align', type=bool, default=False,
                        help='（保留兼容，v4.7.3 取枪移动固定走无对准分支）')
    return parser.parse_args(argv)


def main():
    args = parse_args()
    if args.debug:
        logging.getLogger().setLevel(logging.DEBUG)

    step_mode = args.step_mode
    debug_start_step = args.debug_start_step

    _STEP_EXEC_ORDER = [
        AutoState.STATE_1_MOVE_ALIGN_POINT,
        AutoState.STATE_2_ALIGN_INSERT,
        AutoState.STATE_3_TAKE_MOVE,
        AutoState.STATE_4_OFFSET_A,
        AutoState.STATE_5_RETRACT_C,
        AutoState.STATE_6_PRE_INSERT,
        AutoState.STATE_7_FORCE_IN,
        AutoState.STATE_8_FORCE_OUT,
        AutoState.STATE_9_RETURN_GUN,
        AutoState.STATE_10_FINAL_POINT,
    ]

    # 启动 Unix Domain Socket 监听线程
    threading.Thread(target=_socket_server, daemon=True, name="uds-server").start()

    takegun_offset = None
    charging_offset = None
    already_return_gun = False

    # 加载全局配置
    cfg = get_config()
    robot_cfg = cfg.get_robot(driver=args.robot_driver)

    # 加载手眼标定
    T_c2g = load_hand_eye_result(args.hand_eye)
    logger.info("Hand-eye calibration loaded: t=[%.2f, %.2f, %.2f]",
                T_c2g[0, 3], T_c2g[1, 3], T_c2g[2, 3])

    # --- 加载插枪参考位姿 (Contour + TCP) ---
    T_contour2cam_ref_insert = None
    if os.path.isfile(args.contour_ref):
        ref_pose = load_pose_file(args.contour_ref)[-1]
        T_contour2cam_ref_insert = pose_to_matrix(ref_pose)
        logger.info("Insert contour ref loaded: %s  t=[%.2f, %.2f, %.2f] mm",
                    args.contour_ref, *ref_pose[:3])
    else:
        logger.info("Insert contour ref file not found; move to reference position and press 'r'")

    tcp_ref_path_insert = args.contour_ref.replace('contour_pose_ref', 'tcp_ref')
    T_g2b_ref_insert = None
    if os.path.isfile(tcp_ref_path_insert):
        tcp_ref_pose = load_pose_file(tcp_ref_path_insert)[-1]
        T_g2b_ref_insert = pose_to_matrix(tcp_ref_pose)
        logger.info("Insert ref TCP (tool %d) loaded: t=[%.2f, %.2f, %.2f] mm",
                    BASE_TOOL_ID, *tcp_ref_pose[:3])

    # 加载取枪相对位移偏移量
    loaded_offset = load_offset_from_file(args.takegun_offset_file)
    if loaded_offset is not None:
        takegun_offset = loaded_offset

    charging_offset = load_offset_from_file(args.charging_offset_file)

    # --- 初始化机器人 ---
    flow = CoverActionFlow.__new__(CoverActionFlow)
    flow._connected = False
    flow.gripper = GripperController(port='/dev/ttysWK3', baudrate=115200, slave_id=4)
    with open("/home/nvidia/Downloads/HD/HD_0701/scripts/poses_config.json", "r", encoding="utf-8") as f:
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

    # --- 加载 YOLO 模型 ---
    if not os.path.isfile(args.yolo_model):
        logger.error("YOLO model not found: %s", args.yolo_model)
        sys.exit(1)
    yolo_model = YOLOv5(args.yolo_model)
    logger.info("YOLO model loaded: %s", args.yolo_model)

    # --- 初始化相机 ---
    camera = build_camera(args.camera, cfg)
    camera.open()
    intrinsics = camera.get_intrinsics()
    K = intrinsics.camera_matrix
    dist = intrinsics.dist_coeffs

    camera.set_gain(INIT_GAIN)
    camera.set_exposure_time(INIT_EXPOSURE)

    ref_set_insert = T_contour2cam_ref_insert is not None
    moving = False

    win = f"OneShotInsert_v5 [{args.camera}] [Contour]"
    cv2.namedWindow(win, cv2.WINDOW_NORMAL)
    cv2.resizeWindow(win, 1280, 720)

    # --- 检测线程: Contour only ---
    det_lock = threading.Lock()
    latest_contour = {}
    latest_det_frame = None
    stop_event = threading.Event()

    contour_prior = {'rvec': None, 'tvec': None, 'smooth_rvec': None, 'smooth_tvec': None,
                     'valid': False, 'frames_lost': 0}
    pnp_guide = {'rvec': None, 'tvec': None}

    def _detection_loop():
        nonlocal latest_contour, latest_det_frame
        while not stop_event.is_set():
            ok_d, frm = camera.read_frame()
            if not ok_d or frm is None:
                time.sleep(0.005)
                continue
            frm = frm.copy()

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

            if contour_result and 0 in contour_result and contour_result[0].get('R_m2c') is not None:
                rv = contour_result[0]['rvec_m2c']
                tv = contour_result[0]['tvec_m2c']
                reproj = contour_result[0].get('reproj_err', 0)
                if reproj < _CONTOUR_MAX_REPROJ:
                    with det_lock:
                        was_valid = contour_prior['valid']
                        if was_valid:
                            ok_phys, phys_reason = _check_pnp_physics(rv, tv)
                            if ok_phys:
                                contour_prior['smooth_rvec'] = (_CONTOUR_EMA_ALPHA * rv +
                                    (1.0 - _CONTOUR_EMA_ALPHA) * contour_prior['smooth_rvec'])
                                contour_prior['smooth_tvec'] = (_CONTOUR_EMA_ALPHA * tv +
                                    (1.0 - _CONTOUR_EMA_ALPHA) * contour_prior['smooth_tvec'])
                                contour_prior['rvec'] = rv
                                contour_prior['tvec'] = tv
                                contour_prior['frames_lost'] = 0
                            else:
                                contour_prior['frames_lost'] += 1
                                if contour_prior['frames_lost'] == 1:
                                    logger.warning("PnP physics check failed (EMA): %s — skipping frame", phys_reason)
                        else:
                            ok_phys, phys_reason = _check_pnp_physics(rv, tv)
                            if ok_phys:
                                if rv_ref is not None and tv_ref is not None:
                                    contour_prior['smooth_rvec'] = 0.3 * rv + 0.7 * rv_ref
                                    contour_prior['smooth_tvec'] = 0.3 * tv + 0.7 * tv_ref
                                else:
                                    contour_prior['smooth_rvec'] = rv.copy()
                                    contour_prior['smooth_tvec'] = tv.copy()
                                contour_prior['valid'] = True
                                contour_prior['rvec'] = rv
                                contour_prior['tvec'] = tv
                                contour_prior['frames_lost'] = 0
                                logger.debug("Contour prior initialized (reproj=%.2f px)", reproj)
                            else:
                                contour_prior['frames_lost'] += 1
                                if contour_prior['frames_lost'] == 1:
                                    logger.warning("PnP physics check failed: %s — prior NOT established, will retry", phys_reason)
                else:
                    with det_lock:
                        contour_prior['frames_lost'] += 1
                    if contour_prior['frames_lost'] == 1:
                        logger.warning("Contour reproj too high: %.2f px (max %.0f)", reproj, _CONTOUR_MAX_REPROJ)
                        rect = contour_result[0].get('rectangle')
                        if rect and frm is not None:
                            (left, top), (right, bottom) = rect
                            cv2.imwrite(os.path.join(_CONTOUR_DEBUG_DIR, "contour_debug_full.jpg"), frm)
                            cv2.imwrite(os.path.join(_CONTOUR_DEBUG_DIR, "contour_debug_crop.jpg"), frm[top:bottom, left:right])
                            ellipses = contour_result[0].get('ellipses')
                            if ellipses:
                                dbg = frm[top:bottom, left:right].copy()
                                for e in ellipses:
                                    ec = (int(e[0][0] - left), int(e[0][1] - top))
                                    ea = (int(e[1][0]/2), int(e[1][1]/2))
                                    cv2.ellipse(dbg, ec, ea, e[2], 0, 360, (0,255,0), 2)
                                cv2.imwrite(os.path.join(_CONTOUR_DEBUG_DIR, "contour_debug_ellipse.jpg"), dbg)
                            logger.debug("Debug images saved to %s/contour_debug_*.jpg", _CONTOUR_DEBUG_DIR)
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
                            cv2.imwrite(os.path.join(_CONTOUR_DEBUG_DIR, "contour_debug_crop.jpg"), crop)
                            gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY) if crop.ndim == 3 else crop
                            _, binary = cv2.threshold(gray, 180, 255, cv2.THRESH_BINARY_INV)
                            cv2.imwrite(os.path.join(_CONTOUR_DEBUG_DIR, "contour_debug_binary.jpg"), binary)
                            roi_info = " (ROI crop saved to %s/contour_debug_*.jpg)" % _CONTOUR_DEBUG_DIR
                    logger.warning("Contour detection lost for %d frames%s",
                                contour_prior['frames_lost'], roi_info)

            with det_lock:
                if contour_prior['frames_lost'] > _CONTOUR_MAX_LOST_FRAMES:
                    if contour_prior['valid']:
                        logger.info("Contour prior reset after %d lost frames", contour_prior['frames_lost'])
                    contour_prior['valid'] = False

            # contour 自适应曝光
            if contour_result and 0 in contour_result:
                brightness = contour_result[0].get("brightness")
                if brightness is not None and (brightness < TARGET_BRIGHTNESS - TOLERANCE or brightness > TARGET_BRIGHTNESS + TOLERANCE):
                    exposure = camera.get_exposure_time()
                    target_exposure = adaptive_exposure(exposure, brightness)
                    camera.set_exposure_time(target_exposure)

            with det_lock:
                latest_contour = contour_result
                latest_det_frame = frm

    det_thread = threading.Thread(target=_detection_loop, daemon=True)
    det_thread.start()
    logger.info("Ready: UDS trigger or manual keys r=InsRef(Contour) f=Run q=Quit (contour detection thread started)")

    # --- 细粒度运动计时器 ---
    timer = MotionSegmentTimer(robot, robot_cfg, robot_connected, output_dir="data")

    # --- v5.0: contour 自动对准闭包 ---
    last_valid_trans_err_insert = None

    def _read_alignment_context(marker_type):
        if marker_type != "插枪":
            return None
        with det_lock:
            T_contour2cam_cur = contour_prior_to_matrix(contour_prior)
        if T_contour2cam_cur is None:
            return None
        ref = T_contour2cam_ref_insert
        if ref is None:
            return None
        xyz, norm, rot = compute_pose_error_in_frame(T_contour2cam_cur, ref)
        cur_tcp = get_robot_tcp_pose_mm(robot, robot_cfg)
        if cur_tcp is None:
            return None
        T_g2b_now = pose_to_matrix(cur_tcp)
        T_target = compute_new_tool_pose(
            base_from_tool_old=T_g2b_now,
            cam_from_target_old=T_contour2cam_cur,
            tool_from_cam=T_c2g,
            cam_from_target_new=ref,
        )
        if T_g2b_ref_insert is not None:
            ok_rot, rot_reason = _check_target_rotation(T_target, T_g2b_ref_insert)
            if not ok_rot:
                logger.warning("TCP rotation check failed: %s", rot_reason)
                return None
        t_err, r_err = compute_pose_error(T_g2b_now, T_target)
        return {
            "contour_norm": norm, "contour_rot": rot,
            "trans_err": t_err, "rot_err": r_err,
            "target_pose": matrix_to_pose(T_target),
        }

    def _wait_alignment_context(marker_type):
        time.sleep(args.align_settle_s)
        samples = []
        t0 = time.time()
        while len(samples) < args.align_stable_samples:
            if time.time() - t0 > args.align_stable_timeout_s:
                logger.debug("Stable wait timeout (%d/%d samples)",
                             len(samples), args.align_stable_samples)
                break
            ctx = _read_alignment_context(marker_type)
            if ctx is not None:
                samples.append(ctx)
            time.sleep(0.05)
        if not samples:
            return None
        chosen, spread = pick_stable_alignment_context(samples, args.align_stable_spread_mm)
        if chosen is None:
            logger.debug("Alignment unstable: spread=%.2f mm > %.2f mm",
                         spread or 0, args.align_stable_spread_mm)
            return samples[len(samples) // 2]
        logger.debug("Stable alignment: spread=%.2f mm, n=%d", spread, len(samples))
        return chosen

    # ── 自动化步骤函数 ──

    def _check_abort():
        key = cv2.waitKey(1) & 0xFF
        if key in (ord('q'), 27):
            logger.info("Auto flow aborted by user")
            return True
        return False

    def _execute_auto_align_contour():
        nonlocal moving, last_valid_trans_err_insert
        if T_contour2cam_ref_insert is None:
            logger.warning("Auto-align: contour reference not set for 插枪")
            return False

        moving = True
        align_success = False
        logger.info("=== 自动对准 插枪(Contour) (max=%d, success<%.1fmm, min=%d) ===",
                    args.align_max_attempts, args.align_success_mm, args.align_min_attempts)

        for attempt in range(1, args.align_max_attempts + 1):
            if _check_abort():
                moving = False
                return False
            ctx = _wait_alignment_context("插枪")
            if ctx is None:
                logger.warning("对准 #%d: 未检测到 contour 或无法稳定", attempt)
                break

            if last_valid_trans_err_insert is not None and \
                    abs(ctx["trans_err"] - last_valid_trans_err_insert) > _CONTOUR_JUMP_GUARD_MM:
                logger.warning(
                    "trans_err 跳变 %.1f -> %.1f mm (delta=%.1f mm > guard=%.0f mm)，"
                    "contour prior 可能已污染，自动重置 prior 并跳过本次对准。",
                    last_valid_trans_err_insert, ctx["trans_err"],
                    abs(ctx["trans_err"] - last_valid_trans_err_insert),
                    _CONTOUR_JUMP_GUARD_MM)
                with det_lock:
                    contour_prior['valid'] = False
                break

            last_valid_trans_err_insert = ctx["trans_err"]

            logger.info("对准 #%d/%d: Contour误差=%.2f mm %.2f deg | 运动误差=%.2f mm %.2f deg",
                        attempt, args.align_max_attempts,
                        ctx["contour_norm"], ctx["contour_rot"],
                        ctx["trans_err"], ctx["rot_err"])
            if should_finish_alignment(attempt, ctx["contour_norm"],
                                       args.align_success_mm, args.align_min_attempts):
                logger.info("对准成功: 误差 %.2f mm <= %.2f mm (完成 %d 次)",
                            ctx["contour_norm"], args.align_success_mm, attempt)
                align_success = True
                break
            safe, reason = check_oneshot_safety(ctx["trans_err"], ctx["rot_err"],
                                                args.max_trans, args.max_rot)
            if not safe:
                logger.warning("对准 #%d 安全检查失败: %s", attempt, reason)
                break
            if args.no_robot:
                logger.info("[DRY RUN] 跳过对准运动 #%d", attempt)
                align_success = True
                break
            with timer.segment("对准Contour #%d/%d" % (attempt, args.align_max_attempts)):
                ok = robot.move_and_wait(ctx["target_pose"], speeds=[20], timeout=args.move_timeout)
            if not ok:
                logger.warning("对准 #%d 运动失败", attempt)
                break
            new_tcp = get_robot_tcp_pose_mm(robot, robot_cfg)
            if new_tcp is not None:
                logger.info("  对准 #%d 运动后 TCP: X=%.2f Y=%.2f Z=%.2f Rx=%.2f Ry=%.2f Rz=%.2f",
                            attempt, *new_tcp)
            if new_tcp is not None and T_g2b_ref_insert is not None \
                    and T_contour2cam_ref_insert is not None:
                T_g2b_after = pose_to_matrix(new_tcp)
                base_from_target_ref = T_g2b_ref_insert @ T_c2g @ T_contour2cam_ref_insert
                T_contour2cam_expected = (np.linalg.inv(T_c2g)
                                          @ np.linalg.inv(T_g2b_after)
                                          @ base_from_target_ref)
                rvec_new, _ = cv2.Rodrigues(T_contour2cam_expected[:3, :3])
                tvec_new = T_contour2cam_expected[:3, 3:4]
                with det_lock:
                    pnp_guide['rvec'] = rvec_new
                    pnp_guide['tvec'] = tvec_new
                    contour_prior['valid'] = False
            else:
                with det_lock:
                    contour_prior['valid'] = False

        if not align_success:
            ctx = _wait_alignment_context("插枪")
            if ctx is not None and ctx["contour_norm"] <= args.align_success_mm:
                logger.info("最终检查通过: 误差 %.2f mm <= %.2f mm",
                            ctx["contour_norm"], args.align_success_mm)
                align_success = True

        moving = False
        logger.info("=== 自动对准结束: %s ===", "成功" if align_success else "未达标")

        if robot_connected:
            new_tcp = get_robot_tcp_pose_mm(robot, robot_cfg)
            if new_tcp is not None:
                T_g2b_after = pose_to_matrix(new_tcp)
                if T_g2b_ref_insert is not None:
                    ref_xyz, ref_res_t, ref_res_r = compute_pose_error_in_frame(T_g2b_after, T_g2b_ref_insert)
                    logger.info("插枪 residual (vs ref): trans=%.2f mm, rot=%.2f deg", ref_res_t, ref_res_r)
                    logger.info("  ref axes: dX=%.2f dY=%.2f dZ=%.2f mm", *ref_xyz)
                logger.info("  Actual TCP: X=%.2f Y=%.2f Z=%.2f Rx=%.2f Ry=%.2f Rz=%.2f", *new_tcp)

        return align_success

    def _step_1_move_align_point():
        nonlocal moving
        if _check_abort(): return AutoState.IDLE
        timer.set_step("STATE_1")
        logger.info("=== STATE_1: 移动至对准初始点 ===")
        if robot_connected:
            start_loop("charging_will_start", gap_seconds=7, max_play_seconds=None)
            stop_loop()
            with timer.segment("移动至对准初始点(占位:INIT_JOINT)"):
                moving = True
                temp_joint = [94.792, 78.274, -11.725, 78.318, 16.12, -72.396]
                async def parallel_task():
                    await asyncio.gather(to_thread(flow.gripper.set_position, 100),
                                    to_thread(robot.move_by_joint_list, [INIT_JOINT, temp_joint], [60, 40]))
                asyncio.run(parallel_task())
                moving = False
        else:
            logger.info("[DRY RUN] STATE_1 skipped")
        logger.info("=== STATE_1 完成 ===")
        return AutoState.STATE_2_ALIGN_INSERT

    def _step_2_align_insert():
        nonlocal already_return_gun, moving
        if _check_abort(): return AutoState.IDLE
        timer.set_step("STATE_2")
        logger.info("=== STATE_2: 自动对准插枪 Contour ===")
        if robot_connected:
            success = _execute_auto_align_contour()
            if not success:
                logger.error("STATE_2 失败: 自动对准未达标")
                with timer.segment("对准失败→FINALL_POINT"):
                    moving = True
                    robot.move_by_joint_list(joints=[flow.CFG["FINALL_POINT"]], speeds=[60])
                    moving = False
                return AutoState.IDLE
            if not already_return_gun:
                current_tcp = robot.get_tcp_pose()
                current_matrix = pose_to_matrix(current_tcp)
                offset_pose = INSERT_BEFORE_OFFSET_POSE
                offset_matrix = pose_to_matrix(offset_pose)
                target_matrix = current_matrix @ offset_matrix
                z_offset_pose = [0, 0, -50, 0, 0, 0]
                z_offset_matrix = pose_to_matrix(z_offset_pose)
                target_matrix = target_matrix @ z_offset_matrix
                target_pose = matrix_to_pose(target_matrix)
                with open('/home/nvidia/Downloads/HD/HD_0701/scripts/poses_config.json', 'r', encoding='utf-8') as f:
                    data = json.load(f)
                    data["INSERT_BEFORE_TEMPLATE"] = target_pose
                with open('/home/nvidia/Downloads/HD/HD_0701/scripts/poses_config.json', 'w', encoding='utf-8') as f:
                    json.dump(data, f, ensure_ascii=False, indent=4)
                flow.update_CFG()
        logger.info("=== STATE_2 完成 ===")
        return AutoState.STATE_3_TAKE_MOVE

    def _step_3_take_move():
        nonlocal moving
        if _check_abort(): return AutoState.IDLE
        timer.set_step("STATE_3")
        logger.info("=== STATE_3: 取枪移动（固定偏移，无视觉对准） ===")
        start_loop("taking_gun", gap_seconds=7, max_play_seconds=None)
        stop_loop()

        robot.move_by_joint_list(joints=[[175.206, 57.992, -45.384, 164.558, 26.166, -66.766]],
                                 speeds=[60])

        cur_post = robot.get_tcp_pose()
        cur_tcp_matrix = pose_to_matrix(cur_post)
        offset = [214.868, -109.383, 17.271, 0.004, 0.007, 0.006]
        offset_mat = pose_to_matrix(offset)
        target_mat = cur_tcp_matrix @ offset_mat
        target_pose = matrix_to_pose(target_mat)

        with timer.segment("无对准取枪运动"):
            cart = CartesianPose(
                x=target_pose[0], y=target_pose[1], z=target_pose[2],
                rx=target_pose[3], ry=target_pose[4], rz=target_pose[5],
            )
            ok = robot.move_joint_and_wait(cart, speed=30, timeout=args.move_timeout)
            if ok:
                logger.info("无对准取枪运动完成")
            else:
                logger.warning("无对准取枪运动失败")

        logger.info("=== STATE_3 完成 ===")
        return AutoState.STATE_4_OFFSET_A

    def _step_4_offset_a():
        nonlocal moving
        if _check_abort(): return AutoState.IDLE
        timer.set_step("STATE_4")
        logger.info("=== STATE_4: 固定偏移后沿法兰z前进 + 夹爪闭合（不按舵机） ===")
        if robot_connected:
            current_pose = get_tcp_pose_in_tool_mm(
                robot, robot_cfg, INSERT_TOOL_ID, label=f"tool {INSERT_TOOL_ID}(insert)")
            if current_pose is None:
                logger.error("STATE_4 失败: 无法读取 TCP")
                return AutoState.IDLE
            current_matrix = pose_to_matrix(current_pose)
            offset_pose = TAKEGUN_OFFSET_POSE
            offset_matrix = pose_to_matrix(offset_pose)
            target_matrix = current_matrix @ offset_matrix
            target_pose = matrix_to_pose(target_matrix)
            logger.info("Applying relative offset:")
            logger.info("  Current:  X=%.2f Y=%.2f Z=%.2f mm, Rx=%.2f Ry=%.2f Rz=%.2f deg", *current_pose)
            logger.info("  Target:   X=%.2f Y=%.2f Z=%.2f mm, Rx=%.2f Ry=%.2f Rz=%.2f deg", *target_pose)
            if not args.no_robot:
                moving = True
                motion_success = True
                ok = True
                if ok:
                    logger.info("Relative offset move complete")
                    current_tool_pose = get_robot_tcp_pose_mm(robot, robot_cfg)
                    if current_tool_pose is not None:
                        advance_pose = offset_pose_along_tool_axis(current_tool_pose, 120.0, axis='z')
                        logger.info("Take gun: advance 120 mm along tool Z-axis")
                        logger.info("  Target: X=%.2f Y=%.2f Z=%.2f Rx=%.2f Ry=%.2f Rz=%.2f",
                                    *advance_pose)
                        robot.set_speed(100)
                        with timer.segment("沿法兰z前进120mm"):
                            ok = robot.move_and_wait(advance_pose, speeds=[30], timeout=args.move_timeout)
                        if ok:
                            logger.info("Take-gun advance 120mm complete")
                        else:
                            logger.warning("Take-gun advance 120mm failed")
                            motion_success = False
                    else:
                        logger.warning("Failed to read TCP for 120mm advance")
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
                        time.sleep(0.1)
                    logger.info("Auto-trigger gripper close")
                    with timer.segment("夹爪闭合"):
                        flow.gripper.set_speed(40)
                        flow.gripper.set_force(100)
                        flow.gripper.set_position(0)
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
                else:
                    logger.error("STATE_4 失败: 运动失败")
                    return AutoState.IDLE
        logger.info("=== STATE_4 完成 ===")
        return AutoState.STATE_5_RETRACT_C

    def _step_5_retract_c():
        nonlocal moving
        if _check_abort(): return AutoState.IDLE
        timer.set_step("STATE_5")
        logger.info("=== STATE_5: 沿法兰z退出 + 复位舵机 ===")
        if robot_connected:
            current_tool_pose = get_tcp_pose_in_tool_mm(
                robot, robot_cfg, INSERT_TOOL_ID, label=f"tool {INSERT_TOOL_ID}(insert)")
            if current_tool_pose is None:
                logger.error("STATE_5 失败: 无法读取 TCP")
                return AutoState.IDLE
            before_retract_joint = robot.get_joint_pose()
            retract_pose = offset_pose_along_tool_axis(current_tool_pose, -90.0, axis='z')
            retract_joint = robot.inverse_kinematics(target_pose=retract_pose, initial_joints=before_retract_joint)
            logger.info("Retract 90 mm along tool Z-axis")
            logger.info("  Current TCP: X=%.2f Y=%.2f Z=%.2f Rx=%.2f Ry=%.2f Rz=%.2f", *current_tool_pose)
            logger.info("  Target TCP:  X=%.2f Y=%.2f Z=%.2f Rx=%.2f Ry=%.2f Rz=%.2f", *retract_pose)
            if not args.no_robot:
                moving = True
                motion_success = True
                with timer.segment("沿法兰z退出120mm"):
                    ok = robot.move_and_wait(retract_pose, speeds=[30], timeout=args.move_timeout)
                if ok:
                    logger.info("Retract 120mm complete")
                else:
                    logger.warning("Retract 120mm failed")
                    motion_success = False
                moving = False
                try:
                    tcp_after = get_robot_tcp_pose_mm(robot, robot_cfg)
                except Exception:
                    tcp_after = None
                if tcp_after is not None:
                    logger.info("  After retract TCP: X=%.2f Y=%.2f Z=%.2f Rx=%.2f Ry=%.2f Rz=%.2f", *tcp_after)
                robot.set_speed(DEFAULT_SPEED)
                flow.gripper.brake()
        logger.info("=== STATE_5 完成 ===")
        return AutoState.STATE_6_PRE_INSERT

    def _step_6_pre_insert():
        if _check_abort(): return AutoState.IDLE
        timer.set_step("STATE_6")
        logger.info("=== STATE_6: 插枪前运动 ===")
        logger.info("Auto-trigger servo reset")
        flow.run(3, timer=timer)
        logger.info("=== STATE_6 完成 ===")
        return AutoState.STATE_7_FORCE_IN

    def _step_7_force_in():
        if _check_abort(): return AutoState.IDLE
        timer.set_step("STATE_7")
        logger.info("=== STATE_7: 力控插枪 ===")
        with timer.segment("力控插枪"):
            force_ctrl.run_forcecontrol_charge_in()
            time.sleep(9)
        logger.info("=== STATE_7 完成 ===")
        return AutoState.STATE_8_FORCE_OUT

    def _step_8_force_out():
        if _check_abort(): return AutoState.IDLE
        timer.set_step("STATE_8")
        logger.info("=== STATE_8: 力控拔枪 ===")
        if robot_connected:
            def _servo_close_async():
                arm_controller = SMSSTSController("/dev/ttysWK1")
                arm_controller.connect()
                time.sleep(2)
                arm_controller.press_trigger()
                arm_controller.disconnect()
            async def parallel_task():
                await asyncio.gather(to_thread(_servo_close_async),
                                to_thread(force_ctrl.run_forcecontrol_charge_out))
            with timer.segment("舵机延时按压 + 力控拔枪"):
                asyncio.run(parallel_task())
                time.sleep(9)
            stop_loop()
        logger.info("=== STATE_8 完成 ===")
        return AutoState.STATE_9_RETURN_GUN

    def _step_9_return_gun():
        nonlocal already_return_gun
        if _check_abort(): return AutoState.IDLE
        timer.set_step("STATE_9")
        logger.info("=== STATE_9: 归枪运动 ===")
        flow.run(4, timer=timer)
        already_return_gun = True
        logger.info("=== STATE_9 完成 ===")
        return AutoState.STATE_10_FINAL_POINT

    def _step_10_final_point():
        nonlocal moving
        if _check_abort(): return AutoState.IDLE
        timer.set_step("STATE_10")
        logger.info("=== STATE_10: 回到 FINAL_POINT ===")
        if robot_connected:
            with timer.segment("回到FINAL_POINT"):
                moving = True
                robot.move_by_joint_list(joints=[flow.CFG["FINALL_POINT"]], speeds=[30])
                moving = False
        else:
            logger.info("[DRY RUN] STATE_10 skipped")
        start_loop("charging_finished", gap_seconds=7, max_play_seconds=None)
        stop_loop()
        logger.info("=== STATE_10 完成 === 全流程结束")
        return AutoState.IDLE

    _STEP_DISPATCH = {
        AutoState.STATE_1_MOVE_ALIGN_POINT: _step_1_move_align_point,
        AutoState.STATE_2_ALIGN_INSERT: _step_2_align_insert,
        AutoState.STATE_3_TAKE_MOVE: _step_3_take_move,
        AutoState.STATE_4_OFFSET_A: _step_4_offset_a,
        AutoState.STATE_5_RETRACT_C: _step_5_retract_c,
        AutoState.STATE_6_PRE_INSERT: _step_6_pre_insert,
        AutoState.STATE_7_FORCE_IN: _step_7_force_in,
        AutoState.STATE_8_FORCE_OUT: _step_8_force_out,
        AutoState.STATE_9_RETURN_GUN: _step_9_return_gun,
        AutoState.STATE_10_FINAL_POINT: _step_10_final_point,
    }

    def _execute_auto_step(state):
        fn = _STEP_DISPATCH.get(state)
        if fn is None:
            logger.error("Unknown auto state: %s", state)
            return AutoState.IDLE
        _step_t0 = time.time()
        next_state = fn()
        _step_dt = time.time() - _step_t0
        logger.info("[计时] %s 耗时 %.3f 秒", state.name, _step_dt)
        return next_state

    try:
        _start_state = AutoState.STATE_1_MOVE_ALIGN_POINT
        if debug_start_step is not None:
            if 1 <= debug_start_step <= len(_STEP_EXEC_ORDER):
                _start_state = _STEP_EXEC_ORDER[debug_start_step - 1]
                logger.info("[STEP MODE] 从第 %d 步 %s 开始执行",
                            debug_start_step, _start_state.name)
            else:
                logger.warning("--debug-start-step %d 无效（有效范围 1-%d），从第1步开始",
                               debug_start_step, len(_STEP_EXEC_ORDER))
        fullworkflow = _step_1_move_align_point
        first_move = 0
        auto_state = AutoState.IDLE
        auto_flow_start_time = None
        while True:
            with open('/home/nvidia/Downloads/HD/HD_0701/Intergration/stereo_camera_calib/yrq/first_move.json', 'r', encoding='utf-8') as f:
                fcntl.flock(f, fcntl.LOCK_SH)
                first_move = json.load(f)
                fcntl.flock(f, fcntl.LOCK_UN)

            ok, frame = camera.read_frame()
            if not ok or frame is None:
                if cv2.waitKey(10) & 0xFF in (ord('q'), 27):
                    break
                continue

            with det_lock:
                contour_result = latest_contour

            insertgun_data = contour_result.get(0) if contour_result else None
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
                frame, {}, intrinsics,
                insertgun_data,
                robot_pose=overlay_tcp,
                use_kalman=False,
                robot_connected=robot_connected,
                max_width=DISPLAY_MAX_WIDTH,
                max_height=DISPLAY_MAX_HEIGHT,
            )
            h_disp, w_disp = vis.shape[:2]
            y = 35

            # --- 显示插枪 (Contour) 状态 ---
            if not insertgun_visible:
                put_text(vis, "Insert (Contour) NOT DETECTED", y, (0, 0, 255))
                y += 40
            else:
                put_text(vis, "Insert (Contour): DETECTED", y, (0, 255, 0))
                y += 40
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

            contour_disp_xyz = None
            contour_disp_norm = None
            contour_disp_rot = None

            if T_contour2cam_ref_insert is not None and insertgun_visible:
                R_raw = insertgun_data['R_m2c']
                T_raw = np.eye(4)
                T_raw[:3, :3] = R_raw
                T_raw[:3, 3] = insertgun_data['tvec_m2c'].flatten()
                contour_disp_xyz, contour_disp_norm, contour_disp_rot = compute_pose_error_in_frame(
                    T_raw, T_contour2cam_ref_insert)

            if contour_disp_norm is not None:
                if contour_disp_norm < 2.0:
                    err_color = (0, 255, 0)
                elif contour_disp_norm < 10.0:
                    err_color = (0, 200, 255)
                else:
                    err_color = (0, 0, 255)
                put_text(vis, f"Insert Contour Error: {contour_disp_norm:.2f} mm  {contour_disp_rot:.2f} deg", y, err_color)
                y += 30
                put_text(vis, f"  Insert dX={contour_disp_xyz[0]:+.2f}  dY={contour_disp_xyz[1]:+.2f}  dZ={contour_disp_xyz[2]:+.2f} mm",
                         y, err_color)
                y += 28
            elif not ref_set_insert:
                put_text(vis, "Press r at insert ref position to set contour reference", y, PROMPT_TEXT_COLOR)
                y += 30
            y += 10

            if moving:
                put_text(vis, "MOVING...", y, (0, 100, 255))
                y += 30

            try:
                exp = camera.get_exposure_time()
                gain_db = camera.get_gain()
                if exp is not None:
                    exp_str = f"Exposure: {exp/1000:.2f}ms  Gain: {gain_db:.1f}dB" if gain_db is not None else f"Exposure: {exp/1000:.2f}ms"
                    put_text(vis, exp_str, y, (180, 180, 180))
                    y += 30
            except Exception:
                pass

            ba_flag = " BA" if args.ba else ""
            robot_str = "Robot:ON" if robot_connected else ("Robot:OFF(dry)" if args.no_robot else "Robot:OFF")
            ref_str = f"Ref:Insert{'SET' if ref_set_insert else 'NONE'}"
            auto_state_str = f"State:{auto_state.name}" if auto_state != AutoState.IDLE else ""
            status = (f"V5.0 CONTOUR+AUTO{ba_flag} | {ref_str} | {robot_str} | {auto_state_str} | "
                      "f=Run r=InsRef(Contour) q=Quit")
            put_text(vis, status, h_disp - 15, (140, 140, 140))

            cv2.imshow(win, vis)
            key = cv2.waitKey(1) & 0xFF

            if first_move == 1:
                robot.move_joint(INIT_JOINT, speed=50)
                first_move = 0
                with open('/home/nvidia/Downloads/HD/HD_0701/Intergration/stereo_camera_calib/yrq/first_move.json', 'w', encoding='utf-8') as f:
                    fcntl.flock(f, fcntl.LOCK_EX)
                    json.dump(0, f)
                    f.flush()
                    os.fsync(f.fileno())
                    fcntl.flock(f, fcntl.LOCK_UN)

            # ── 自动化流程状态机 ──
            if auto_state > AutoState.IDLE:
                if key in (ord('q'), 27):
                    logger.info("Auto flow aborted by user")
                    moving = False
                    auto_state = AutoState.IDLE
                    if auto_flow_start_time is not None:
                        logger.info("[计时] 自动流程总耗时（从触发到中止）: %.3f 秒",
                                    time.time() - auto_flow_start_time)
                        auto_flow_start_time = None
                    timer.export_txt()
                    continue
                prev_state = auto_state
                auto_state = _execute_auto_step(auto_state)
                if auto_state == AutoState.IDLE:
                    if auto_flow_start_time is not None:
                        logger.info("[计时] 自动流程总耗时（从触发到11步全部结束）: %.3f 秒",
                                    time.time() - auto_flow_start_time)
                        auto_flow_start_time = None
                    timer.export_txt()
                    logger.info("Auto flow terminated (back to IDLE)")
                elif step_mode:
                    logger.info("[STEP MODE] %s 完成, 下一步: %s | ENTER=继续 q=退出",
                                prev_state.name, auto_state.name)
                    while True:
                        ok_p, frame_p = camera.read_frame()
                        if ok_p and frame_p is not None:
                            vis_p = frame_p.copy()
                            cv2.putText(vis_p, "[STEP MODE] Step done, next: %s" % auto_state.name,
                                        (20, 60), _FONT, 0.7, (0, 255, 255), 2)
                            cv2.putText(vis_p, "  ENTER / SPACE = continue   q = quit",
                                        (20, 95), _FONT, 0.6, (0, 255, 255), 2)
                            cv2.imshow(win, vis_p)
                        key_p = cv2.waitKey(30) & 0xFF
                        if key_p in (13, 32):
                            break
                        if key_p in (ord('q'), 27):
                            logger.info("[STEP MODE] Aborted by user")
                            auto_state = AutoState.IDLE
                            moving = False
                            break
                continue

            # ── IDLE 模式: UDS 触发 + 手动按键 ──
            if key in (ord('q'), 27):
                break

            if auto_trigger_event.is_set():
                auto_trigger_event.clear()
                auto_state = _start_state
                auto_flow_start_time = auto_trigger_time if auto_trigger_time is not None else time.time()
                logger.info("Auto flow triggered by UDS signal")
                continue

            if key == ord('f'):
                auto_state = _start_state
                auto_flow_start_time = time.time()
                logger.info("Auto flow started by manual key 'f'")
                continue

            # --- 手动按键（IDLE 状态下） ---
            if key == ord('r'):
                if not insertgun_visible:
                    logger.warning("No contour detected, cannot save insert reference")
                    continue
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
                logger.info("Insert contour ref saved (robust EMA): t=[%.2f, %.2f, %.2f] mm", *ref_pose_vec[:3])

                if T_g2b_cur is not None:
                    T_g2b_ref_insert = T_g2b_cur
                    save_pose_file(tcp_ref_path_insert, np.array([matrix_to_pose(T_g2b_cur)]))
                    logger.info("Insert ref TCP (tool %d) saved: t=[%.2f, %.2f, %.2f] mm",
                                BASE_TOOL_ID, T_g2b_cur[0, 3], T_g2b_cur[1, 3], T_g2b_cur[2, 3])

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
